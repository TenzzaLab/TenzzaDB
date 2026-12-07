// SPDX-License-Identifier: Apache-2.0
// Private device-and-host helpers shared exclusively among the zero-LibTorch
// multi-variant grouped aggregation translation units (A0..A8).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "include/tqex_grouped_agg_v2_c_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "tcr/tcr_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace tqex_gagg {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint32_t kEmptyRowId = 0xFFFFFFFFu;
constexpr uint64_t kEmptyEntryU64 = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint32_t kInvalidGroupId = 0xFFFFFFFFu;
constexpr uint32_t kA1MaxDomain = 64u;
constexpr uint32_t kA2SmemCap = 256u;
constexpr uint32_t kA2TileRows = 2048u;

static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit ULL required");

// ---------------------------------------------------------------------------
// Host & Device Numeric / Alignment / Bitmask Helpers
// ---------------------------------------------------------------------------

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool CheckedMul(size_t a, size_t b, size_t &out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return false;
    out = a * b;
    return true;
}

inline bool CheckedAdd(size_t a, size_t b, size_t &out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return false;
    out = a + b;
    return true;
}

inline uint64_t NextPow2(uint64_t v) {
    if (v <= 1ULL) return 1ULL;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    v |= v >> 32u;
    return v + 1ULL;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items, uint32_t threads = kBlockThreads) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + static_cast<uint64_t>(threads) - 1ULL) / threads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

__host__ __device__ inline uint64_t NumBitmaskWords(uint64_t rows) {
    return (rows + 63ULL) >> 6u;
}

__host__ __device__ inline uint64_t WordTailMask(uint64_t w, uint64_t num_words, uint64_t n) {
    if (w + 1ULL < num_words) return ~0ULL;
    const uint64_t rem = n & 63ULL;
    return (rem == 0ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__host__ __device__ inline bool IsSignedIntDType(int32_t dt) {
    return dt == TQEX_TCR_I8 || dt == TQEX_TCR_I16 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_I64;
}

__host__ __device__ inline bool IsUnsignedIntDType(int32_t dt) {
    return dt == TQEX_TCR_U8 || dt == TQEX_TCR_U16 || dt == TQEX_TCR_U32 || dt == TQEX_TCR_U64;
}

__host__ __device__ inline bool IsIntegerDType(int32_t dt) {
    return IsSignedIntDType(dt) || IsUnsignedIntDType(dt);
}

__host__ __device__ inline bool IsFloatDType(int32_t dt) {
    return dt == TQEX_TCR_F32 || dt == TQEX_TCR_F64;
}

__host__ __device__ inline bool IsVarOrStdOp(int32_t op) {
    return op == TQEX_GAGG_OP_VAR_SAMP || op == TQEX_GAGG_OP_VAR_POP ||
           op == TQEX_GAGG_OP_STDDEV_SAMP || op == TQEX_GAGG_OP_STDDEV_POP;
}

__host__ __device__ inline bool IsMinMaxOp(int32_t op) {
    return op == TQEX_GAGG_OP_MIN || op == TQEX_GAGG_OP_MAX;
}

__host__ __device__ inline bool IsRowIdMinMaxDType(int32_t dt) {
    return dt == TQEX_TCR_VARCHAR || dt == TQEX_TCR_I128;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TQEX_GAGG_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TQEX_GAGG_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TQEX_GAGG_ERR_INVALID_ARG;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// RAII Stream Fence, Bounded Scratch Tracker, & Device/Host Guards
// ---------------------------------------------------------------------------

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        if (HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming))) return false;
        return !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev != nullptr) (void)hipEventDestroy(ev);
    }
};

struct ScratchBudgetTracker {
    uint64_t budget_bytes = 0ULL; // 0 = unbounded
    uint64_t current_bytes = 0ULL;
    uint64_t peak_bytes = 0ULL;

    bool CanReserve(uint64_t bytes) const {
        if (budget_bytes == 0ULL) return true;
        if (bytes > budget_bytes || current_bytes > budget_bytes - bytes) return false;
        return true;
    }

    bool Reserve(uint64_t bytes) {
        if (!CanReserve(bytes)) return false;
        current_bytes += bytes;
        if (current_bytes > peak_bytes) peak_bytes = current_bytes;
        return true;
    }

    void Release(uint64_t bytes) {
        current_bytes = (bytes >= current_bytes) ? 0ULL : (current_bytes - bytes);
    }

    void RecordUsed(uint64_t bytes) {
        if (bytes > peak_bytes) peak_bytes = bytes;
    }
};

struct DeviceBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;
    ScratchBudgetTracker *tracker = nullptr;

    DeviceBuf() = default;
    DeviceBuf(const DeviceBuf &) = delete;
    DeviceBuf &operator=(const DeviceBuf &) = delete;
    DeviceBuf(DeviceBuf &&o) noexcept : ptr(o.ptr), bytes(o.bytes), tracker(o.tracker) {
        o.ptr = nullptr;
        o.bytes = 0u;
        o.tracker = nullptr;
    }
    DeviceBuf &operator=(DeviceBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            bytes = o.bytes;
            tracker = o.tracker;
            o.ptr = nullptr;
            o.bytes = 0u;
            o.tracker = nullptr;
        }
        return *this;
    }
    ~DeviceBuf() { Reset(); }

    bool Alloc(size_t nbytes, ScratchBudgetTracker *trk = nullptr) {
        Reset();
        const size_t req = (nbytes == 0u) ? kScratchAlign : AlignUp(nbytes);
        if (trk && !trk->Reserve(static_cast<uint64_t>(req))) return false;
        void *p = nullptr;
        if (HipFail(hipMalloc(&p, req))) {
            if (trk) trk->Release(static_cast<uint64_t>(req));
            return false;
        }
        ptr = p;
        bytes = req;
        tracker = trk;
        return true;
    }

    void Reset() {
        if (ptr != nullptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
        }
        if (tracker != nullptr && bytes > 0u) {
            tracker->Release(static_cast<uint64_t>(bytes));
        }
        bytes = 0u;
        tracker = nullptr;
    }

    template <typename T>
    T *As() const {
        return static_cast<T *>(ptr);
    }
};

struct PinnedHostBuf {
    void *ptr = nullptr;
    size_t bytes = 0u;

    PinnedHostBuf() = default;
    PinnedHostBuf(const PinnedHostBuf &) = delete;
    PinnedHostBuf &operator=(const PinnedHostBuf &) = delete;
    ~PinnedHostBuf() { Reset(); }

    bool Alloc(size_t nbytes) {
        Reset();
        const size_t req = (nbytes == 0u) ? 64u : AlignUp(nbytes, 64u);
        void *p = nullptr;
        if (HipFail(hipHostMalloc(&p, req))) return false;
        ptr = p;
        bytes = req;
        return true;
    }

    void Reset() {
        if (ptr != nullptr) {
            (void)hipHostFree(ptr);
            ptr = nullptr;
        }
        bytes = 0u;
    }

    template <typename T>
    T *As() const {
        return static_cast<T *>(ptr);
    }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;

    BumpAlloc() = default;
    BumpAlloc(uint8_t *b, size_t c) : base(b), cap(c), off(0u) {}

    void Reset() { off = 0u; }

    void *AllocBytes(size_t nbytes) {
        const size_t aligned = AlignUp(nbytes == 0u ? kScratchAlign : nbytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }

    template <typename T>
    T *Alloc(size_t count) {
        size_t nbytes = 0u;
        return CheckedMul(count, sizeof(T), nbytes) ? static_cast<T *>(AllocBytes(nbytes)) : nullptr;
    }
};

// ---------------------------------------------------------------------------
// Device-Copyable Column, Key, Aggregate, & Partial State Descriptors
// ---------------------------------------------------------------------------

struct GaggDeviceCol {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    uint64_t row_count;
    uint64_t byte_count;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t _pad[3];
};

inline GaggDeviceCol MakeDeviceCol(const TqexTcrColumnView &v) {
    GaggDeviceCol c{};
    c.data = v.data;
    c.offsets = v.offsets;
    c.lengths = v.lengths;
    c.valid_bits = v.valid_bits;
    c.row_count = v.row_count;
    c.byte_count = v.byte_count;
    c.dtype = v.dtype;
    c.has_nulls = (v.has_nulls != 0u && v.valid_bits != nullptr) ? 1u : 0u;
    return c;
}

struct GaggKeySet {
    uint32_t num_keys;
    uint32_t _pad;
    GaggDeviceCol cols[TQEX_GROUPED_AGG_MAX_KEYS];
};

struct GaggAggDesc {
    int32_t agg_op;
    int32_t distinct_tier_hint;
    GaggDeviceCol val_col;
    const uint64_t *filter_bits;
    uint8_t has_filter;
    uint8_t is_int_avg;
    uint8_t _pad[6];
};

struct GaggAggSet {
    uint32_t num_aggs;
    uint32_t _pad;
    const uint64_t *global_filter;
    GaggAggDesc aggs[TQEX_GROUPED_AGG_MAX_AGGS];
};

struct WelfordState {
    uint64_t count;
    double mean;
    double m2;
};

struct GaggPartialAggState {
    uint64_t u0; // count / sum_i128.lo / ord_key / best_row_id
    uint64_t u1; // sum_i128.hi / valid_cnt
    uint64_t u2; // sum_i128.ext
    uint64_t u3; // sum_i128.cnt / valid_cnt
    double d0;   // sum_f64 / welford.mean
    double d1;   // welford.m2
};

struct AggSoaPtrs {
    uint64_t *u64_a;  // count / lo / ord_key
    uint64_t *u64_b;  // hi / cnt (for MIN/MAX fixed, SUM_F64, AVG, VAR)
    uint64_t *u64_c;  // ext (SUM_I128 / int AVG)
    uint64_t *u64_d;  // cnt (SUM_I128)
    double *f64_a;    // sum (SUM_F64, AVG, VAR)
    double *f64_b;    // m2 (VAR)
    double *f64_c;    // corr (VAR)
    uint32_t *row_id; // best_row (MIN/MAX VARCHAR/I128)
    WelfordState *wf; // optional Welford merge accumulator
};

struct AggSoaSet {
    AggSoaPtrs ptrs[TQEX_GROUPED_AGG_MAX_AGGS];
};

struct FlushedSmemKey {
    uint32_t owner_row;
    uint32_t _pad;
    uint64_t hash64;
};

struct SpillHandoff {
    const FlushedSmemKey *d_flushed_keys;
    const GaggPartialAggState *d_flushed_aggs; // [num_flushed * num_aggs]
    uint64_t num_flushed;
    const uint32_t *d_overflow_rows;
    uint64_t num_overflow_rows;
    const uint8_t *d_tile_done; // [num_tiles], 1 = aggregated in SMEM+overflow, 0 = unclaimed
    uint64_t num_tiles;
    uint32_t tile_rows;
};

struct GaggResolvedContext {
    uint64_t row_count = 0ULL;
    GaggKeySet keys{};
    GaggAggSet aggs{};
    TqexTcrColumnView key_views[TQEX_GROUPED_AGG_MAX_KEYS]{};
    TqexTcrColumnView agg_views[TQEX_GROUPED_AGG_MAX_AGGS]{};
    bool has_any_var = false;
    bool has_any_distinct = false;
    std::vector<DeviceBuf> owned_expr_bufs;
};

// ---------------------------------------------------------------------------
// Portable Math, Bitmask, Hash, & DuckDB 1.3.0 Value Accessors
// ---------------------------------------------------------------------------

__host__ __device__ inline bool RowIsValid(const uint64_t *valid_bits, uint64_t row) {
    if (!valid_bits) return true;
    return ((valid_bits[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL;
}

__host__ __device__ inline bool ColRowValid(const GaggDeviceCol &col, uint64_t row) {
    return (col.has_nulls == 0u) || RowIsValid(col.valid_bits, row);
}

__host__ __device__ inline bool RowPassesFilter(const uint64_t *global_filter,
                                                const uint64_t *agg_filter, uint64_t row) {
    if (global_filter != nullptr && !RowIsValid(global_filter, row)) return false;
    if (agg_filter != nullptr && !RowIsValid(agg_filter, row)) return false;
    return true;
}

__host__ __device__ inline bool IsFiniteF64(double x) {
    return (tqex_semantics::DoubleToBits(x) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

__host__ __device__ inline double SqrtF64(double x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return sqrt(x);
#else
    return std::sqrt(x);
#endif
}

__host__ __device__ inline double SignedI128ToDouble(tqex_semantics::SignedI128 v) {
    constexpr double kTwo64 = 18446744073709551616.0;
    if (v.hi < 0) {
        if (v.hi == INT64_MIN && v.lo == 0ULL) return -9223372036854775808.0 * kTwo64;
        tqex_semantics::SignedI128 neg{};
        (void)tqex_semantics::CheckedNegI128(v, neg);
        return -(static_cast<double>(static_cast<uint64_t>(neg.hi)) * kTwo64 +
                 static_cast<double>(neg.lo));
    }
    return static_cast<double>(static_cast<uint64_t>(v.hi)) * kTwo64 + static_cast<double>(v.lo);
}

__host__ __device__ inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__host__ __device__ inline uint64_t CombineHash64(uint64_t seed, uint64_t v) {
    return SplitMix64(seed ^ (v + 0x9E3779B97F4A7C15ULL + (seed << 6u) + (seed >> 2u)));
}

__host__ __device__ inline void GetVarcharSpan(const GaggDeviceCol &col, uint64_t row,
                                               const uint8_t *&ptr_out, uint32_t &len_out) {
    const uint32_t off = col.offsets ? col.offsets[row] : 0u;
    const uint32_t len =
        col.lengths ? col.lengths[row] : (col.offsets ? (col.offsets[row + 1u] - off) : 0u);
    ptr_out = col.data ? (static_cast<const uint8_t *>(col.data) + off) : nullptr;
    len_out = len;
}

__host__ __device__ inline uint64_t LoadPrefix64(const uint8_t *p, uint32_t count) {
    uint64_t out = 0ULL;
    const uint32_t n = (count < 8u) ? count : 8u;
    for (uint32_t i = 0u; i < n; ++i) {
        out |= static_cast<uint64_t>(p[i]) << ((7u - i) * 8u);
    }
    return out;
}

__host__ __device__ inline uint64_t HashVarcharRow(const GaggDeviceCol &col, uint64_t row) {
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return SplitMix64(h ^ (static_cast<uint64_t>(len) << 32u));
}

// Fast Prefix64 short-circuit + exact byte lexicographical comparison (handles embedded NULs).
__host__ __device__ inline int CompareVarcharRows(const GaggDeviceCol &col, uint64_t row_a,
                                                  uint64_t row_b) {
    const uint8_t *pa = nullptr;
    const uint8_t *pb = nullptr;
    uint32_t la = 0u;
    uint32_t lb = 0u;
    GetVarcharSpan(col, row_a, pa, la);
    GetVarcharSpan(col, row_b, pb, lb);
    const uint32_t min_len = (la < lb) ? la : lb;
    const uint32_t min_p = (min_len < 8u) ? min_len : 8u;
    if (min_p > 0u) {
        const uint64_t p64a = LoadPrefix64(pa, min_p);
        const uint64_t p64b = LoadPrefix64(pb, min_p);
        if (p64a != p64b) return (p64a < p64b) ? -1 : 1;
    }
    for (uint32_t i = min_p; i < min_len; ++i) {
        if (pa[i] != pb[i]) return (pa[i] < pb[i]) ? -1 : 1;
    }
    if (la != lb) return (la < lb) ? -1 : 1;
    return 0;
}

__host__ __device__ inline bool VarcharRowsEqual(const GaggDeviceCol &col, uint64_t row_a,
                                                 uint64_t row_b) {
    const uint8_t *pa = nullptr;
    const uint8_t *pb = nullptr;
    uint32_t la = 0u;
    uint32_t lb = 0u;
    GetVarcharSpan(col, row_a, pa, la);
    GetVarcharSpan(col, row_b, pb, lb);
    if (la != lb) return false;
    const uint32_t pbytes = (la < 8u) ? la : 8u;
    if (pbytes > 0u && LoadPrefix64(pa, pbytes) != LoadPrefix64(pb, pbytes)) return false;
    for (uint32_t i = pbytes; i < la; ++i) {
        if (pa[i] != pb[i]) return false;
    }
    return true;
}

// Base-257 order-preserving 7-byte key for VARCHAR (0 = NULL, 1 = "", digit = byte + 1).
__host__ __device__ inline uint64_t EncodeVarcharBase257Key(const GaggDeviceCol &col, uint64_t row,
                                                            uint32_t *len_out = nullptr) {
    if (!ColRowValid(col, row)) {
        if (len_out) *len_out = 0u;
        return 0ULL;
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    GetVarcharSpan(col, row, p, len);
    if (len_out) *len_out = len;
    uint64_t acc = 0ULL;
    for (uint32_t i = 0u; i < 7u; ++i) {
        const uint64_t digit = (i < len) ? (static_cast<uint64_t>(p[i]) + 1ULL) : 0ULL;
        acc = acc * 257ULL + digit;
    }
    return acc + 1ULL;
}

__host__ __device__ inline tqex_semantics::SignedI128 LoadNumericAsI128(const GaggDeviceCol &col,
                                                                        uint64_t row) {
    switch (col.dtype) {
    case TQEX_TCR_I8:
        return tqex_semantics::MakeI128FromI64(static_cast<const int8_t *>(col.data)[row]);
    case TQEX_TCR_I16:
        return tqex_semantics::MakeI128FromI64(static_cast<const int16_t *>(col.data)[row]);
    case TQEX_TCR_I32:
        return tqex_semantics::MakeI128FromI64(static_cast<const int32_t *>(col.data)[row]);
    case TQEX_TCR_I64:
        return tqex_semantics::MakeI128FromI64(static_cast<const int64_t *>(col.data)[row]);
    case TQEX_TCR_U8:
        return tqex_semantics::SignedI128{static_cast<const uint8_t *>(col.data)[row], 0LL};
    case TQEX_TCR_U16:
        return tqex_semantics::SignedI128{static_cast<const uint16_t *>(col.data)[row], 0LL};
    case TQEX_TCR_U32:
        return tqex_semantics::SignedI128{static_cast<const uint32_t *>(col.data)[row], 0LL};
    case TQEX_TCR_U64:
        return tqex_semantics::SignedI128{static_cast<const uint64_t *>(col.data)[row], 0LL};
    case TQEX_TCR_BOOL:
        return tqex_semantics::SignedI128{
            static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row] != 0u), 0LL};
    case TQEX_TCR_I128: {
        const TqexTcrI128 v = static_cast<const TqexTcrI128 *>(col.data)[row];
        return tqex_semantics::SignedI128{v.lo, v.hi};
    }
    default:
        return tqex_semantics::SignedI128{0ULL, 0LL};
    }
}

__host__ __device__ inline double LoadNumericAsDouble(const GaggDeviceCol &col, uint64_t row) {
    switch (col.dtype) {
    case TQEX_TCR_I8:   return static_cast<double>(static_cast<const int8_t *>(col.data)[row]);
    case TQEX_TCR_I16:  return static_cast<double>(static_cast<const int16_t *>(col.data)[row]);
    case TQEX_TCR_I32:  return static_cast<double>(static_cast<const int32_t *>(col.data)[row]);
    case TQEX_TCR_I64:  return static_cast<double>(static_cast<const int64_t *>(col.data)[row]);
    case TQEX_TCR_U8:   return static_cast<double>(static_cast<const uint8_t *>(col.data)[row]);
    case TQEX_TCR_U16:  return static_cast<double>(static_cast<const uint16_t *>(col.data)[row]);
    case TQEX_TCR_U32:  return static_cast<double>(static_cast<const uint32_t *>(col.data)[row]);
    case TQEX_TCR_U64:  return static_cast<double>(static_cast<const uint64_t *>(col.data)[row]);
    case TQEX_TCR_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1.0 : 0.0;
    case TQEX_TCR_F32:  return static_cast<double>(static_cast<const float *>(col.data)[row]);
    case TQEX_TCR_F64:  return static_cast<const double *>(col.data)[row];
    case TQEX_TCR_I128: return SignedI128ToDouble(LoadNumericAsI128(col, row));
    default:            return 0.0;
    }
}

__host__ __device__ inline int64_t LoadIntKeyAsI64(const GaggDeviceCol &col, uint64_t row) {
    switch (col.dtype) {
    case TQEX_TCR_I8:   return static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
    case TQEX_TCR_I16:  return static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
    case TQEX_TCR_I32:  return static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
    case TQEX_TCR_I64:  return static_cast<const int64_t *>(col.data)[row];
    case TQEX_TCR_U8:   return static_cast<int64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TQEX_TCR_U16:  return static_cast<int64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TQEX_TCR_U32:  return static_cast<int64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TQEX_TCR_U64:  return static_cast<int64_t>(static_cast<const uint64_t *>(col.data)[row]);
    case TQEX_TCR_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1LL : 0LL;
    default:            return 0LL;
    }
}

// Unsigned total-order key for <= 64-bit fixed types (DuckDB: -Inf < finite < +Inf < NaN, -0 == +0).
__host__ __device__ inline uint64_t EncodeTotalOrderKey64(const GaggDeviceCol &col, uint64_t row) {
    switch (col.dtype) {
    case TQEX_TCR_I8:
        return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<const int8_t *>(col.data)[row]) ^
                                     0x80u);
    case TQEX_TCR_I16:
        return static_cast<uint64_t>(
            static_cast<uint16_t>(static_cast<const int16_t *>(col.data)[row]) ^ 0x8000u);
    case TQEX_TCR_I32:
        return static_cast<uint64_t>(
            static_cast<uint32_t>(static_cast<const int32_t *>(col.data)[row]) ^ 0x80000000u);
    case TQEX_TCR_I64:
        return static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]) ^
               0x8000000000000000ULL;
    case TQEX_TCR_U8:   return static_cast<const uint8_t *>(col.data)[row];
    case TQEX_TCR_U16:  return static_cast<const uint16_t *>(col.data)[row];
    case TQEX_TCR_U32:  return static_cast<const uint32_t *>(col.data)[row];
    case TQEX_TCR_U64:  return static_cast<const uint64_t *>(col.data)[row];
    case TQEX_TCR_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    case TQEX_TCR_F32:
        return static_cast<uint64_t>(
            tqex_semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
    case TQEX_TCR_F64:
        return tqex_semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
    default:
        return 0ULL;
    }
}

__host__ __device__ inline void DecodeTotalOrderKey64(void *dst, int32_t dtype, uint64_t idx,
                                                      uint64_t key) {
    switch (dtype) {
    case TQEX_TCR_I8:
        static_cast<int8_t *>(dst)[idx] = static_cast<int8_t>(static_cast<uint8_t>(key) ^ 0x80u);
        break;
    case TQEX_TCR_I16:
        static_cast<int16_t *>(dst)[idx] =
            static_cast<int16_t>(static_cast<uint16_t>(key) ^ 0x8000u);
        break;
    case TQEX_TCR_I32:
        static_cast<int32_t *>(dst)[idx] =
            static_cast<int32_t>(static_cast<uint32_t>(key) ^ 0x80000000u);
        break;
    case TQEX_TCR_I64:
        static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(key ^ 0x8000000000000000ULL);
        break;
    case TQEX_TCR_U8:   static_cast<uint8_t *>(dst)[idx] = static_cast<uint8_t>(key); break;
    case TQEX_TCR_U16:  static_cast<uint16_t *>(dst)[idx] = static_cast<uint16_t>(key); break;
    case TQEX_TCR_U32:  static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(key); break;
    case TQEX_TCR_U64:  static_cast<uint64_t *>(dst)[idx] = key; break;
    case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[idx] = (key != 0ULL) ? 1u : 0u; break;
    case TQEX_TCR_F32:
        static_cast<float *>(dst)[idx] =
            tqex_tcr_prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(key));
        break;
    case TQEX_TCR_F64:
        static_cast<double *>(dst)[idx] = tqex_tcr_prim::CanonicalOrderKeyToDouble(key);
        break;
    default:
        break;
    }
}

__host__ __device__ inline uint64_t HashSingleValue(const GaggDeviceCol &col, uint64_t row) {
    switch (col.dtype) {
    case TQEX_TCR_I8:
    case TQEX_TCR_I16:
    case TQEX_TCR_I32:
    case TQEX_TCR_I64:
    case TQEX_TCR_U8:
    case TQEX_TCR_U16:
    case TQEX_TCR_U32:
    case TQEX_TCR_U64:
    case TQEX_TCR_BOOL:
    case TQEX_TCR_F32:
    case TQEX_TCR_F64:
        return SplitMix64(EncodeTotalOrderKey64(col, row));
    case TQEX_TCR_I128: {
        const TqexTcrI128 v = static_cast<const TqexTcrI128 *>(col.data)[row];
        return CombineHash64(SplitMix64(v.lo), SplitMix64(static_cast<uint64_t>(v.hi)));
    }
    case TQEX_TCR_VARCHAR:
        return HashVarcharRow(col, row);
    default:
        return 0ULL;
    }
}

__host__ __device__ inline bool SingleValuesEqual(const GaggDeviceCol &col, uint64_t row_a,
                                                  uint64_t row_b) {
    if (col.dtype == TQEX_TCR_VARCHAR) return VarcharRowsEqual(col, row_a, row_b);
    if (col.dtype == TQEX_TCR_I128) {
        const TqexTcrI128 a = static_cast<const TqexTcrI128 *>(col.data)[row_a];
        const TqexTcrI128 b = static_cast<const TqexTcrI128 *>(col.data)[row_b];
        return a.lo == b.lo && a.hi == b.hi;
    }
    return EncodeTotalOrderKey64(col, row_a) == EncodeTotalOrderKey64(col, row_b);
}

__host__ __device__ inline int CompareSingleValuesNonNull(const GaggDeviceCol &col, uint64_t row_a,
                                                          uint64_t row_b) {
    if (col.dtype == TQEX_TCR_VARCHAR) return CompareVarcharRows(col, row_a, row_b);
    if (col.dtype == TQEX_TCR_I128) {
        return tqex_semantics::CmpI128(LoadNumericAsI128(col, row_a),
                                       LoadNumericAsI128(col, row_b));
    }
    const uint64_t ka = EncodeTotalOrderKey64(col, row_a);
    const uint64_t kb = EncodeTotalOrderKey64(col, row_b);
    return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
}

__host__ __device__ inline uint64_t HashKeyTuple(const GaggKeySet &keys, uint64_t row) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        if (!ColRowValid(keys.cols[k], row)) {
            h = CombineHash64(h, 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(k));
        } else {
            h = CombineHash64(h, HashSingleValue(keys.cols[k], row));
        }
    }
    return (h == 0ULL) ? 1ULL : h;
}

__host__ __device__ inline bool KeyTuplesEqual(const GaggKeySet &keys, uint64_t row_a,
                                               uint64_t row_b) {
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const bool va = ColRowValid(keys.cols[k], row_a);
        const bool vb = ColRowValid(keys.cols[k], row_b);
        if (va != vb) return false;
        if (!va) continue;
        if (keys.cols[k].dtype != TQEX_TCR_VARCHAR) {
            if (!SingleValuesEqual(keys.cols[k], row_a, row_b)) return false;
        }
    }
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        if (keys.cols[k].dtype != TQEX_TCR_VARCHAR) continue;
        const bool va = ColRowValid(keys.cols[k], row_a);
        const bool vb = ColRowValid(keys.cols[k], row_b);
        if (!va && !vb) continue;
        if (!VarcharRowsEqual(keys.cols[k], row_a, row_b)) return false;
    }
    return true;
}

// Canonical total order on multi-key tuples (NULLS FIRST, -Inf < finite < +Inf < NaN, -0 == +0).
__host__ __device__ inline int CompareKeyTuples(const GaggKeySet &keys, uint64_t row_a,
                                                uint64_t row_b) {
    for (uint32_t k = 0u; k < keys.num_keys; ++k) {
        const bool va = ColRowValid(keys.cols[k], row_a);
        const bool vb = ColRowValid(keys.cols[k], row_b);
        if (!va && !vb) continue;
        if (!va) return -1;
        if (!vb) return 1;
        const int cmp = CompareSingleValuesNonNull(keys.cols[k], row_a, row_b);
        if (cmp != 0) return cmp;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Welford Parallel Merge & Finalization (DuckDB 1.3.0 Parity)
// ---------------------------------------------------------------------------

__host__ __device__ inline void WelfordAdd(WelfordState &st, double x) {
    if (st.count == 0ULL) {
        st.count = 1ULL;
        st.mean = x;
        st.m2 = 0.0;
        return;
    }
    const uint64_t n = st.count + 1ULL;
    const double delta = x - st.mean;
    st.mean += delta / static_cast<double>(n);
    const double delta2 = x - st.mean;
    st.m2 += delta * delta2;
    st.count = n;
}

__host__ __device__ inline WelfordState WelfordMerge(WelfordState a, WelfordState b) {
    if (a.count == 0ULL) return b;
    if (b.count == 0ULL) return a;
    WelfordState out{};
    out.count = a.count + b.count;
    const double na = static_cast<double>(a.count);
    const double nb = static_cast<double>(b.count);
    const double n = static_cast<double>(out.count);
    const double delta = b.mean - a.mean;
    out.mean = a.mean + delta * (nb / n);
    out.m2 = a.m2 + b.m2 + delta * delta * (na * nb / n);
    return out;
}

__host__ __device__ inline bool FinalizeVarianceOp(int32_t op, uint64_t count, double m2,
                                                   double &out_val) {
    if (count == 0ULL) {
        out_val = 0.0;
        return false;
    }
    if (op == TQEX_GAGG_OP_VAR_SAMP || op == TQEX_GAGG_OP_STDDEV_SAMP) {
        if (count < 2ULL) {
            out_val = 0.0;
            return false;
        }
        double v = m2 / static_cast<double>(count - 1ULL);
        if (IsFiniteF64(v) && v < 0.0) v = 0.0;
        out_val = (op == TQEX_GAGG_OP_STDDEV_SAMP) ? SqrtF64(v) : v;
        return true;
    }
    if (count == 1ULL) {
        out_val = 0.0;
        return true;
    }
    double v = m2 / static_cast<double>(count);
    if (IsFiniteF64(v) && v < 0.0) v = 0.0;
    out_val = (op == TQEX_GAGG_OP_STDDEV_POP) ? SqrtF64(v) : v;
    return true;
}

// ---------------------------------------------------------------------------
// Portable Lock-Free Device Atomics (Zero Spin-Locks, CUDA + ROCm Safe)
// ---------------------------------------------------------------------------

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ inline uint32_t AtomicLoadU32(const uint32_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline uint64_t AtomicLoadU64(const uint64_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline uint64_t AtomicAddU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ inline uint64_t AtomicCasU64(uint64_t *addr, uint64_t expected, uint64_t desired) {
    return static_cast<uint64_t>(atomicCAS(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(expected),
                                           static_cast<unsigned long long>(desired)));
}

__device__ inline void AtomicAddF64(double *addr, double val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *uaddr;
    unsigned long long assumed = 0ULL;
    do {
        assumed = old;
        const double next = __longlong_as_double(static_cast<long long>(assumed)) + val;
        old = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(__double_as_longlong(next)));
    } while (old != assumed);
}

__device__ inline void AtomicMinU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *uaddr;
    while (val < static_cast<uint64_t>(old)) {
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) break;
        old = prev;
    }
}

__device__ inline void AtomicMaxU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *uaddr;
    while (val > static_cast<uint64_t>(old)) {
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) break;
        old = prev;
    }
}

// 192-bit lock-free carry-safe signed addition (exact 128-bit overflow verified at finalization).
__device__ inline void AtomicAddI128Checked(uint64_t *lo_ptr, uint64_t *hi_ptr, uint64_t *ext_ptr,
                                            tqex_semantics::SignedI128 v) {
    const uint64_t old_lo = AtomicAddU64(lo_ptr, v.lo);
    const uint64_t c0 = ((old_lo + v.lo) < old_lo) ? 1ULL : 0ULL;
    const uint64_t v_hi_u = static_cast<uint64_t>(v.hi);
    const uint64_t v_ext = (v.hi < 0) ? ~0ULL : 0ULL;
    uint64_t c1 = 0ULL;
    if (v_hi_u != 0ULL) {
        const uint64_t old_hi = AtomicAddU64(hi_ptr, v_hi_u);
        if ((old_hi + v_hi_u) < old_hi) c1 += 1ULL;
    }
    if (c0 != 0ULL) {
        const uint64_t old_hi2 = AtomicAddU64(hi_ptr, 1ULL);
        if (old_hi2 == 0xFFFFFFFFFFFFFFFFULL) c1 += 1ULL;
    }
    const uint64_t ext_delta = v_ext + c1;
    if (ext_delta != 0ULL) {
        AtomicAddU64(ext_ptr, ext_delta);
    }
}

// Lock-free CAS loop for VARCHAR (Prefix64 + exact byte) and I128 MIN/MAX via row IDs.
__device__ inline void AtomicMinMaxRowId(uint32_t *best_row_ptr, uint32_t cand_row,
                                         const GaggDeviceCol &col, bool is_min) {
    uint32_t cur = AtomicLoadU32(best_row_ptr);
    for (;;) {
        if (cur != kEmptyRowId) {
            const int cmp = CompareSingleValuesNonNull(col, cand_row, cur);
            if (is_min ? (cmp >= 0) : (cmp <= 0)) break;
        }
        const uint32_t prev = atomicCAS(best_row_ptr, cur, cand_row);
        if (prev == cur) break;
        cur = prev;
    }
}

// Updates one aggregate `ad` into SoA slot `gid` for one row (lock-free).
__device__ inline void AtomicAccumulateSingleAggToSoa(const GaggAggDesc &ad, const AggSoaPtrs &p,
                                                      uint32_t gid, uint32_t row) {
    if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) return;
    if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) return;
    if (ad.agg_op == TQEX_GAGG_OP_COUNT_STAR) {
        AtomicAddU64(&p.u64_a[gid], 1ULL);
        return;
    }
    if (!ColRowValid(ad.val_col, row)) return;
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT:
        AtomicAddU64(&p.u64_a[gid], 1ULL);
        break;
    case TQEX_GAGG_OP_SUM_I128: {
        const auto v = LoadNumericAsI128(ad.val_col, row);
        AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
        AtomicAddU64(&p.u64_d[gid], 1ULL);
        break;
    }
    case TQEX_GAGG_OP_SUM_F64:
        AtomicAddF64(&p.f64_a[gid], LoadNumericAsDouble(ad.val_col, row));
        AtomicAddU64(&p.u64_b[gid], 1ULL);
        break;
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = LoadNumericAsI128(ad.val_col, row);
            AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
            AtomicAddU64(&p.u64_d[gid], 1ULL);
        } else {
            AtomicAddF64(&p.f64_a[gid], LoadNumericAsDouble(ad.val_col, row));
            AtomicAddU64(&p.u64_b[gid], 1ULL);
        }
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
        if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
            AtomicMinMaxRowId(&p.row_id[gid], row, ad.val_col, is_min);
        } else {
            const uint64_t ok = EncodeTotalOrderKey64(ad.val_col, row);
            if (is_min) AtomicMinU64(&p.u64_a[gid], ok);
            else AtomicMaxU64(&p.u64_a[gid], ok);
            AtomicAddU64(&p.u64_b[gid], 1ULL);
        }
        break;
    }
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP:
        AtomicAddF64(&p.f64_a[gid], LoadNumericAsDouble(ad.val_col, row));
        AtomicAddU64(&p.u64_b[gid], 1ULL);
        break;
    default:
        break;
    }
}

// Updates a dense SoA group slot `gid` for one row across all non-DISTINCT aggregates.
__device__ inline void AtomicAccumulateRowToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                                uint32_t gid, uint32_t row) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        AtomicAccumulateSingleAggToSoa(aggs.aggs[a], soa.ptrs[a], gid, row);
    }
}

// Merges a flushed SMEM partial aggregate state into SoA group `gid` (zero rescan).
__device__ inline void AtomicMergePartialToSoa(const GaggAggSet &aggs, const AggSoaSet &soa,
                                               uint32_t gid, const GaggPartialAggState *partials) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) continue;
        const GaggPartialAggState &st = partials[a];
        const AggSoaPtrs &p = soa.ptrs[a];

        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT:
            if (st.u0 != 0ULL) AtomicAddU64(&p.u64_a[gid], st.u0);
            break;
        case TQEX_GAGG_OP_SUM_I128:
            if (st.u3 != 0ULL) {
                const tqex_semantics::SignedI128 v{st.u0, static_cast<int64_t>(st.u1)};
                AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                const uint64_t sign_ext = (static_cast<int64_t>(st.u1) < 0) ? ~0ULL : 0ULL;
                if (st.u2 != sign_ext) {
                    AtomicAddU64(&p.u64_c[gid], st.u2 - sign_ext);
                }
                AtomicAddU64(&p.u64_d[gid], st.u3);
            }
            break;
        case TQEX_GAGG_OP_SUM_F64:
            if (st.u3 != 0ULL) {
                AtomicAddF64(&p.f64_a[gid], st.d0);
                AtomicAddU64(&p.u64_b[gid], st.u3);
            }
            break;
        case TQEX_GAGG_OP_AVG:
            if (st.u3 != 0ULL) {
                if (ad.is_int_avg != 0u) {
                    const tqex_semantics::SignedI128 v{st.u0, static_cast<int64_t>(st.u1)};
                    AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
                    const uint64_t sign_ext = (static_cast<int64_t>(st.u1) < 0) ? ~0ULL : 0ULL;
                    if (st.u2 != sign_ext) {
                        AtomicAddU64(&p.u64_c[gid], st.u2 - sign_ext);
                    }
                    AtomicAddU64(&p.u64_d[gid], st.u3);
                } else {
                    AtomicAddF64(&p.f64_a[gid], st.d0);
                    AtomicAddU64(&p.u64_b[gid], st.u3);
                }
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX: {
            const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
            if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
                const uint32_t brow = static_cast<uint32_t>(st.u0);
                if (brow != kEmptyRowId) AtomicMinMaxRowId(&p.row_id[gid], brow, ad.val_col, is_min);
            } else if (st.u3 != 0ULL) {
                if (is_min) AtomicMinU64(&p.u64_a[gid], st.u0);
                else AtomicMaxU64(&p.u64_a[gid], st.u0);
                AtomicAddU64(&p.u64_b[gid], st.u3);
            }
            break;
        }
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            // Variance partials hold WelfordState (u3=count, d0=mean, d1=m2) merged separately.
            break;
        default:
            break;
        }
    }
}

// Wave32/wave64-safe LSB-first validity bitmask packer (256 rows -> 4 uint64_t words).
__device__ inline void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag, uint64_t block_row,
                                          uint64_t total_rows, uint64_t *dst_valid,
                                          uint32_t *d_any_null) {
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + tid;
        const uint64_t num_words = NumBitmaskWords(total_rows);
        if (word_idx < num_words) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            const uint64_t remain = total_rows - (word_idx << 6u);
            const uint32_t lim = (remain < 64ULL) ? static_cast<uint32_t>(remain) : 64u;
            for (uint32_t b = 0u; b < lim; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            if (dst_valid != nullptr) dst_valid[word_idx] = word;
            if (d_any_null != nullptr && word != WordTailMask(word_idx, num_words, total_rows)) {
                atomicOr(d_any_null, 1u);
            }
        }
    }
    __syncthreads();
}

// Shared partial-state helpers (used by A0 tree reduce, A2 SMEM, and A6 ReduceByKey).
__host__ __device__ inline GaggPartialAggState IdentityPartial(const GaggAggDesc &ad) {
    GaggPartialAggState st{};
    if (ad.agg_op == TQEX_GAGG_OP_MIN) {
        st.u0 = IsRowIdMinMaxDType(ad.val_col.dtype) ? static_cast<uint64_t>(kEmptyRowId)
                                                     : 0xFFFFFFFFFFFFFFFFULL;
    } else if (ad.agg_op == TQEX_GAGG_OP_MAX) {
        st.u0 = IsRowIdMinMaxDType(ad.val_col.dtype) ? static_cast<uint64_t>(kEmptyRowId) : 0ULL;
    }
    return st;
}

__host__ __device__ inline void CombinePartialInPlace(const GaggAggDesc &ad,
                                                      GaggPartialAggState &dst,
                                                      const GaggPartialAggState &src,
                                                      uint32_t *d_overflow) {
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT_STAR:
    case TQEX_GAGG_OP_COUNT:
        dst.u0 += src.u0;
        break;
    case TQEX_GAGG_OP_SUM_I128:
        if (src.u3 != 0ULL) {
            if (dst.u3 == 0ULL) { dst = src; return; }
            const int64_t ahi = static_cast<int64_t>(dst.u1);
            const int64_t bhi = static_cast<int64_t>(src.u1);
            const bool ovf_in = (dst.u2 != ((ahi < 0) ? ~0ULL : 0ULL)) ||
                                (src.u2 != ((bhi < 0) ? ~0ULL : 0ULL));
            tqex_semantics::SignedI128 a{dst.u0, ahi};
            tqex_semantics::SignedI128 b{src.u0, bhi};
            tqex_semantics::SignedI128 sum{};
            const bool ok = tqex_semantics::CheckedAddI128(a, b, sum);
            const uint64_t exp_ext = (sum.hi < 0) ? ~0ULL : 0ULL;
            dst.u0 = sum.lo;
            dst.u1 = static_cast<uint64_t>(sum.hi);
            dst.u2 = (ovf_in || !ok) ? (exp_ext ^ 1ULL) : exp_ext;
            dst.u3 += src.u3;
            (void)d_overflow;
        }
        break;
    case TQEX_GAGG_OP_SUM_F64:
        if (src.u3 != 0ULL) {
            dst.d0 = (dst.u3 == 0ULL) ? src.d0 : (dst.d0 + src.d0);
            dst.u3 += src.u3;
        }
        break;
    case TQEX_GAGG_OP_AVG:
        if (src.u3 != 0ULL) {
            if (dst.u3 == 0ULL) { dst = src; return; }
            if (ad.is_int_avg != 0u) {
                tqex_semantics::SignedI128 a{dst.u0, static_cast<int64_t>(dst.u1)};
                tqex_semantics::SignedI128 b{src.u0, static_cast<int64_t>(src.u1)};
                tqex_semantics::SignedI128 sum{};
                (void)tqex_semantics::CheckedAddI128(a, b, sum);
                dst.u0 = sum.lo;
                dst.u1 = static_cast<uint64_t>(sum.hi);
                dst.u2 = (sum.hi < 0) ? ~0ULL : 0ULL;
            } else {
                dst.d0 += src.d0;
            }
            dst.u3 += src.u3;
        }
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TQEX_GAGG_OP_MIN);
        if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
            const uint32_t srow = static_cast<uint32_t>(src.u0);
            const uint32_t drow = static_cast<uint32_t>(dst.u0);
            if (srow != kEmptyRowId) {
                if (drow == kEmptyRowId) dst.u0 = static_cast<uint64_t>(srow);
                else {
                    const int cmp = CompareSingleValuesNonNull(ad.val_col, srow, drow);
                    if (is_min ? (cmp < 0) : (cmp > 0)) dst.u0 = static_cast<uint64_t>(srow);
                }
            }
        } else if (src.u3 != 0ULL) {
            if (dst.u3 == 0ULL || (is_min ? (src.u0 < dst.u0) : (src.u0 > dst.u0))) dst.u0 = src.u0;
            dst.u3 += src.u3;
        }
        break;
    }
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP:
        if (src.u3 != 0ULL) {
            const WelfordState wm =
                WelfordMerge(WelfordState{dst.u3, dst.d0, dst.d1}, WelfordState{src.u3, src.d0, src.d1});
            dst.u3 = wm.count;
            dst.d0 = wm.mean;
            dst.d1 = wm.m2;
        }
        break;
    default:
        break;
    }
}

__device__ inline void UnpackPartialToSoaSlot(const GaggAggDesc &ad, const GaggPartialAggState &f,
                                              uint64_t g, const AggSoaPtrs &dst) {
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT_STAR:
    case TQEX_GAGG_OP_COUNT: dst.u64_a[g] = f.u0; break;
    case TQEX_GAGG_OP_SUM_I128:
        dst.u64_a[g] = f.u0; dst.u64_b[g] = f.u1; dst.u64_c[g] = f.u2; dst.u64_d[g] = f.u3;
        break;
    case TQEX_GAGG_OP_SUM_F64: dst.f64_a[g] = f.d0; dst.u64_b[g] = f.u3; break;
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            dst.u64_a[g] = f.u0; dst.u64_b[g] = f.u1; dst.u64_c[g] = f.u2; dst.u64_d[g] = f.u3;
        } else {
            dst.f64_a[g] = f.d0; dst.u64_b[g] = f.u3;
        }
        break;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX:
        if (IsRowIdMinMaxDType(ad.val_col.dtype)) dst.row_id[g] = static_cast<uint32_t>(f.u0);
        else { dst.u64_a[g] = f.u0; dst.u64_b[g] = f.u3; }
        break;
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP:
        dst.wf[g] = WelfordState{f.u3, f.d0, f.d1};
        break;
    default: break;
    }
}

__device__ inline void WriteU64AsIntDst(void *dst, int32_t dtype, uint64_t idx, uint64_t v) {
    switch (dtype) {
    case TQEX_TCR_I64: static_cast<int64_t *>(dst)[idx] = static_cast<int64_t>(v); break;
    case TQEX_TCR_U64: static_cast<uint64_t *>(dst)[idx] = v; break;
    case TQEX_TCR_I32: static_cast<int32_t *>(dst)[idx] = static_cast<int32_t>(v); break;
    case TQEX_TCR_U32: static_cast<uint32_t *>(dst)[idx] = static_cast<uint32_t>(v); break;
    case TQEX_TCR_F64: static_cast<double *>(dst)[idx] = static_cast<double>(v); break;
    default: break;
    }
}

__device__ inline void WriteF64Dst(void *dst, int32_t dtype, uint64_t idx, double v) {
    if (dtype == TQEX_TCR_F32) static_cast<float *>(dst)[idx] = tqex_semantics::CanonicalizeF32(static_cast<float>(v));
    else if (dtype == TQEX_TCR_F64) static_cast<double *>(dst)[idx] = tqex_semantics::CanonicalizeF64(v);
}

// Finalizes one non-VARCHAR aggregate value from SoA group `g` into output index `dst_i`.
__device__ inline uint8_t FinalizeSingleAggToDst(const GaggAggDesc &ad, const AggSoaPtrs &p,
                                                 uint32_t g, uint64_t dst_i, uint8_t use_welford_soa,
                                                 void *dst_data, int32_t dst_dtype,
                                                 uint32_t *d_overflow) {
    switch (ad.agg_op) {
    case TQEX_GAGG_OP_COUNT_STAR:
    case TQEX_GAGG_OP_COUNT:
    case TQEX_GAGG_OP_COUNT_DISTINCT:
        WriteU64AsIntDst(dst_data, dst_dtype, dst_i, p.u64_a[g]);
        return 1u;
    case TQEX_GAGG_OP_SUM_I128: {
        if (p.u64_d[g] > 0ULL) {
            const uint64_t lo = p.u64_a[g];
            const int64_t hi = static_cast<int64_t>(p.u64_b[g]);
            if (p.u64_c[g] != ((hi < 0) ? ~0ULL : 0ULL)) atomicOr(d_overflow, 1u);
            if (dst_dtype == TQEX_TCR_I128) static_cast<TqexTcrI128 *>(dst_data)[dst_i] = TqexTcrI128{lo, hi};
            else if (dst_dtype == TQEX_TCR_I64) {
                if (hi != ((static_cast<int64_t>(lo) < 0) ? -1LL : 0LL)) atomicOr(d_overflow, 1u);
                static_cast<int64_t *>(dst_data)[dst_i] = static_cast<int64_t>(lo);
            } else if (dst_dtype == TQEX_TCR_F64) {
                static_cast<double *>(dst_data)[dst_i] = SignedI128ToDouble(tqex_semantics::SignedI128{lo, hi});
            }
            return 1u;
        }
        if (dst_dtype == TQEX_TCR_I128) static_cast<TqexTcrI128 *>(dst_data)[dst_i] = TqexTcrI128{0ULL, 0LL};
        else if (dst_dtype == TQEX_TCR_I64) static_cast<int64_t *>(dst_data)[dst_i] = 0LL;
        else if (dst_dtype == TQEX_TCR_F64) static_cast<double *>(dst_data)[dst_i] = 0.0;
        return 0u;
    }
    case TQEX_GAGG_OP_SUM_F64:
        if (p.u64_b[g] > 0ULL) { WriteF64Dst(dst_data, dst_dtype, dst_i, p.f64_a[g]); return 1u; }
        WriteF64Dst(dst_data, dst_dtype, dst_i, 0.0);
        return 0u;
    case TQEX_GAGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            if (p.u64_d[g] > 0ULL) {
                const tqex_semantics::SignedI128 sv{p.u64_a[g], static_cast<int64_t>(p.u64_b[g])};
                WriteF64Dst(dst_data, dst_dtype, dst_i, SignedI128ToDouble(sv) / static_cast<double>(p.u64_d[g]));
                return 1u;
            }
        } else if (p.u64_b[g] > 0ULL) {
            WriteF64Dst(dst_data, dst_dtype, dst_i, p.f64_a[g] / static_cast<double>(p.u64_b[g]));
            return 1u;
        }
        WriteF64Dst(dst_data, dst_dtype, dst_i, 0.0);
        return 0u;
    case TQEX_GAGG_OP_MIN:
    case TQEX_GAGG_OP_MAX:
        if (ad.val_col.dtype == TQEX_TCR_I128) {
            const uint32_t brow = p.row_id[g];
            if (brow != kEmptyRowId) {
                const auto sv = LoadNumericAsI128(ad.val_col, brow);
                static_cast<TqexTcrI128 *>(dst_data)[dst_i] = TqexTcrI128{sv.lo, sv.hi};
                return 1u;
            }
            static_cast<TqexTcrI128 *>(dst_data)[dst_i] = TqexTcrI128{0ULL, 0LL};
            return 0u;
        }
        if (p.u64_b[g] > 0ULL) { DecodeTotalOrderKey64(dst_data, dst_dtype, dst_i, p.u64_a[g]); return 1u; }
        DecodeTotalOrderKey64(dst_data, dst_dtype, dst_i, 0ULL);
        return 0u;
    case TQEX_GAGG_OP_VAR_SAMP:
    case TQEX_GAGG_OP_VAR_POP:
    case TQEX_GAGG_OP_STDDEV_SAMP:
    case TQEX_GAGG_OP_STDDEV_POP: {
        uint64_t cnt = 0ULL;
        double m2 = 0.0;
        if (use_welford_soa != 0u && p.wf != nullptr) {
            cnt = p.wf[g].count;
            m2 = p.wf[g].m2;
        } else {
            cnt = p.u64_b[g];
            if (cnt >= 2ULL) {
                const double raw_m2 = p.f64_b[g];
                const double corr = p.f64_c[g];
                m2 = IsFiniteF64(raw_m2) && IsFiniteF64(corr)
                         ? (raw_m2 - (corr * corr) / static_cast<double>(cnt))
                         : raw_m2;
            }
        }
        double out_v = 0.0;
        if (FinalizeVarianceOp(ad.agg_op, cnt, m2, out_v)) { WriteF64Dst(dst_data, dst_dtype, dst_i, out_v); return 1u; }
        WriteF64Dst(dst_data, dst_dtype, dst_i, 0.0);
        return 0u;
    }
    default:
        return 0u;
    }
}

#endif // __CUDACC__ || __HIPCC__

// ---------------------------------------------------------------------------
// Host SoA Buffer Sizing & Initialization Helpers
// ---------------------------------------------------------------------------

inline size_t EstimateAggSoaBytes(const GaggAggSet &aggs, uint64_t num_groups,
                                  bool alloc_welford = false) {
    if (num_groups == 0ULL) return kScratchAlign;
    size_t total = 0u;
    const size_t g = static_cast<size_t>(num_groups);
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT:
        case TQEX_GAGG_OP_COUNT_DISTINCT:
            total += AlignUp(g * sizeof(uint64_t));
            break;
        case TQEX_GAGG_OP_SUM_I128:
            total += 4u * AlignUp(g * sizeof(uint64_t));
            break;
        case TQEX_GAGG_OP_SUM_F64:
            total += AlignUp(g * sizeof(double)) + AlignUp(g * sizeof(uint64_t));
            break;
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) total += 4u * AlignUp(g * sizeof(uint64_t));
            else total += AlignUp(g * sizeof(double)) + AlignUp(g * sizeof(uint64_t));
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX:
            if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
                total += AlignUp(g * sizeof(uint32_t));
            } else {
                total += 2u * AlignUp(g * sizeof(uint64_t));
            }
            break;
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            if (alloc_welford) {
                total += AlignUp(g * sizeof(WelfordState));
            } else {
                total += AlignUp(g * sizeof(uint64_t)) + 3u * AlignUp(g * sizeof(double));
            }
            break;
        default:
            break;
        }
    }
    return total + kScratchAlign;
}

inline bool AllocAndInitAggSoa(const GaggAggSet &aggs, uint64_t num_groups, BumpAlloc &ba,
                               hipStream_t stream, AggSoaSet &soa_out, bool alloc_welford = false) {
    soa_out = AggSoaSet{};
    const size_t g = static_cast<size_t>(num_groups);
    if (g == 0u) return true;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        AggSoaPtrs &p = soa_out.ptrs[a];
        switch (ad.agg_op) {
        case TQEX_GAGG_OP_COUNT_STAR:
        case TQEX_GAGG_OP_COUNT:
        case TQEX_GAGG_OP_COUNT_DISTINCT:
            p.u64_a = ba.Alloc<uint64_t>(g);
            if (!p.u64_a || HipFail(hipMemsetAsync(p.u64_a, 0, g * sizeof(uint64_t), stream))) {
                return false;
            }
            break;
        case TQEX_GAGG_OP_SUM_I128:
            p.u64_a = ba.Alloc<uint64_t>(g);
            p.u64_b = ba.Alloc<uint64_t>(g);
            p.u64_c = ba.Alloc<uint64_t>(g);
            p.u64_d = ba.Alloc<uint64_t>(g);
            if (!p.u64_a || !p.u64_b || !p.u64_c || !p.u64_d ||
                HipFail(hipMemsetAsync(p.u64_a, 0, g * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(p.u64_b, 0, g * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(p.u64_c, 0, g * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(p.u64_d, 0, g * sizeof(uint64_t), stream))) {
                return false;
            }
            break;
        case TQEX_GAGG_OP_SUM_F64:
            p.f64_a = ba.Alloc<double>(g);
            p.u64_b = ba.Alloc<uint64_t>(g);
            if (!p.f64_a || !p.u64_b ||
                HipFail(hipMemsetAsync(p.f64_a, 0, g * sizeof(double), stream)) ||
                HipFail(hipMemsetAsync(p.u64_b, 0, g * sizeof(uint64_t), stream))) {
                return false;
            }
            break;
        case TQEX_GAGG_OP_AVG:
            if (ad.is_int_avg != 0u) {
                p.u64_a = ba.Alloc<uint64_t>(g);
                p.u64_b = ba.Alloc<uint64_t>(g);
                p.u64_c = ba.Alloc<uint64_t>(g);
                p.u64_d = ba.Alloc<uint64_t>(g);
                if (!p.u64_a || !p.u64_b || !p.u64_c || !p.u64_d ||
                    HipFail(hipMemsetAsync(p.u64_a, 0, g * sizeof(uint64_t), stream)) ||
                    HipFail(hipMemsetAsync(p.u64_b, 0, g * sizeof(uint64_t), stream)) ||
                    HipFail(hipMemsetAsync(p.u64_c, 0, g * sizeof(uint64_t), stream)) ||
                    HipFail(hipMemsetAsync(p.u64_d, 0, g * sizeof(uint64_t), stream))) {
                    return false;
                }
            } else {
                p.f64_a = ba.Alloc<double>(g);
                p.u64_b = ba.Alloc<uint64_t>(g);
                if (!p.f64_a || !p.u64_b ||
                    HipFail(hipMemsetAsync(p.f64_a, 0, g * sizeof(double), stream)) ||
                    HipFail(hipMemsetAsync(p.u64_b, 0, g * sizeof(uint64_t), stream))) {
                    return false;
                }
            }
            break;
        case TQEX_GAGG_OP_MIN:
        case TQEX_GAGG_OP_MAX:
            if (IsRowIdMinMaxDType(ad.val_col.dtype)) {
                p.row_id = ba.Alloc<uint32_t>(g);
                if (!p.row_id ||
                    HipFail(hipMemsetAsync(p.row_id, 0xFF, g * sizeof(uint32_t), stream))) {
                    return false;
                }
            } else {
                p.u64_a = ba.Alloc<uint64_t>(g);
                p.u64_b = ba.Alloc<uint64_t>(g);
                const int fill_byte = (ad.agg_op == TQEX_GAGG_OP_MIN) ? 0xFF : 0x00;
                if (!p.u64_a || !p.u64_b ||
                    HipFail(hipMemsetAsync(p.u64_a, fill_byte, g * sizeof(uint64_t), stream)) ||
                    HipFail(hipMemsetAsync(p.u64_b, 0, g * sizeof(uint64_t), stream))) {
                    return false;
                }
            }
            break;
        case TQEX_GAGG_OP_VAR_SAMP:
        case TQEX_GAGG_OP_VAR_POP:
        case TQEX_GAGG_OP_STDDEV_SAMP:
        case TQEX_GAGG_OP_STDDEV_POP:
            if (alloc_welford) {
                p.wf = ba.Alloc<WelfordState>(g);
                if (!p.wf || HipFail(hipMemsetAsync(p.wf, 0, g * sizeof(WelfordState), stream))) {
                    return false;
                }
            } else {
                p.u64_b = ba.Alloc<uint64_t>(g);
                p.f64_a = ba.Alloc<double>(g);
                p.f64_b = ba.Alloc<double>(g);
                p.f64_c = ba.Alloc<double>(g);
                if (!p.u64_b || !p.f64_a || !p.f64_b || !p.f64_c ||
                    HipFail(hipMemsetAsync(p.u64_b, 0, g * sizeof(uint64_t), stream)) ||
                    HipFail(hipMemsetAsync(p.f64_a, 0, g * sizeof(double), stream)) ||
                    HipFail(hipMemsetAsync(p.f64_b, 0, g * sizeof(double), stream)) ||
                    HipFail(hipMemsetAsync(p.f64_c, 0, g * sizeof(double), stream))) {
                    return false;
                }
            }
            break;
        default:
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Cross-TU Entry Points (grouped_agg_fast_smem / hash_partition / sort_bloom_special)
// ---------------------------------------------------------------------------

// Provided by grouped_agg_fast_smem.hip:
int32_t MaterializeFinalOutputs(hipStream_t stream, uint8_t *h_meta,
                                const GaggResolvedContext &ctx, uint64_t out_groups,
                                const uint32_t *d_rep_rows, const AggSoaSet &soa,
                                const uint32_t *d_selected_gids_or_null, bool use_welford_soa,
                                TqexGroupAggResultDesc *result, ScratchBudgetTracker &tracker);

int32_t GatherSingleColumnByRowIds(hipStream_t stream, uint8_t *h_meta, const GaggDeviceCol &src,
                                   const uint32_t *d_row_ids, uint64_t out_count,
                                   TqexTcrColumnView *dst_out, ScratchBudgetTracker &tracker);

int32_t FinalizeEmptyResult(hipStream_t stream, const GaggResolvedContext &ctx,
                            int32_t executed_variant, TqexGroupAggResultDesc *result);

// Provided by grouped_agg_hash_partition.hip:
int32_t RunA4GlobalHash(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                        TqexGroupAggResultDesc *result, int32_t device_id,
                        ScratchBudgetTracker &tracker);

int32_t RunA4FromSpill(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                       TqexGroupAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker, const SpillHandoff &handoff,
                       hipStream_t existing_stream, uint8_t *existing_h_meta);

int32_t RunA5RadixPartitioned(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                              TqexGroupAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker);

// Provided by grouped_agg_sort_bloom_special.hip:
int32_t RunA6SortRadix257(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                          TqexGroupAggResultDesc *result, int32_t device_id,
                          ScratchBudgetTracker &tracker);

int32_t RunA7BloomTopK(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                       TqexGroupAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker);

int32_t RunA8UnorderedLimit(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                            TqexGroupAggResultDesc *result, int32_t device_id,
                            ScratchBudgetTracker &tracker);

int32_t ComputeCountDistinctForGroups(hipStream_t stream, uint8_t *h_meta, const GaggAggDesc &agg,
                                      const uint64_t *d_global_filter,
                                      const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_gids, uint64_t num_rows,
                                      uint64_t num_groups, uint64_t *d_distinct_counts_out,
                                      ScratchBudgetTracker &tracker);

} // namespace tqex_gagg
