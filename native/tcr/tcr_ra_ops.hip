// SPDX-License-Identifier: Apache-2.0
// Native zero-LibTorch TCR Composable Relational Algebra:
//   - TcrWindow (14 window functions x 3 non-bounded framing modes + fail-closed checks)
//   - TcrSetOps (UNION/INTERSECT/EXCEPT [ALL], multi-column mixed types)
//   - Composable filter/projection stage (E3 bytecode VM + select_nonzero)
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe) via hip* & tqex_tcr_prim::*.

#include "include/tqex_tcr_ra_c_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "tcr/tcr_table.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#define TQEX_RA_GRID_STRIDE(idx, limit)                                                            \
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;              \
         idx < (limit); idx += static_cast<uint64_t>(gridDim.x) * blockDim.x)

namespace tqex_tcr_ra {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr size_t kTempHeadroomBytes = 65536u;
constexpr uint32_t kMaxWindowSortKeys = TQEX_TCR_RA_MAX_KEYS * 2u;
constexpr uint32_t kValidOrderMask =
    static_cast<uint32_t>(TQEX_TCR_ORDER_DESC) |
    static_cast<uint32_t>(TQEX_TCR_ORDER_NULLS_LAST);

// ---------------------------------------------------------------------------
// Device-Safe Column Descriptors, Multi-Type Comparators, & Monoid Functors
// (Named namespace avoids internal-linkage template warnings across compilers.)
// ---------------------------------------------------------------------------

struct RaDeviceCol {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    uint64_t byte_count;
    int32_t dtype;
    uint32_t _pad;
};

struct alignas(8) SetRowRef {
    uint32_t row_id;
    uint32_t side; // 0 = lhs, 1 = rhs
};

template <typename T>
struct ValidState {
    T val;
    uint64_t has_val;
};

struct AvgState {
    double sum;
    uint64_t count;
};

template <typename T>
__host__ __device__ __forceinline__ int CmpScalar(const void *da, uint32_t ra, const void *db,
                                                  uint32_t rb) {
    const T a = static_cast<const T *>(da)[ra];
    const T b = static_cast<const T *>(db)[rb];
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

__host__ __device__ __forceinline__ int CompareI128Vals(TqexTcrI128 a, TqexTcrI128 b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    return (a.lo < b.lo) ? -1 : ((a.lo > b.lo) ? 1 : 0);
}

__host__ __device__ __forceinline__ TqexTcrI128 AddI128Vals(TqexTcrI128 a, TqexTcrI128 b) {
    const uint64_t lo = a.lo + b.lo;
    const uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
    const uint64_t hi_u = static_cast<uint64_t>(a.hi) + static_cast<uint64_t>(b.hi) + carry;
    return TqexTcrI128{lo, static_cast<int64_t>(hi_u)};
}

__host__ __device__ __forceinline__ double I128ToDouble(TqexTcrI128 v) {
    if (v.hi < 0LL) {
        const uint64_t neg_lo = ~v.lo + 1ULL;
        const uint64_t neg_hi = static_cast<uint64_t>(~v.hi) + (neg_lo == 0ULL ? 1ULL : 0ULL);
        return -(static_cast<double>(neg_hi) * 18446744073709551616.0 +
                 static_cast<double>(neg_lo));
    }
    return static_cast<double>(v.hi) * 18446744073709551616.0 + static_cast<double>(v.lo);
}

// Canonical DuckDB 1.3.0 total-order compare: NULL==NULL, NaN==NaN, NaN>+Inf, -0.0==+0.0.
__host__ __device__ inline int CompareColPair(const RaDeviceCol &ca, uint32_t ra,
                                              const RaDeviceCol &cb, uint32_t rb,
                                              bool descending, bool nulls_last) {
    const bool va = tqex_tcr_prim::BitmaskRowValid(ca.valid_bits, ra);
    const bool vb = tqex_tcr_prim::BitmaskRowValid(cb.valid_bits, rb);
    if (!va && !vb) return 0;
    if (va != vb) return nulls_last ? (va ? -1 : 1) : (va ? 1 : -1);

    int cmp = 0;
    switch (ca.dtype) {
    case TQEX_TCR_I8:   cmp = CmpScalar<int8_t>(ca.data, ra, cb.data, rb); break;
    case TQEX_TCR_I16:  cmp = CmpScalar<int16_t>(ca.data, ra, cb.data, rb); break;
    case TQEX_TCR_I32:  cmp = CmpScalar<int32_t>(ca.data, ra, cb.data, rb); break;
    case TQEX_TCR_I64:  cmp = CmpScalar<int64_t>(ca.data, ra, cb.data, rb); break;
    case TQEX_TCR_U8:   cmp = CmpScalar<uint8_t>(ca.data, ra, cb.data, rb); break;
    case TQEX_TCR_U16:  cmp = CmpScalar<uint16_t>(ca.data, ra, cb.data, rb); break;
    case TQEX_TCR_U32:  cmp = CmpScalar<uint32_t>(ca.data, ra, cb.data, rb); break;
    case TQEX_TCR_U64:  cmp = CmpScalar<uint64_t>(ca.data, ra, cb.data, rb); break;
    case TQEX_TCR_BOOL: {
        const uint8_t a = (static_cast<const uint8_t *>(ca.data)[ra] != 0u) ? 1u : 0u;
        const uint8_t b = (static_cast<const uint8_t *>(cb.data)[rb] != 0u) ? 1u : 0u;
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        break;
    }
    case TQEX_TCR_F32: {
        const uint32_t ka = tqex_tcr_prim::FloatToCanonicalOrderKey(
            static_cast<const float *>(ca.data)[ra]);
        const uint32_t kb = tqex_tcr_prim::FloatToCanonicalOrderKey(
            static_cast<const float *>(cb.data)[rb]);
        cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
        break;
    }
    case TQEX_TCR_F64: {
        const uint64_t ka = tqex_tcr_prim::DoubleToCanonicalOrderKey(
            static_cast<const double *>(ca.data)[ra]);
        const uint64_t kb = tqex_tcr_prim::DoubleToCanonicalOrderKey(
            static_cast<const double *>(cb.data)[rb]);
        cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
        break;
    }
    case TQEX_TCR_I128:
        cmp = CompareI128Vals(static_cast<const TqexTcrI128 *>(ca.data)[ra],
                              static_cast<const TqexTcrI128 *>(cb.data)[rb]);
        break;
    case TQEX_TCR_VARCHAR: {
        const uint32_t oa = ca.offsets[ra];
        const uint32_t la = ca.lengths ? ca.lengths[ra] : (ca.offsets[ra + 1u] - oa);
        const uint32_t ob = cb.offsets[rb];
        const uint32_t lb = cb.lengths ? cb.lengths[rb] : (cb.offsets[rb + 1u] - ob);
        const uint32_t min_len = (la < lb) ? la : lb;
        const auto *ba = static_cast<const uint8_t *>(ca.data);
        const auto *bb = static_cast<const uint8_t *>(cb.data);
        for (uint32_t k = 0u; k < min_len; ++k) {
            if (ba[oa + k] != bb[ob + k]) {
                cmp = (ba[oa + k] < bb[ob + k]) ? -1 : 1;
                break;
            }
        }
        if (cmp == 0 && la != lb) cmp = (la < lb) ? -1 : 1;
        break;
    }
    default: break;
    }
    return descending ? -cmp : cmp;
}

__host__ __device__ __forceinline__ void DecodeOrderU64(void *dst, int32_t dt, uint64_t row,
                                                        uint64_t bits) {
    switch (dt) {
    case TQEX_TCR_I8:   static_cast<int8_t *>(dst)[row] = static_cast<int8_t>(static_cast<uint8_t>(bits) ^ 0x80u); break;
    case TQEX_TCR_I16:  static_cast<int16_t *>(dst)[row] = static_cast<int16_t>(static_cast<uint16_t>(bits) ^ 0x8000u); break;
    case TQEX_TCR_I32:  static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(static_cast<uint32_t>(bits) ^ 0x80000000u); break;
    case TQEX_TCR_I64:  static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(bits ^ 0x8000000000000000ULL); break;
    case TQEX_TCR_U8:   static_cast<uint8_t *>(dst)[row] = static_cast<uint8_t>(bits); break;
    case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[row] = (bits != 0ULL) ? 1u : 0u; break;
    case TQEX_TCR_U16:  static_cast<uint16_t *>(dst)[row] = static_cast<uint16_t>(bits); break;
    case TQEX_TCR_U32:  static_cast<uint32_t *>(dst)[row] = static_cast<uint32_t>(bits); break;
    case TQEX_TCR_U64:  static_cast<uint64_t *>(dst)[row] = bits; break;
    case TQEX_TCR_F32:  static_cast<float *>(dst)[row] = tqex_tcr_prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(bits)); break;
    case TQEX_TCR_F64:  static_cast<double *>(dst)[row] = tqex_tcr_prim::CanonicalOrderKeyToDouble(bits); break;
    default: break;
    }
}

__host__ __device__ __forceinline__ void WriteZeroFixed(void *dst, int32_t dt, uint64_t row) {
    switch (dt) {
    case TQEX_TCR_I8: case TQEX_TCR_U8: case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[row] = 0u; break;
    case TQEX_TCR_I16: case TQEX_TCR_U16: static_cast<uint16_t *>(dst)[row] = 0u; break;
    case TQEX_TCR_I32: case TQEX_TCR_U32: case TQEX_TCR_F32: static_cast<uint32_t *>(dst)[row] = 0u; break;
    case TQEX_TCR_I64: case TQEX_TCR_U64: case TQEX_TCR_F64: static_cast<uint64_t *>(dst)[row] = 0ULL; break;
    case TQEX_TCR_I128: static_cast<TqexTcrI128 *>(dst)[row] = TqexTcrI128{0ULL, 0LL}; break;
    default: break;
    }
}

__host__ __device__ __forceinline__ void WriteIntValue(void *dst, int32_t dt, uint64_t row,
                                                       uint64_t v) {
    switch (dt) {
    case TQEX_TCR_I64: static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(v); break;
    case TQEX_TCR_U64: static_cast<uint64_t *>(dst)[row] = v; break;
    case TQEX_TCR_I32: static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(v); break;
    case TQEX_TCR_U32: static_cast<uint32_t *>(dst)[row] = static_cast<uint32_t>(v); break;
    default: break;
    }
}

struct WindowRowCompare {
    const RaDeviceCol *cols;
    const uint32_t *flags;
    uint32_t num_keys;

    __host__ __device__ inline bool operator()(uint32_t a, uint32_t b) const {
        for (uint32_t k = 0u; k < num_keys; ++k) {
            const uint32_t fl = flags[k];
            const int c = CompareColPair(cols[k], a, cols[k], b,
                                         (fl & TQEX_TCR_ORDER_DESC) != 0u,
                                         (fl & TQEX_TCR_ORDER_NULLS_LAST) != 0u);
            if (c != 0) return c < 0;
        }
        return a < b;
    }
};

struct SetRowCompare {
    const RaDeviceCol *lhs_cols;
    const RaDeviceCol *rhs_cols;
    uint32_t num_cols;

    __host__ __device__ inline bool operator()(const SetRowRef &a, const SetRowRef &b) const {
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const RaDeviceCol &ca = (a.side == 0u) ? lhs_cols[c] : rhs_cols[c];
            const RaDeviceCol &cb = (b.side == 0u) ? lhs_cols[c] : rhs_cols[c];
            const int cmp = CompareColPair(ca, a.row_id, cb, b.row_id, false, false);
            if (cmp != 0) return cmp < 0;
        }
        return (a.side != b.side) ? (a.side < b.side) : (a.row_id < b.row_id);
    }
};

template <typename T, typename Op>
struct ValidCombineOp {
    Op op;
    __host__ __device__ __forceinline__ ValidState<T> operator()(const ValidState<T> &a,
                                                                 const ValidState<T> &b) const {
        if (a.has_val == 0ULL) return b;
        if (b.has_val == 0ULL) return a;
        return ValidState<T>{op(a.val, b.val), 1ULL};
    }
};

struct PlusU64Op {
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b) const { return a + b; }
};
struct PlusF64Op {
    __host__ __device__ __forceinline__ double operator()(double a, double b) const { return a + b; }
};
struct PlusI128Op {
    __host__ __device__ __forceinline__ TqexTcrI128 operator()(TqexTcrI128 a, TqexTcrI128 b) const {
        return AddI128Vals(a, b);
    }
};
struct MinU64Op {
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b) const { return a < b ? a : b; }
};
struct MaxU64Op {
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b) const { return a > b ? a : b; }
};
struct MinI128Op {
    __host__ __device__ __forceinline__ TqexTcrI128 operator()(TqexTcrI128 a, TqexTcrI128 b) const {
        return CompareI128Vals(a, b) <= 0 ? a : b;
    }
};
struct MaxI128Op {
    __host__ __device__ __forceinline__ TqexTcrI128 operator()(TqexTcrI128 a, TqexTcrI128 b) const {
        return CompareI128Vals(a, b) >= 0 ? a : b;
    }
};
struct AvgCombineOp {
    __host__ __device__ __forceinline__ AvgState operator()(const AvgState &a,
                                                            const AvgState &b) const {
        return AvgState{a.sum + b.sum, a.count + b.count};
    }
};

struct StoreSumI128Fn {
    __device__ __forceinline__ void operator()(const ValidState<TqexTcrI128> &st, void *dst,
                                               int32_t /*dt*/, uint32_t row, uint8_t *vf) const {
        static_cast<TqexTcrI128 *>(dst)[row] = st.has_val ? st.val : TqexTcrI128{0ULL, 0LL};
        vf[row] = st.has_val ? 1u : 0u;
    }
};

struct StoreSumF64Fn {
    __device__ __forceinline__ void operator()(const ValidState<double> &st, void *dst, int32_t dt,
                                               uint32_t row, uint8_t *vf) const {
        if (st.has_val) {
            if (dt == TQEX_TCR_F32) static_cast<float *>(dst)[row] = static_cast<float>(st.val);
            else static_cast<double *>(dst)[row] = st.val;
            vf[row] = 1u;
        } else {
            WriteZeroFixed(dst, dt, row);
            vf[row] = 0u;
        }
    }
};

struct StoreAvgFn {
    __device__ __forceinline__ void operator()(const AvgState &st, void *dst, int32_t dt,
                                               uint32_t row, uint8_t *vf) const {
        if (st.count != 0ULL) {
            const double avg = st.sum / static_cast<double>(st.count);
            if (dt == TQEX_TCR_F32) static_cast<float *>(dst)[row] = static_cast<float>(avg);
            else static_cast<double *>(dst)[row] = avg;
            vf[row] = 1u;
        } else {
            WriteZeroFixed(dst, dt, row);
            vf[row] = 0u;
        }
    }
};

struct StoreMinMaxU64Fn {
    __device__ __forceinline__ void operator()(const ValidState<uint64_t> &st, void *dst,
                                               int32_t dt, uint32_t row, uint8_t *vf) const {
        if (st.has_val) {
            DecodeOrderU64(dst, dt, row, st.val);
            vf[row] = 1u;
        } else {
            WriteZeroFixed(dst, dt, row);
            vf[row] = 0u;
        }
    }
};

struct StoreCountFn {
    __device__ __forceinline__ void operator()(const uint64_t &st, void *dst, int32_t dt,
                                               uint32_t row, uint8_t *vf) const {
        WriteIntValue(dst, dt, row, st);
        vf[row] = 1u;
    }
};

namespace {

// ---------------------------------------------------------------------------
// Host Utility Helpers (Overflow, Bump Allocator, Stream Fence, Validation)
// ---------------------------------------------------------------------------

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddRegion(size_t &total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    const size_t min_raw = (raw == 0u) ? kScratchAlign : raw;
    if (min_raw > std::numeric_limits<size_t>::max() - kScratchAlign) return false;
    const size_t aligned = AlignUp(min_raw);
    if (aligned > std::numeric_limits<size_t>::max() - total) return false;
    total += aligned;
    return true;
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline uint64_t NumBitmaskWords(uint64_t rows) { return (rows + 63ULL) >> 6u; }

inline tqex_arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need <= tqex_arena_pool::kFastSlotMaxResidentBytes)
               ? tqex_arena_pool::ExecLane::FAST
               : tqex_arena_pool::ExecLane::HEAVY;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TQEX_TCR_RA_ERR_INVALID_ARG;
    return HipFail(hipSetDevice(device_id)) ? TQEX_TCR_RA_ERR_INVALID_ARG : TQEX_TCR_RA_OK;
}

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

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c), off(0u) {}
    void *AllocBytes(size_t bytes) {
        const size_t aligned = AlignUp(bytes == 0u ? kScratchAlign : bytes);
        if (off > cap || aligned > cap - off) return nullptr;
        void *out = base + off;
        off += aligned;
        return out;
    }
    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr : static_cast<T *>(AllocBytes(bytes));
    }
};

struct ScopedDeviceRaw {
    void *ptr = nullptr;
    ~ScopedDeviceRaw() {
        if (ptr != nullptr) (void)hipFree(ptr);
    }
};

inline bool IsValidDType(int32_t dt) {
    return dt >= static_cast<int32_t>(TQEX_TCR_I8) && dt <= static_cast<int32_t>(TQEX_TCR_I128);
}
inline bool IsFixedWidthDType(int32_t dt) { return IsValidDType(dt) && dt != TQEX_TCR_VARCHAR; }
inline bool IsIntOutDType(int32_t dt) {
    return dt == TQEX_TCR_I64 || dt == TQEX_TCR_U64 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_U32;
}
inline bool IsNumericDType(int32_t dt) {
    return (dt >= TQEX_TCR_I8 && dt <= TQEX_TCR_F64) || dt == TQEX_TCR_I128;
}
inline bool IsIntLikeDType(int32_t dt) {
    return (dt >= TQEX_TCR_I8 && dt <= TQEX_TCR_U64) || dt == TQEX_TCR_BOOL || dt == TQEX_TCR_I128;
}

inline int32_t ValidateColumnView(const TqexTcrColumnView &col, uint64_t expected_rows,
                                  int32_t non_flat_err) {
    if (col.storage_kind != TQEX_TCR_STORAGE_FLAT) return non_flat_err;
    if (!IsValidDType(col.dtype) || col.row_count != expected_rows) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (expected_rows > 0ULL) {
        if (col.dtype == TQEX_TCR_VARCHAR) {
            if (!col.offsets || (col.byte_count > 0ULL && !col.data)) return TQEX_TCR_RA_ERR_INVALID_ARG;
        } else if (!col.data) {
            return TQEX_TCR_RA_ERR_INVALID_ARG;
        }
    }
    return TQEX_TCR_RA_OK;
}

inline RaDeviceCol MakeDeviceCol(const TqexTcrColumnView &v) {
    return RaDeviceCol{v.data, v.offsets, v.lengths, v.valid_bits, v.byte_count, v.dtype, 0u};
}

template <typename T>
inline int32_t CopyScalarToHostSync(hipStream_t stream, const T *d_src, void *h_scratch, T &out) {
    auto *h_dst = reinterpret_cast<T *>(h_scratch);
    if (HipFail(hipMemcpyAsync(h_dst, d_src, sizeof(T), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    out = *h_dst;
    return TQEX_TCR_RA_OK;
}

inline int32_t RunRleAndStarts(const uint32_t *d_ids, size_t n_sz, uint32_t *d_unique,
                               uint32_t *d_lens, uint32_t *d_starts, uint64_t *d_num_runs,
                               void *d_temp, size_t temp_alloc, void *h_scalar, hipStream_t stream,
                               uint64_t &num_runs_out) {
    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::RunLengthEncode(d_temp, exec_temp, d_ids, d_unique, d_lens,
                                               d_num_runs, n_sz, stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    const int32_t crc = CopyScalarToHostSync(stream, d_num_runs, h_scalar, num_runs_out);
    if (crc != TQEX_TCR_RA_OK || num_runs_out == 0ULL) return crc;
    size_t req_ex = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, req_ex, d_lens, d_starts,
                                            static_cast<size_t>(num_runs_out), stream)) ||
        req_ex > temp_alloc) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_lens, d_starts,
                                            static_cast<size_t>(num_runs_out), stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    return TQEX_TCR_RA_OK;
}

// ---------------------------------------------------------------------------
// Device Value Helpers & Bitmask Kernels (wave32/wave64 safe)
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ uint64_t WordTailMask(uint64_t w, uint64_t nw, uint64_t n) {
    if (w + 1ULL < nw) return ~0ULL;
    const uint64_t rem = n & 63ULL;
    return (rem == 0ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__host__ __device__ __forceinline__ uint64_t EncodeOrderU64(const void *data, int32_t dt,
                                                            uint64_t row) {
    switch (dt) {
    case TQEX_TCR_I8:   return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<const int8_t *>(data)[row]) ^ 0x80u);
    case TQEX_TCR_I16:  return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<const int16_t *>(data)[row]) ^ 0x8000u);
    case TQEX_TCR_I32:  return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<const int32_t *>(data)[row]) ^ 0x80000000u);
    case TQEX_TCR_I64:  return static_cast<uint64_t>(static_cast<const int64_t *>(data)[row]) ^ 0x8000000000000000ULL;
    case TQEX_TCR_U8:   return static_cast<const uint8_t *>(data)[row];
    case TQEX_TCR_BOOL: return (static_cast<const uint8_t *>(data)[row] != 0u) ? 1ULL : 0ULL;
    case TQEX_TCR_U16:  return static_cast<const uint16_t *>(data)[row];
    case TQEX_TCR_U32:  return static_cast<const uint32_t *>(data)[row];
    case TQEX_TCR_U64:  return static_cast<const uint64_t *>(data)[row];
    case TQEX_TCR_F32:  return tqex_tcr_prim::FloatToCanonicalOrderKey(static_cast<const float *>(data)[row]);
    case TQEX_TCR_F64:  return tqex_tcr_prim::DoubleToCanonicalOrderKey(static_cast<const double *>(data)[row]);
    default:            return 0ULL;
    }
}

__host__ __device__ __forceinline__ double LoadAsDouble(const void *data, int32_t dt, uint64_t row) {
    switch (dt) {
    case TQEX_TCR_I8:   return static_cast<double>(static_cast<const int8_t *>(data)[row]);
    case TQEX_TCR_I16:  return static_cast<double>(static_cast<const int16_t *>(data)[row]);
    case TQEX_TCR_I32:  return static_cast<double>(static_cast<const int32_t *>(data)[row]);
    case TQEX_TCR_I64:  return static_cast<double>(static_cast<const int64_t *>(data)[row]);
    case TQEX_TCR_U8:   return static_cast<double>(static_cast<const uint8_t *>(data)[row]);
    case TQEX_TCR_U16:  return static_cast<double>(static_cast<const uint16_t *>(data)[row]);
    case TQEX_TCR_U32:  return static_cast<double>(static_cast<const uint32_t *>(data)[row]);
    case TQEX_TCR_U64:  return static_cast<double>(static_cast<const uint64_t *>(data)[row]);
    case TQEX_TCR_F32:  return static_cast<double>(static_cast<const float *>(data)[row]);
    case TQEX_TCR_F64:  return static_cast<const double *>(data)[row];
    case TQEX_TCR_I128: return I128ToDouble(static_cast<const TqexTcrI128 *>(data)[row]);
    default:            return 0.0;
    }
}

__host__ __device__ __forceinline__ TqexTcrI128 LoadAsI128(const void *data, int32_t dt,
                                                           uint64_t row) {
    auto from_i64 = [](int64_t v) { return TqexTcrI128{static_cast<uint64_t>(v), v < 0LL ? -1LL : 0LL}; };
    switch (dt) {
    case TQEX_TCR_I8:   return from_i64(static_cast<const int8_t *>(data)[row]);
    case TQEX_TCR_I16:  return from_i64(static_cast<const int16_t *>(data)[row]);
    case TQEX_TCR_I32:  return from_i64(static_cast<const int32_t *>(data)[row]);
    case TQEX_TCR_I64:  return from_i64(static_cast<const int64_t *>(data)[row]);
    case TQEX_TCR_U8:   return TqexTcrI128{static_cast<const uint8_t *>(data)[row], 0LL};
    case TQEX_TCR_BOOL: return TqexTcrI128{(static_cast<const uint8_t *>(data)[row] != 0u) ? 1ULL : 0ULL, 0LL};
    case TQEX_TCR_U16:  return TqexTcrI128{static_cast<const uint16_t *>(data)[row], 0LL};
    case TQEX_TCR_U32:  return TqexTcrI128{static_cast<const uint32_t *>(data)[row], 0LL};
    case TQEX_TCR_U64:  return TqexTcrI128{static_cast<const uint64_t *>(data)[row], 0LL};
    case TQEX_TCR_I128: return static_cast<const TqexTcrI128 *>(data)[row];
    default:            return TqexTcrI128{0ULL, 0LL};
    }
}

__host__ __device__ __forceinline__ void CopyFixedElem(const void *src, void *dst, int32_t dt,
                                                       uint64_t sr, uint64_t dr) {
    switch (dt) {
    case TQEX_TCR_I8: case TQEX_TCR_U8: static_cast<uint8_t *>(dst)[dr] = static_cast<const uint8_t *>(src)[sr]; break;
    case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[dr] = (static_cast<const uint8_t *>(src)[sr] != 0u) ? 1u : 0u; break;
    case TQEX_TCR_I16: case TQEX_TCR_U16: static_cast<uint16_t *>(dst)[dr] = static_cast<const uint16_t *>(src)[sr]; break;
    case TQEX_TCR_I32: case TQEX_TCR_U32: case TQEX_TCR_F32: static_cast<uint32_t *>(dst)[dr] = static_cast<const uint32_t *>(src)[sr]; break;
    case TQEX_TCR_I64: case TQEX_TCR_U64: case TQEX_TCR_F64: static_cast<uint64_t *>(dst)[dr] = static_cast<const uint64_t *>(src)[sr]; break;
    case TQEX_TCR_I128: static_cast<TqexTcrI128 *>(dst)[dr] = static_cast<const TqexTcrI128 *>(src)[sr]; break;
    default: break;
    }
}

__host__ __device__ __forceinline__ void StoreDefaultFixed(void *dst, int32_t dt, uint64_t row,
                                                           int64_t def_bits) {
    const uint64_t u = static_cast<uint64_t>(def_bits);
    switch (dt) {
    case TQEX_TCR_I8:   static_cast<int8_t *>(dst)[row] = static_cast<int8_t>(def_bits); break;
    case TQEX_TCR_I16:  static_cast<int16_t *>(dst)[row] = static_cast<int16_t>(def_bits); break;
    case TQEX_TCR_I32:  static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(def_bits); break;
    case TQEX_TCR_I64:  static_cast<int64_t *>(dst)[row] = def_bits; break;
    case TQEX_TCR_U8:   static_cast<uint8_t *>(dst)[row] = static_cast<uint8_t>(u); break;
    case TQEX_TCR_U16:  static_cast<uint16_t *>(dst)[row] = static_cast<uint16_t>(u); break;
    case TQEX_TCR_U32:  static_cast<uint32_t *>(dst)[row] = static_cast<uint32_t>(u); break;
    case TQEX_TCR_U64:  static_cast<uint64_t *>(dst)[row] = u; break;
    case TQEX_TCR_BOOL: static_cast<uint8_t *>(dst)[row] = (def_bits != 0LL) ? 1u : 0u; break;
    case TQEX_TCR_F32:  static_cast<float *>(dst)[row] = tqex_semantics::BitsToFloat(static_cast<uint32_t>(u)); break;
    case TQEX_TCR_F64:  static_cast<double *>(dst)[row] = tqex_semantics::BitsToDouble(u); break;
    case TQEX_TCR_I128: static_cast<TqexTcrI128 *>(dst)[row] = TqexTcrI128{u, def_bits < 0LL ? -1LL : 0LL}; break;
    default: break;
    }
}

__global__ void FillArangeU32Kernel(uint32_t *dst, uint64_t n) {
    TQEX_RA_GRID_STRIDE(i, n) { dst[i] = static_cast<uint32_t>(i); }
}

__global__ void FillAllValidBitmaskKernel(uint64_t *valid_bits, uint64_t n) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TQEX_RA_GRID_STRIDE(w, nw) { valid_bits[w] = WordTailMask(w, nw, n); }
}

__global__ void PackFlagsToBitmaskKernel(const uint8_t *flags, uint64_t n, uint64_t *valid_out,
                                         uint32_t *any_null_out) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TQEX_RA_GRID_STRIDE(w, nw) {
        uint64_t word = 0ULL;
        const uint64_t base = w << 6u;
        const uint64_t limit = (base + 64ULL < n) ? 64ULL : (n - base);
        for (uint64_t b = 0ULL; b < limit; ++b) {
            if (flags[base + b] != 0u) word |= (1ULL << b);
        }
        if (valid_out != nullptr) valid_out[w] = word;
        if (any_null_out != nullptr && word != WordTailMask(w, nw, n)) atomicOr(any_null_out, 1u);
    }
}

// ---------------------------------------------------------------------------
// Window Evaluation Kernels
// ---------------------------------------------------------------------------

__global__ void MarkWindowBoundariesKernel(const uint32_t *sorted_rows, const RaDeviceCol *cols,
                                           uint32_t num_part_keys, uint32_t num_order_keys,
                                           uint64_t n, uint32_t *part_heads,
                                           uint32_t *peer_heads) {
    TQEX_RA_GRID_STRIDE(s, n) {
        if (s == 0ULL) {
            part_heads[0] = 0u;
            peer_heads[0] = 0u;
            continue;
        }
        const uint32_t prev_r = sorted_rows[s - 1ULL];
        const uint32_t curr_r = sorted_rows[s];
        uint32_t diff_part = 0u;
        for (uint32_t k = 0u; k < num_part_keys; ++k) {
            if (CompareColPair(cols[k], prev_r, cols[k], curr_r, false, false) != 0) {
                diff_part = 1u;
                break;
            }
        }
        uint32_t diff_peer = diff_part;
        if (diff_peer == 0u) {
            for (uint32_t k = 0u; k < num_order_keys; ++k) {
                const uint32_t idx = num_part_keys + k;
                if (CompareColPair(cols[idx], prev_r, cols[idx], curr_r, false, false) != 0) {
                    diff_peer = 1u;
                    break;
                }
            }
        }
        part_heads[s] = diff_part;
        peer_heads[s] = diff_peer;
    }
}

__global__ void MapPeerToPartitionKernel(const uint32_t *peer_starts, const uint32_t *part_ids,
                                         uint64_t num_peers, uint32_t *peer_part_ids) {
    TQEX_RA_GRID_STRIDE(g, num_peers) { peer_part_ids[g] = part_ids[peer_starts[g]]; }
}

__global__ void EvalRankWindowKernel(int32_t func_kind, const uint32_t *sorted_rows,
                                     const uint32_t *part_ids, const uint32_t *peer_ids,
                                     const uint32_t *part_starts, const uint32_t *peer_starts,
                                     uint64_t n, int32_t out_dtype, void *dst_data) {
    TQEX_RA_GRID_STRIDE(s, n) {
        const uint32_t p_start = part_starts[part_ids[s]];
        uint64_t val = 0ULL;
        if (func_kind == TQEX_WIN_ROW_NUMBER) {
            val = (s - static_cast<uint64_t>(p_start)) + 1ULL;
        } else if (func_kind == TQEX_WIN_RANK) {
            val = static_cast<uint64_t>(peer_starts[peer_ids[s]] - p_start) + 1ULL;
        } else {
            val = static_cast<uint64_t>(peer_ids[s] - peer_ids[p_start]) + 1ULL;
        }
        WriteIntValue(dst_data, out_dtype, sorted_rows[s], val);
    }
}

__global__ void EvalLagLeadWindowKernel(bool is_lead, int64_t offset, uint8_t has_default,
                                        int64_t def_bits, const uint32_t *sorted_rows,
                                        const uint32_t *part_ids, const uint32_t *part_starts,
                                        const uint32_t *part_lens, const void *src_data,
                                        const uint64_t *src_valid, int32_t dtype, uint64_t n,
                                        void *dst_data, uint8_t *out_valid_flags) {
    TQEX_RA_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        const uint32_t p = part_ids[s];
        const uint64_t p_start = static_cast<uint64_t>(part_starts[p]);
        const uint64_t p_end = p_start + static_cast<uint64_t>(part_lens[p]);
        const bool forward = (offset >= 0LL) ? is_lead : !is_lead;
        const uint64_t mag = (offset >= 0LL)
                                 ? static_cast<uint64_t>(offset)
                                 : ((offset == INT64_MIN)
                                        ? (static_cast<uint64_t>(INT64_MAX) + 1ULL)
                                        : static_cast<uint64_t>(-offset));
        const bool in_bounds = forward ? (mag < p_end - s) : (mag <= s - p_start);
        if (in_bounds) {
            const uint64_t target_s = forward ? (s + mag) : (s - mag);
            const uint32_t src_row = sorted_rows[target_s];
            if (tqex_tcr_prim::BitmaskRowValid(src_valid, src_row)) {
                CopyFixedElem(src_data, dst_data, dtype, src_row, orig_row);
                out_valid_flags[orig_row] = 1u;
            } else {
                WriteZeroFixed(dst_data, dtype, orig_row);
                out_valid_flags[orig_row] = 0u;
            }
        } else if (has_default != 0u) {
            StoreDefaultFixed(dst_data, dtype, orig_row, def_bits);
            out_valid_flags[orig_row] = 1u;
        } else {
            WriteZeroFixed(dst_data, dtype, orig_row);
            out_valid_flags[orig_row] = 0u;
        }
    }
}

__global__ void PrepWinSumI128Kernel(const uint32_t *sorted_rows, const void *src_data,
                                     const uint64_t *src_valid, int32_t src_dtype, uint64_t n,
                                     ValidState<TqexTcrI128> *out) {
    TQEX_RA_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = tqex_tcr_prim::BitmaskRowValid(src_valid, r)
                     ? ValidState<TqexTcrI128>{LoadAsI128(src_data, src_dtype, r), 1ULL}
                     : ValidState<TqexTcrI128>{TqexTcrI128{0ULL, 0LL}, 0ULL};
    }
}

__global__ void PrepWinSumF64Kernel(const uint32_t *sorted_rows, const void *src_data,
                                    const uint64_t *src_valid, int32_t src_dtype, uint64_t n,
                                    ValidState<double> *out) {
    TQEX_RA_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = tqex_tcr_prim::BitmaskRowValid(src_valid, r)
                     ? ValidState<double>{LoadAsDouble(src_data, src_dtype, r), 1ULL}
                     : ValidState<double>{0.0, 0ULL};
    }
}

__global__ void PrepWinAvgKernel(const uint32_t *sorted_rows, const void *src_data,
                                 const uint64_t *src_valid, int32_t src_dtype, uint64_t n,
                                 AvgState *out) {
    TQEX_RA_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = tqex_tcr_prim::BitmaskRowValid(src_valid, r)
                     ? AvgState{LoadAsDouble(src_data, src_dtype, r), 1ULL}
                     : AvgState{0.0, 0ULL};
    }
}

__global__ void PrepWinMinMaxU64Kernel(const uint32_t *sorted_rows, const void *src_data,
                                       const uint64_t *src_valid, int32_t src_dtype, uint64_t n,
                                       ValidState<uint64_t> *out) {
    TQEX_RA_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = tqex_tcr_prim::BitmaskRowValid(src_valid, r)
                     ? ValidState<uint64_t>{EncodeOrderU64(src_data, src_dtype, r), 1ULL}
                     : ValidState<uint64_t>{0ULL, 0ULL};
    }
}

__global__ void PrepWinCountKernel(const uint32_t *sorted_rows, const uint64_t *src_valid,
                                   bool count_star, uint64_t n, uint64_t *out) {
    TQEX_RA_GRID_STRIDE(s, n) {
        out[s] = (count_star || tqex_tcr_prim::BitmaskRowValid(src_valid, sorted_rows[s])) ? 1ULL : 0ULL;
    }
}

template <typename StateT, typename StoreFn>
__global__ void ScatterWindowAggKernel(const StateT *states, const uint32_t *index_map_or_null,
                                       const uint32_t *sorted_rows, uint64_t n, void *dst_data,
                                       int32_t out_dtype, uint8_t *out_valid_flags,
                                       StoreFn store_fn) {
    TQEX_RA_GRID_STRIDE(s, n) {
        const uint64_t src_idx = index_map_or_null ? static_cast<uint64_t>(index_map_or_null[s]) : s;
        store_fn(states[src_idx], dst_data, out_dtype, sorted_rows[s], out_valid_flags);
    }
}

// ---------------------------------------------------------------------------
// Set Operations Kernels
// ---------------------------------------------------------------------------

__global__ void FillUnionAllKernel(uint64_t lhs_n, uint64_t total, uint8_t *out_side,
                                   uint32_t *out_ids) {
    TQEX_RA_GRID_STRIDE(i, total) {
        out_side[i] = (i < lhs_n) ? 0u : 1u;
        out_ids[i] = static_cast<uint32_t>((i < lhs_n) ? i : (i - lhs_n));
    }
}

__global__ void InitSetRefsKernel(uint64_t lhs_n, uint64_t total, SetRowRef *refs) {
    TQEX_RA_GRID_STRIDE(i, total) {
        refs[i] = (i < lhs_n) ? SetRowRef{static_cast<uint32_t>(i), 0u}
                              : SetRowRef{static_cast<uint32_t>(i - lhs_n), 1u};
    }
}

__global__ void MarkSetGroupHeadsKernel(const SetRowRef *refs, const RaDeviceCol *lhs_cols,
                                        const RaDeviceCol *rhs_cols, uint32_t num_cols,
                                        uint64_t total, uint32_t *heads) {
    TQEX_RA_GRID_STRIDE(s, total) {
        if (s == 0ULL) { heads[0] = 0u; continue; }
        const SetRowRef a = refs[s - 1ULL];
        const SetRowRef b = refs[s];
        uint32_t diff = 0u;
        for (uint32_t c = 0u; c < num_cols; ++c) {
            const RaDeviceCol &ca = (a.side == 0u) ? lhs_cols[c] : rhs_cols[c];
            const RaDeviceCol &cb = (b.side == 0u) ? lhs_cols[c] : rhs_cols[c];
            if (CompareColPair(ca, a.row_id, cb, b.row_id, false, false) != 0) { diff = 1u; break; }
        }
        heads[s] = diff;
    }
}

__global__ void ComputeSetEmitCountsKernel(int32_t setop_kind, const SetRowRef *refs,
                                           const uint32_t *grp_starts, const uint32_t *grp_lens,
                                           uint64_t num_groups, uint64_t *emit_counts) {
    TQEX_RA_GRID_STRIDE(g, num_groups) {
        const uint32_t start = grp_starts[g];
        const uint32_t len = grp_lens[g];
        uint32_t lo = 0u, hi = len;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (refs[start + mid].side == 0u) lo = mid + 1u;
            else hi = mid;
        }
        const uint32_t c_l = lo;
        const uint32_t c_r = len - lo;
        uint32_t emit = 0u;
        switch (setop_kind) {
        case TQEX_SETOP_UNION:         emit = (len > 0u) ? 1u : 0u; break;
        case TQEX_SETOP_INTERSECT:     emit = (c_l > 0u && c_r > 0u) ? 1u : 0u; break;
        case TQEX_SETOP_INTERSECT_ALL: emit = (c_l < c_r) ? c_l : c_r; break;
        case TQEX_SETOP_EXCEPT:        emit = (c_l > 0u && c_r == 0u) ? 1u : 0u; break;
        case TQEX_SETOP_EXCEPT_ALL:    emit = (c_l > c_r) ? (c_l - c_r) : 0u; break;
        default:                       emit = 0u; break;
        }
        emit_counts[g] = static_cast<uint64_t>(emit);
    }
}

__device__ __forceinline__ uint64_t UpperBoundU64(const uint64_t *prefix, uint64_t n,
                                                  uint64_t target) {
    uint64_t lo = 0ULL, hi = n;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (target < prefix[mid]) hi = mid;
        else lo = mid + 1ULL;
    }
    return lo;
}

__global__ void EmitSetOpResultKernel(const SetRowRef *refs, const uint32_t *grp_starts,
                                      const uint64_t *emit_prefix, uint64_t num_groups,
                                      uint64_t out_count, uint8_t *out_side, uint32_t *out_ids) {
    TQEX_RA_GRID_STRIDE(out_i, out_count) {
        const uint64_t g = UpperBoundU64(emit_prefix, num_groups, out_i);
        if (g >= num_groups) continue;
        const uint64_t base = (g == 0ULL) ? 0ULL : emit_prefix[g - 1ULL];
        const SetRowRef ref = refs[static_cast<uint64_t>(grp_starts[g]) + (out_i - base)];
        out_side[out_i] = static_cast<uint8_t>(ref.side);
        out_ids[out_i] = ref.row_id;
    }
}

// ---------------------------------------------------------------------------
// Host Orchestration Helpers
// ---------------------------------------------------------------------------

inline size_t WindowAggStateSize(int32_t fn, int32_t val_dtype) {
    switch (fn) {
    case TQEX_WIN_SUM_I128: return sizeof(ValidState<TqexTcrI128>);
    case TQEX_WIN_SUM_F64:  return sizeof(ValidState<double>);
    case TQEX_WIN_AVG:      return sizeof(AvgState);
    case TQEX_WIN_MIN:
    case TQEX_WIN_MAX:
        return (val_dtype == TQEX_TCR_I128) ? sizeof(ValidState<TqexTcrI128>)
                                            : sizeof(ValidState<uint64_t>);
    case TQEX_WIN_COUNT:
    case TQEX_WIN_COUNT_STAR: return sizeof(uint64_t);
    default: return 0u;
    }
}

template <typename StateT, typename CombineOp>
int32_t QueryWindowAggTemp(int32_t frame_kind, size_t n, CombineOp op, size_t &max_temp) {
    size_t t = 0u;
    if (frame_kind != TQEX_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) {
        if (HipFail(tqex_tcr_prim::ReduceByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<const StateT *>(nullptr),
                static_cast<StateT *>(nullptr), static_cast<uint64_t *>(nullptr), op, n,
                nullptr))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    }
    if (frame_kind != TQEX_WIN_FRAME_FULL_PARTITION) {
        t = 0u;
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<const StateT *>(nullptr), static_cast<StateT *>(nullptr), op, n,
                nullptr))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    }
    return TQEX_TCR_RA_OK;
}

template <typename StateT, typename CombineOp, typename PrepFn, typename StoreFn>
int32_t ExecuteWindowAgg(int32_t frame_kind, uint64_t n, uint64_t num_peers,
                         const uint32_t *d_sorted_rows, const uint32_t *d_part_id,
                         const uint32_t *d_peer_id, const uint32_t *d_peer_part_id,
                         uint32_t *d_rle_unique, uint64_t *d_num_runs, void *d_state_a_raw,
                         void *d_state_b_raw, void *d_temp, size_t temp_alloc,
                         TqexTcrColumnView *dst_out, uint8_t *d_out_valid_flags, CombineOp op,
                         PrepFn prep_fn, StoreFn store_fn, hipStream_t stream) {
    auto *d_a = static_cast<StateT *>(d_state_a_raw);
    auto *d_b = static_cast<StateT *>(d_state_b_raw);
    const uint32_t grid = GridBlocksFor(n);

    prep_fn(d_a, stream);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    const StateT *d_final = nullptr;
    const uint32_t *d_idx_map = nullptr;
    size_t exec_temp = temp_alloc;

    if (frame_kind == TQEX_WIN_FRAME_FULL_PARTITION) {
        if (HipFail(tqex_tcr_prim::ReduceByKey(d_temp, exec_temp, d_part_id, d_rle_unique, d_a,
                                               d_b, d_num_runs, op, static_cast<size_t>(n),
                                               stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        d_final = d_b;
        d_idx_map = d_part_id;
    } else if (frame_kind == TQEX_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) {
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(d_temp, exec_temp, d_part_id, d_a, d_b, op,
                                                      static_cast<size_t>(n), stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        d_final = d_b;
    } else {
        if (HipFail(tqex_tcr_prim::ReduceByKey(d_temp, exec_temp, d_peer_id, d_rle_unique, d_a,
                                               d_b, d_num_runs, op, static_cast<size_t>(n),
                                               stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        size_t req_scan = 0u;
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(
                nullptr, req_scan, d_peer_part_id, d_b, d_a, op, static_cast<size_t>(num_peers),
                stream)) ||
            req_scan > temp_alloc) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        exec_temp = temp_alloc;
        if (HipFail(tqex_tcr_prim::InclusiveScanByKey(d_temp, exec_temp, d_peer_part_id, d_b, d_a,
                                                      op, static_cast<size_t>(num_peers),
                                                      stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        d_final = d_a;
        d_idx_map = d_peer_id;
    }

    ScatterWindowAggKernel<StateT, StoreFn><<<grid, kBlockThreads, 0, stream>>>(
        d_final, d_idx_map, d_sorted_rows, n, dst_out->data, dst_out->dtype, d_out_valid_flags,
        store_fn);
    return HipFail(hipGetLastError()) ? TQEX_TCR_RA_ERR_KERNEL_LAUNCH : TQEX_TCR_RA_OK;
}

inline int32_t MapExprStatusToRa(int32_t rc) {
    switch (rc) {
    case TQEX_EXPR_OK:                       return TQEX_TCR_RA_OK;
    case TQEX_EXPR_ERR_INVALID_ARG:          return TQEX_TCR_RA_ERR_INVALID_ARG;
    case TQEX_EXPR_ERR_UNSUPPORTED:
    case TQEX_EXPR_ERR_PROGRAM_TOO_LARGE:    return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    case TQEX_EXPR_ERR_NON_BINARY_COLLATION: return TQEX_TCR_RA_ERR_NON_BINARY_COLLATION;
    case TQEX_EXPR_ERR_DEVICE_ALLOC:         return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    default:                                 return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
}

inline int32_t MapTcrStatusToRa(int32_t rc) {
    switch (rc) {
    case TQEX_TCR_OK:                    return TQEX_TCR_RA_OK;
    case TQEX_TCR_ERR_INVALID_ARG:       return TQEX_TCR_RA_ERR_INVALID_ARG;
    case TQEX_TCR_ERR_UNSUPPORTED_DTYPE: return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    case TQEX_TCR_ERR_DEVICE_ALLOC:      return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    default:                             return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
}

} // namespace
} // namespace tqex_tcr_ra

// ============================================================================
// Pure-C ABI Exports
// ============================================================================

extern "C" uint32_t tqex_tcr_ra_abi_version_v1(void) {
    return TQEX_TCR_RA_ABI_VERSION;
}

extern "C" int32_t tqex_tcr_window_eval_v1(const TqexTcrTableDesc *input_table,
                                           const TqexTcrWindowSpec *spec,
                                           TqexTcrColumnView *dst_out, int32_t device_id) {
    using namespace tqex_tcr_ra;
    if (!input_table || !spec || !dst_out) return TQEX_TCR_RA_ERR_INVALID_ARG;

    // 1. Mandatory fail-closed checks FIRST.
    if (spec->collation_is_non_binary != 0u) return TQEX_TCR_RA_ERR_NON_BINARY_COLLATION;
    if (spec->frame_kind < TQEX_WIN_FRAME_FULL_PARTITION ||
        spec->frame_kind >= TQEX_WIN_FRAME_UNSUPPORTED ||
        spec->has_exclude_clause != 0u || spec->ignore_nulls != 0u ||
        spec->has_filter_clause != 0u) {
        return TQEX_TCR_RA_ERR_UNSUPPORTED_FRAME;
    }

    const int32_t fn = spec->func_kind;
    if (fn == TQEX_WIN_FIRST_VALUE || fn == TQEX_WIN_LAST_VALUE ||
        ((fn == TQEX_WIN_MIN || fn == TQEX_WIN_MAX) && dst_out->dtype == TQEX_TCR_VARCHAR)) {
        return tqex_tcr_window_eval_bounded_v1(input_table, spec, nullptr, dst_out, device_id);
    }
    if (fn < TQEX_WIN_ROW_NUMBER || fn > TQEX_WIN_COUNT_STAR) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    if (spec->num_partition_keys > TQEX_TCR_RA_MAX_KEYS ||
        spec->num_order_keys > TQEX_TCR_RA_MAX_KEYS) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (input_table->num_cols > 0u && !input_table->cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TQEX_TCR_STORAGE_FLAT || !IsValidDType(dst_out->dtype)) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }

    const uint64_t n = input_table->row_count;
    const uint32_t total_keys = spec->num_partition_keys + spec->num_order_keys;
    RaDeviceCol h_key_cols[kMaxWindowSortKeys]{};
    uint32_t h_key_flags[kMaxWindowSortKeys]{};

    for (uint32_t k = 0u; k < spec->num_partition_keys; ++k) {
        const uint32_t ci = spec->partition_col_idxs[k];
        if (ci >= input_table->num_cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
        const int32_t vrc = ValidateColumnView(input_table->cols[ci], n, TQEX_TCR_RA_ERR_UNSUPPORTED_OP);
        if (vrc != TQEX_TCR_RA_OK) return vrc;
        h_key_cols[k] = MakeDeviceCol(input_table->cols[ci]);
        h_key_flags[k] = 0u;
    }
    for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
        const uint32_t ci = spec->order_col_idxs[k];
        if (ci >= input_table->num_cols || (spec->order_flags[k] & ~kValidOrderMask) != 0u) {
            return TQEX_TCR_RA_ERR_INVALID_ARG;
        }
        const int32_t vrc = ValidateColumnView(input_table->cols[ci], n, TQEX_TCR_RA_ERR_UNSUPPORTED_OP);
        if (vrc != TQEX_TCR_RA_OK) return vrc;
        h_key_cols[spec->num_partition_keys + k] = MakeDeviceCol(input_table->cols[ci]);
        h_key_flags[spec->num_partition_keys + k] = spec->order_flags[k];
    }

    const bool needs_val = (fn != TQEX_WIN_ROW_NUMBER && fn != TQEX_WIN_RANK &&
                            fn != TQEX_WIN_DENSE_RANK && fn != TQEX_WIN_COUNT_STAR);
    const TqexTcrColumnView *val_col = nullptr;
    if (needs_val) {
        if (spec->value_col_idx >= input_table->num_cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
        val_col = &input_table->cols[spec->value_col_idx];
        const int32_t vrc = ValidateColumnView(*val_col, n, TQEX_TCR_RA_ERR_UNSUPPORTED_OP);
        if (vrc != TQEX_TCR_RA_OK) return vrc;
    }

    switch (fn) {
    case TQEX_WIN_ROW_NUMBER: case TQEX_WIN_RANK: case TQEX_WIN_DENSE_RANK:
    case TQEX_WIN_COUNT: case TQEX_WIN_COUNT_STAR:
        if (!IsIntOutDType(dst_out->dtype)) return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        break;
    case TQEX_WIN_LAG: case TQEX_WIN_LEAD: case TQEX_WIN_MIN: case TQEX_WIN_MAX:
        if (!IsFixedWidthDType(val_col->dtype) || dst_out->dtype != val_col->dtype) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        break;
    case TQEX_WIN_SUM_I128:
        if (!IsIntLikeDType(val_col->dtype) || dst_out->dtype != TQEX_TCR_I128) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        break;
    case TQEX_WIN_SUM_F64: case TQEX_WIN_AVG:
        if (!IsNumericDType(val_col->dtype) ||
            (dst_out->dtype != TQEX_TCR_F64 && dst_out->dtype != TQEX_TCR_F32)) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        break;
    default: return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_RA_OK) return dev_rc;
    if (n == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->has_nulls = 0u;
        return TQEX_TCR_RA_OK;
    }
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) || !dst_out->data) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }

    // 2. Query temporary collective storage requirements.
    const size_t n_sz = static_cast<size_t>(n);
    size_t max_temp = kScratchAlign, t = 0u;
    if (total_keys > 0u) {
        if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, t, static_cast<uint32_t *>(nullptr),
                                                  static_cast<uint32_t *>(nullptr), n_sz,
                                                  WindowRowCompare{nullptr, nullptr, total_keys},
                                                  nullptr))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        max_temp = std::max(max_temp, t);
    }
    t = 0u;
    if (HipFail(tqex_tcr_prim::InclusiveSum(nullptr, t, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), n_sz, nullptr))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);
    t = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, t, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), n_sz, nullptr))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);
    t = 0u;
    if (HipFail(tqex_tcr_prim::RunLengthEncode(
            nullptr, t, static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<uint64_t *>(nullptr), n_sz, nullptr))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);

    const int32_t val_dtype = val_col ? val_col->dtype : TQEX_TCR_I64;
    const size_t agg_state_sz = WindowAggStateSize(fn, val_dtype);
    if (agg_state_sz > 0u) {
        int32_t qrc = TQEX_TCR_RA_OK;
        if (fn == TQEX_WIN_SUM_I128)
            qrc = QueryWindowAggTemp<ValidState<TqexTcrI128>>(spec->frame_kind, n_sz, ValidCombineOp<TqexTcrI128, PlusI128Op>{PlusI128Op{}}, max_temp);
        else if (fn == TQEX_WIN_SUM_F64)
            qrc = QueryWindowAggTemp<ValidState<double>>(spec->frame_kind, n_sz, ValidCombineOp<double, PlusF64Op>{PlusF64Op{}}, max_temp);
        else if (fn == TQEX_WIN_AVG)
            qrc = QueryWindowAggTemp<AvgState>(spec->frame_kind, n_sz, AvgCombineOp{}, max_temp);
        else if (fn == TQEX_WIN_MIN && val_dtype == TQEX_TCR_I128)
            qrc = QueryWindowAggTemp<ValidState<TqexTcrI128>>(spec->frame_kind, n_sz, ValidCombineOp<TqexTcrI128, MinI128Op>{MinI128Op{}}, max_temp);
        else if (fn == TQEX_WIN_MAX && val_dtype == TQEX_TCR_I128)
            qrc = QueryWindowAggTemp<ValidState<TqexTcrI128>>(spec->frame_kind, n_sz, ValidCombineOp<TqexTcrI128, MaxI128Op>{MaxI128Op{}}, max_temp);
        else if (fn == TQEX_WIN_MIN)
            qrc = QueryWindowAggTemp<ValidState<uint64_t>>(spec->frame_kind, n_sz, ValidCombineOp<uint64_t, MinU64Op>{MinU64Op{}}, max_temp);
        else if (fn == TQEX_WIN_MAX)
            qrc = QueryWindowAggTemp<ValidState<uint64_t>>(spec->frame_kind, n_sz, ValidCombineOp<uint64_t, MaxU64Op>{MaxU64Op{}}, max_temp);
        else
            qrc = QueryWindowAggTemp<uint64_t>(spec->frame_kind, n_sz, PlusU64Op{}, max_temp);
        if (qrc != TQEX_TCR_RA_OK) return qrc;
    }

    const size_t temp_alloc = AlignUp(max_temp + kTempHeadroomBytes);
    size_t need_dev = 0u;
    if (!AddRegion(need_dev, kMaxWindowSortKeys, sizeof(RaDeviceCol)) ||
        !AddRegion(need_dev, kMaxWindowSortKeys, sizeof(uint32_t)) ||
        !AddRegion(need_dev, n_sz, sizeof(uint32_t)) || !AddRegion(need_dev, n_sz, sizeof(uint32_t)) ||
        !AddRegion(need_dev, n_sz, sizeof(uint32_t)) || !AddRegion(need_dev, n_sz, sizeof(uint32_t)) ||
        !AddRegion(need_dev, n_sz, sizeof(uint32_t)) || !AddRegion(need_dev, n_sz, sizeof(uint32_t)) ||
        !AddRegion(need_dev, n_sz, sizeof(uint32_t)) || !AddRegion(need_dev, n_sz, sizeof(uint32_t)) ||
        !AddRegion(need_dev, n_sz, sizeof(uint32_t)) || !AddRegion(need_dev, n_sz, sizeof(uint32_t)) ||
        !AddRegion(need_dev, n_sz, sizeof(uint8_t)) || !AddRegion(need_dev, 1u, sizeof(uint64_t)) ||
        !AddRegion(need_dev, 1u, sizeof(uint32_t)) || !AddRegion(need_dev, temp_alloc, 1u) ||
        (agg_state_sz > 0u && (!AddRegion(need_dev, n_sz, agg_state_sz) ||
                               !AddRegion(need_dev, n_sz, agg_state_sz)))) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }
    const size_t h_flags_off = AlignUp(sizeof(h_key_cols), 64u);
    const size_t h_scalar_off = h_flags_off + AlignUp(sizeof(h_key_flags), 64u);
    const size_t need_host = h_scalar_off + 128u;

    // 3. Acquire ArenaPool slot and allocate scratch buffers.
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_key_cols = ba.Alloc<RaDeviceCol>(kMaxWindowSortKeys);
    auto *d_key_flags = ba.Alloc<uint32_t>(kMaxWindowSortKeys);
    auto *d_sorted_rows = ba.Alloc<uint32_t>(n_sz);
    auto *d_work_u32 = ba.Alloc<uint32_t>(n_sz);
    auto *d_part_id = ba.Alloc<uint32_t>(n_sz);
    auto *d_peer_id = ba.Alloc<uint32_t>(n_sz);
    auto *d_rle_unique = ba.Alloc<uint32_t>(n_sz);
    auto *d_part_lens = ba.Alloc<uint32_t>(n_sz);
    auto *d_part_starts = ba.Alloc<uint32_t>(n_sz);
    auto *d_peer_lens = ba.Alloc<uint32_t>(n_sz);
    auto *d_peer_starts = ba.Alloc<uint32_t>(n_sz);
    auto *d_peer_part_id = ba.Alloc<uint32_t>(n_sz);
    auto *d_out_valid_flags = ba.Alloc<uint8_t>(n_sz);
    auto *d_num_runs = ba.Alloc<uint64_t>(1u);
    auto *d_any_null = ba.Alloc<uint32_t>(1u);
    void *d_temp = ba.AllocBytes(temp_alloc);
    void *d_state_a = (agg_state_sz > 0u) ? ba.AllocBytes(n_sz * agg_state_sz) : nullptr;
    void *d_state_b = (agg_state_sz > 0u) ? ba.AllocBytes(n_sz * agg_state_sz) : nullptr;
    if (!d_key_cols || !d_key_flags || !d_sorted_rows || !d_work_u32 || !d_part_id ||
        !d_peer_id || !d_rle_unique || !d_part_lens || !d_part_starts || !d_peer_lens ||
        !d_peer_starts || !d_peer_part_id || !d_out_valid_flags || !d_num_runs || !d_any_null ||
        !d_temp || (agg_state_sz > 0u && (!d_state_a || !d_state_b))) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }

    const uint32_t grid = GridBlocksFor(n);
    FillArangeU32Kernel<<<grid, kBlockThreads, 0, stream>>>(d_sorted_rows, n);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    // 4. Sort row indices by (partition_keys..., order_keys...).
    if (total_keys > 0u) {
        auto *h_cols_s = sc.h_meta();
        auto *h_flags_s = sc.h_meta() + h_flags_off;
        std::memcpy(h_cols_s, h_key_cols, static_cast<size_t>(total_keys) * sizeof(RaDeviceCol));
        std::memcpy(h_flags_s, h_key_flags, static_cast<size_t>(total_keys) * sizeof(uint32_t));
        if (HipFail(hipMemcpyAsync(d_key_cols, h_cols_s,
                                   static_cast<size_t>(total_keys) * sizeof(RaDeviceCol),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(d_key_flags, h_flags_s,
                                   static_cast<size_t>(total_keys) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        size_t exec_temp = temp_alloc;
        if (HipFail(tqex_tcr_prim::MergeSortPairs(d_temp, exec_temp, d_sorted_rows, d_work_u32,
                                                  n_sz, WindowRowCompare{d_key_cols, d_key_flags, total_keys},
                                                  stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
    }

    // 5. Compute partition & peer-group boundaries and RLE metadata.
    if (total_keys == 0u) {
        if (HipFail(hipMemsetAsync(d_part_id, 0, n_sz * sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_peer_id, 0, n_sz * sizeof(uint32_t), stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
    } else {
        MarkWindowBoundariesKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_sorted_rows, d_key_cols, spec->num_partition_keys, spec->num_order_keys, n,
            d_work_u32, d_part_lens);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        size_t exec_temp = temp_alloc;
        if (HipFail(tqex_tcr_prim::InclusiveSum(d_temp, exec_temp, d_work_u32, d_part_id, n_sz,
                                                stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        exec_temp = temp_alloc;
        if (HipFail(tqex_tcr_prim::InclusiveSum(d_temp, exec_temp, d_part_lens, d_peer_id, n_sz,
                                                stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }

    void *h_scalar = sc.h_meta() + h_scalar_off;
    uint64_t num_parts = 0ULL, num_peers = 0ULL;
    int32_t rrc = RunRleAndStarts(d_part_id, n_sz, d_rle_unique, d_part_lens, d_part_starts,
                                  d_num_runs, d_temp, temp_alloc, h_scalar, stream, num_parts);
    if (rrc != TQEX_TCR_RA_OK) return rrc;
    rrc = RunRleAndStarts(d_peer_id, n_sz, d_rle_unique, d_peer_lens, d_peer_starts, d_num_runs,
                          d_temp, temp_alloc, h_scalar, stream, num_peers);
    if (rrc != TQEX_TCR_RA_OK) return rrc;
    MapPeerToPartitionKernel<<<GridBlocksFor(num_peers), kBlockThreads, 0, stream>>>(
        d_peer_starts, d_part_id, num_peers, d_peer_part_id);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    // 6. Evaluate window function & re-scatter to original input row order.
    bool all_valid_out = false;
    int32_t arc = TQEX_TCR_RA_OK;
    if (fn == TQEX_WIN_ROW_NUMBER || fn == TQEX_WIN_RANK || fn == TQEX_WIN_DENSE_RANK) {
        EvalRankWindowKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn, d_sorted_rows, d_part_id, d_peer_id, d_part_starts, d_peer_starts, n,
            dst_out->dtype, dst_out->data);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        all_valid_out = true;
    } else if (fn == TQEX_WIN_LAG || fn == TQEX_WIN_LEAD) {
        EvalLagLeadWindowKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TQEX_WIN_LEAD, spec->lag_lead_offset, spec->has_default_value,
            spec->default_i64_or_bits, d_sorted_rows, d_part_id, d_part_starts, d_part_lens,
            val_col->data, val_col->valid_bits, val_col->dtype, n, dst_out->data,
            d_out_valid_flags);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    } else if (fn == TQEX_WIN_SUM_I128) {
        arc = ExecuteWindowAgg<ValidState<TqexTcrI128>>(
            spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id, d_peer_part_id,
            d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp, temp_alloc, dst_out,
            d_out_valid_flags, ValidCombineOp<TqexTcrI128, PlusI128Op>{PlusI128Op{}},
            [&](ValidState<TqexTcrI128> *d_in, hipStream_t s) {
                PrepWinSumI128Kernel<<<grid, kBlockThreads, 0, s>>>(
                    d_sorted_rows, val_col->data, val_col->valid_bits, val_col->dtype, n, d_in);
            },
            StoreSumI128Fn{}, stream);
    } else if (fn == TQEX_WIN_SUM_F64) {
        arc = ExecuteWindowAgg<ValidState<double>>(
            spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id, d_peer_part_id,
            d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp, temp_alloc, dst_out,
            d_out_valid_flags, ValidCombineOp<double, PlusF64Op>{PlusF64Op{}},
            [&](ValidState<double> *d_in, hipStream_t s) {
                PrepWinSumF64Kernel<<<grid, kBlockThreads, 0, s>>>(
                    d_sorted_rows, val_col->data, val_col->valid_bits, val_col->dtype, n, d_in);
            },
            StoreSumF64Fn{}, stream);
    } else if (fn == TQEX_WIN_AVG) {
        arc = ExecuteWindowAgg<AvgState>(
            spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id, d_peer_part_id,
            d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp, temp_alloc, dst_out,
            d_out_valid_flags, AvgCombineOp{},
            [&](AvgState *d_in, hipStream_t s) {
                PrepWinAvgKernel<<<grid, kBlockThreads, 0, s>>>(
                    d_sorted_rows, val_col->data, val_col->valid_bits, val_col->dtype, n, d_in);
            },
            StoreAvgFn{}, stream);
    } else if ((fn == TQEX_WIN_MIN || fn == TQEX_WIN_MAX) && val_col->dtype == TQEX_TCR_I128) {
        auto prep = [&](ValidState<TqexTcrI128> *d_in, hipStream_t s) {
            PrepWinSumI128Kernel<<<grid, kBlockThreads, 0, s>>>(
                d_sorted_rows, val_col->data, val_col->valid_bits, val_col->dtype, n, d_in);
        };
        arc = (fn == TQEX_WIN_MIN)
                  ? ExecuteWindowAgg<ValidState<TqexTcrI128>>(
                        spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id,
                        d_peer_part_id, d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp,
                        temp_alloc, dst_out, d_out_valid_flags,
                        ValidCombineOp<TqexTcrI128, MinI128Op>{MinI128Op{}}, prep, StoreSumI128Fn{},
                        stream)
                  : ExecuteWindowAgg<ValidState<TqexTcrI128>>(
                        spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id,
                        d_peer_part_id, d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp,
                        temp_alloc, dst_out, d_out_valid_flags,
                        ValidCombineOp<TqexTcrI128, MaxI128Op>{MaxI128Op{}}, prep, StoreSumI128Fn{},
                        stream);
    } else if (fn == TQEX_WIN_MIN || fn == TQEX_WIN_MAX) {
        auto prep = [&](ValidState<uint64_t> *d_in, hipStream_t s) {
            PrepWinMinMaxU64Kernel<<<grid, kBlockThreads, 0, s>>>(
                d_sorted_rows, val_col->data, val_col->valid_bits, val_col->dtype, n, d_in);
        };
        arc = (fn == TQEX_WIN_MIN)
                  ? ExecuteWindowAgg<ValidState<uint64_t>>(
                        spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id,
                        d_peer_part_id, d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp,
                        temp_alloc, dst_out, d_out_valid_flags,
                        ValidCombineOp<uint64_t, MinU64Op>{MinU64Op{}}, prep, StoreMinMaxU64Fn{},
                        stream)
                  : ExecuteWindowAgg<ValidState<uint64_t>>(
                        spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id,
                        d_peer_part_id, d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp,
                        temp_alloc, dst_out, d_out_valid_flags,
                        ValidCombineOp<uint64_t, MaxU64Op>{MaxU64Op{}}, prep, StoreMinMaxU64Fn{},
                        stream);
    } else {
        const bool is_star = (fn == TQEX_WIN_COUNT_STAR);
        const uint64_t *val_valid = is_star ? nullptr : val_col->valid_bits;
        arc = ExecuteWindowAgg<uint64_t>(
            spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id, d_peer_part_id,
            d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp, temp_alloc, dst_out,
            d_out_valid_flags, PlusU64Op{},
            [&](uint64_t *d_in, hipStream_t s) {
                PrepWinCountKernel<<<grid, kBlockThreads, 0, s>>>(d_sorted_rows, val_valid, is_star,
                                                                  n, d_in);
            },
            StoreCountFn{}, stream);
        all_valid_out = true;
    }
    if (arc != TQEX_TCR_RA_OK) return arc;

    // 7. Pack validity bitmask (zero tail bits) & synchronize.
    uint32_t any_null = 0u;
    if (all_valid_out) {
        if (dst_out->valid_bits != nullptr) {
            FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0,
                                        stream>>>(dst_out->valid_bits, n);
            if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    } else {
        if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        PackFlagsToBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0, stream>>>(
            d_out_valid_flags, n, dst_out->valid_bits, d_any_null);
        if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        const int32_t crc = CopyScalarToHostSync(stream, d_any_null, h_scalar, any_null);
        if (crc != TQEX_TCR_RA_OK) return crc;
    }

    dst_out->row_count = n;
    dst_out->has_nulls = (any_null != 0u) ? 1u : 0u;
    return TQEX_TCR_RA_OK;
}

extern "C" int32_t tqex_tcr_setop_eval_v1(const TqexTcrTableDesc *lhs_table,
                                          const TqexTcrTableDesc *rhs_table,
                                          const TqexTcrSetOpSpec *spec,
                                          TqexTcrSetOpResult *result_inout, int32_t device_id) {
    using namespace tqex_tcr_ra;
    if (!lhs_table || !rhs_table || !spec || !result_inout) return TQEX_TCR_RA_ERR_INVALID_ARG;

    if (spec->collation_is_non_binary != 0u) return TQEX_TCR_RA_ERR_NON_BINARY_COLLATION;
    if (spec->setop_kind < TQEX_SETOP_UNION || spec->setop_kind > TQEX_SETOP_EXCEPT_ALL) {
        return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    }
    if (spec->num_cols == 0u) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (spec->num_cols > TQEX_TCR_RA_MAX_KEYS || lhs_table->num_cols != rhs_table->num_cols ||
        lhs_table->num_cols != spec->num_cols) {
        return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
    }
    if (!lhs_table->cols || !rhs_table->cols) return TQEX_TCR_RA_ERR_INVALID_ARG;

    const uint32_t num_cols = spec->num_cols;
    const uint64_t lhs_n = lhs_table->row_count;
    const uint64_t rhs_n = rhs_table->row_count;
    RaDeviceCol h_lhs_cols[TQEX_TCR_RA_MAX_KEYS]{};
    RaDeviceCol h_rhs_cols[TQEX_TCR_RA_MAX_KEYS]{};

    for (uint32_t c = 0u; c < num_cols; ++c) {
        if (lhs_table->cols[c].dtype != rhs_table->cols[c].dtype) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
        int32_t vrc = ValidateColumnView(lhs_table->cols[c], lhs_n, TQEX_TCR_RA_ERR_UNSUPPORTED_OP);
        if (vrc != TQEX_TCR_RA_OK) return vrc;
        vrc = ValidateColumnView(rhs_table->cols[c], rhs_n, TQEX_TCR_RA_ERR_UNSUPPORTED_OP);
        if (vrc != TQEX_TCR_RA_OK) return vrc;
        h_lhs_cols[c] = MakeDeviceCol(lhs_table->cols[c]);
        h_rhs_cols[c] = MakeDeviceCol(rhs_table->cols[c]);
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_RA_OK) return dev_rc;

    const uint64_t max_u32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (lhs_n > max_u32 || rhs_n > max_u32 || lhs_n + rhs_n > max_u32) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }
    const uint64_t total = lhs_n + rhs_n;

    if (spec->setop_kind == TQEX_SETOP_UNION_ALL) {
        result_inout->out_row_count = total;
        if (total == 0ULL) return TQEX_TCR_RA_OK;
        if (result_inout->capacity_rows < total) return TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL;
        if (!result_inout->d_out_side || !result_inout->d_out_row_ids) {
            return TQEX_TCR_RA_ERR_INVALID_ARG;
        }
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u,
                                                       device_id);
        if (!sc) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        FillUnionAllKernel<<<GridBlocksFor(total), kBlockThreads, 0, stream>>>(
            lhs_n, total, result_inout->d_out_side, result_inout->d_out_row_ids);
        return (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
                   ? TQEX_TCR_RA_ERR_KERNEL_LAUNCH
                   : TQEX_TCR_RA_OK;
    }

    if (total == 0ULL ||
        ((spec->setop_kind == TQEX_SETOP_INTERSECT ||
          spec->setop_kind == TQEX_SETOP_INTERSECT_ALL) &&
         (lhs_n == 0ULL || rhs_n == 0ULL)) ||
        ((spec->setop_kind == TQEX_SETOP_EXCEPT || spec->setop_kind == TQEX_SETOP_EXCEPT_ALL) &&
         lhs_n == 0ULL)) {
        result_inout->out_row_count = 0ULL;
        return TQEX_TCR_RA_OK;
    }

    const size_t total_sz = static_cast<size_t>(total);
    size_t max_temp = kScratchAlign, t = 0u;
    if (HipFail(tqex_tcr_prim::MergeSortPairs(nullptr, t, static_cast<SetRowRef *>(nullptr),
                                              static_cast<uint32_t *>(nullptr), total_sz,
                                              SetRowCompare{nullptr, nullptr, num_cols}, nullptr))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);
    t = 0u;
    if (HipFail(tqex_tcr_prim::InclusiveSum(nullptr, t, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), total_sz, nullptr))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);
    t = 0u;
    if (HipFail(tqex_tcr_prim::InclusiveSum(nullptr, t, static_cast<const uint64_t *>(nullptr),
                                            static_cast<uint64_t *>(nullptr), total_sz, nullptr))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);
    t = 0u;
    if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, t, static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), total_sz, nullptr))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);
    t = 0u;
    if (HipFail(tqex_tcr_prim::RunLengthEncode(
            nullptr, t, static_cast<const uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<uint64_t *>(nullptr), total_sz,
            nullptr))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    max_temp = std::max(max_temp, t);

    const size_t temp_alloc = AlignUp(max_temp + kTempHeadroomBytes);
    size_t need_dev = 0u;
    if (!AddRegion(need_dev, TQEX_TCR_RA_MAX_KEYS, sizeof(RaDeviceCol)) ||
        !AddRegion(need_dev, TQEX_TCR_RA_MAX_KEYS, sizeof(RaDeviceCol)) ||
        !AddRegion(need_dev, total_sz, sizeof(SetRowRef)) ||
        !AddRegion(need_dev, total_sz, sizeof(uint32_t)) || !AddRegion(need_dev, total_sz, sizeof(uint32_t)) ||
        !AddRegion(need_dev, total_sz, sizeof(uint32_t)) || !AddRegion(need_dev, total_sz, sizeof(uint32_t)) ||
        !AddRegion(need_dev, total_sz, sizeof(uint32_t)) || !AddRegion(need_dev, total_sz, sizeof(uint64_t)) ||
        !AddRegion(need_dev, total_sz, sizeof(uint64_t)) || !AddRegion(need_dev, 1u, sizeof(uint64_t)) ||
        !AddRegion(need_dev, temp_alloc, 1u)) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }
    const size_t h_rhs_off = AlignUp(sizeof(h_lhs_cols), 64u);
    const size_t h_scalar_off = h_rhs_off * 2u;
    const size_t need_host = h_scalar_off + 128u;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_lhs_cols = ba.Alloc<RaDeviceCol>(TQEX_TCR_RA_MAX_KEYS);
    auto *d_rhs_cols = ba.Alloc<RaDeviceCol>(TQEX_TCR_RA_MAX_KEYS);
    auto *d_refs = ba.Alloc<SetRowRef>(total_sz);
    auto *d_work_u32 = ba.Alloc<uint32_t>(total_sz);
    auto *d_group_id = ba.Alloc<uint32_t>(total_sz);
    auto *d_rle_unique = ba.Alloc<uint32_t>(total_sz);
    auto *d_grp_lens = ba.Alloc<uint32_t>(total_sz);
    auto *d_grp_starts = ba.Alloc<uint32_t>(total_sz);
    auto *d_emit_counts = ba.Alloc<uint64_t>(total_sz);
    auto *d_emit_prefix = ba.Alloc<uint64_t>(total_sz);
    auto *d_num_groups = ba.Alloc<uint64_t>(1u);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_lhs_cols || !d_rhs_cols || !d_refs || !d_work_u32 || !d_group_id || !d_rle_unique ||
        !d_grp_lens || !d_grp_starts || !d_emit_counts || !d_emit_prefix || !d_num_groups ||
        !d_temp) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }

    auto *h_lhs_s = sc.h_meta();
    auto *h_rhs_s = sc.h_meta() + h_rhs_off;
    void *h_scalar = sc.h_meta() + h_scalar_off;
    const size_t cols_bytes = static_cast<size_t>(num_cols) * sizeof(RaDeviceCol);
    std::memcpy(h_lhs_s, h_lhs_cols, cols_bytes);
    std::memcpy(h_rhs_s, h_rhs_cols, cols_bytes);
    if (HipFail(hipMemcpyAsync(d_lhs_cols, h_lhs_s, cols_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_rhs_cols, h_rhs_s, cols_bytes, hipMemcpyHostToDevice, stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(total);
    InitSetRefsKernel<<<grid, kBlockThreads, 0, stream>>>(lhs_n, total, d_refs);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    size_t exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::MergeSortPairs(d_temp, exec_temp, d_refs, d_work_u32, total_sz,
                                              SetRowCompare{d_lhs_cols, d_rhs_cols, num_cols},
                                              stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }

    MarkSetGroupHeadsKernel<<<grid, kBlockThreads, 0, stream>>>(d_refs, d_lhs_cols, d_rhs_cols,
                                                                num_cols, total, d_work_u32);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::InclusiveSum(d_temp, exec_temp, d_work_u32, d_group_id, total_sz,
                                            stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }

    uint64_t num_groups = 0ULL;
    const int32_t grc = RunRleAndStarts(d_group_id, total_sz, d_rle_unique, d_grp_lens,
                                        d_grp_starts, d_num_groups, d_temp, temp_alloc, h_scalar,
                                        stream, num_groups);
    if (grc != TQEX_TCR_RA_OK) return grc;
    if (num_groups == 0ULL) {
        result_inout->out_row_count = 0ULL;
        return TQEX_TCR_RA_OK;
    }

    ComputeSetEmitCountsKernel<<<GridBlocksFor(num_groups), kBlockThreads, 0, stream>>>(
        spec->setop_kind, d_refs, d_grp_starts, d_grp_lens, num_groups, d_emit_counts);
    if (HipFail(hipGetLastError())) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;

    size_t req_in = 0u;
    if (HipFail(tqex_tcr_prim::InclusiveSum(nullptr, req_in, d_emit_counts, d_emit_prefix,
                                            static_cast<size_t>(num_groups), stream)) ||
        req_in > temp_alloc) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }
    exec_temp = temp_alloc;
    if (HipFail(tqex_tcr_prim::InclusiveSum(d_temp, exec_temp, d_emit_counts, d_emit_prefix,
                                            static_cast<size_t>(num_groups), stream))) {
        return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
    }

    uint64_t out_row_count = 0ULL;
    const int32_t orc = CopyScalarToHostSync(stream, d_emit_prefix + (num_groups - 1ULL),
                                             h_scalar, out_row_count);
    if (orc != TQEX_TCR_RA_OK) return orc;

    result_inout->out_row_count = out_row_count;
    if (out_row_count == 0ULL) return TQEX_TCR_RA_OK;
    if (result_inout->capacity_rows < out_row_count) return TQEX_TCR_RA_ERR_BUFFER_TOO_SMALL;
    if (!result_inout->d_out_side || !result_inout->d_out_row_ids) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }

    EmitSetOpResultKernel<<<GridBlocksFor(out_row_count), kBlockThreads, 0, stream>>>(
        d_refs, d_grp_starts, d_emit_prefix, num_groups, out_row_count, result_inout->d_out_side,
        result_inout->d_out_row_ids);
    return (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
               ? TQEX_TCR_RA_ERR_KERNEL_LAUNCH
               : TQEX_TCR_RA_OK;
}

extern "C" int32_t tqex_tcr_ra_filter_project_v1(const TqexTcrTableDesc *input_table,
                                                 const TqexExprProgramDesc *filter_pred_or_null,
                                                 const uint32_t *project_col_idxs,
                                                 uint32_t num_project_cols,
                                                 uint32_t *d_surviving_row_ids_out,
                                                 uint64_t *h_out_count, int32_t device_id) {
    using namespace tqex_tcr_ra;
    if (!input_table || !h_out_count) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (input_table->num_cols > 0u && !input_table->cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
    if (num_project_cols > 0u && !project_col_idxs) return TQEX_TCR_RA_ERR_INVALID_ARG;

    if (filter_pred_or_null != nullptr) {
        if (filter_pred_or_null->collation_is_non_binary != 0u) {
            return TQEX_TCR_RA_ERR_NON_BINARY_COLLATION;
        }
        if (filter_pred_or_null->output_dtype != TQEX_TCR_BOOL) {
            return TQEX_TCR_RA_ERR_UNSUPPORTED_OP;
        }
    }

    const uint64_t n = input_table->row_count;
    for (uint32_t p = 0u; p < num_project_cols; ++p) {
        const uint32_t ci = project_col_idxs[p];
        if (ci >= input_table->num_cols) return TQEX_TCR_RA_ERR_INVALID_ARG;
        const int32_t vrc =
            ValidateColumnView(input_table->cols[ci], n, TQEX_TCR_RA_ERR_UNSUPPORTED_OP);
        if (vrc != TQEX_TCR_RA_OK) return vrc;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TQEX_TCR_RA_OK) return dev_rc;
    if (n == 0ULL) {
        *h_out_count = 0ULL;
        return TQEX_TCR_RA_OK;
    }
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
        !d_surviving_row_ids_out) {
        return TQEX_TCR_RA_ERR_INVALID_ARG;
    }

    if (filter_pred_or_null == nullptr) {
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 0u,
                                                       device_id);
        if (!sc) return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        FillArangeU32Kernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            d_surviving_row_ids_out, n);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TQEX_TCR_RA_ERR_KERNEL_LAUNCH;
        }
        *h_out_count = n;
        return TQEX_TCR_RA_OK;
    }

    // Keep zero ExecSlotLease held across nested C ABI calls (lock-order invariant).
    const size_t flags_bytes = AlignUp(static_cast<size_t>(n));
    const size_t valid_bytes = AlignUp(static_cast<size_t>(NumBitmaskWords(n)) * sizeof(uint64_t));
    ScopedDeviceRaw pred_buf;
    if (HipFail(hipMalloc(&pred_buf.ptr, flags_bytes + valid_bytes))) {
        return TQEX_TCR_RA_ERR_DEVICE_ALLOC;
    }
    auto *d_pred_flags = static_cast<uint8_t *>(pred_buf.ptr);
    auto *d_pred_valid = reinterpret_cast<uint64_t *>(d_pred_flags + flags_bytes);

    TqexTcrColumnView pred_view{};
    pred_view.data = d_pred_flags;
    pred_view.valid_bits = d_pred_valid;
    pred_view.row_count = n;
    pred_view.dtype = TQEX_TCR_BOOL;
    pred_view.storage_kind = TQEX_TCR_STORAGE_FLAT;

    int32_t expr_rc = tqex_expr_eval_vm_v1(filter_pred_or_null, input_table->cols,
                                           input_table->num_cols, nullptr, 0u, &pred_view,
                                           device_id);
    if (expr_rc == TQEX_EXPR_ERR_UNSUPPORTED || expr_rc == TQEX_EXPR_ERR_PROGRAM_TOO_LARGE) {
        expr_rc = tqex_expr_eval_microtile_v1(filter_pred_or_null, input_table->cols,
                                              input_table->num_cols, nullptr, 0u, &pred_view,
                                              device_id);
    }
    if (expr_rc != TQEX_EXPR_OK) return MapExprStatusToRa(expr_rc);

    const int32_t sel_rc = tqex_tcr_select_nonzero_v1(
        d_pred_flags, d_pred_valid, n, d_surviving_row_ids_out, h_out_count, device_id);
    return MapTcrStatusToRa(sel_rc);
}

#undef TQEX_RA_GRID_STRIDE
