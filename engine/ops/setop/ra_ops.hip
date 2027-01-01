// SPDX-License-Identifier: Apache-2.0
// Floating mean output changes are licensed under LicenseRef-MITNAR-1.0.
// Native GPU Tenzza Composable Relational Algebra:
//   - WindowEngine (14 window functions x 3 non-bounded framing modes + fail-closed checks)
//   - SetOpEngine (UNION/INTERSECT/EXCEPT [ALL], multi-column mixed types)
//   - Composable filter/projection stage (E3 bytecode VM + select_nonzero)
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe) via hip* & tenzza::runtime::prim::*.

#include "common/semantics/floating_mean.hpp"
#include "tenzza_setop_api.h"
#include "tenzza_window_api.h"
#include "tenzza_expr_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/device_table.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "ops/window/window_bounded_common.hpp"
#include "ops/setop/ra_hash_setop.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#define TENZZA_RA_GRID_STRIDE(idx, limit)                                                            \
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;              \
         idx < (limit); idx += static_cast<uint64_t>(gridDim.x) * blockDim.x)

namespace tenzza::setop::ra {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr size_t kTempHeadroomBytes = 65536u;
constexpr uint32_t kMaxWindowSortKeys = TENZZA_WINDOW_MAX_KEYS * 2u;
constexpr uint32_t kValidOrderMask =
    static_cast<uint32_t>(TENZZA_ORDER_DESC) |
    static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);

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

__host__ __device__ __forceinline__ int CompareI128Vals(TenzzaI128 a, TenzzaI128 b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    return (a.lo < b.lo) ? -1 : ((a.lo > b.lo) ? 1 : 0);
}

__host__ __device__ __forceinline__ double I128ToDouble(TenzzaI128 v) {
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
    const bool va = tenzza::runtime::prim::BitmaskRowValid(ca.valid_bits, ra);
    const bool vb = tenzza::runtime::prim::BitmaskRowValid(cb.valid_bits, rb);
    if (!va && !vb) return 0;
    if (va != vb) return nulls_last ? (va ? -1 : 1) : (va ? 1 : -1);

    int cmp = 0;
    switch (ca.dtype) {
    case TENZZA_DTYPE_I8:   cmp = CmpScalar<int8_t>(ca.data, ra, cb.data, rb); break;
    case TENZZA_DTYPE_I16:  cmp = CmpScalar<int16_t>(ca.data, ra, cb.data, rb); break;
    case TENZZA_DTYPE_I32:  cmp = CmpScalar<int32_t>(ca.data, ra, cb.data, rb); break;
    case TENZZA_DTYPE_I64:  cmp = CmpScalar<int64_t>(ca.data, ra, cb.data, rb); break;
    case TENZZA_DTYPE_U8:   cmp = CmpScalar<uint8_t>(ca.data, ra, cb.data, rb); break;
    case TENZZA_DTYPE_U16:  cmp = CmpScalar<uint16_t>(ca.data, ra, cb.data, rb); break;
    case TENZZA_DTYPE_U32:  cmp = CmpScalar<uint32_t>(ca.data, ra, cb.data, rb); break;
    case TENZZA_DTYPE_U64:  cmp = CmpScalar<uint64_t>(ca.data, ra, cb.data, rb); break;
    case TENZZA_DTYPE_BOOL: {
        const uint8_t a = (static_cast<const uint8_t *>(ca.data)[ra] != 0u) ? 1u : 0u;
        const uint8_t b = (static_cast<const uint8_t *>(cb.data)[rb] != 0u) ? 1u : 0u;
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        break;
    }
    case TENZZA_DTYPE_F32: {
        const uint32_t ka = tenzza::runtime::semantics::CanonicalKeyCodec<float>::Encode(
            static_cast<const float *>(ca.data)[ra]);
        const uint32_t kb = tenzza::runtime::semantics::CanonicalKeyCodec<float>::Encode(
            static_cast<const float *>(cb.data)[rb]);
        cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
        break;
    }
    case TENZZA_DTYPE_F64: {
        const uint64_t ka = tenzza::runtime::semantics::CanonicalKeyCodec<double>::Encode(
            static_cast<const double *>(ca.data)[ra]);
        const uint64_t kb = tenzza::runtime::semantics::CanonicalKeyCodec<double>::Encode(
            static_cast<const double *>(cb.data)[rb]);
        cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
        break;
    }
    case TENZZA_DTYPE_I128:
        cmp = CompareI128Vals(static_cast<const TenzzaI128 *>(ca.data)[ra],
                              static_cast<const TenzzaI128 *>(cb.data)[rb]);
        break;
    case TENZZA_DTYPE_VARCHAR: {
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
    case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst)[row] = static_cast<int8_t>(static_cast<uint8_t>(bits) ^ 0x80u); break;
    case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst)[row] = static_cast<int16_t>(static_cast<uint16_t>(bits) ^ 0x8000u); break;
    case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(static_cast<uint32_t>(bits) ^ 0x80000000u); break;
    case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(bits ^ 0x8000000000000000ULL); break;
    case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[row] = static_cast<uint8_t>(bits); break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[row] = (bits != 0ULL) ? 1u : 0u; break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[row] = static_cast<uint16_t>(bits); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[row] = static_cast<uint32_t>(bits); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[row] = bits; break;
    case TENZZA_DTYPE_F32:  static_cast<float *>(dst)[row] = tenzza::runtime::semantics::CanonicalKeyCodec<float>::Decode(static_cast<uint32_t>(bits)); break;
    case TENZZA_DTYPE_F64:  static_cast<double *>(dst)[row] = tenzza::runtime::semantics::CanonicalKeyCodec<double>::Decode(bits); break;
    default: break;
    }
}

__host__ __device__ __forceinline__ void WriteZeroFixed(void *dst, int32_t dt, uint64_t row) {
    switch (dt) {
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[row] = 0u; break;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: static_cast<uint16_t *>(dst)[row] = 0u; break;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: static_cast<uint32_t *>(dst)[row] = 0u; break;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: static_cast<uint64_t *>(dst)[row] = 0ULL; break;
    case TENZZA_DTYPE_I128: static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{0ULL, 0LL}; break;
    default: break;
    }
}

__host__ __device__ __forceinline__ void WriteIntValue(void *dst, int32_t dt, uint64_t row,
                                                       uint64_t v) {
    switch (dt) {
    case TENZZA_DTYPE_I64: static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(v); break;
    case TENZZA_DTYPE_U64: static_cast<uint64_t *>(dst)[row] = v; break;
    case TENZZA_DTYPE_I32: static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(v); break;
    case TENZZA_DTYPE_U32: static_cast<uint32_t *>(dst)[row] = static_cast<uint32_t>(v); break;
    default: break;
    }
}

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
using MinU64ValidOp = tenzza::runtime::semantics::FirstSeenMinMaxCombiner<true>;
using MaxU64ValidOp = tenzza::runtime::semantics::FirstSeenMinMaxCombiner<false>;
struct MinI128Op {
    __host__ __device__ __forceinline__ TenzzaI128 operator()(TenzzaI128 a, TenzzaI128 b) const {
        return CompareI128Vals(a, b) <= 0 ? a : b;
    }
};
struct MaxI128Op {
    __host__ __device__ __forceinline__ TenzzaI128 operator()(TenzzaI128 a, TenzzaI128 b) const {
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
    __device__ __forceinline__ void operator()(const ValidState<TenzzaI128> &st, void *dst,
                                               int32_t /*dt*/, uint32_t row, uint8_t *vf) const {
        static_cast<TenzzaI128 *>(dst)[row] = st.has_val ? st.val : TenzzaI128{0ULL, 0LL};
        vf[row] = st.has_val ? 1u : 0u;
    }
};

struct StoreSumF64Fn {
    __device__ __forceinline__ void operator()(const ValidState<double> &st, void *dst, int32_t dt,
                                               uint32_t row, uint8_t *vf) const {
        if (st.has_val) {
            if (dt == TENZZA_DTYPE_F32) {
                static_cast<float *>(dst)[row] =
                    tenzza::runtime::semantics::CanonicalizeF32(static_cast<float>(st.val));
            } else {
                static_cast<double *>(dst)[row] =
                    tenzza::runtime::semantics::CanonicalizeF64(st.val);
            }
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
            const double avg = tenzza::common::semantics::FloatingMean(st.sum, st.count);
            if (dt == TENZZA_DTYPE_F32) {
                static_cast<float *>(dst)[row] =
                    tenzza::runtime::semantics::CanonicalizeNaNF32(static_cast<float>(avg));
            } else {
                static_cast<double *>(dst)[row] = tenzza::runtime::semantics::CanonicalizeNaNF64(avg);
            }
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
            if (!tenzza::runtime::semantics::MinMaxZeroTag::DecodeWindowNegZero(
                    dst, dt, row, st.has_val)) {
                DecodeOrderU64(dst, dt, row, st.val);
            }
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

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_WIN_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_WIN_ERR_INVALID_ARG;
    return HipFail(hipSetDevice(device_id)) ? TENZZA_WIN_ERR_INVALID_ARG : TENZZA_WIN_OK;
}

using tenzza::runtime::DefaultStreamFence;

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

inline bool IsValidDType(int32_t dt) {
    return dt >= static_cast<int32_t>(TENZZA_DTYPE_I8) && dt <= static_cast<int32_t>(TENZZA_DTYPE_I128);
}
inline bool IsFixedWidthDType(int32_t dt) { return IsValidDType(dt) && dt != TENZZA_DTYPE_VARCHAR; }
inline bool IsIntOutDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32;
}
inline bool IsNumericDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_F64) || dt == TENZZA_DTYPE_I128;
}
inline bool IsIntLikeDType(int32_t dt) {
    return (dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_I128;
}

inline int32_t ValidateColumnView(const TenzzaColumnView &col, uint64_t expected_rows,
                                  int32_t non_flat_err) {
    if (col.storage_kind != TENZZA_STORAGE_FLAT) return non_flat_err;
    if (!IsValidDType(col.dtype) || col.row_count != expected_rows) return TENZZA_WIN_ERR_INVALID_ARG;
    if (expected_rows > 0ULL) {
        if (col.dtype == TENZZA_DTYPE_VARCHAR) {
            if (!col.d_offs || (col.byte_count > 0ULL && !col.d_data)) return TENZZA_WIN_ERR_INVALID_ARG;
        } else if (!col.d_data) {
            return TENZZA_WIN_ERR_INVALID_ARG;
        }
    }
    return TENZZA_WIN_OK;
}

inline RaDeviceCol MakeDeviceCol(const TenzzaColumnView &v) {
    return RaDeviceCol{v.d_data, v.d_offs, v.d_lens, v.d_valid_bits, v.byte_count, v.dtype, 0u};
}

struct OwnedFlatGuard {
    std::vector<tenzza::runtime::StreamScopedDeviceBuf> owned_bufs;
    int32_t device_id = 0;
    explicit OwnedFlatGuard(int32_t dev) : device_id(dev) {}
    OwnedFlatGuard(const OwnedFlatGuard &) = delete;
    OwnedFlatGuard &operator=(const OwnedFlatGuard &) = delete;
    ~OwnedFlatGuard() = default;
    int32_t MaterializeView(const TenzzaColumnView &src, TenzzaColumnView &dst,
                            int32_t err_invalid, int32_t err_alloc) {
        if (src.storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            dst = src;
            return 0;
        }
        if (src.dtype != TENZZA_DTYPE_VARCHAR) return err_invalid;
        if (src.row_count == 0ULL) {
            dst = TenzzaColumnView{};
            dst.dtype = TENZZA_DTYPE_VARCHAR;
            dst.storage_kind = TENZZA_STORAGE_FLAT;
            return 0;
        }
        TenzzaColumnView flat_v{};
        const int32_t mrc = tenzza_dict_materialize_flat(&src, &flat_v, device_id);
        if (mrc != TENZZA_EXPR_OK) {
            return (mrc == TENZZA_EXPR_ERR_DEVICE_ALLOC) ? err_alloc : err_invalid;
        }
        auto b_data = tenzza::runtime::StreamScopedDeviceBuf::Adopt(flat_v.d_data, device_id);
        auto b_offs = tenzza::runtime::StreamScopedDeviceBuf::Adopt(flat_v.d_offs, device_id);
        auto b_lens = tenzza::runtime::StreamScopedDeviceBuf::Adopt(flat_v.d_lens, device_id);
        auto b_valid =
            tenzza::runtime::StreamScopedDeviceBuf::Adopt(flat_v.d_valid_bits, device_id);
        owned_bufs.reserve(owned_bufs.size() + 4u);
        if (b_data) owned_bufs.push_back(std::move(b_data));
        if (b_offs) owned_bufs.push_back(std::move(b_offs));
        if (b_lens) owned_bufs.push_back(std::move(b_lens));
        if (b_valid) owned_bufs.push_back(std::move(b_valid));
        dst = flat_v;
        return 0;
    }
};

template <typename T>
inline int32_t CopyScalarToHostSync(hipStream_t stream, const T *d_src, void *h_scratch, T &out) {
    auto *h_dst = reinterpret_cast<T *>(h_scratch);
    if (HipFail(hipMemcpyAsync(h_dst, d_src, sizeof(T), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    out = *h_dst;
    return TENZZA_WIN_OK;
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
    case TENZZA_DTYPE_I8:   return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<const int8_t *>(data)[row]) ^ 0x80u);
    case TENZZA_DTYPE_I16:  return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<const int16_t *>(data)[row]) ^ 0x8000u);
    case TENZZA_DTYPE_I32:  return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<const int32_t *>(data)[row]) ^ 0x80000000u);
    case TENZZA_DTYPE_I64:  return static_cast<uint64_t>(static_cast<const int64_t *>(data)[row]) ^ 0x8000000000000000ULL;
    case TENZZA_DTYPE_U8:   return static_cast<const uint8_t *>(data)[row];
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(data)[row] != 0u) ? 1ULL : 0ULL;
    case TENZZA_DTYPE_U16:  return static_cast<const uint16_t *>(data)[row];
    case TENZZA_DTYPE_U32:  return static_cast<const uint32_t *>(data)[row];
    case TENZZA_DTYPE_U64:  return static_cast<const uint64_t *>(data)[row];
    case TENZZA_DTYPE_F32:  return static_cast<uint64_t>(tenzza::runtime::semantics::CanonicalKeyCodec<float>::Encode(static_cast<const float *>(data)[row]));
    case TENZZA_DTYPE_F64:  return tenzza::runtime::semantics::CanonicalKeyCodec<double>::Encode(static_cast<const double *>(data)[row]);
    default:            return 0ULL;
    }
}

__host__ __device__ __forceinline__ double LoadAsDouble(const void *data, int32_t dt, uint64_t row) {
    switch (dt) {
    case TENZZA_DTYPE_I8:   return static_cast<double>(static_cast<const int8_t *>(data)[row]);
    case TENZZA_DTYPE_I16:  return static_cast<double>(static_cast<const int16_t *>(data)[row]);
    case TENZZA_DTYPE_I32:  return static_cast<double>(static_cast<const int32_t *>(data)[row]);
    case TENZZA_DTYPE_I64:  return static_cast<double>(static_cast<const int64_t *>(data)[row]);
    case TENZZA_DTYPE_U8:   return static_cast<double>(static_cast<const uint8_t *>(data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<double>(static_cast<const uint16_t *>(data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<double>(static_cast<const uint32_t *>(data)[row]);
    case TENZZA_DTYPE_U64:  return static_cast<double>(static_cast<const uint64_t *>(data)[row]);
    case TENZZA_DTYPE_F32:  return static_cast<double>(static_cast<const float *>(data)[row]);
    case TENZZA_DTYPE_F64:  return static_cast<const double *>(data)[row];
    case TENZZA_DTYPE_I128: return I128ToDouble(static_cast<const TenzzaI128 *>(data)[row]);
    default:            return 0.0;
    }
}

__host__ __device__ __forceinline__ TenzzaI128 LoadAsI128(const void *data, int32_t dt,
                                                           uint64_t row) {
    auto from_i64 = [](int64_t v) { return TenzzaI128{static_cast<uint64_t>(v), v < 0LL ? -1LL : 0LL}; };
    switch (dt) {
    case TENZZA_DTYPE_I8:   return from_i64(static_cast<const int8_t *>(data)[row]);
    case TENZZA_DTYPE_I16:  return from_i64(static_cast<const int16_t *>(data)[row]);
    case TENZZA_DTYPE_I32:  return from_i64(static_cast<const int32_t *>(data)[row]);
    case TENZZA_DTYPE_I64:  return from_i64(static_cast<const int64_t *>(data)[row]);
    case TENZZA_DTYPE_U8:   return TenzzaI128{static_cast<const uint8_t *>(data)[row], 0LL};
    case TENZZA_DTYPE_BOOL: return TenzzaI128{(static_cast<const uint8_t *>(data)[row] != 0u) ? 1ULL : 0ULL, 0LL};
    case TENZZA_DTYPE_U16:  return TenzzaI128{static_cast<const uint16_t *>(data)[row], 0LL};
    case TENZZA_DTYPE_U32:  return TenzzaI128{static_cast<const uint32_t *>(data)[row], 0LL};
    case TENZZA_DTYPE_U64:  return TenzzaI128{static_cast<const uint64_t *>(data)[row], 0LL};
    case TENZZA_DTYPE_I128: return static_cast<const TenzzaI128 *>(data)[row];
    default:            return TenzzaI128{0ULL, 0LL};
    }
}

__host__ __device__ __forceinline__ void CopyFixedElem(const void *src, void *dst, int32_t dt,
                                                       uint64_t sr, uint64_t dr) {
    switch (dt) {
    case TENZZA_DTYPE_I8: case TENZZA_DTYPE_U8: static_cast<uint8_t *>(dst)[dr] = static_cast<const uint8_t *>(src)[sr]; break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[dr] = (static_cast<const uint8_t *>(src)[sr] != 0u) ? 1u : 0u; break;
    case TENZZA_DTYPE_I16: case TENZZA_DTYPE_U16: static_cast<uint16_t *>(dst)[dr] = static_cast<const uint16_t *>(src)[sr]; break;
    case TENZZA_DTYPE_I32: case TENZZA_DTYPE_U32: case TENZZA_DTYPE_F32: static_cast<uint32_t *>(dst)[dr] = static_cast<const uint32_t *>(src)[sr]; break;
    case TENZZA_DTYPE_I64: case TENZZA_DTYPE_U64: case TENZZA_DTYPE_F64: static_cast<uint64_t *>(dst)[dr] = static_cast<const uint64_t *>(src)[sr]; break;
    case TENZZA_DTYPE_I128: static_cast<TenzzaI128 *>(dst)[dr] = static_cast<const TenzzaI128 *>(src)[sr]; break;
    default: break;
    }
}

__host__ __device__ __forceinline__ void StoreDefaultFixed(void *dst, int32_t dt, uint64_t row,
                                                           int64_t def_bits) {
    const uint64_t u = static_cast<uint64_t>(def_bits);
    switch (dt) {
    case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst)[row] = static_cast<int8_t>(def_bits); break;
    case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst)[row] = static_cast<int16_t>(def_bits); break;
    case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(def_bits); break;
    case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst)[row] = def_bits; break;
    case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[row] = static_cast<uint8_t>(u); break;
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[row] = static_cast<uint16_t>(u); break;
    case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[row] = static_cast<uint32_t>(u); break;
    case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[row] = u; break;
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[row] = (def_bits != 0LL) ? 1u : 0u; break;
    case TENZZA_DTYPE_F32:  static_cast<float *>(dst)[row] = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(u)); break;
    case TENZZA_DTYPE_F64:  static_cast<double *>(dst)[row] = tenzza::runtime::semantics::BitsToDouble(u); break;
    case TENZZA_DTYPE_I128: static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{u, def_bits < 0LL ? -1LL : 0LL}; break;
    default: break;
    }
}

__global__ void FillArangeU32Kernel(uint32_t *dst, uint64_t n) {
    TENZZA_RA_GRID_STRIDE(i, n) { dst[i] = static_cast<uint32_t>(i); }
}

__global__ void FillAllValidBitmaskKernel(uint64_t *valid_bits, uint64_t n) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_RA_GRID_STRIDE(w, nw) { valid_bits[w] = WordTailMask(w, nw, n); }
}

__global__ void PackFlagsToBitmaskKernel(const uint8_t *flags, uint64_t n, uint64_t *valid_out,
                                         uint32_t *any_null_out) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    TENZZA_RA_GRID_STRIDE(w, nw) {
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

__global__ void ScatterDenseRankKernel(const uint32_t *rows, const uint32_t *peers,
                                       uint64_t n, int32_t dtype, void *dst) {
    TENZZA_RA_GRID_STRIDE(i, n) {
        const uint64_t rank = (peers ? static_cast<uint64_t>(peers[i]) : i) + 1u;
        WriteIntValue(dst, dtype, rows[i], rank);
    }
}

__global__ void EvalRankWindowKernel(int32_t func_kind, const uint32_t *sorted_rows,
                                     const uint32_t *part_ids, const uint32_t *peer_ids,
                                     const uint32_t *part_starts, const uint32_t *peer_starts,
                                     uint64_t n, int32_t out_dtype, void *dst_data) {
    TENZZA_RA_GRID_STRIDE(s, n) {
        const uint32_t p_start = part_starts[part_ids[s]];
        uint64_t val = 0ULL;
        if (func_kind == TENZZA_WIN_ROW_NUMBER) {
            val = (s - static_cast<uint64_t>(p_start)) + 1ULL;
        } else if (func_kind == TENZZA_WIN_RANK) {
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
                                        const void *src_data,
                                        const uint64_t *src_valid, int32_t dtype, uint64_t n,
                                        void *dst_data, uint8_t *out_valid_flags) {
    TENZZA_RA_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        const uint32_t p = part_ids[s];
        const uint64_t p_start = static_cast<uint64_t>(part_starts[p]);
        const uint64_t p_end = static_cast<uint64_t>(part_starts[p + 1u]);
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
            if (tenzza::runtime::prim::BitmaskRowValid(src_valid, src_row)) {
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
                                     ValidState<TenzzaI128> *out) {
    TENZZA_RA_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = tenzza::runtime::prim::BitmaskRowValid(src_valid, r)
                     ? ValidState<TenzzaI128>{LoadAsI128(src_data, src_dtype, r), 1ULL}
                     : ValidState<TenzzaI128>{TenzzaI128{0ULL, 0LL}, 0ULL};
    }
}

__global__ void PrepWinSumF64Kernel(const uint32_t *sorted_rows, const void *src_data,
                                    const uint64_t *src_valid, int32_t src_dtype, uint64_t n,
                                    ValidState<double> *out) {
    TENZZA_RA_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = tenzza::runtime::prim::BitmaskRowValid(src_valid, r)
                     ? ValidState<double>{LoadAsDouble(src_data, src_dtype, r), 1ULL}
                     : ValidState<double>{0.0, 0ULL};
    }
}

__global__ void PrepWinAvgKernel(const uint32_t *sorted_rows, const void *src_data,
                                 const uint64_t *src_valid, int32_t src_dtype, uint64_t n,
                                 AvgState *out) {
    TENZZA_RA_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        out[s] = tenzza::runtime::prim::BitmaskRowValid(src_valid, r)
                     ? AvgState{LoadAsDouble(src_data, src_dtype, r), 1ULL}
                     : AvgState{0.0, 0ULL};
    }
}

__global__ void PrepWinMinMaxU64Kernel(const uint32_t *sorted_rows, const void *src_data,
                                       const uint64_t *src_valid, int32_t src_dtype, uint64_t n,
                                       ValidState<uint64_t> *out) {
    TENZZA_RA_GRID_STRIDE(s, n) {
        const uint32_t r = sorted_rows[s];
        if (!tenzza::runtime::prim::BitmaskRowValid(src_valid, r)) {
            out[s] = ValidState<uint64_t>{0ULL, 0ULL};
            continue;
        }
        const uint64_t tag =
            tenzza::runtime::semantics::MinMaxZeroTag::WindowStateTag(src_dtype, src_data, r);
        out[s] = ValidState<uint64_t>{EncodeOrderU64(src_data, src_dtype, r), tag};
    }
}

__global__ void PrepWinCountKernel(const uint32_t *sorted_rows, const uint64_t *src_valid,
                                   bool count_star, uint64_t n, uint64_t *out) {
    TENZZA_RA_GRID_STRIDE(s, n) {
        out[s] = (count_star || tenzza::runtime::prim::BitmaskRowValid(src_valid, sorted_rows[s])) ? 1ULL : 0ULL;
    }
}

template <typename StateT, typename StoreFn>
__global__ void ScatterWindowAggKernel(const StateT *states, const uint32_t *index_map_or_null,
                                       const uint32_t *sorted_rows, uint64_t n, void *dst_data,
                                       int32_t out_dtype, uint8_t *out_valid_flags,
                                       StoreFn store_fn) {
    TENZZA_RA_GRID_STRIDE(s, n) {
        const uint64_t src_idx = index_map_or_null ? static_cast<uint64_t>(index_map_or_null[s]) : s;
        store_fn(states[src_idx], dst_data, out_dtype, sorted_rows[s], out_valid_flags);
    }
}

// ---------------------------------------------------------------------------
// Set Operations Kernels
// ---------------------------------------------------------------------------

__global__ void FillUnionAllKernel(uint64_t lhs_n, uint64_t total, uint8_t *out_side,
                                   uint32_t *out_ids) {
    TENZZA_RA_GRID_STRIDE(i, total) {
        out_side[i] = (i < lhs_n) ? 0u : 1u;
        out_ids[i] = static_cast<uint32_t>((i < lhs_n) ? i : (i - lhs_n));
    }
}

__global__ void InitSetRefsKernel(uint64_t lhs_n, uint64_t total, SetRowRef *refs,
                                  uint8_t *dummy) {
    TENZZA_RA_GRID_STRIDE(i, total) {
        dummy[i] = 0u;
        refs[i] = (i < lhs_n) ? SetRowRef{static_cast<uint32_t>(i), 0u}
                              : SetRowRef{static_cast<uint32_t>(i - lhs_n), 1u};
    }
}

__global__ void MarkSetGroupHeadsKernel(const SetRowRef *refs, const RaDeviceCol *lhs_cols,
                                        const RaDeviceCol *rhs_cols, uint32_t num_cols,
                                        uint64_t total, uint32_t *heads) {
    TENZZA_RA_GRID_STRIDE(s, total) {
        if (s == 0ULL) { heads[0] = 1u; continue; }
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

// SetRowCompare sorts each run by (side, row_id) after the complete key.
// Its first reference is the representative for UNION and DISTINCT results.
// The inclusive sum of one-based head flags never exceeds total (<= UINT32_MAX).
__global__ void EmitUnionHeadsKernel(const SetRowRef *refs, const uint32_t *ids,
                                     uint64_t total, uint64_t capacity,
                                     uint8_t *out_side, uint32_t *out_ids) {
    if (ids[total - 1u] > capacity) return;
    TENZZA_RA_GRID_STRIDE(i, total) {
        if (i && ids[i] == ids[i - 1u]) continue;
        const uint32_t dst = ids[i] - 1u;
        out_side[dst] = static_cast<uint8_t>(refs[i].side);
        out_ids[dst] = refs[i].row_id;
    }
}

__global__ void IndexSetRunsKernel(const uint32_t *ids, uint64_t total, uint32_t *starts) {
    TENZZA_RA_GRID_STRIDE(i, total) {
        const uint32_t id = ids[i];
        if (!i || id != ids[i - 1u]) starts[id - 1u] = static_cast<uint32_t>(i);
        if (i + 1u == total) starts[id] = static_cast<uint32_t>(total);
    }
}

// Only mixed runs need a search, and only ALL variants need the exact split.
// Write into the previous ID array after IndexSetRunsKernel has finished.
__global__ void ComputeSetEmitCountsKernel(int32_t kind, const SetRowRef *refs,
                                           const uint32_t *starts, uint64_t groups,
                                           uint32_t *counts) {
    TENZZA_RA_GRID_STRIDE(g, groups) {
        const uint32_t start = starts[g], end = starts[g + 1u];
        const uint32_t len = end - start;
        const bool left = refs[start].side == 0u;
        const bool right = refs[end - 1u].side == 1u;
        uint32_t emit = 0u;
        if (kind == TENZZA_SETOP_INTERSECT) {
            emit = left && right;
        } else if (kind == TENZZA_SETOP_EXCEPT) {
            emit = left && !right;
        } else if (left && !right) {
            emit = kind == TENZZA_SETOP_EXCEPT_ALL ? len : 0u;
        } else if (left) {
            uint32_t lo = 1u, hi = len - 1u;
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (refs[start + mid].side == 0u) lo = mid + 1u;
                else hi = mid;
            }
            const uint32_t right_count = len - lo;
            emit = kind == TENZZA_SETOP_INTERSECT_ALL
                       ? (lo < right_count ? lo : right_count)
                       : (lo > right_count ? lo - right_count : 0u);
        }
        counts[g] = emit;
    }
}

__global__ void EmitDistinctSetRowsKernel(const SetRowRef *refs, const uint32_t *starts,
                                          const uint32_t *prefix, uint64_t groups,
                                          uint8_t *out_side, uint32_t *out_ids) {
    TENZZA_RA_GRID_STRIDE(g, groups) {
        const uint32_t pos = prefix[g];
        if (pos == (g ? prefix[g - 1u] : 0u)) continue;
        const SetRowRef ref = refs[starts[g]];
        out_side[pos - 1u] = static_cast<uint8_t>(ref.side);
        out_ids[pos - 1u] = ref.row_id;
    }
}

// Output-parallel placement keeps long duplicate runs from serializing on
// one thread. Equal adjacent prefixes are empty groups and must be skipped.
__global__ void EmitBagSetRowsKernel(const SetRowRef *refs, const uint32_t *starts,
                                     const uint32_t *prefix, uint64_t groups,
                                     uint64_t output_rows, uint8_t *out_side, uint32_t *out_ids) {
    TENZZA_RA_GRID_STRIDE(i, output_rows) {
        uint64_t lo = 0u, hi = groups;
        while (lo < hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1u);
            if (i < prefix[mid]) hi = mid;
            else lo = mid + 1u;
        }
        const uint32_t base = lo ? prefix[lo - 1u] : 0u;
        const SetRowRef ref = refs[starts[lo] + (i - base)];
        out_side[i] = static_cast<uint8_t>(ref.side);
        out_ids[i] = ref.row_id;
    }
}

// ---------------------------------------------------------------------------
// Host Orchestration Helpers
// ---------------------------------------------------------------------------

inline size_t WindowAggStateSize(int32_t fn, int32_t val_dtype) {
    switch (fn) {
    case TENZZA_WIN_SUM_F64:  return sizeof(ValidState<double>);
    case TENZZA_WIN_AVG:      return sizeof(AvgState);
    case TENZZA_WIN_MIN:
    case TENZZA_WIN_MAX:
        return (val_dtype == TENZZA_DTYPE_I128) ? sizeof(ValidState<TenzzaI128>)
                                            : sizeof(ValidState<uint64_t>);
    case TENZZA_WIN_COUNT:
    case TENZZA_WIN_COUNT_STAR: return sizeof(uint64_t);
    default: return 0u;
    }
}

// ---------------------------------------------------------------------------
// Full-GPU Multi-CTA 2-Pass Block-Prefix Segmented Scan (Portable CUDA/ROCm)
// ---------------------------------------------------------------------------

constexpr uint32_t kPrefixTileThreads = 256u;
constexpr uint32_t kPrefixItemsPerThread = 4u;
constexpr uint32_t kPrefixTileItems = kPrefixTileThreads * kPrefixItemsPerThread;

template <typename StateT>
inline size_t TwoPassBlockPrefixTempBytesRa(size_t n) {
    size_t total = 0u;
    size_t cur = n;
    while (cur > kPrefixTileItems) {
        const size_t tiles = (cur + kPrefixTileItems - 1u) / kPrefixTileItems;
        total += AlignUp(tiles * sizeof(uint32_t)) + AlignUp(tiles * sizeof(StateT));
        cur = tiles;
    }
    return total;
}

template <typename StateT, typename CombineOp>
__global__ void TwoPassPrefixPass1RaKernel(const uint32_t *d_keys, StateT *d_vals, uint64_t n,
                                           uint32_t *d_blk_keys, StateT *d_blk_totals,
                                           CombineOp op) {
    __shared__ uint32_t s_key[2][kPrefixTileThreads];
    __shared__ StateT s_val[2][kPrefixTileThreads];

    const uint32_t t = threadIdx.x;
    const uint64_t num_tiles = (n + kPrefixTileItems - 1ULL) / kPrefixTileItems;
    for (uint64_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        const uint64_t tile_base = tile * static_cast<uint64_t>(kPrefixTileItems);
        const uint64_t tile_len =
            (n - tile_base < kPrefixTileItems) ? (n - tile_base) : kPrefixTileItems;
        const uint32_t last_t = static_cast<uint32_t>((tile_len - 1ULL) >> 2u);
        const uint64_t t_base = tile_base + static_cast<uint64_t>(t) * kPrefixItemsPerThread;
        const uint32_t m = (t_base < n)
                               ? static_cast<uint32_t>((n - t_base < kPrefixItemsPerThread)
                                                           ? (n - t_base)
                                                           : kPrefixItemsPerThread)
                               : 0u;

        uint32_t lk[kPrefixItemsPerThread];
        StateT lv[kPrefixItemsPerThread];
        for (uint32_t j = 0u; j < m; ++j) {
            lk[j] = d_keys[t_base + j];
            lv[j] = d_vals[t_base + j];
            if (j > 0u && lk[j] == lk[j - 1u]) {
                lv[j] = op(lv[j - 1u], lv[j]);
            }
        }

        uint32_t cur = 0u;
        if (m > 0u) {
            s_key[0][t] = lk[m - 1u];
            s_val[0][t] = lv[m - 1u];
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t offset = 1u; offset < kPrefixTileThreads; offset <<= 1u) {
            const uint32_t nxt = cur ^ 1u;
            if (m > 0u) {
                const uint32_t my_k = s_key[cur][t];
                StateT my_v = s_val[cur][t];
                if (t >= offset && s_key[cur][t - offset] == my_k) {
                    my_v = op(s_val[cur][t - offset], my_v);
                }
                s_key[nxt][t] = my_k;
                s_val[nxt][t] = my_v;
            }
            cur = nxt;
            __syncthreads();
        }

        if (m > 0u) {
            if (t > 0u) {
                const uint32_t ck = s_key[cur][t - 1u];
                const StateT cv = s_val[cur][t - 1u];
                for (uint32_t j = 0u; j < m; ++j) {
                    if (lk[j] == ck) lv[j] = op(cv, lv[j]);
                    else break;
                }
            }
            for (uint32_t j = 0u; j < m; ++j) {
                d_vals[t_base + j] = lv[j];
            }
        }
        if (d_blk_keys != nullptr && t == last_t) {
            d_blk_keys[tile] = s_key[cur][last_t];
            d_blk_totals[tile] = s_val[cur][last_t];
        }
        __syncthreads();
    }
}

template <typename StateT, typename CombineOp>
__global__ void TwoPassPrefixPass2RaKernel(const uint32_t *d_keys, StateT *d_vals, uint64_t n,
                                           const uint32_t *d_blk_keys, const StateT *d_blk_totals,
                                           CombineOp op) {
    const uint32_t t = threadIdx.x;
    const uint64_t num_tiles = (n + kPrefixTileItems - 1ULL) / kPrefixTileItems;
    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x) + 1ULL; tile < num_tiles;
         tile += gridDim.x) {
        const uint64_t tile_base = tile * static_cast<uint64_t>(kPrefixTileItems);
        const uint32_t carry_k = d_blk_keys[tile - 1ULL];
        if (d_keys[tile_base] != carry_k) continue;
        const StateT carry_v = d_blk_totals[tile - 1ULL];
        #pragma unroll
        for (uint32_t j = 0u; j < kPrefixItemsPerThread; ++j) {
            const uint64_t idx = tile_base + static_cast<uint64_t>(j) * kPrefixTileThreads + t;
            if (idx < n && d_keys[idx] == carry_k) {
                d_vals[idx] = op(carry_v, d_vals[idx]);
            }
        }
    }
}

template <typename StateT, typename CombineOp>
inline hipError_t RunTwoPassBlockPrefixRa(const uint32_t *d_keys, StateT *d_vals, size_t n,
                                          CombineOp op, void *d_temp, size_t temp_cap,
                                          hipStream_t stream) {
    if (n == 0u) return hipSuccess;
    if (n <= kPrefixTileItems) {
        TwoPassPrefixPass1RaKernel<StateT, CombineOp><<<1u, kPrefixTileThreads, 0, stream>>>(
            d_keys, d_vals, static_cast<uint64_t>(n), nullptr, nullptr, op);
        return hipGetLastError();
    }
    const size_t need = TwoPassBlockPrefixTempBytesRa<StateT>(n);
    if (!d_temp || temp_cap < need) {
        size_t avail = temp_cap;
        return tenzza::runtime::prim::InclusiveScanByKey(d_temp, avail, d_keys, d_vals, d_vals,
                                                         op, n, stream);
    }
    const size_t num_tiles = (n + kPrefixTileItems - 1u) / kPrefixTileItems;
    const size_t k_bytes = AlignUp(num_tiles * sizeof(uint32_t));
    const size_t v_bytes = AlignUp(num_tiles * sizeof(StateT));
    auto *base = static_cast<uint8_t *>(d_temp);
    auto *d_blk_keys = reinterpret_cast<uint32_t *>(base);
    auto *d_blk_totals = reinterpret_cast<StateT *>(base + k_bytes);
    void *next_temp = base + k_bytes + v_bytes;
    const size_t next_cap = temp_cap - (k_bytes + v_bytes);

    const uint32_t g1 = static_cast<uint32_t>(
        num_tiles > kMaxGridBlocks ? kMaxGridBlocks : num_tiles);
    TwoPassPrefixPass1RaKernel<StateT, CombineOp><<<g1, kPrefixTileThreads, 0, stream>>>(
        d_keys, d_vals, static_cast<uint64_t>(n), d_blk_keys, d_blk_totals, op);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    err = RunTwoPassBlockPrefixRa<StateT, CombineOp>(d_blk_keys, d_blk_totals, num_tiles, op,
                                                     next_temp, next_cap, stream);
    if (err != hipSuccess) return err;

    const uint32_t g2 = static_cast<uint32_t>(
        (num_tiles - 1u) > kMaxGridBlocks ? kMaxGridBlocks : (num_tiles - 1u));
    TwoPassPrefixPass2RaKernel<StateT, CombineOp><<<g2, kPrefixTileThreads, 0, stream>>>(
        d_keys, d_vals, static_cast<uint64_t>(n), d_blk_keys, d_blk_totals, op);
    return hipGetLastError();
}

template <typename StateT, typename CombineOp>
int32_t QueryWindowAggTemp(int32_t frame_kind, size_t n, CombineOp op, size_t &max_temp) {
    size_t t = 0u;
    if (frame_kind != TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) {
        if (HipFail(tenzza::runtime::prim::ReduceByKey(
                nullptr, t, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<const StateT *>(nullptr),
                static_cast<StateT *>(nullptr), static_cast<uint64_t *>(nullptr), op, n,
                nullptr))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        max_temp = std::max(max_temp, t);
    }
    if (frame_kind != TENZZA_WIN_FRAME_FULL_PARTITION) {
        max_temp = std::max(max_temp, TwoPassBlockPrefixTempBytesRa<StateT>(n));
    }
    return TENZZA_WIN_OK;
}

template <typename StateT, typename CombineOp, typename PrepFn, typename StoreFn>
int32_t ExecuteWindowAgg(int32_t frame_kind, uint64_t n, uint64_t num_peers,
                         const uint32_t *d_sorted_rows, const uint32_t *d_part_id,
                         const uint32_t *d_peer_id, const uint32_t *d_peer_part_id,
                         uint32_t *d_rle_unique, uint64_t *d_num_runs, void *d_state_a_raw,
                         void *d_state_b_raw, void *d_temp, size_t temp_alloc,
                         TenzzaColumnView *dst_out, uint8_t *d_out_valid_flags, CombineOp op,
                         PrepFn prep_fn, StoreFn store_fn, hipStream_t stream) {
    auto *d_a = static_cast<StateT *>(d_state_a_raw);
    auto *d_b = static_cast<StateT *>(d_state_b_raw);
    const uint32_t grid = GridBlocksFor(n);

    prep_fn(d_a, stream);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    const StateT *d_final = nullptr;
    const uint32_t *d_idx_map = nullptr;
    size_t exec_temp = temp_alloc;

    if (frame_kind == TENZZA_WIN_FRAME_FULL_PARTITION) {
        if (HipFail(tenzza::runtime::prim::ReduceByKey(d_temp, exec_temp, d_part_id, d_rle_unique, d_a,
                                               d_b, d_num_runs, op, static_cast<size_t>(n),
                                               stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        d_final = d_b;
        d_idx_map = d_part_id;
    } else if (frame_kind == TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) {
        if (HipFail(RunTwoPassBlockPrefixRa<StateT, CombineOp>(
                d_part_id, d_a, static_cast<size_t>(n), op, d_temp, temp_alloc, stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        d_final = d_a;
    } else {
        if (HipFail(tenzza::runtime::prim::ReduceByKey(d_temp, exec_temp, d_peer_id, d_rle_unique, d_a,
                                               d_b, d_num_runs, op, static_cast<size_t>(n),
                                               stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(RunTwoPassBlockPrefixRa<StateT, CombineOp>(
                d_peer_part_id, d_b, static_cast<size_t>(num_peers), op, d_temp, temp_alloc,
                stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        d_final = d_b;
        d_idx_map = d_peer_id;
    }

    ScatterWindowAggKernel<StateT, StoreFn><<<grid, kBlockThreads, 0, stream>>>(
        d_final, d_idx_map, d_sorted_rows, n, dst_out->d_data, dst_out->dtype, d_out_valid_flags,
        store_fn);
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

inline uint32_t ComputeRaRmqLevels(uint64_t num_blocks) {
    uint32_t lvls = 1u;
    while ((1ULL << lvls) <= num_blocks) ++lvls;
    return lvls;
}

template <typename CombineOp>
__global__ void RaBuildRmqBlocksKernel(
    const ValidState<uint64_t> *vals, uint64_t n, uint64_t num_blocks,
    ValidState<uint64_t> *blk_pref, ValidState<uint64_t> *blk_suff,
    ValidState<uint64_t> *st_lvl0, CombineOp combine) {
    TENZZA_RA_GRID_STRIDE(b, num_blocks) {
        const uint64_t start = b << tenzza::window::ext::kRmqBlockShift;
        const uint64_t end =
            (start + tenzza::window::ext::kRmqBlockSize < n)
                ? (start + tenzza::window::ext::kRmqBlockSize)
                : n;
        ValidState<uint64_t> acc = vals[start];
        blk_pref[start] = acc;
        for (uint64_t i = start + 1ULL; i < end; ++i) {
            acc = combine(acc, vals[i]);
            blk_pref[i] = acc;
        }
        st_lvl0[b] = acc;
        ValidState<uint64_t> r_acc = vals[end - 1ULL];
        blk_suff[end - 1ULL] = r_acc;
        for (uint64_t i = end - 1ULL; i > start; --i) {
            r_acc = combine(vals[i - 1ULL], r_acc);
            blk_suff[i - 1ULL] = r_acc;
        }
    }
}

template <typename CombineOp>
__global__ void RaBuildRmqSparseLevelKernel(
    const ValidState<uint64_t> *prev_lvl, ValidState<uint64_t> *curr_lvl,
    uint64_t half, uint64_t count, CombineOp combine) {
    TENZZA_RA_GRID_STRIDE(b, count) {
        curr_lvl[b] = combine(prev_lvl[b], prev_lvl[b + half]);
    }
}

template <typename CombineOp>
__global__ void EvalRaFloatMinMaxRmqKernel(
    int32_t frame_kind, const uint32_t *sorted_rows, const uint32_t *part_id,
    const uint32_t *part_starts, const uint32_t *peer_id, const uint32_t *peer_starts,
    const uint32_t *part_tree_offsets,
    const ValidState<uint64_t> *vals, const ValidState<uint64_t> *blk_pref,
    const ValidState<uint64_t> *blk_suff, const ValidState<uint64_t> *st,
    uint64_t num_blocks, uint64_t n, int32_t dst_dtype, void *dst_data,
    uint8_t *out_valid_flags, CombineOp combine) {
    TENZZA_RA_GRID_STRIDE(s, n) {
        const uint32_t orig_row = sorted_rows[s];
        const uint32_t p = part_id[s];
        const uint64_t part_lo = static_cast<uint64_t>(part_starts[p]);
        const uint64_t tree_off =
            part_tree_offsets ? static_cast<uint64_t>(part_tree_offsets[p]) : 0ULL;
        const uint64_t frame_end =
            (frame_kind == TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT)
                ? (s + 1ULL)
                : static_cast<uint64_t>(peer_starts[peer_id[s] + 1u]);
        const ValidState<uint64_t> best = tenzza::window::ext::SelectFrameExtremum(
            part_lo, part_lo, frame_end, ValidState<uint64_t>{0ULL, 0ULL},
            [&](uint64_t a, uint64_t b) {
                return tenzza::window::ext::QueryRmqRange(
                    a, b - 1ULL, vals, blk_pref, blk_suff, st, num_blocks, combine);
            },
            combine, false, 0ULL, tree_off);
        StoreMinMaxU64Fn{}(best, dst_data, dst_dtype, orig_row, out_valid_flags);
    }
}

template <typename CombineOp>
int32_t ExecuteRaFloatMinMaxRmq(
    int32_t frame_kind, uint64_t n, const uint32_t *d_sorted_rows, const uint32_t *d_part_id,
    const uint32_t *d_part_starts, const uint32_t *d_peer_id, const uint32_t *d_peer_starts,
    const uint32_t *d_part_tree_offsets,
    const TenzzaColumnView *val_col, ValidState<uint64_t> *d_vals, ValidState<uint64_t> *d_pref,
    ValidState<uint64_t> *d_suff, ValidState<uint64_t> *d_st, uint64_t rmq_blocks,
    uint32_t rmq_levels, TenzzaColumnView *dst_out, uint8_t *d_out_valid_flags, CombineOp op,
    hipStream_t stream) {
    const uint32_t grid = GridBlocksFor(n);
    PrepWinMinMaxU64Kernel<<<grid, kBlockThreads, 0, stream>>>(
        d_sorted_rows, val_col->d_data, val_col->d_valid_bits, val_col->dtype, n, d_vals);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    RaBuildRmqBlocksKernel<CombineOp><<<GridBlocksFor(rmq_blocks), kBlockThreads, 0, stream>>>(
        d_vals, n, rmq_blocks, d_pref, d_suff, d_st, op);
    if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    for (uint32_t k = 1u; k < rmq_levels; ++k) {
        const uint64_t half = 1ULL << (k - 1u);
        const uint64_t count = (rmq_blocks > half) ? (rmq_blocks - half) : 0ULL;
        if (count == 0ULL) break;
        RaBuildRmqSparseLevelKernel<CombineOp><<<GridBlocksFor(count), kBlockThreads, 0, stream>>>(
            d_st + static_cast<uint64_t>(k - 1u) * rmq_blocks,
            d_st + static_cast<uint64_t>(k) * rmq_blocks, half, count, op);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    EvalRaFloatMinMaxRmqKernel<CombineOp><<<grid, kBlockThreads, 0, stream>>>(
        frame_kind, d_sorted_rows, d_part_id, d_part_starts, d_peer_id, d_peer_starts,
        d_part_tree_offsets, d_vals, d_pref, d_suff, d_st, rmq_blocks, n, dst_out->dtype,
        dst_out->d_data, d_out_valid_flags, op);
    return HipFail(hipGetLastError()) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
}

inline int32_t MapExprStatusToRa(int32_t rc) {
    switch (rc) {
    case TENZZA_EXPR_OK:                       return TENZZA_WIN_OK;
    case TENZZA_EXPR_ERR_INVALID_ARG:          return TENZZA_WIN_ERR_INVALID_ARG;
    case TENZZA_EXPR_ERR_UNSUPPORTED:
    case TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE:    return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    case TENZZA_EXPR_ERR_NON_BINARY_COLLATION: return TENZZA_WIN_ERR_NON_BINARY_COLLATION;
    case TENZZA_EXPR_ERR_DEVICE_ALLOC:         return TENZZA_WIN_ERR_DEVICE_ALLOC;
    default:                                 return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
}

inline int32_t MapPrimStatusToRa(int32_t rc) {
    switch (rc) {
    case TENZZA_PRIM_OK:                    return TENZZA_WIN_OK;
    case TENZZA_PRIM_ERR_INVALID_ARG:       return TENZZA_WIN_ERR_INVALID_ARG;
    case TENZZA_PRIM_ERR_UNSUPPORTED_DTYPE: return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    case TENZZA_PRIM_ERR_DEVICE_ALLOC:      return TENZZA_WIN_ERR_DEVICE_ALLOC;
    default:                             return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
}

struct WindowBatchPlan {
    size_t max_temp = kScratchAlign;
    size_t max_state = 0;
    size_t max_reduce_state = 0;
    bool need_peers = false;
    bool map_peer_parts = false;
    bool need_float_minmax_rmq = false;
};

inline const TenzzaColumnView *WindowValue(const TenzzaTableDesc *input,
                                            const TenzzaWindowSpec *spec) {
    return tenzza::window::ext::NeedsWindowValue(spec->func_kind)
               ? &input->cols[spec->value_col_idx] : nullptr;
}

int32_t PlanWindowOutput(const TenzzaTableDesc *input_table, const TenzzaWindowSpec *spec,
                         const TenzzaColumnView *dst_out, WindowBatchPlan &plan,
                         int32_t device_id, bool first) {
    // 1. Mandatory fail-closed checks FIRST.
    if (spec->collation_is_non_binary != 0u) return TENZZA_WIN_ERR_NON_BINARY_COLLATION;
    if (spec->frame_kind < TENZZA_WIN_FRAME_FULL_PARTITION ||
        spec->frame_kind >= TENZZA_WIN_FRAME_UNSUPPORTED ||
        spec->has_exclude_clause != 0u || spec->ignore_nulls != 0u ||
        spec->has_filter_clause != 0u) {
        return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
    }

    const int32_t fn = spec->func_kind;
    if ((fn < TENZZA_WIN_ROW_NUMBER || fn > TENZZA_WIN_COUNT_STAR) &&
        !tenzza::window::ext::IsRelativeRank(fn) && fn != TENZZA_WIN_NTILE)
        return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    if (spec->num_partition_keys > TENZZA_WINDOW_MAX_KEYS ||
        spec->num_order_keys > TENZZA_WINDOW_MAX_KEYS) return TENZZA_WIN_ERR_INVALID_ARG;
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_WIN_ERR_INVALID_ARG;
    if (dst_out->storage_kind != TENZZA_STORAGE_FLAT || !IsValidDType(dst_out->dtype)) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }

    const uint64_t n = input_table->row_count;

    for (uint32_t k = 0u; k < spec->num_partition_keys; ++k) {
        const uint32_t ci = spec->partition_col_idxs[k];
        if (ci >= input_table->num_cols) return TENZZA_WIN_ERR_INVALID_ARG;
        const int32_t vrc = ValidateColumnView(input_table->cols[ci], n, TENZZA_WIN_ERR_UNSUPPORTED_OP);
        if (vrc != TENZZA_WIN_OK) return vrc;
    }
    for (uint32_t k = 0u; k < spec->num_order_keys; ++k) {
        const uint32_t ci = spec->order_col_idxs[k];
        if (ci >= input_table->num_cols || (spec->order_flags[k] & ~kValidOrderMask) != 0u) {
            return TENZZA_WIN_ERR_INVALID_ARG;
        }
        const int32_t vrc = ValidateColumnView(input_table->cols[ci], n, TENZZA_WIN_ERR_UNSUPPORTED_OP);
        if (vrc != TENZZA_WIN_OK) return vrc;
    }

    const bool needs_val = tenzza::window::ext::NeedsWindowValue(fn);
    const TenzzaColumnView *val_col = nullptr;
    if (needs_val) {
        if (spec->value_col_idx >= input_table->num_cols) return TENZZA_WIN_ERR_INVALID_ARG;
        val_col = &input_table->cols[spec->value_col_idx];
        const int32_t vrc = ValidateColumnView(*val_col, n, TENZZA_WIN_ERR_UNSUPPORTED_OP);
        if (vrc != TENZZA_WIN_OK) return vrc;
    }

    switch (fn) {
    case TENZZA_WIN_PERCENT_RANK: case TENZZA_WIN_CUME_DIST:
        if (dst_out->dtype != TENZZA_DTYPE_F64) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        break;
    case TENZZA_WIN_NTILE:
        if (val_col->dtype != TENZZA_DTYPE_I64 || dst_out->dtype != TENZZA_DTYPE_I64)
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        break;
    case TENZZA_WIN_ROW_NUMBER: case TENZZA_WIN_RANK: case TENZZA_WIN_DENSE_RANK:
    case TENZZA_WIN_COUNT: case TENZZA_WIN_COUNT_STAR:
        if (!IsIntOutDType(dst_out->dtype)) return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        break;
    case TENZZA_WIN_LAG: case TENZZA_WIN_LEAD: case TENZZA_WIN_MIN: case TENZZA_WIN_MAX:
        if (!IsFixedWidthDType(val_col->dtype) || dst_out->dtype != val_col->dtype) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        break;
    case TENZZA_WIN_SUM_I128:
        if (!IsIntLikeDType(val_col->dtype) || dst_out->dtype != TENZZA_DTYPE_I128) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        break;
    case TENZZA_WIN_SUM_F64: case TENZZA_WIN_AVG:
        if (tenzza::window::ext::IsDiscreteAverage(fn, val_col->dtype, dst_out->dtype)) break;
        if (!IsNumericDType(val_col->dtype) ||
            (dst_out->dtype != TENZZA_DTYPE_F64 && dst_out->dtype != TENZZA_DTYPE_F32)) {
            return TENZZA_WIN_ERR_UNSUPPORTED_OP;
        }
        break;
    default: return TENZZA_WIN_ERR_UNSUPPORTED_OP;
    }

    if (first) {
        const int32_t rc = ValidateDevice(device_id);
        if (rc != TENZZA_WIN_OK) return rc;
    }
    if (!n) return TENZZA_WIN_OK;
    if (fn == TENZZA_WIN_LAG && spec->lag_lead_offset == INT64_MIN)
        return TENZZA_WIN_ERR_OFFSET_OVERFLOW;
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) || !dst_out->d_data) {
        return TENZZA_WIN_ERR_INVALID_ARG;
    }

    const size_t n_sz = static_cast<size_t>(n);
    size_t &max_temp = plan.max_temp;
    const int32_t val_dtype = val_col ? val_col->dtype : TENZZA_DTYPE_I64;
    if (tenzza::window::ext::IsIntegralSum(fn, val_dtype)) {
        using State = tenzza::window::ext::I128SumState;
        plan.max_state = std::max(plan.max_state, sizeof(State));
        if (spec->frame_kind == TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT) plan.need_peers = true;
        // The same prefix supports complete partitions, ROWS and peer-inclusive RANGE.
        return QueryWindowAggTemp<State>(TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT, n_sz,
                                         tenzza::window::ext::PlusI128SumOp{}, max_temp);
    }
    const size_t agg_state_sz = WindowAggStateSize(fn, val_dtype);
    plan.max_state = std::max(plan.max_state, agg_state_sz);
    if (spec->frame_kind != TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT)
        plan.max_reduce_state = std::max(plan.max_reduce_state, agg_state_sz);
    if (fn == TENZZA_WIN_RANK || fn == TENZZA_WIN_DENSE_RANK || tenzza::window::ext::IsRelativeRank(fn))
        plan.need_peers = true;
    if (agg_state_sz && spec->frame_kind == TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT) {
        plan.need_peers = true;
        plan.map_peer_parts = true;
    }
    if ((fn == TENZZA_WIN_MIN || fn == TENZZA_WIN_MAX) &&
        (val_dtype == TENZZA_DTYPE_F32 || val_dtype == TENZZA_DTYPE_F64) &&
        spec->frame_kind != TENZZA_WIN_FRAME_FULL_PARTITION &&
        n > 16ULL) {
        plan.need_float_minmax_rmq = true;
    }
    if (agg_state_sz > 0u) {
        int32_t qrc = TENZZA_WIN_OK;
        if (fn == TENZZA_WIN_SUM_F64)
            qrc = QueryWindowAggTemp<ValidState<double>>(spec->frame_kind, n_sz, ValidCombineOp<double, PlusF64Op>{PlusF64Op{}}, max_temp);
        else if (fn == TENZZA_WIN_AVG)
            qrc = QueryWindowAggTemp<AvgState>(spec->frame_kind, n_sz, AvgCombineOp{}, max_temp);
        else if (fn == TENZZA_WIN_MIN && val_dtype == TENZZA_DTYPE_I128)
            qrc = QueryWindowAggTemp<ValidState<TenzzaI128>>(spec->frame_kind, n_sz, ValidCombineOp<TenzzaI128, MinI128Op>{MinI128Op{}}, max_temp);
        else if (fn == TENZZA_WIN_MAX && val_dtype == TENZZA_DTYPE_I128)
            qrc = QueryWindowAggTemp<ValidState<TenzzaI128>>(spec->frame_kind, n_sz, ValidCombineOp<TenzzaI128, MaxI128Op>{MaxI128Op{}}, max_temp);
        else if (fn == TENZZA_WIN_MIN)
            qrc = QueryWindowAggTemp<ValidState<uint64_t>>(spec->frame_kind, n_sz, MinU64ValidOp{}, max_temp);
        else if (fn == TENZZA_WIN_MAX)
            qrc = QueryWindowAggTemp<ValidState<uint64_t>>(spec->frame_kind, n_sz, MaxU64ValidOp{}, max_temp);
        else
            qrc = QueryWindowAggTemp<uint64_t>(spec->frame_kind, n_sz, PlusU64Op{}, max_temp);
        if (qrc != TENZZA_WIN_OK) return qrc;
    }

    return TENZZA_WIN_OK;
}

int32_t EvalWindowOutput(const TenzzaTableDesc *input_table, const TenzzaWindowSpec *spec,
                         TenzzaColumnView *dst_out, const tenzza::window::ext::WindowOrder &order,
                         const WindowBatchPlan &plan, size_t temp_alloc, size_t need_dev) {
    const int32_t fn = spec->func_kind;
    const auto *val_col = WindowValue(input_table, spec);
    const uint64_t n = input_table->row_count;
    const size_t n_sz = static_cast<size_t>(n);
    const uint32_t grid = GridBlocksFor(n);
    hipStream_t stream = order.lease.stream();
    auto *d_sorted_rows = order.rows;
    auto *d_part_id = order.parts;
    auto *d_part_starts = order.part_starts;
    auto *d_peer_id = order.peers;
    auto *d_peer_starts = order.peer_starts;
    auto *d_peer_part_id = order.peer_parts;
    const uint64_t num_peers = order.peer_count;
    void *h_scalar = order.host_scalar;
    const size_t agg_state_sz = plan.max_state;
    BumpAlloc ba(order.workspace, need_dev);
    auto *d_rle_unique = plan.max_reduce_state ? ba.Alloc<uint32_t>(n_sz) : nullptr;
    auto *d_out_valid_flags = ba.Alloc<uint8_t>(n_sz);
    auto *d_num_runs = ba.Alloc<uint64_t>(1u);
    auto *d_any_null = ba.Alloc<uint32_t>(1u);
    void *d_temp = ba.AllocBytes(temp_alloc);
    void *d_state_a = (agg_state_sz > 0u) ? ba.AllocBytes(n_sz * agg_state_sz) : nullptr;
    void *d_state_b = plan.max_reduce_state ? ba.AllocBytes(n_sz * plan.max_reduce_state) : nullptr;
    const uint64_t rmq_blocks =
        plan.need_float_minmax_rmq
            ? ((n + tenzza::window::ext::kRmqBlockSize - 1ULL) >> tenzza::window::ext::kRmqBlockShift)
            : 0ULL;
    const uint32_t rmq_levels =
        plan.need_float_minmax_rmq ? ComputeRaRmqLevels(rmq_blocks) : 0u;
    const size_t rmq_st_count =
        plan.need_float_minmax_rmq
            ? (static_cast<size_t>(rmq_levels) * static_cast<size_t>(rmq_blocks))
            : 0u;
    auto *d_rmq_pref =
        plan.need_float_minmax_rmq ? ba.Alloc<ValidState<uint64_t>>(n_sz) : nullptr;
    auto *d_rmq_suff =
        plan.need_float_minmax_rmq ? ba.Alloc<ValidState<uint64_t>>(n_sz) : nullptr;
    auto *d_rmq_st =
        plan.need_float_minmax_rmq ? ba.Alloc<ValidState<uint64_t>>(rmq_st_count) : nullptr;
    if (!d_out_valid_flags || !d_num_runs || !d_any_null || !d_temp ||
        (agg_state_sz && !d_state_a) || (plan.max_reduce_state && (!d_state_b || !d_rle_unique)) ||
        (plan.need_float_minmax_rmq && (!d_rmq_pref || !d_rmq_suff || !d_rmq_st)))
        return TENZZA_WIN_ERR_DEVICE_ALLOC;

    // Evaluate window function & re-scatter to original input row order.
    bool all_valid_out = false;
    int32_t arc = TENZZA_WIN_OK;
    const bool integral = val_col && tenzza::window::ext::IsIntegralSum(fn, val_col->dtype);
    if (fn == TENZZA_WIN_ROW_NUMBER || fn == TENZZA_WIN_RANK || fn == TENZZA_WIN_DENSE_RANK) {
        EvalRankWindowKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn, d_sorted_rows, d_part_id, d_peer_id, d_part_starts, d_peer_starts, n,
            dst_out->dtype, dst_out->d_data);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        all_valid_out = true;
    } else if (fn == TENZZA_WIN_LAG || fn == TENZZA_WIN_LEAD) {
        EvalLagLeadWindowKernel<<<grid, kBlockThreads, 0, stream>>>(
            fn == TENZZA_WIN_LEAD, spec->lag_lead_offset, spec->has_default_value,
            spec->default_i64_or_bits, d_sorted_rows, d_part_id, d_part_starts,
            val_col->d_data, val_col->d_valid_bits, val_col->dtype, n, dst_out->d_data,
            d_out_valid_flags);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else if (integral || fn == TENZZA_WIN_NTILE || tenzza::window::ext::IsRelativeRank(fn)) {
        tenzza::window::ext::WinDeviceCol value{};
        if (val_col) {
            value.data = val_col->d_data;
            value.valid_bits = val_col->d_valid_bits;
            value.dtype = val_col->dtype;
        }
        if (integral) {
            arc = tenzza::window::ext::EvalIntegralWindow(
                order, *spec, TenzzaWindowBoundedFrameSpec{}, value, n,
                static_cast<tenzza::window::ext::I128SumState *>(d_state_a), d_temp, temp_alloc,
                *dst_out, d_out_valid_flags, d_any_null);
        } else {
            arc = tenzza::window::ext::EvalDistributionWindow(order, fn, value, n, *dst_out,
                                                           d_out_valid_flags, d_any_null);
            all_valid_out = tenzza::window::ext::IsRelativeRank(fn);
        }
    } else if (fn == TENZZA_WIN_SUM_F64) {
        arc = ExecuteWindowAgg<ValidState<double>>(
            spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id, d_peer_part_id,
            d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp, temp_alloc, dst_out,
            d_out_valid_flags, ValidCombineOp<double, PlusF64Op>{PlusF64Op{}},
            [&](ValidState<double> *d_in, hipStream_t s) {
                PrepWinSumF64Kernel<<<grid, kBlockThreads, 0, s>>>(
                    d_sorted_rows, val_col->d_data, val_col->d_valid_bits, val_col->dtype, n, d_in);
            },
            StoreSumF64Fn{}, stream);
    } else if (fn == TENZZA_WIN_AVG) {
        arc = ExecuteWindowAgg<AvgState>(
            spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id, d_peer_part_id,
            d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp, temp_alloc, dst_out,
            d_out_valid_flags, AvgCombineOp{},
            [&](AvgState *d_in, hipStream_t s) {
                PrepWinAvgKernel<<<grid, kBlockThreads, 0, s>>>(
                    d_sorted_rows, val_col->d_data, val_col->d_valid_bits, val_col->dtype, n, d_in);
            },
            StoreAvgFn{}, stream);
    } else if ((fn == TENZZA_WIN_MIN || fn == TENZZA_WIN_MAX) && val_col->dtype == TENZZA_DTYPE_I128) {
        auto prep = [&](ValidState<TenzzaI128> *d_in, hipStream_t s) {
            PrepWinSumI128Kernel<<<grid, kBlockThreads, 0, s>>>(
                d_sorted_rows, val_col->d_data, val_col->d_valid_bits, val_col->dtype, n, d_in);
        };
        arc = (fn == TENZZA_WIN_MIN)
                  ? ExecuteWindowAgg<ValidState<TenzzaI128>>(
                        spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id,
                        d_peer_part_id, d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp,
                        temp_alloc, dst_out, d_out_valid_flags,
                        ValidCombineOp<TenzzaI128, MinI128Op>{MinI128Op{}}, prep, StoreSumI128Fn{},
                        stream)
                  : ExecuteWindowAgg<ValidState<TenzzaI128>>(
                        spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id,
                        d_peer_part_id, d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp,
                        temp_alloc, dst_out, d_out_valid_flags,
                        ValidCombineOp<TenzzaI128, MaxI128Op>{MaxI128Op{}}, prep, StoreSumI128Fn{},
                        stream);
    } else if (fn == TENZZA_WIN_MIN || fn == TENZZA_WIN_MAX) {
        if ((val_col->dtype == TENZZA_DTYPE_F32 || val_col->dtype == TENZZA_DTYPE_F64) &&
            spec->frame_kind != TENZZA_WIN_FRAME_FULL_PARTITION &&
            n > 16ULL) {
            tenzza::runtime::StreamScopedDeviceBuf d_part_tree_offsets;
            if (order.num_part_keys > 0u) {
                const int32_t dev_id = order.lease.raw() ? order.lease.raw()->device_id : 0;
                const int32_t trc = tenzza::window::ext::ComputeDuckDbPartTreeOffsetsHost(
                    order.d_keys, order.num_part_keys, d_sorted_rows, d_part_id, d_part_starts, n,
                    d_part_tree_offsets, stream, dev_id);
                if (trc != TENZZA_WIN_OK) return trc;
            }
            auto *d_vals = static_cast<ValidState<uint64_t> *>(d_state_a);
            arc = (fn == TENZZA_WIN_MIN)
                      ? ExecuteRaFloatMinMaxRmq(
                            spec->frame_kind, n, d_sorted_rows, d_part_id, d_part_starts,
                            d_peer_id, d_peer_starts, d_part_tree_offsets.As<uint32_t>(), val_col,
                            d_vals, d_rmq_pref, d_rmq_suff, d_rmq_st, rmq_blocks, rmq_levels,
                            dst_out, d_out_valid_flags, MinU64ValidOp{}, stream)
                      : ExecuteRaFloatMinMaxRmq(
                            spec->frame_kind, n, d_sorted_rows, d_part_id, d_part_starts,
                            d_peer_id, d_peer_starts, d_part_tree_offsets.As<uint32_t>(), val_col,
                            d_vals, d_rmq_pref, d_rmq_suff, d_rmq_st, rmq_blocks, rmq_levels,
                            dst_out, d_out_valid_flags, MaxU64ValidOp{}, stream);
        } else {
            auto prep = [&](ValidState<uint64_t> *d_in, hipStream_t s) {
                PrepWinMinMaxU64Kernel<<<grid, kBlockThreads, 0, s>>>(
                    d_sorted_rows, val_col->d_data, val_col->d_valid_bits, val_col->dtype, n, d_in);
            };
            arc = (fn == TENZZA_WIN_MIN)
                      ? ExecuteWindowAgg<ValidState<uint64_t>>(
                            spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id,
                            d_peer_part_id, d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp,
                            temp_alloc, dst_out, d_out_valid_flags, MinU64ValidOp{}, prep,
                            StoreMinMaxU64Fn{}, stream)
                      : ExecuteWindowAgg<ValidState<uint64_t>>(
                            spec->frame_kind, n, num_peers, d_sorted_rows, d_part_id, d_peer_id,
                            d_peer_part_id, d_rle_unique, d_num_runs, d_state_a, d_state_b, d_temp,
                            temp_alloc, dst_out, d_out_valid_flags, MaxU64ValidOp{}, prep,
                            StoreMinMaxU64Fn{}, stream);
        }
    } else {
        const bool is_star = (fn == TENZZA_WIN_COUNT_STAR);
        const uint64_t *val_valid = is_star ? nullptr : val_col->d_valid_bits;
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
    if (arc != TENZZA_WIN_OK) return arc;

    // Pack validity bitmask (zero tail bits) & synchronize.
    uint32_t any_null = 0u;
    if (all_valid_out) {
        if (dst_out->d_valid_bits != nullptr) {
            FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0,
                                        stream>>>(dst_out->d_valid_bits, n);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    } else {
        if (!integral && fn != TENZZA_WIN_NTILE &&
            HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
            return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        }
        PackFlagsToBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n)), kBlockThreads, 0, stream>>>(
            d_out_valid_flags, n, dst_out->d_valid_bits, d_any_null);
        if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
        const int32_t crc = CopyScalarToHostSync(stream, d_any_null, h_scalar, any_null);
        if (crc != TENZZA_WIN_OK) return crc;
        if (any_null & tenzza::window::ext::kWindowOverflow) return TENZZA_WIN_ERR_OVERFLOW;
        if (any_null & tenzza::window::ext::kBadBucketCount) return TENZZA_WIN_ERR_BUCKET_COUNT;
    }

    dst_out->row_count = n;
    dst_out->has_nulls = (any_null != 0u) ? 1u : 0u;
    return TENZZA_WIN_OK;
}

} // namespace
} // namespace tenzza::setop::ra

// ============================================================================
// Pure-C ABI Exports
// ============================================================================

extern "C" uint32_t tenzza_setop_abi_version(void) {
    return TENZZA_SETOP_ABI_VERSION;
}

extern "C" int32_t tenzza_window_eval_batch(
    const TenzzaTableDesc *input_table, const TenzzaWindowSpec *specs, uint32_t count,
    TenzzaColumnView *outputs, int32_t device_id) {
    using namespace tenzza::setop::ra;
    if (!count || !input_table || !specs || !outputs) return TENZZA_WIN_ERR_INVALID_ARG;
    OwnedFlatGuard flat_guard(device_id);
    std::vector<TenzzaColumnView> mat_cols;
    TenzzaTableDesc mat_table{};
    if (input_table->num_cols > 0u && input_table->cols != nullptr) {
        bool has_tdict = false;
        for (uint32_t c = 0u; c < input_table->num_cols; ++c) {
            if (input_table->cols[c].storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                has_tdict = true;
                break;
            }
        }
        if (has_tdict) {
            const int32_t drc = ValidateDevice(device_id);
            if (drc != TENZZA_WIN_OK) return drc;
            mat_cols.assign(input_table->cols, input_table->cols + input_table->num_cols);
            for (uint32_t c = 0u; c < input_table->num_cols; ++c) {
                if (mat_cols[c].storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                    const int32_t mrc = flat_guard.MaterializeView(
                        input_table->cols[c], mat_cols[c], TENZZA_WIN_ERR_INVALID_ARG,
                        TENZZA_WIN_ERR_DEVICE_ALLOC);
                    if (mrc != 0) return mrc;
                }
            }
            mat_table = *input_table;
            mat_table.cols = mat_cols.data();
            input_table = &mat_table;
        }
    }
    WindowBatchPlan plan;
    bool global_dense = specs[0].num_partition_keys == 0u;
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t rc = PlanWindowOutput(input_table, specs + i, outputs + i, plan,
                                            device_id, i == 0);
        if (rc != TENZZA_WIN_OK) return rc;
        if (i && !tenzza::window::ext::SameWindowOrder(specs[0], specs[i])) return TENZZA_WIN_ERR_INVALID_ARG;
        global_dense = global_dense && specs[i].func_kind == TENZZA_WIN_DENSE_RANK;
    }
    const size_t n_sz = static_cast<size_t>(input_table->row_count);
    if (!n_sz) {
        for (uint32_t i = 0; i < count; ++i) {
            outputs[i].row_count = 0;
            outputs[i].has_nulls = 0;
        }
        return TENZZA_WIN_OK;
    }

    const size_t temp_alloc = AlignUp(plan.max_temp + kTempHeadroomBytes);
    const size_t agg_state_sz = plan.max_state;
    const uint64_t rmq_blocks =
        plan.need_float_minmax_rmq
            ? ((n_sz + tenzza::window::ext::kRmqBlockSize - 1ULL) >> tenzza::window::ext::kRmqBlockShift)
            : 0ULL;
    const size_t rmq_st_count =
        plan.need_float_minmax_rmq
            ? (static_cast<size_t>(ComputeRaRmqLevels(rmq_blocks)) * static_cast<size_t>(rmq_blocks))
            : 0u;
    size_t need_dev = 0;
    if (!global_dense && ((plan.max_reduce_state && !AddRegion(need_dev, n_sz, sizeof(uint32_t))) ||
        !AddRegion(need_dev, n_sz, sizeof(uint8_t)) || !AddRegion(need_dev, 1u, sizeof(uint64_t)) ||
        !AddRegion(need_dev, 1u, sizeof(uint32_t)) || !AddRegion(need_dev, temp_alloc, 1u) ||
        (agg_state_sz && !AddRegion(need_dev, n_sz, agg_state_sz)) ||
        (plan.max_reduce_state && !AddRegion(need_dev, n_sz, plan.max_reduce_state)) ||
        (plan.need_float_minmax_rmq &&
         (!AddRegion(need_dev, n_sz, sizeof(ValidState<uint64_t>)) ||
          !AddRegion(need_dev, n_sz, sizeof(ValidState<uint64_t>)) ||
          !AddRegion(need_dev, rmq_st_count, sizeof(ValidState<uint64_t>)))))) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    tenzza::window::ext::WinDeviceCol keys[kMaxWindowSortKeys]{};
    const auto &first = specs[0];
    for (uint32_t k = 0; k < first.num_partition_keys + first.num_order_keys; ++k) {
        const uint32_t idx = k < first.num_partition_keys
                                 ? first.partition_col_idxs[k]
                                 : first.order_col_idxs[k - first.num_partition_keys];
        const auto &src = input_table->cols[idx];
        keys[k].data = src.d_data;
        keys[k].offsets = src.d_offs;
        keys[k].lengths = src.d_lens;
        keys[k].valid_bits = src.d_valid_bits;
        keys[k].byte_count = src.byte_count;
        keys[k].dtype = src.dtype;
    }
    tenzza::window::ext::WindowOrder order;
    const int32_t order_rc = order.Build(input_table, specs, keys, device_id, plan.need_peers,
                                         plan.map_peer_parts, need_dev, global_dense);
    if (order_rc != TENZZA_WIN_OK) return order_rc;
    if (global_dense) {
        const auto stream = order.lease.stream();
        for (uint32_t i = 0; i < count; ++i) {
            auto &dst = outputs[i];
            ScatterDenseRankKernel<<<GridBlocksFor(n_sz), kBlockThreads, 0, stream>>>(
                order.rows, order.peers, n_sz, dst.dtype, dst.d_data);
            if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            if (dst.d_valid_bits) {
                FillAllValidBitmaskKernel<<<GridBlocksFor(NumBitmaskWords(n_sz)), kBlockThreads, 0,
                                            stream>>>(dst.d_valid_bits, n_sz);
                if (HipFail(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
            }
            dst.row_count = n_sz;
            dst.has_nulls = 0;
        }
        return HipFail(hipStreamSynchronize(stream)) ? TENZZA_WIN_ERR_KERNEL_LAUNCH : TENZZA_WIN_OK;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t rc = EvalWindowOutput(input_table, specs + i, outputs + i, order,
                                            plan, temp_alloc, need_dev);
        if (rc != TENZZA_WIN_OK) return rc;
    }
    return TENZZA_WIN_OK;
}

extern "C" int32_t tenzza_window_eval(const TenzzaTableDesc *input_table,
                                           const TenzzaWindowSpec *spec,
                                           TenzzaColumnView *dst_out, int32_t device_id) {
    if (!input_table || !spec || !dst_out) return TENZZA_WIN_ERR_INVALID_ARG;

    const int32_t fn = spec->func_kind;
    if (fn == TENZZA_WIN_FIRST_VALUE || fn == TENZZA_WIN_LAST_VALUE ||
        fn == TENZZA_WIN_AVG_TIME_TZ || fn == TENZZA_WIN_AVG_INTERVAL ||
        fn == TENZZA_WIN_NTH_ROW_ID ||
        fn == TENZZA_WIN_LAG_ROW_ID || fn == TENZZA_WIN_LEAD_ROW_ID ||
        fn == TENZZA_WIN_MIN_ROW_ID || fn == TENZZA_WIN_MAX_ROW_ID ||
        ((fn == TENZZA_WIN_MIN || fn == TENZZA_WIN_MAX) && dst_out->dtype == TENZZA_DTYPE_VARCHAR)) {
        if (spec->frame_kind >= TENZZA_WIN_FRAME_UNSUPPORTED)
            return TENZZA_WIN_ERR_UNSUPPORTED_FRAME;
        return tenzza_window_eval_bounded(input_table, spec, nullptr, dst_out, device_id);
    }
    return tenzza_window_eval_batch(input_table, spec, 1u, dst_out, device_id);
}

extern "C" int32_t tenzza_setop_eval(const TenzzaTableDesc *lhs_table,
                                          const TenzzaTableDesc *rhs_table,
                                          const TenzzaSetOpSpec *spec,
                                          TenzzaSetOpResult *result_inout, int32_t device_id) {
    using namespace tenzza::setop::ra;
    if (!lhs_table || !rhs_table || !spec || !result_inout) return TENZZA_SETOP_ERR_INVALID_ARG;

    if (spec->collation_is_non_binary != 0u) return TENZZA_SETOP_ERR_NON_BINARY_COLLATION;
    if (spec->setop_kind < TENZZA_SETOP_UNION || spec->setop_kind > TENZZA_SETOP_EXCEPT_ALL) {
        return TENZZA_SETOP_ERR_UNSUPPORTED_OP;
    }
    if (spec->num_cols == 0u) return TENZZA_SETOP_ERR_INVALID_ARG;
    if (spec->num_cols > TENZZA_SETOP_MAX_COLS || lhs_table->num_cols != rhs_table->num_cols ||
        lhs_table->num_cols != spec->num_cols) {
        return TENZZA_SETOP_ERR_UNSUPPORTED_OP;
    }
    if (!lhs_table->cols || !rhs_table->cols) return TENZZA_SETOP_ERR_INVALID_ARG;

    const uint32_t num_cols = spec->num_cols;
    const uint64_t lhs_n = lhs_table->row_count;
    const uint64_t rhs_n = rhs_table->row_count;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_SETOP_OK) return dev_rc;

    OwnedFlatGuard flat_guard(device_id);
    TenzzaColumnView h_lhs_views[TENZZA_SETOP_MAX_COLS]{};
    TenzzaColumnView h_rhs_views[TENZZA_SETOP_MAX_COLS]{};
    RaDeviceCol h_lhs_cols[TENZZA_SETOP_MAX_COLS]{};
    RaDeviceCol h_rhs_cols[TENZZA_SETOP_MAX_COLS]{};

    for (uint32_t c = 0u; c < num_cols; ++c) {
        if (lhs_table->cols[c].dtype != rhs_table->cols[c].dtype) {
            return TENZZA_SETOP_ERR_UNSUPPORTED_OP;
        }
        TenzzaColumnView lhs_v = lhs_table->cols[c];
        TenzzaColumnView rhs_v = rhs_table->cols[c];
        if (lhs_v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            if (lhs_v.row_count != lhs_n || lhs_v.dtype != TENZZA_DTYPE_VARCHAR) {
                return TENZZA_SETOP_ERR_INVALID_ARG;
            }
            if (spec->setop_kind != TENZZA_SETOP_UNION_ALL) {
                const int32_t mrc = flat_guard.MaterializeView(
                    lhs_v, lhs_v, TENZZA_SETOP_ERR_INVALID_ARG, TENZZA_SETOP_ERR_DEVICE_ALLOC);
                if (mrc != 0) return mrc;
            } else {
                lhs_v.storage_kind = TENZZA_STORAGE_FLAT;
            }
        }
        if (rhs_v.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            if (rhs_v.row_count != rhs_n || rhs_v.dtype != TENZZA_DTYPE_VARCHAR) {
                return TENZZA_SETOP_ERR_INVALID_ARG;
            }
            if (spec->setop_kind != TENZZA_SETOP_UNION_ALL) {
                const int32_t mrc = flat_guard.MaterializeView(
                    rhs_v, rhs_v, TENZZA_SETOP_ERR_INVALID_ARG, TENZZA_SETOP_ERR_DEVICE_ALLOC);
                if (mrc != 0) return mrc;
            } else {
                rhs_v.storage_kind = TENZZA_STORAGE_FLAT;
            }
        }
        if (spec->setop_kind != TENZZA_SETOP_UNION_ALL) {
            int32_t vrc = ValidateColumnView(lhs_v, lhs_n, TENZZA_SETOP_ERR_UNSUPPORTED_OP);
            if (vrc != TENZZA_SETOP_OK) return vrc;
            vrc = ValidateColumnView(rhs_v, rhs_n, TENZZA_SETOP_ERR_UNSUPPORTED_OP);
            if (vrc != TENZZA_SETOP_OK) return vrc;
        } else {
            if (lhs_table->cols[c].storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                const int32_t vrc = ValidateColumnView(lhs_v, lhs_n, TENZZA_SETOP_ERR_UNSUPPORTED_OP);
                if (vrc != TENZZA_SETOP_OK) return vrc;
            }
            if (rhs_table->cols[c].storage_kind != TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
                const int32_t vrc = ValidateColumnView(rhs_v, rhs_n, TENZZA_SETOP_ERR_UNSUPPORTED_OP);
                if (vrc != TENZZA_SETOP_OK) return vrc;
            }
        }
        h_lhs_views[c] = lhs_v;
        h_rhs_views[c] = rhs_v;
        h_lhs_cols[c] = MakeDeviceCol(lhs_v);
        h_rhs_cols[c] = MakeDeviceCol(rhs_v);
    }

    const uint64_t max_u32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (lhs_n > max_u32 || rhs_n > max_u32 || lhs_n + rhs_n > max_u32) {
        return TENZZA_SETOP_ERR_INVALID_ARG;
    }
    const uint64_t total = lhs_n + rhs_n;

    if (spec->setop_kind == TENZZA_SETOP_UNION_ALL) {
        result_inout->out_row_count = total;
        if (total == 0ULL) return TENZZA_SETOP_OK;
        if (result_inout->capacity_rows < total) return TENZZA_SETOP_ERR_BUFFER_TOO_SMALL;
        if (!result_inout->d_out_side || !result_inout->d_out_row_ids) {
            return TENZZA_SETOP_ERR_INVALID_ARG;
        }
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u,
                                                       device_id);
        if (!sc) return TENZZA_SETOP_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        FillUnionAllKernel<<<GridBlocksFor(total), kBlockThreads, 0, stream>>>(
            lhs_n, total, result_inout->d_out_side, result_inout->d_out_row_ids);
        return (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
                   ? TENZZA_SETOP_ERR_KERNEL_LAUNCH
                   : TENZZA_SETOP_OK;
    }

    if (total == 0ULL ||
        ((spec->setop_kind == TENZZA_SETOP_INTERSECT ||
          spec->setop_kind == TENZZA_SETOP_INTERSECT_ALL) &&
         (lhs_n == 0ULL || rhs_n == 0ULL)) ||
        ((spec->setop_kind == TENZZA_SETOP_EXCEPT || spec->setop_kind == TENZZA_SETOP_EXCEPT_ALL) &&
         lhs_n == 0ULL)) {
        result_inout->out_row_count = 0ULL;
        return TENZZA_SETOP_OK;
    }

    if (spec->setop_kind == TENZZA_SETOP_UNION ||
        spec->setop_kind == TENZZA_SETOP_INTERSECT ||
        spec->setop_kind == TENZZA_SETOP_INTERSECT_ALL ||
        spec->setop_kind == TENZZA_SETOP_EXCEPT ||
        spec->setop_kind == TENZZA_SETOP_EXCEPT_ALL) {
        int32_t hash_rc = TENZZA_SETOP_OK;
        if (tenzza::setop::hash::TryExecuteHashSetOp(
                h_lhs_views, lhs_n, h_rhs_views, rhs_n, num_cols,
                spec->setop_kind, result_inout, device_id, &hash_rc)) {
            return hash_rc;
        }
    }

    const size_t total_sz = static_cast<size_t>(total);
    const bool is_union = spec->setop_kind == TENZZA_SETOP_UNION;
    size_t sort_bytes = 0u, scan_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::MergeSortPairs(nullptr, sort_bytes, static_cast<SetRowRef *>(nullptr),
                                              static_cast<uint8_t *>(nullptr), total_sz,
                                              SetRowCompare{nullptr, nullptr, num_cols}, nullptr)) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, scan_bytes, static_cast<uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), total_sz, nullptr))) {
        return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
    }

    // Each phase is ordered on one stream. The merge workspace is dead before
    // the first scan, so the run table and scan temporary can reuse its bytes.
    const size_t limit = std::numeric_limits<size_t>::max() - kTempHeadroomBytes;
    if (sort_bytes > limit || scan_bytes > limit || total_sz == std::numeric_limits<size_t>::max())
        return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    size_t sort_alloc = 0u, scan_alloc = 0u, run_alloc = 0u, need_dev = 0u;
    if (!AddRegion(sort_alloc, sort_bytes + kTempHeadroomBytes, 1u) ||
        !AddRegion(scan_alloc, scan_bytes + kTempHeadroomBytes, 1u) ||
        (!is_union && !AddRegion(run_alloc, total_sz + 1u, sizeof(uint32_t))) ||
        !AddRegion(run_alloc, scan_alloc, 1u) ||
        !AddRegion(need_dev, num_cols, sizeof(RaDeviceCol)) ||
        !AddRegion(need_dev, num_cols, sizeof(RaDeviceCol)) ||
        !AddRegion(need_dev, total_sz, sizeof(SetRowRef)) ||
        !AddRegion(need_dev, total_sz, sizeof(uint32_t)) ||
        !AddRegion(need_dev, std::max(sort_alloc, run_alloc), 1u)) {
        return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    }
    const size_t h_rhs_off = AlignUp(sizeof(h_lhs_cols), 64u);
    const size_t h_scalar_off = h_rhs_off * 2u;
    const size_t need_host = h_scalar_off + 128u;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need_dev), need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_host, device_id)) return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), need_dev);
    auto *d_lhs_cols = ba.Alloc<RaDeviceCol>(num_cols);
    auto *d_rhs_cols = ba.Alloc<RaDeviceCol>(num_cols);
    auto *d_refs = ba.Alloc<SetRowRef>(total_sz);
    auto *d_work = ba.Alloc<uint32_t>(total_sz);
    auto *d_temp = static_cast<uint8_t *>(ba.AllocBytes(std::max(sort_alloc, run_alloc)));
    if (!d_lhs_cols || !d_rhs_cols || !d_refs || !d_work || !d_temp)
        return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    BumpAlloc runs(d_temp, run_alloc);
    auto *d_starts = is_union ? nullptr : runs.Alloc<uint32_t>(total_sz + 1u);
    void *d_scan = runs.AllocBytes(scan_alloc);
    if ((!is_union && !d_starts) || !d_scan) return TENZZA_SETOP_ERR_DEVICE_ALLOC;

    auto *h_lhs_s = sc.h_meta();
    auto *h_rhs_s = sc.h_meta() + h_rhs_off;
    void *h_scalar = sc.h_meta() + h_scalar_off;
    const size_t cols_bytes = static_cast<size_t>(num_cols) * sizeof(RaDeviceCol);
    std::memcpy(h_lhs_s, h_lhs_cols, cols_bytes);
    std::memcpy(h_rhs_s, h_rhs_cols, cols_bytes);
    if (HipFail(hipMemcpyAsync(d_lhs_cols, h_lhs_s, cols_bytes, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_rhs_cols, h_rhs_s, cols_bytes, hipMemcpyHostToDevice, stream))) {
        return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
    }

    const uint32_t grid = GridBlocksFor(total);
    // MergeSortPairs requires a payload even though the references are the
    // complete sort keys. A byte suffices and its lifetime ends with the sort.
    auto *d_dummy = reinterpret_cast<uint8_t *>(d_work);
    InitSetRefsKernel<<<grid, kBlockThreads, 0, stream>>>(lhs_n, total, d_refs, d_dummy);
    size_t exec_temp = sort_alloc;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::MergeSortPairs(d_temp, exec_temp, d_refs, d_dummy, total_sz,
                                              SetRowCompare{d_lhs_cols, d_rhs_cols, num_cols},
                                              stream))) {
        return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
    }

    MarkSetGroupHeadsKernel<<<grid, kBlockThreads, 0, stream>>>(d_refs, d_lhs_cols, d_rhs_cols,
                                                                num_cols, total, d_work);
    exec_temp = scan_alloc;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::InclusiveSum(d_scan, exec_temp, d_work, d_work, total_sz, stream)))
        return TENZZA_SETOP_ERR_KERNEL_LAUNCH;

    auto *out_side = result_inout->d_out_side;
    auto *out_ids = result_inout->d_out_row_ids;
    const uint64_t capacity = result_inout->capacity_rows;
    if (is_union) {
        // The kernel checks the final ID before writing. A sizing call or
        // a short output buffer must not change either output array.
        if (out_side && out_ids) {
            EmitUnionHeadsKernel<<<grid, kBlockThreads, 0, stream>>>(
                d_refs, d_work, total, capacity, out_side, out_ids);
            if (HipFail(hipGetLastError())) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        }
    } else {
        IndexSetRunsKernel<<<grid, kBlockThreads, 0, stream>>>(d_work, total, d_starts);
        if (HipFail(hipGetLastError())) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
    }
    uint32_t groups = 0u;
    const int32_t grc = CopyScalarToHostSync(stream, d_work + total_sz - 1u, h_scalar, groups);
    if (grc != TENZZA_SETOP_OK) return grc;
    if (!groups || groups > total) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;

    uint32_t out_count = groups;
    if (!is_union) {
        // Reuse group IDs as counts and then as the inclusive output prefix.
        // Both group count and emitted rows are bounded by the checked total.
        ComputeSetEmitCountsKernel<<<GridBlocksFor(groups), kBlockThreads, 0, stream>>>(
            spec->setop_kind, d_refs, d_starts, groups, d_work);
        size_t required = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::InclusiveSum(nullptr, required, d_work, d_work, groups, stream)) ||
            required > scan_alloc) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        exec_temp = scan_alloc;
        if (HipFail(tenzza::runtime::prim::InclusiveSum(d_scan, exec_temp, d_work, d_work, groups, stream)))
            return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        const int32_t rc = CopyScalarToHostSync(stream, d_work + groups - 1u, h_scalar, out_count);
        if (rc != TENZZA_SETOP_OK) return rc;
    }
    result_inout->out_row_count = out_count;
    if (!out_count) return TENZZA_SETOP_OK;
    if (capacity < out_count) return TENZZA_SETOP_ERR_BUFFER_TOO_SMALL;
    if (!out_side || !out_ids) return TENZZA_SETOP_ERR_INVALID_ARG;
    if (is_union) return TENZZA_SETOP_OK;

    if (spec->setop_kind == TENZZA_SETOP_INTERSECT || spec->setop_kind == TENZZA_SETOP_EXCEPT) {
        EmitDistinctSetRowsKernel<<<GridBlocksFor(groups), kBlockThreads, 0, stream>>>(
            d_refs, d_starts, d_work, groups, out_side, out_ids);
    } else {
        EmitBagSetRowsKernel<<<GridBlocksFor(out_count), kBlockThreads, 0, stream>>>(
            d_refs, d_starts, d_work, groups, out_count, out_side, out_ids);
    }
    return (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream)))
               ? TENZZA_SETOP_ERR_KERNEL_LAUNCH
               : TENZZA_SETOP_OK;
}

extern "C" int32_t tenzza_ra_filter_project(const TenzzaTableDesc *input_table,
                                                 const TenzzaExprProgramDesc *filter_pred_or_null,
                                                 const uint32_t *project_col_idxs,
                                                 uint32_t num_project_cols,
                                                 uint32_t *d_surviving_row_ids_out,
                                                 uint64_t *h_out_count, int32_t device_id) {
    using namespace tenzza::setop::ra;
    if (!input_table || !h_out_count) return TENZZA_SETOP_ERR_INVALID_ARG;
    if (input_table->num_cols > 0u && !input_table->cols) return TENZZA_SETOP_ERR_INVALID_ARG;
    if (num_project_cols > 0u && !project_col_idxs) return TENZZA_SETOP_ERR_INVALID_ARG;

    if (filter_pred_or_null != nullptr) {
        if (filter_pred_or_null->collation_is_non_binary != 0u) {
            return TENZZA_SETOP_ERR_NON_BINARY_COLLATION;
        }
        if (filter_pred_or_null->output_dtype != TENZZA_DTYPE_BOOL) {
            return TENZZA_SETOP_ERR_UNSUPPORTED_OP;
        }
    }

    const uint64_t n = input_table->row_count;
    for (uint32_t p = 0u; p < num_project_cols; ++p) {
        const uint32_t ci = project_col_idxs[p];
        if (ci >= input_table->num_cols) return TENZZA_SETOP_ERR_INVALID_ARG;
        const auto &pc = input_table->cols[ci];
        if (pc.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
            if (pc.dtype != TENZZA_DTYPE_VARCHAR || pc.row_count != n) {
                return TENZZA_SETOP_ERR_INVALID_ARG;
            }
            continue;
        }
        const int32_t vrc = ValidateColumnView(pc, n, TENZZA_SETOP_ERR_UNSUPPORTED_OP);
        if (vrc != TENZZA_SETOP_OK) return vrc;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_SETOP_OK) return dev_rc;
    if (n == 0ULL) {
        *h_out_count = 0ULL;
        return TENZZA_SETOP_OK;
    }
    if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
        !d_surviving_row_ids_out) {
        return TENZZA_SETOP_ERR_INVALID_ARG;
    }

    if (filter_pred_or_null == nullptr) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 0u,
                                                       device_id);
        if (!sc) return TENZZA_SETOP_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        FillArangeU32Kernel<<<GridBlocksFor(n), kBlockThreads, 0, stream>>>(
            d_surviving_row_ids_out, n);
        if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_SETOP_ERR_KERNEL_LAUNCH;
        }
        *h_out_count = n;
        return TENZZA_SETOP_OK;
    }

    // Keep zero ExecSlotLease held across nested C ABI calls (lock-order invariant).
    const size_t flags_bytes = AlignUp(static_cast<size_t>(n));
    const size_t valid_bytes = AlignUp(static_cast<size_t>(NumBitmaskWords(n)) * sizeof(uint64_t));
    tenzza::runtime::StreamScopedDeviceBuf pred_buf(device_id, nullptr);
    if (!pred_buf.Alloc(static_cast<uint64_t>(flags_bytes + valid_bytes))) {
        return TENZZA_SETOP_ERR_DEVICE_ALLOC;
    }
    auto *d_pred_flags = static_cast<uint8_t *>(pred_buf.ptr);
    auto *d_pred_valid = reinterpret_cast<uint64_t *>(d_pred_flags + flags_bytes);

    TenzzaColumnView pred_view{};
    pred_view.d_data = d_pred_flags;
    pred_view.d_valid_bits = d_pred_valid;
    pred_view.row_count = n;
    pred_view.dtype = TENZZA_DTYPE_BOOL;
    pred_view.storage_kind = TENZZA_STORAGE_FLAT;

    int32_t expr_rc = tenzza_expr_eval_vm(filter_pred_or_null, input_table->cols,
                                           input_table->num_cols, nullptr, 0u, &pred_view,
                                           device_id);
    if (expr_rc == TENZZA_EXPR_ERR_UNSUPPORTED || expr_rc == TENZZA_EXPR_ERR_PROGRAM_TOO_LARGE) {
        expr_rc = tenzza_expr_eval_microtile(filter_pred_or_null, input_table->cols,
                                              input_table->num_cols, nullptr, 0u, &pred_view,
                                              device_id);
    }
    if (expr_rc != TENZZA_EXPR_OK) return MapExprStatusToRa(expr_rc);

    const int32_t sel_rc = tenzza_prim_select_nonzero(
        d_pred_flags, d_pred_valid, n, d_surviving_row_ids_out, h_out_count, device_id);
    return MapPrimStatusToRa(sel_rc);
}

#undef TENZZA_RA_GRID_STRIDE
