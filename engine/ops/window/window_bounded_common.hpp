// SPDX-License-Identifier: Apache-2.0
// Shared device/host helpers, frame math, and RMQ primitives for window_bounded.hip.
#pragma once

#include "tenzza_sort_api.h"
#include "tenzza_window_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "runtime/prim_compat.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#define TENZZA_WIN_GRID_STRIDE(idx, limit)                                                           \
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;              \
         idx < (limit); idx += static_cast<uint64_t>(gridDim.x) * blockDim.x)

namespace tenzza::window::ext {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr size_t kTempHeadroomBytes = 65536u;
constexpr uint32_t kMaxWindowSortKeys = TENZZA_WINDOW_MAX_KEYS * 2u;
constexpr uint32_t kValidOrderMask =
    static_cast<uint32_t>(TENZZA_ORDER_DESC) |
    static_cast<uint32_t>(TENZZA_ORDER_NULLS_LAST);
constexpr uint32_t kNullRowSentinel = 0xFFFFFFFFu;
constexpr uint64_t kRmqBlockSize = 64ULL;
constexpr uint32_t kRmqBlockShift = 6u;
constexpr uint64_t kWindowSegTreeFanout = 16ULL;
constexpr uint64_t kSortV2MinRows = 65536ULL;
constexpr int64_t kI64Max = INT64_MAX;
constexpr int64_t kI64Min = INT64_MIN;
constexpr uint64_t kMaxU32 = 0xFFFFFFFFULL;

// ---------------------------------------------------------------------------
// Unified Device Column Descriptor (FLAT, FIXED_COMP_REF, VARCHAR_NATIVE/DICT)
// ---------------------------------------------------------------------------

struct WinDeviceCol {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    uint64_t byte_count;
    int32_t dtype;
    uint8_t fixed_width; // 0 = native flat dtype width, else 1/2/4/8 for GpuFixedCol
    uint8_t valid_is_u8; // 1 iff valid_u8 is active instead of valid_bits
    uint8_t is_flex_str; // 1 iff flex_str is active (VARCHAR_NATIVE_REF / VARCHAR_DICT_REF)
    uint8_t _pad;
    tenzza::storage::internal::FlexStrColDev flex_str;
};

// Compact 32-byte fixed-column descriptor (omits FlexStrColDev for non-VARCHAR kernels).
struct WinFixedColLight {
    const void *data;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    int32_t dtype;
    uint8_t fixed_width;
    uint8_t valid_is_u8;
    uint8_t _pad[2];
};

inline WinFixedColLight MakeWinFixedColLight(const WinDeviceCol &c) {
    return WinFixedColLight{c.data, c.valid_bits, c.valid_u8, c.dtype,
                            c.fixed_width, c.valid_is_u8, {0u, 0u}};
}

inline bool SameWindowOrder(const TenzzaWindowSpec &a, const TenzzaWindowSpec &b) {
    if (a.num_partition_keys != b.num_partition_keys || a.num_order_keys != b.num_order_keys)
        return false;
    for (uint32_t k = 0; k < a.num_partition_keys; ++k)
        if (a.partition_col_idxs[k] != b.partition_col_idxs[k]) return false;
    for (uint32_t k = 0; k < a.num_order_keys; ++k)
        if (a.order_col_idxs[k] != b.order_col_idxs[k] || a.order_flags[k] != b.order_flags[k])
            return false;
    return true;
}

struct ScopedDeviceRaw {
    void *ptr = nullptr;
    int32_t device_id = 0;
    ScopedDeviceRaw() = default;
    ScopedDeviceRaw(const ScopedDeviceRaw &) = delete;
    ScopedDeviceRaw &operator=(const ScopedDeviceRaw &) = delete;
    void Reset() {
        if (ptr != nullptr) {
            (void)tenzza_device_free(ptr, device_id);
            ptr = nullptr;
        }
    }
    bool Alloc(size_t bytes, int32_t dev) {
        Reset();
        device_id = dev;
        const size_t req = (bytes == 0u) ? 16u : bytes;
        return tenzza_device_alloc(static_cast<uint64_t>(req), &ptr, device_id) ==
                   TENZZA_PRIM_OK &&
               ptr != nullptr;
    }
    ~ScopedDeviceRaw() { Reset(); }
};

// A single permutation, valid only for one call on one input. Adjacent starts
// delimit half-open runs. The last start is the terminal row count.
struct WindowOrder {
    ScopedDeviceRaw presorted;
    tenzza::runtime::arena_pool::ExecSlotLease lease;
    uint32_t *rows = nullptr;
    uint32_t *parts = nullptr;
    uint32_t *part_starts = nullptr;
    uint32_t *peers = nullptr;
    uint32_t *peer_starts = nullptr;
    uint32_t *peer_parts = nullptr;
    uint64_t peer_count = 0;
    uint8_t *workspace = nullptr;
    void *host_scalar = nullptr;
    const WinDeviceCol *d_keys = nullptr;
    uint32_t num_part_keys = 0u;

    int32_t Build(const TenzzaTableDesc *input, const TenzzaWindowSpec *spec,
                  const WinDeviceCol *keys, int32_t device_id, bool need_peers,
                  bool map_peer_parts, size_t workspace_bytes, bool global_dense = false);
};

template <typename T>
struct ValidState {
    T val;
    uint64_t has_val;
};

// Keep the high carry through prefix subtraction. A prefix that is too large
// for HUGEINT need not belong to the frame being returned. At most UINT32_MAX
// input rows fit in a window, so both counters and the extra limb are bounded.
struct alignas(16) I128SumState {
    TenzzaI128 sum;
    int64_t wraps;
    uint32_t count;
    uint32_t large;
};

struct alignas(16) FloatSumState {
    double finite_sum;
    uint32_t cnt_valid;
    uint32_t cnt_nan;
    uint32_t cnt_pinf;
    uint32_t cnt_ninf;
    double correction;
};
struct alignas(16) I64SumValidState {
    int64_t sum;
    uint64_t has_val;
};
static_assert(sizeof(I128SumState) == 32 && sizeof(FloatSumState) == 32 &&
              sizeof(I64SumValidState) == 16, "window prefix state");

constexpr uint32_t kWindowOverflow = 2u;
constexpr uint32_t kBadBucketCount = 4u;
constexpr uint64_t kWindowFanout = 16u; // DuckDB 1.3.0 window_segment_tree.cpp
inline bool IsRelativeRank(int32_t fn) {
    return fn == TENZZA_WIN_PERCENT_RANK || fn == TENZZA_WIN_CUME_DIST;
}
inline bool NeedsWindowValue(int32_t fn) {
    return fn != TENZZA_WIN_ROW_NUMBER && fn != TENZZA_WIN_RANK && fn != TENZZA_WIN_DENSE_RANK &&
           !IsRelativeRank(fn) && fn != TENZZA_WIN_COUNT_STAR;
}

int32_t EvalDistributionWindow(const WindowOrder &order, int32_t fn, const WinDeviceCol &value,
                               uint64_t n, TenzzaColumnView &dst, uint8_t *valid, uint32_t *status);
inline bool IsIntegralSum(int32_t fn, int32_t dt) {
    return (fn == TENZZA_WIN_SUM_I128 || fn == TENZZA_WIN_AVG || fn == TENZZA_WIN_SUM_F64 ||
            fn == TENZZA_WIN_AVG_TIME_TZ) &&
           ((dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_U64) || dt == TENZZA_DTYPE_I128 ||
            dt == TENZZA_DTYPE_BOOL);
}
inline bool IsDiscreteAverage(int32_t fn, int32_t input, int32_t output) {
    return fn == TENZZA_WIN_AVG && input == TENZZA_DTYPE_I64 && output == TENZZA_DTYPE_I64;
}

inline bool IsFastRunningSumI64Eligible(const TenzzaWindowSpec &spec,
                                        const TenzzaWindowBoundedFrameSpec &bounds,
                                        const WinDeviceCol &val_col, int32_t dst_dtype,
                                        uint64_t n) {
    if (spec.func_kind != TENZZA_WIN_SUM_I128 || dst_dtype != TENZZA_DTYPE_I128) return false;
    if (spec.has_exclude_clause != 0u || spec.ignore_nulls != 0u || spec.has_filter_clause != 0u)
        return false;
    const bool is_running_rows =
        (spec.frame_kind == TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) ||
        (spec.frame_kind == TENZZA_WIN_FRAME_ROWS_BOUNDED &&
         bounds.start_kind == TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING &&
         bounds.end_kind == TENZZA_WIN_BOUND_CURRENT_ROW);
    if (!is_running_rows || n == 0ULL || n > (1ULL << 30u)) return false;
    switch (val_col.dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_BOOL:
        return true;
    default:
        return false;
    }
}

int32_t EvalIntegralWindow(const WindowOrder &order, const TenzzaWindowSpec &spec,
                          TenzzaWindowBoundedFrameSpec bounds, const WinDeviceCol &value,
                          uint64_t n, I128SumState *prefix, void *temp, size_t capacity,
                          TenzzaColumnView &dst, uint8_t *valid, uint32_t *status,
                          bool reuse_prefix = false);
int32_t EvalRunningSumI64Window(const WindowOrder &order, const WinDeviceCol &value, uint64_t n,
                                int64_t *prefix, void *temp, size_t capacity,
                                TenzzaColumnView &dst);
int32_t EvalRunningSumI64ValidWindow(const WindowOrder &order, const WinDeviceCol &value,
                                     uint64_t n, I64SumValidState *prefix, void *temp,
                                     size_t capacity, TenzzaColumnView &dst, uint8_t *valid);

struct alignas(16) VarcharGatherMeta {
    unsigned long long total_bytes;
    uint32_t any_null;
    uint32_t _pad;
};
static_assert(sizeof(VarcharGatherMeta) == 16u, "VarcharGatherMeta layout");

// ---------------------------------------------------------------------------
// Portable 128-bit & IEEE-754 Device/Host Value Helpers
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ int CompareI128Vals(TenzzaI128 a, TenzzaI128 b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    return (a.lo < b.lo) ? -1 : ((a.lo > b.lo) ? 1 : 0);
}

__host__ __device__ __forceinline__ TenzzaI128 AddI128Vals(TenzzaI128 a, TenzzaI128 b) {
    const uint64_t lo = a.lo + b.lo;
    const uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
    const uint64_t hi_u = static_cast<uint64_t>(a.hi) + static_cast<uint64_t>(b.hi) + carry;
    return TenzzaI128{lo, static_cast<int64_t>(hi_u)};
}

__host__ __device__ __forceinline__ TenzzaI128 SubI128Vals(TenzzaI128 a, TenzzaI128 b) {
    const uint64_t lo = a.lo - b.lo;
    const uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    const uint64_t hi_u = static_cast<uint64_t>(a.hi) - static_cast<uint64_t>(b.hi) - borrow;
    return TenzzaI128{lo, static_cast<int64_t>(hi_u)};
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

__host__ __device__ __forceinline__ bool IsFiniteF64(double v) {
    const uint64_t b = tenzza::runtime::semantics::DoubleToBits(v);
    return (b & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

__host__ __device__ __forceinline__ bool IsPosInfF64(double v) {
    return tenzza::runtime::semantics::DoubleToBits(v) == 0x7FF0000000000000ULL;
}

__host__ __device__ __forceinline__ bool IsNegInfF64(double v) {
    return tenzza::runtime::semantics::DoubleToBits(v) == 0xFFF0000000000000ULL;
}

__host__ __device__ __forceinline__ double QuietNaNF64() {
    return tenzza::runtime::semantics::BitsToDouble(0x7FF8000000000000ULL);
}

__host__ __device__ __forceinline__ double PosInfF64() {
    return tenzza::runtime::semantics::BitsToDouble(0x7FF0000000000000ULL);
}

__host__ __device__ __forceinline__ double NegInfF64() {
    return tenzza::runtime::semantics::BitsToDouble(0xFFF0000000000000ULL);
}

__host__ __device__ __forceinline__ int64_t LoadNarrowSignedI64(const void *data, uint8_t width,
                                                                uint64_t row) {
    if (width == 1u) return static_cast<int64_t>(static_cast<const int8_t *>(data)[row]);
    if (width == 2u) return static_cast<int64_t>(static_cast<const int16_t *>(data)[row]);
    if (width == 4u) return static_cast<int64_t>(static_cast<const int32_t *>(data)[row]);
    return static_cast<const int64_t *>(data)[row];
}

__device__ __forceinline__ int64_t ReadWindowIndex(const WinDeviceCol &col, uint32_t row) {
    return col.fixed_width ? LoadNarrowSignedI64(col.data, col.fixed_width, row)
                           : static_cast<const int64_t *>(col.data)[row];
}

__device__ __forceinline__ VarcharNativeRowSpan ReadVarcharWinRowDev(
    const WinDeviceCol &col, uint64_t row, const uint64_t *&sym_out, const uint8_t *&slen_out) {
    sym_out = nullptr;
    slen_out = nullptr;
    if (col.is_flex_str != 0u) {
        return tenzza::storage::internal::ReadFlexStrRowDev(col.flex_str, row, sym_out, slen_out);
    }
    VarcharNativeRowSpan sp{};
    if (!tenzza::runtime::prim::BitmaskRowValid(col.valid_bits, row)) {
        sp.is_null = 1u;
        return sp;
    }
    const uint32_t off = col.offsets[row];
    const uint32_t len = (col.lengths != nullptr)
                             ? col.lengths[row]
                             : ((col.offsets[row + 1ULL] >= off)
                                    ? (col.offsets[row + 1ULL] - off)
                                    : 0u);
    sp.len = len;
    sp.ptr = (len > 0u && col.data != nullptr)
                 ? (static_cast<const uint8_t *>(col.data) + off)
                 : nullptr;
    return sp;
}

__host__ __device__ __forceinline__ bool WinColRowValid(const WinDeviceCol &col, uint64_t row) {
    if (col.is_flex_str != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const auto sp = tenzza::storage::internal::ReadFlexStrRowDev(col.flex_str, row, sym, slen);
        return sp.is_null == 0u;
#else
        return true;
#endif
    }
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return tenzza::runtime::prim::BitmaskRowValid(col.valid_bits, row);
}

__host__ __device__ __forceinline__ uint64_t EncodeWinColOrderU64(const WinDeviceCol &col,
                                                                  uint64_t row) {
    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) {
            return static_cast<uint64_t>(
                tenzza::runtime::prim::FloatToCanonicalOrderKey(static_cast<const float *>(col.data)[row]));
        }
        if (col.dtype == TENZZA_DTYPE_F64) {
            return tenzza::runtime::prim::DoubleToCanonicalOrderKey(
                static_cast<const double *>(col.data)[row]);
        }
        const int64_t sv = LoadNarrowSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_I8:
            return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(sv)) ^ 0x80u);
        case TENZZA_DTYPE_I16:
            return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(sv)) ^ 0x8000u);
        case TENZZA_DTYPE_I32:
            return static_cast<uint64_t>(
                static_cast<uint32_t>(static_cast<int32_t>(sv)) ^ 0x80000000u);
        case TENZZA_DTYPE_I64:
            return static_cast<uint64_t>(sv) ^ 0x8000000000000000ULL;
        case TENZZA_DTYPE_U8:
            return static_cast<uint64_t>(sv) & 0xFFULL;
        case TENZZA_DTYPE_U16:
            return static_cast<uint64_t>(sv) & 0xFFFFULL;
        case TENZZA_DTYPE_U32:
            return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
        case TENZZA_DTYPE_U64:
            return static_cast<uint64_t>(sv);
        case TENZZA_DTYPE_BOOL:
            return (sv != 0LL) ? 1ULL : 0ULL;
        default:
            return 0ULL;
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
        return static_cast<uint64_t>(
            static_cast<uint8_t>(static_cast<const int8_t *>(col.data)[row]) ^ 0x80u);
    case TENZZA_DTYPE_I16:
        return static_cast<uint64_t>(
            static_cast<uint16_t>(static_cast<const int16_t *>(col.data)[row]) ^ 0x8000u);
    case TENZZA_DTYPE_I32:
        return static_cast<uint64_t>(
            static_cast<uint32_t>(static_cast<const int32_t *>(col.data)[row]) ^ 0x80000000u);
    case TENZZA_DTYPE_I64:
        return static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]) ^
               0x8000000000000000ULL;
    case TENZZA_DTYPE_U8:
        return static_cast<const uint8_t *>(col.data)[row];
    case TENZZA_DTYPE_BOOL:
        return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    case TENZZA_DTYPE_U16:
        return static_cast<const uint16_t *>(col.data)[row];
    case TENZZA_DTYPE_U32:
        return static_cast<const uint32_t *>(col.data)[row];
    case TENZZA_DTYPE_U64:
        return static_cast<const uint64_t *>(col.data)[row];
    case TENZZA_DTYPE_F32:
        return static_cast<uint64_t>(
            tenzza::runtime::prim::FloatToCanonicalOrderKey(static_cast<const float *>(col.data)[row]));
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::prim::DoubleToCanonicalOrderKey(static_cast<const double *>(col.data)[row]);
    default:
        return 0ULL;
    }
}

// Deterministic first-seen-tie state for window MIN/MAX:
//   val     = canonical total-order key (-0.0 == +0.0)
//   has_val = 0 (NULL), 1 (valid, non--0.0), or 3 (valid, exact IEEE-754 -0.0).
__host__ __device__ __forceinline__ ValidState<uint64_t> MakeWinMinMaxStateU64(
    const WinDeviceCol &col, uint64_t row) {
    uint64_t tag = 1ULL;
    if (col.dtype == TENZZA_DTYPE_F32 &&
        tenzza::runtime::semantics::FloatToBits(static_cast<const float *>(col.data)[row]) ==
            0x80000000u) {
        tag = 3ULL;
    } else if (col.dtype == TENZZA_DTYPE_F64 &&
               tenzza::runtime::semantics::DoubleToBits(
                   static_cast<const double *>(col.data)[row]) == 0x8000000000000000ULL) {
        tag = 3ULL;
    }
    return ValidState<uint64_t>{EncodeWinColOrderU64(col, row), tag};
}

__host__ __device__ __forceinline__ bool WinFixedColRowValid(const WinFixedColLight &col,
                                                             uint64_t row) {
    if (col.valid_is_u8 != 0u) {
        return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    }
    return tenzza::runtime::prim::BitmaskRowValid(col.valid_bits, row);
}

__host__ __device__ __forceinline__ uint64_t EncodeWinFixedColOrderU64(const WinFixedColLight &col,
                                                                       uint64_t row) {
    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) {
            return static_cast<uint64_t>(
                tenzza::runtime::prim::FloatToCanonicalOrderKey(static_cast<const float *>(col.data)[row]));
        }
        if (col.dtype == TENZZA_DTYPE_F64) {
            return tenzza::runtime::prim::DoubleToCanonicalOrderKey(
                static_cast<const double *>(col.data)[row]);
        }
        const int64_t sv = LoadNarrowSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_I8:
            return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(sv)) ^ 0x80u);
        case TENZZA_DTYPE_I16:
            return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(sv)) ^ 0x8000u);
        case TENZZA_DTYPE_I32:
            return static_cast<uint64_t>(
                static_cast<uint32_t>(static_cast<int32_t>(sv)) ^ 0x80000000u);
        case TENZZA_DTYPE_I64:
            return static_cast<uint64_t>(sv) ^ 0x8000000000000000ULL;
        case TENZZA_DTYPE_U8:
            return static_cast<uint64_t>(sv) & 0xFFULL;
        case TENZZA_DTYPE_U16:
            return static_cast<uint64_t>(sv) & 0xFFFFULL;
        case TENZZA_DTYPE_U32:
            return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
        case TENZZA_DTYPE_U64:
            return static_cast<uint64_t>(sv);
        case TENZZA_DTYPE_BOOL:
            return (sv != 0LL) ? 1ULL : 0ULL;
        default:
            return 0ULL;
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:
        return static_cast<uint64_t>(
            static_cast<uint8_t>(static_cast<const int8_t *>(col.data)[row]) ^ 0x80u);
    case TENZZA_DTYPE_I16:
        return static_cast<uint64_t>(
            static_cast<uint16_t>(static_cast<const int16_t *>(col.data)[row]) ^ 0x8000u);
    case TENZZA_DTYPE_I32:
        return static_cast<uint64_t>(
            static_cast<uint32_t>(static_cast<const int32_t *>(col.data)[row]) ^ 0x80000000u);
    case TENZZA_DTYPE_I64:
        return static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]) ^
               0x8000000000000000ULL;
    case TENZZA_DTYPE_U8:
        return static_cast<const uint8_t *>(col.data)[row];
    case TENZZA_DTYPE_BOOL:
        return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    case TENZZA_DTYPE_U16:
        return static_cast<const uint16_t *>(col.data)[row];
    case TENZZA_DTYPE_U32:
        return static_cast<const uint32_t *>(col.data)[row];
    case TENZZA_DTYPE_U64:
        return static_cast<const uint64_t *>(col.data)[row];
    case TENZZA_DTYPE_F32:
        return static_cast<uint64_t>(
            tenzza::runtime::prim::FloatToCanonicalOrderKey(static_cast<const float *>(col.data)[row]));
    case TENZZA_DTYPE_F64:
        return tenzza::runtime::prim::DoubleToCanonicalOrderKey(static_cast<const double *>(col.data)[row]);
    default:
        return 0ULL;
    }
}

__host__ __device__ __forceinline__ void DecodeOrderU64(void *dst, int32_t dt, uint64_t row,
                                                        uint64_t bits) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
        static_cast<int8_t *>(dst)[row] =
            static_cast<int8_t>(static_cast<uint8_t>(bits) ^ 0x80u);
        break;
    case TENZZA_DTYPE_I16:
        static_cast<int16_t *>(dst)[row] =
            static_cast<int16_t>(static_cast<uint16_t>(bits) ^ 0x8000u);
        break;
    case TENZZA_DTYPE_I32:
        static_cast<int32_t *>(dst)[row] =
            static_cast<int32_t>(static_cast<uint32_t>(bits) ^ 0x80000000u);
        break;
    case TENZZA_DTYPE_I64:
        static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(bits ^ 0x8000000000000000ULL);
        break;
    case TENZZA_DTYPE_U8:
        static_cast<uint8_t *>(dst)[row] = static_cast<uint8_t>(bits);
        break;
    case TENZZA_DTYPE_BOOL:
        static_cast<uint8_t *>(dst)[row] = (bits != 0ULL) ? 1u : 0u;
        break;
    case TENZZA_DTYPE_U16:
        static_cast<uint16_t *>(dst)[row] = static_cast<uint16_t>(bits);
        break;
    case TENZZA_DTYPE_U32:
        static_cast<uint32_t *>(dst)[row] = static_cast<uint32_t>(bits);
        break;
    case TENZZA_DTYPE_U64:
        static_cast<uint64_t *>(dst)[row] = bits;
        break;
    case TENZZA_DTYPE_F32:
        static_cast<float *>(dst)[row] =
            tenzza::runtime::prim::CanonicalOrderKeyToFloat(static_cast<uint32_t>(bits));
        break;
    case TENZZA_DTYPE_F64:
        static_cast<double *>(dst)[row] = tenzza::runtime::prim::CanonicalOrderKeyToDouble(bits);
        break;
    default:
        break;
    }
}

__host__ __device__ __forceinline__ void DecodeWinMinMaxStateU64(
    void *dst, int32_t dt, uint64_t row, const ValidState<uint64_t> &st) {
    if ((st.has_val & 2ULL) != 0ULL) {
        if (dt == TENZZA_DTYPE_F32) {
            static_cast<float *>(dst)[row] =
                tenzza::runtime::semantics::BitsToFloat(0x80000000u);
            return;
        }
        if (dt == TENZZA_DTYPE_F64) {
            static_cast<double *>(dst)[row] =
                tenzza::runtime::semantics::BitsToDouble(0x8000000000000000ULL);
            return;
        }
    }
    DecodeOrderU64(dst, dt, row, st.val);
}

__host__ __device__ __forceinline__ double LoadWinColAsDouble(const WinDeviceCol &col,
                                                              uint64_t row) {
    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) return static_cast<double>(static_cast<const float *>(col.data)[row]);
        if (col.dtype == TENZZA_DTYPE_F64) return static_cast<const double *>(col.data)[row];
        const int64_t sv = LoadNarrowSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_U8:  return static_cast<double>(static_cast<uint64_t>(sv) & 0xFFULL);
        case TENZZA_DTYPE_U16: return static_cast<double>(static_cast<uint64_t>(sv) & 0xFFFFULL);
        case TENZZA_DTYPE_U32: return static_cast<double>(static_cast<uint64_t>(sv) & 0xFFFFFFFFULL);
        case TENZZA_DTYPE_U64: return static_cast<double>(static_cast<uint64_t>(sv));
        default:           return static_cast<double>(sv);
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:   return static_cast<double>(static_cast<const int8_t *>(col.data)[row]);
    case TENZZA_DTYPE_I16:  return static_cast<double>(static_cast<const int16_t *>(col.data)[row]);
    case TENZZA_DTYPE_I32:  return static_cast<double>(static_cast<const int32_t *>(col.data)[row]);
    case TENZZA_DTYPE_I64:  return static_cast<double>(static_cast<const int64_t *>(col.data)[row]);
    case TENZZA_DTYPE_U8:   return static_cast<double>(static_cast<const uint8_t *>(col.data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<double>(static_cast<const uint16_t *>(col.data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<double>(static_cast<const uint32_t *>(col.data)[row]);
    case TENZZA_DTYPE_U64:  return static_cast<double>(static_cast<const uint64_t *>(col.data)[row]);
    case TENZZA_DTYPE_F32:  return static_cast<double>(static_cast<const float *>(col.data)[row]);
    case TENZZA_DTYPE_F64:  return static_cast<const double *>(col.data)[row];
    case TENZZA_DTYPE_I128: return I128ToDouble(static_cast<const TenzzaI128 *>(col.data)[row]);
    default:            return 0.0;
    }
}

__host__ __device__ __forceinline__ int64_t LoadWinFixedNarrowAsI64(const WinFixedColLight &col,
                                                                    uint64_t row) {
    if (col.fixed_width != 0u) {
        const int64_t sv = LoadNarrowSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_U8:   return static_cast<int64_t>(static_cast<uint64_t>(sv) & 0xFFULL);
        case TENZZA_DTYPE_U16:  return static_cast<int64_t>(static_cast<uint64_t>(sv) & 0xFFFFULL);
        case TENZZA_DTYPE_U32:  return static_cast<int64_t>(static_cast<uint64_t>(sv) & 0xFFFFFFFFULL);
        case TENZZA_DTYPE_BOOL: return (sv != 0LL) ? 1LL : 0LL;
        default:            return sv;
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:   return static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
    case TENZZA_DTYPE_I16:  return static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
    case TENZZA_DTYPE_I32:  return static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
    case TENZZA_DTYPE_U8:   return static_cast<int64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TENZZA_DTYPE_U16:  return static_cast<int64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TENZZA_DTYPE_U32:  return static_cast<int64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1LL : 0LL;
    default:            return 0LL;
    }
}

__host__ __device__ __forceinline__ TenzzaI128 LoadWinColAsI128(const WinDeviceCol &col,
                                                                 uint64_t row) {
    auto from_i64 = [](int64_t v) {
        return TenzzaI128{static_cast<uint64_t>(v), v < 0LL ? -1LL : 0LL};
    };
    if (col.fixed_width != 0u) {
        const int64_t sv = LoadNarrowSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_U8:   return TenzzaI128{static_cast<uint64_t>(sv) & 0xFFULL, 0LL};
        case TENZZA_DTYPE_U16:  return TenzzaI128{static_cast<uint64_t>(sv) & 0xFFFFULL, 0LL};
        case TENZZA_DTYPE_U32:  return TenzzaI128{static_cast<uint64_t>(sv) & 0xFFFFFFFFULL, 0LL};
        case TENZZA_DTYPE_U64:  return TenzzaI128{static_cast<uint64_t>(sv), 0LL};
        case TENZZA_DTYPE_BOOL: return TenzzaI128{(sv != 0LL) ? 1ULL : 0ULL, 0LL};
        default:            return from_i64(sv);
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8:   return from_i64(static_cast<const int8_t *>(col.data)[row]);
    case TENZZA_DTYPE_I16:  return from_i64(static_cast<const int16_t *>(col.data)[row]);
    case TENZZA_DTYPE_I32:  return from_i64(static_cast<const int32_t *>(col.data)[row]);
    case TENZZA_DTYPE_I64:  return from_i64(static_cast<const int64_t *>(col.data)[row]);
    case TENZZA_DTYPE_U8:   return TenzzaI128{static_cast<const uint8_t *>(col.data)[row], 0LL};
    case TENZZA_DTYPE_BOOL:
        return TenzzaI128{(static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL, 0LL};
    case TENZZA_DTYPE_U16:  return TenzzaI128{static_cast<const uint16_t *>(col.data)[row], 0LL};
    case TENZZA_DTYPE_U32:  return TenzzaI128{static_cast<const uint32_t *>(col.data)[row], 0LL};
    case TENZZA_DTYPE_U64:  return TenzzaI128{static_cast<const uint64_t *>(col.data)[row], 0LL};
    case TENZZA_DTYPE_I128: return static_cast<const TenzzaI128 *>(col.data)[row];
    default:            return TenzzaI128{0ULL, 0LL};
    }
}

__host__ __device__ __forceinline__ void WriteZeroFixed(void *dst, int32_t dt, uint64_t row) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[row] = 0u; break;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[row] = 0u; break;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:  static_cast<uint32_t *>(dst)[row] = 0u; break;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:  static_cast<uint64_t *>(dst)[row] = 0ULL; break;
    case TENZZA_DTYPE_I128: static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{0ULL, 0LL}; break;
    default:            break;
    }
}

__host__ __device__ __forceinline__ void WriteIntValue(void *dst, int32_t dt, uint64_t row,
                                                       uint64_t v) {
    switch (dt) {
    case TENZZA_DTYPE_I64: static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(v); break;
    case TENZZA_DTYPE_U64: static_cast<uint64_t *>(dst)[row] = v; break;
    case TENZZA_DTYPE_I32: static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(v); break;
    case TENZZA_DTYPE_U32: static_cast<uint32_t *>(dst)[row] = static_cast<uint32_t>(v); break;
    default:           break;
    }
}

__host__ __device__ __forceinline__ void CopyWinColFixedElem(const WinDeviceCol &src, void *dst,
                                                             uint64_t sr, uint64_t dr) {
    const int32_t dt = src.dtype;
    if (src.fixed_width != 0u) {
        if (dt == TENZZA_DTYPE_F32) {
            static_cast<uint32_t *>(dst)[dr] = static_cast<const uint32_t *>(src.data)[sr];
            return;
        }
        if (dt == TENZZA_DTYPE_F64) {
            static_cast<uint64_t *>(dst)[dr] = static_cast<const uint64_t *>(src.data)[sr];
            return;
        }
        const int64_t sv = LoadNarrowSignedI64(src.data, src.fixed_width, sr);
        switch (dt) {
        case TENZZA_DTYPE_I8:   static_cast<int8_t *>(dst)[dr] = static_cast<int8_t>(sv); break;
        case TENZZA_DTYPE_I16:  static_cast<int16_t *>(dst)[dr] = static_cast<int16_t>(sv); break;
        case TENZZA_DTYPE_I32:  static_cast<int32_t *>(dst)[dr] = static_cast<int32_t>(sv); break;
        case TENZZA_DTYPE_I64:  static_cast<int64_t *>(dst)[dr] = sv; break;
        case TENZZA_DTYPE_U8:   static_cast<uint8_t *>(dst)[dr] = static_cast<uint8_t>(sv); break;
        case TENZZA_DTYPE_U16:  static_cast<uint16_t *>(dst)[dr] = static_cast<uint16_t>(sv); break;
        case TENZZA_DTYPE_U32:  static_cast<uint32_t *>(dst)[dr] = static_cast<uint32_t>(sv); break;
        case TENZZA_DTYPE_U64:  static_cast<uint64_t *>(dst)[dr] = static_cast<uint64_t>(sv); break;
        case TENZZA_DTYPE_BOOL: static_cast<uint8_t *>(dst)[dr] = (sv != 0LL) ? 1u : 0u; break;
        default:            break;
        }
        return;
    }
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
        static_cast<uint8_t *>(dst)[dr] = static_cast<const uint8_t *>(src.data)[sr];
        break;
    case TENZZA_DTYPE_BOOL:
        static_cast<uint8_t *>(dst)[dr] =
            (static_cast<const uint8_t *>(src.data)[sr] != 0u) ? 1u : 0u;
        break;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        static_cast<uint16_t *>(dst)[dr] = static_cast<const uint16_t *>(src.data)[sr];
        break;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        static_cast<uint32_t *>(dst)[dr] = static_cast<const uint32_t *>(src.data)[sr];
        break;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        static_cast<uint64_t *>(dst)[dr] = static_cast<const uint64_t *>(src.data)[sr];
        break;
    case TENZZA_DTYPE_I128:
        static_cast<TenzzaI128 *>(dst)[dr] = static_cast<const TenzzaI128 *>(src.data)[sr];
        break;
    default:
        break;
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
    case TENZZA_DTYPE_F32:
        static_cast<float *>(dst)[row] = tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(u));
        break;
    case TENZZA_DTYPE_F64:
        static_cast<double *>(dst)[row] = tenzza::runtime::semantics::BitsToDouble(u);
        break;
    case TENZZA_DTYPE_I128:
        static_cast<TenzzaI128 *>(dst)[row] = TenzzaI128{u, def_bits < 0LL ? -1LL : 0LL};
        break;
    default:
        break;
    }
}

inline __host__ __device__ __noinline__ int CompareWinVarcharPair(
    const WinDeviceCol &ca, uint32_t ra, const WinDeviceCol &cb, uint32_t rb, bool descending,
    bool nulls_last) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const uint64_t *sym_a = nullptr;
    const uint64_t *sym_b = nullptr;
    const uint8_t *slen_a = nullptr;
    const uint8_t *slen_b = nullptr;
    const auto sa = ReadVarcharWinRowDev(ca, ra, sym_a, slen_a);
    const auto sb = ReadVarcharWinRowDev(cb, rb, sym_b, slen_b);
    const bool va = (sa.is_null == 0u);
    const bool vb = (sb.is_null == 0u);
    if (!va && !vb) return 0;
    if (va != vb) return nulls_last ? (va ? -1 : 1) : (va ? 1 : -1);
    const int cmp = tenzza::tl::FsstCompareRow(sa, sym_a, slen_a, sb, sym_b, slen_b);
    return descending ? -cmp : cmp;
#else
    (void)ca;
    (void)ra;
    (void)cb;
    (void)rb;
    (void)descending;
    (void)nulls_last;
    return 0;
#endif
}

// Canonical DuckDB 1.3.0 total-order compare: NULL==NULL, NaN==NaN, NaN>+Inf, -0.0==+0.0.
__host__ __device__ inline int CompareWinColPair(const WinDeviceCol &ca, uint32_t ra,
                                                 const WinDeviceCol &cb, uint32_t rb,
                                                 bool descending, bool nulls_last) {
    if (ca.dtype == TENZZA_DTYPE_VARCHAR) {
        return CompareWinVarcharPair(ca, ra, cb, rb, descending, nulls_last);
    }

    const bool va = WinColRowValid(ca, ra);
    const bool vb = WinColRowValid(cb, rb);
    if (!va && !vb) return 0;
    if (va != vb) return nulls_last ? (va ? -1 : 1) : (va ? 1 : -1);

    int cmp = 0;
    if (ca.dtype == TENZZA_DTYPE_I128) {
        cmp = CompareI128Vals(static_cast<const TenzzaI128 *>(ca.data)[ra],
                              static_cast<const TenzzaI128 *>(cb.data)[rb]);
    } else {
        const uint64_t ka = EncodeWinColOrderU64(ca, ra);
        const uint64_t kb = EncodeWinColOrderU64(cb, rb);
        cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
    }
    return descending ? -cmp : cmp;
}

// ---------------------------------------------------------------------------
// Functors (in named namespace to avoid internal-linkage template warnings)
// ---------------------------------------------------------------------------

struct WinRowCompare {
    const WinDeviceCol *cols;
    const uint32_t *flags;
    uint32_t num_keys;

    __host__ __device__ __noinline__ bool Compare(uint32_t a, uint32_t b) const {
        for (uint32_t k = 0u; k < num_keys; ++k) {
            const uint32_t fl = flags[k];
            const int c = CompareWinColPair(cols[k], a, cols[k], b,
                                            (fl & TENZZA_ORDER_DESC) != 0u,
                                            (fl & TENZZA_ORDER_NULLS_LAST) != 0u);
            if (c != 0) return c < 0;
        }
        return a < b;
    }

    __host__ __device__ inline bool operator()(uint32_t a, uint32_t b) const {
        return Compare(a, b);
    }
};

struct WinVarcharTieItem {
    uint32_t run_id;
    uint32_t orig_pos;
    uint32_t row_id;
};

struct WinVarcharTieCompare {
    WinDeviceCol col;
    uint8_t descending;
    uint8_t nulls_last;
    uint8_t _pad[2];

    __host__ __device__ __noinline__ bool Compare(const WinVarcharTieItem &a,
                                                  const WinVarcharTieItem &b) const {
        if (a.run_id != b.run_id) return a.run_id < b.run_id;
        const int c = CompareWinVarcharPair(col, a.row_id, col, b.row_id, descending != 0u,
                                            nulls_last != 0u);
        if (c != 0) return c < 0;
        return a.orig_pos < b.orig_pos;
    }

    __host__ __device__ inline bool operator()(const WinVarcharTieItem &a,
                                               const WinVarcharTieItem &b) const {
        return Compare(a, b);
    }
};

// Order-preserving 7-byte big-endian + length-tag (1..9) encoding for binary-collated VARCHAR.
// When byte_off == 0: NULLS_FIRST -> 0x0, NULLS_LAST -> 0xFFFFFFFFFFFFFFFFULL; non-null codes lie
// strictly in [0x01 .. 0xFFFFFFFFFFFFFF09ULL] (ASC) or [0xF6 .. 0xFFFFFFFFFFFFFFFEULL] (DESC).
// Two non-null strings with equal code can differ ONLY when decoded remaining length >= 8 (tag 9).
__device__ __forceinline__ uint64_t EncodeWinVarcharSlice64(const WinDeviceCol &col, uint64_t row,
                                                            uint32_t byte_off, bool descending,
                                                            bool nulls_last) {
    const uint64_t *sym = nullptr;
    const uint8_t *slen = nullptr;
    const VarcharNativeRowSpan sp = ReadVarcharWinRowDev(col, row, sym, slen);
    if (sp.is_null != 0u) {
        return nulls_last ? 0xFFFFFFFFFFFFFFFFULL : 0x0000000000000000ULL;
    }
    uint64_t pref = 0ULL;
    uint32_t out_len = 0u;
    if (!sp.is_fsst) {
        const uint32_t rem = (sp.len > byte_off) ? (sp.len - byte_off) : 0u;
        const uint32_t take = (rem < 7u) ? rem : 7u;
        for (uint32_t j = 0u; j < take; ++j) {
            pref |= static_cast<uint64_t>(sp.ptr[byte_off + j]) << (56u - (j << 3u));
        }
        out_len = (rem < 8u) ? rem : 8u;
    } else {
        uint32_t i = 0u;
        uint32_t decoded = 0u;
        const uint32_t target = byte_off + 8u;
        while (i < sp.len && decoded < target) {
            const uint8_t c = sp.ptr[i];
            if (c == 255u) {
                if (i + 1u < sp.len) {
                    if (decoded >= byte_off && decoded < byte_off + 7u) {
                        pref |= static_cast<uint64_t>(sp.ptr[i + 1u])
                                << (56u - ((decoded - byte_off) << 3u));
                    }
                    ++decoded;
                }
                i += 2u;
            } else {
                uint64_t w = sym[c];
                const uint32_t L = static_cast<uint32_t>(slen[c]);
                for (uint32_t k = 0u; k < L && decoded < target; ++k) {
                    if (decoded >= byte_off && decoded < byte_off + 7u) {
                        pref |= static_cast<uint64_t>(w & 0xFFULL)
                                << (56u - ((decoded - byte_off) << 3u));
                    }
                    w >>= 8u;
                    ++decoded;
                }
                i += 1u;
            }
        }
        out_len = (decoded > byte_off) ? (decoded - byte_off) : 0u;
    }
    const uint64_t asc_code = pref | static_cast<uint64_t>(out_len + 1u);
    return descending ? ~asc_code : asc_code;
}

__device__ __forceinline__ bool HasLongVarcharSliceTag(uint64_t code, bool descending) {
    if (code == 0x0000000000000000ULL || code == 0xFFFFFFFFFFFFFFFFULL) return false;
    const uint64_t asc = descending ? ~code : code;
    return (asc & 0xFFULL) == 9ULL;
}

struct PlusU64Op {
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t a, uint64_t b) const {
        return a + b;
    }
};

struct PlusI64Op {
    __host__ __device__ __forceinline__ int64_t operator()(int64_t a, int64_t b) const {
        return a + b;
    }
};

struct PlusI64SumValidOp {
    __host__ __device__ __forceinline__ I64SumValidState operator()(
        const I64SumValidState &a, const I64SumValidState &b) const {
        return I64SumValidState{a.sum + b.sum, a.has_val | b.has_val};
    }
};

struct PlusI128SumOp {
    __host__ __device__ __forceinline__ I128SumState operator()(const I128SumState &a,
                                                                const I128SumState &b) const {
        const auto sum = AddI128Vals(a.sum, b.sum);
        int64_t wraps = a.wraps + b.wraps;
        if ((a.sum.hi < 0) == (b.sum.hi < 0) && (sum.hi < 0) != (a.sum.hi < 0))
            wraps += a.sum.hi < 0 ? -1 : 1;
        return I128SumState{sum, wraps, a.count + b.count, a.large + b.large};
    }
};

__device__ __forceinline__ I128SumState Difference(const I128SumState &a, const I128SumState &b) {
    const auto sum = SubI128Vals(a.sum, b.sum);
    int64_t wraps = a.wraps - b.wraps;
    if ((a.sum.hi < 0) != (b.sum.hi < 0) && (sum.hi < 0) != (a.sum.hi < 0))
        wraps += a.sum.hi < 0 ? -1 : 1;
    return I128SumState{sum, wraps, a.count - b.count, a.large - b.large};
}

struct PlusFloatSumOp {
    __host__ __device__ __forceinline__ FloatSumState operator()(const FloatSumState &a,
                                                                 const FloatSumState &b) const {
        // TwoSum retains low-order contributions when a much larger value
        // precedes both endpoints and later drops out of a moving frame.
        const double sum = a.finite_sum + b.finite_sum;
        const double b_hi = sum - a.finite_sum;
        const double error = (a.finite_sum - (sum - b_hi)) + (b.finite_sum - b_hi);
        return FloatSumState{sum,
                             a.cnt_valid + b.cnt_valid,
                             a.cnt_nan + b.cnt_nan,
                             a.cnt_pinf + b.cnt_pinf,
                             a.cnt_ninf + b.cnt_ninf,
                             (a.correction + b.correction) + error};
    }
};

struct MinU64ValidOp {
    __device__ __forceinline__ ValidState<uint64_t> operator()(
        const ValidState<uint64_t> &a, const ValidState<uint64_t> &b) const {
        if (a.has_val == 0ULL) return b;
        if (b.has_val == 0ULL) return a;
        return (a.val <= b.val) ? a : b;
    }
};

struct MaxU64ValidOp {
    __device__ __forceinline__ ValidState<uint64_t> operator()(
        const ValidState<uint64_t> &a, const ValidState<uint64_t> &b) const {
        if (a.has_val == 0ULL) return b;
        if (b.has_val == 0ULL) return a;
        return (a.val >= b.val) ? a : b;
    }
};

struct MinI128ValidOp {
    __device__ __forceinline__ ValidState<TenzzaI128> operator()(
        const ValidState<TenzzaI128> &a, const ValidState<TenzzaI128> &b) const {
        if (a.has_val == 0ULL) return b;
        if (b.has_val == 0ULL) return a;
        return ValidState<TenzzaI128>{
            (CompareI128Vals(a.val, b.val) <= 0) ? a.val : b.val, 1ULL};
    }
};

struct MaxI128ValidOp {
    __device__ __forceinline__ ValidState<TenzzaI128> operator()(
        const ValidState<TenzzaI128> &a, const ValidState<TenzzaI128> &b) const {
        if (a.has_val == 0ULL) return b;
        if (b.has_val == 0ULL) return a;
        return ValidState<TenzzaI128>{
            (CompareI128Vals(a.val, b.val) >= 0) ? a.val : b.val, 1ULL};
    }
};

struct RowExtremumOp {
    WinDeviceCol col;
    uint8_t is_max;
    uint8_t _pad[3];

    __device__ __forceinline__ uint32_t operator()(uint32_t a, uint32_t b) const {
        if (a == kNullRowSentinel) return b;
        if (b == kNullRowSentinel) return a;
        if (a == b) return a;
        const int cmp = CompareWinColPair(col, a, col, b, false, false);
        if (is_max != 0u) {
            return (cmp >= 0) ? a : b;
        }
        return (cmp <= 0) ? a : b;
    }
};

// ---------------------------------------------------------------------------
// Device Helpers: Bitmask, Frame Bounds, & O(1) 2-Level RMQ
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ uint64_t WordTailMask(uint64_t w, uint64_t nw, uint64_t n) {
    if (w + 1ULL < nw) return ~0ULL;
    const uint64_t rem = n & 63ULL;
    return (rem == 0ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__device__ __forceinline__ uint32_t FloorLog2U32(uint32_t x) {
    return 31u - static_cast<uint32_t>(__clz(static_cast<int>(x)));
}

__device__ __forceinline__ int64_t EvalOneBound(int32_t kind, int64_t offset, int64_t pos,
                                                int64_t part_lo, int64_t part_hi) {
    switch (kind) {
    case TENZZA_WIN_BOUND_UNBOUNDED_PRECEDING:
        return part_lo;
    case TENZZA_WIN_BOUND_PRECEDING:
        return pos - offset;
    case TENZZA_WIN_BOUND_CURRENT_ROW:
        return pos;
    case TENZZA_WIN_BOUND_FOLLOWING: {
        const int64_t max_add = kI64Max - pos;
        return (offset > max_add) ? kI64Max : (pos + offset);
    }
    case TENZZA_WIN_BOUND_UNBOUNDED_FOLLOWING:
        return part_hi;
    default:
        return part_hi + 1LL;
    }
}

__device__ __forceinline__ bool ComputeFrameBounds(
    int32_t frame_kind, TenzzaWindowBoundedFrameSpec bounds, uint64_t pos,
    const uint32_t *part_id, const uint32_t *part_starts,
    const uint32_t *peer_id, const uint32_t *peer_starts,
    uint64_t &part_lo_out, uint64_t &lo_out, uint64_t &hi_out) {
    const uint32_t p = part_id[pos];
    const int64_t part_lo = static_cast<int64_t>(part_starts[p]);
    const int64_t part_hi = static_cast<int64_t>(part_starts[p + 1u]) - 1LL;
    part_lo_out = static_cast<uint64_t>(part_lo);
    if (frame_kind == TENZZA_WIN_FRAME_FULL_PARTITION) {
        lo_out = static_cast<uint64_t>(part_lo);
        hi_out = static_cast<uint64_t>(part_hi);
        return true;
    }
    if (frame_kind == TENZZA_WIN_FRAME_ROWS_UNBOUNDED_TO_CURRENT) {
        lo_out = static_cast<uint64_t>(part_lo);
        hi_out = pos;
        return true;
    }
    if (frame_kind == TENZZA_WIN_FRAME_RANGE_UNBOUNDED_TO_CURRENT) {
        const uint32_t g = peer_id[pos];
        lo_out = static_cast<uint64_t>(part_lo);
        hi_out =
            static_cast<uint64_t>(peer_starts[g + 1u]) - 1ULL;
        return true;
    }
    const int64_t pos_i64 = static_cast<int64_t>(pos);
    const int64_t raw_lo =
        EvalOneBound(bounds.start_kind, bounds.start_offset, pos_i64, part_lo, part_hi);
    const int64_t raw_hi =
        EvalOneBound(bounds.end_kind, bounds.end_offset, pos_i64, part_lo, part_hi);
    const int64_t lo = (raw_lo > part_lo) ? raw_lo : part_lo;
    const int64_t hi = (raw_hi < part_hi) ? raw_hi : part_hi;
    if (lo > hi) {
        lo_out = 0ULL;
        hi_out = 0ULL;
        return false;
    }
    lo_out = static_cast<uint64_t>(lo);
    hi_out = static_cast<uint64_t>(hi);
    return true;
}

template <typename StateT, typename CombineOp>
__device__ __forceinline__ StateT QueryRmqRange(
    uint64_t lo, uint64_t hi, const StateT *vals, const StateT *blk_pref, const StateT *blk_suff,
    const StateT *st, uint64_t num_blocks, CombineOp combine) {
    const uint64_t b_lo = lo >> kRmqBlockShift;
    const uint64_t b_hi = hi >> kRmqBlockShift;
    if (b_lo == b_hi) {
        StateT acc = vals[lo];
        for (uint64_t i = lo + 1ULL; i <= hi; ++i) {
            acc = combine(acc, vals[i]);
        }
        return acc;
    }
    StateT acc = blk_suff[lo];
    if (b_lo + 1ULL < b_hi) {
        const uint64_t m_lo = b_lo + 1ULL;
        const uint64_t m_hi = b_hi - 1ULL;
        const uint32_t m_len = static_cast<uint32_t>(m_hi - m_lo + 1ULL);
        const uint32_t k = FloorLog2U32(m_len);
        const uint64_t step = 1ULL << k;
        const StateT *lvl = st + static_cast<uint64_t>(k) * num_blocks;
        StateT mid = lvl[m_lo];
        if (m_len > step) {
            mid = combine(mid, lvl[m_hi - step + 1ULL]);
        }
        acc = combine(acc, mid);
    }
    acc = combine(acc, blk_pref[hi]);
    return acc;
}

// Generic DuckDB 1.3.0 WindowSegmentTree (TREE_FANOUT = 16) order-insensitive traversal:
// visits aligned 16^k upper-level blocks bottom-up (left partial then right partial at each
// level) BEFORE ragged leaves (optional injected cur_row for EXCLUDE TIES, then left fringe,
// then right fringe). query_range(a, b) evaluates half-open [a, b) in global sorted index space.
// `tree_base_offset` is the partition's start index within its DuckDB 1.3.0 WindowHashGroup.
template <typename StateT, typename QueryRangeFn, typename CombineOp>
__device__ inline StateT SelectFrameExtremum(
    uint64_t part_begin, uint64_t frame_begin, uint64_t frame_end, StateT identity,
    QueryRangeFn query_range, CombineOp combine,
    bool inject_cur_leaf = false, uint64_t cur_row = 0ULL,
    uint64_t tree_base_offset = 0ULL) {
    StateT winner = identity;
    if (frame_begin >= frame_end) {
        if (inject_cur_leaf) {
            winner = combine(winner, query_range(cur_row, cur_row + 1ULL));
        }
        return winner;
    }
    auto visit = [&](uint64_t a, uint64_t b) {
        if (a < b) {
            winner = combine(
                winner,
                query_range(part_begin + (a - tree_base_offset),
                            part_begin + (b - tree_base_offset)));
        }
    };
    const uint64_t b0 = tree_base_offset + (frame_begin - part_begin);
    const uint64_t e0 = tree_base_offset + (frame_end - part_begin);
    const uint64_t left =
        ((b0 + kWindowSegTreeFanout - 1ULL) / kWindowSegTreeFanout) * kWindowSegTreeFanout;
    const uint64_t right = (e0 / kWindowSegTreeFanout) * kWindowSegTreeFanout;
    if (left >= right) {
        if (inject_cur_leaf) {
            winner = combine(winner, query_range(cur_row, cur_row + 1ULL));
        }
        visit(b0, e0);
        return winner;
    }
    uint64_t a = left;
    uint64_t b = right;
    for (uint64_t span = kWindowSegTreeFanout * kWindowSegTreeFanout; a < b;
         span *= kWindowSegTreeFanout) {
        if (a / span == b / span) {
            visit(a, b);
            break;
        }
        const uint64_t l = ((a + span - 1ULL) / span) * span;
        const uint64_t r = (b / span) * span;
        visit(a, l);
        visit(r, b);
        a = l;
        b = r;
    }
    if (inject_cur_leaf) {
        winner = combine(winner, query_range(cur_row, cur_row + 1ULL));
    }
    visit(b0, left);
    visit(right, e0);
    return winner;
}

// ---------------------------------------------------------------------------
// DuckDB 1.3.0 WindowHashGroup Per-Partition Segment-Tree Base Offset Helper
// Matches PartitionGlobalSinkState::ResizeGroupingData (radix_bits 4..10,
// shift = 48 - radix_bits) + VectorOperations::Hash / CombineHash + sorted
// partition layout within each hash bin. O(num_parts) on GPU.
// ---------------------------------------------------------------------------
namespace detail {

constexpr uint64_t kDuckDbNullHashConst = 0xbf58476d1ce4e5b9ULL;

inline bool HipFailTreeOff(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline size_t AlignUpTreeOff(size_t n) {
    return (n + kScratchAlign - 1u) & ~(kScratchAlign - 1u);
}

inline uint32_t GridBlocksTreeOff(uint64_t items) {
    if (items == 0ULL) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1ULL) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

__device__ __forceinline__ uint64_t DuckDbMurmur64Dev(uint64_t x) {
    x ^= x >> 32u;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32u;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32u;
    return x;
}

__device__ __forceinline__ uint64_t DuckDbCombineHashDev(uint64_t a, uint64_t b) {
    a ^= a >> 32u;
    a *= 0xd6e8feb86659fd93ULL;
    return a ^ b;
}

__device__ __forceinline__ uint64_t HashWinColRowDuckDbDev(const WinDeviceCol &col, uint64_t row) {
    if (col.dtype == TENZZA_DTYPE_VARCHAR) {
        const uint64_t *sym = nullptr;
        const uint8_t *slen = nullptr;
        const VarcharNativeRowSpan sp = ReadVarcharWinRowDev(col, row, sym, slen);
        if (sp.is_null != 0u) return kDuckDbNullHashConst;
        if (!sp.is_fsst) {
            const uint64_t len = static_cast<uint64_t>(sp.len);
            uint64_t h = 0xe17a1465ULL ^ (len * 0xc6a4a7935bd1e995ULL);
            uint32_t pos = 0u;
            for (; pos + 8u <= sp.len; pos += 8u) {
                uint64_t w = 0ULL;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    w |= static_cast<uint64_t>(sp.ptr[pos + k]) << (k << 3u);
                }
                h ^= w;
                h *= 0xd6e8feb86659fd93ULL;
            }
            const uint32_t rem = sp.len - pos;
            if (rem > 0u) {
                uint64_t hr = 0ULL;
                for (uint32_t k = 0u; k < rem; ++k) {
                    hr |= static_cast<uint64_t>(sp.ptr[pos + k]) << (k << 3u);
                }
                h ^= hr;
                h *= 0xd6e8feb86659fd93ULL;
            }
            return DuckDbMurmur64Dev(h);
        }
        const uint64_t len =
            static_cast<uint64_t>(tenzza::storage::internal::VNativeRowDecodedLenDev(sp, slen));
        uint64_t h = 0xe17a1465ULL ^ (len * 0xc6a4a7935bd1e995ULL);
        uint64_t acc = 0ULL;
        uint32_t shift = 0u;
        for (uint32_t i = 0u; i < sp.len; ) {
            const uint8_t c = sp.ptr[i];
            if (c == 255u) {
                if (i + 1u < sp.len) {
                    acc |= static_cast<uint64_t>(sp.ptr[i + 1u]) << shift;
                    shift += 8u;
                    if (shift == 64u) {
                        h ^= acc;
                        h *= 0xd6e8feb86659fd93ULL;
                        acc = 0ULL;
                        shift = 0u;
                    }
                }
                i += 2u;
            } else {
                uint64_t w = sym[c];
                const uint32_t L = static_cast<uint32_t>(slen[c]);
                for (uint32_t k = 0u; k < L; ++k) {
                    acc |= (w & 0xFFULL) << shift;
                    w >>= 8u;
                    shift += 8u;
                    if (shift == 64u) {
                        h ^= acc;
                        h *= 0xd6e8feb86659fd93ULL;
                        acc = 0ULL;
                        shift = 0u;
                    }
                }
                i += 1u;
            }
        }
        if (shift > 0u) {
            h ^= acc;
            h *= 0xd6e8feb86659fd93ULL;
        }
        return DuckDbMurmur64Dev(h);
    }
    if (!WinColRowValid(col, row)) return kDuckDbNullHashConst;
    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) {
            uint32_t bits = static_cast<const uint32_t *>(col.data)[row];
            if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
            else if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u)
                bits = 0x7FC00000u;
            return DuckDbMurmur64Dev(static_cast<uint64_t>(bits));
        }
        if (col.dtype == TENZZA_DTYPE_F64) {
            uint64_t bits = static_cast<const uint64_t *>(col.data)[row];
            if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) bits = 0ULL;
            else if ((bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
                     (bits & 0x000FFFFFFFFFFFFFULL) != 0ULL)
                bits = 0x7FF8000000000000ULL;
            return DuckDbMurmur64Dev(bits);
        }
        const int64_t sv = LoadNarrowSignedI64(col.data, col.fixed_width, row);
        switch (col.dtype) {
        case TENZZA_DTYPE_BOOL:
            return DuckDbMurmur64Dev(sv != 0LL ? 1ULL : 0ULL);
        case TENZZA_DTYPE_I8:
            return DuckDbMurmur64Dev(
                static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int8_t>(sv))));
        case TENZZA_DTYPE_I16:
            return DuckDbMurmur64Dev(
                static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int16_t>(sv))));
        case TENZZA_DTYPE_I32:
            return DuckDbMurmur64Dev(
                static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(sv))));
        case TENZZA_DTYPE_I64:
            return DuckDbMurmur64Dev(static_cast<uint64_t>(sv));
        case TENZZA_DTYPE_U8:
            return DuckDbMurmur64Dev(static_cast<uint64_t>(sv) & 0xFFULL);
        case TENZZA_DTYPE_U16:
            return DuckDbMurmur64Dev(static_cast<uint64_t>(sv) & 0xFFFFULL);
        case TENZZA_DTYPE_U32:
            return DuckDbMurmur64Dev(static_cast<uint64_t>(sv) & 0xFFFFFFFFULL);
        case TENZZA_DTYPE_U64:
            return DuckDbMurmur64Dev(static_cast<uint64_t>(sv));
        default:
            return kDuckDbNullHashConst;
        }
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_BOOL:
        return DuckDbMurmur64Dev((static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL);
    case TENZZA_DTYPE_I8:
        return DuckDbMurmur64Dev(
            static_cast<uint64_t>(static_cast<uint32_t>(static_cast<const int8_t *>(col.data)[row])));
    case TENZZA_DTYPE_I16:
        return DuckDbMurmur64Dev(
            static_cast<uint64_t>(static_cast<uint32_t>(static_cast<const int16_t *>(col.data)[row])));
    case TENZZA_DTYPE_I32:
        return DuckDbMurmur64Dev(
            static_cast<uint64_t>(static_cast<uint32_t>(static_cast<const int32_t *>(col.data)[row])));
    case TENZZA_DTYPE_I64:
        return DuckDbMurmur64Dev(static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]));
    case TENZZA_DTYPE_U8:
        return DuckDbMurmur64Dev(static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]));
    case TENZZA_DTYPE_U16:
        return DuckDbMurmur64Dev(static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]));
    case TENZZA_DTYPE_U32:
        return DuckDbMurmur64Dev(static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]));
    case TENZZA_DTYPE_U64:
        return DuckDbMurmur64Dev(static_cast<const uint64_t *>(col.data)[row]);
    case TENZZA_DTYPE_F32: {
        uint32_t bits = static_cast<const uint32_t *>(col.data)[row];
        if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
        else if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u)
            bits = 0x7FC00000u;
        return DuckDbMurmur64Dev(static_cast<uint64_t>(bits));
    }
    case TENZZA_DTYPE_F64: {
        uint64_t bits = static_cast<const uint64_t *>(col.data)[row];
        if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) bits = 0ULL;
        else if ((bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL &&
                 (bits & 0x000FFFFFFFFFFFFFULL) != 0ULL)
            bits = 0x7FF8000000000000ULL;
        return DuckDbMurmur64Dev(bits);
    }
    case TENZZA_DTYPE_I128: {
        const TenzzaI128 v = static_cast<const TenzzaI128 *>(col.data)[row];
        return DuckDbMurmur64Dev(v.lo) ^ DuckDbMurmur64Dev(static_cast<uint64_t>(v.hi));
    }
    default:
        return kDuckDbNullHashConst;
    }
}

template <int = 0>
__global__ void ComputePartHashBinsKernel(const WinDeviceCol *d_keys, uint32_t num_part_keys,
                                          const uint32_t *rows, const uint32_t *part_starts,
                                          uint64_t num_parts, uint32_t shift, uint32_t mask,
                                          uint32_t *bins_out, uint32_t *pids_out) {
    TENZZA_WIN_GRID_STRIDE(p, num_parts) {
        const uint32_t r = rows[part_starts[p]];
        uint64_t h = HashWinColRowDuckDbDev(d_keys[0], r);
        for (uint32_t k = 1u; k < num_part_keys; ++k) {
            h = DuckDbCombineHashDev(h, HashWinColRowDuckDbDev(d_keys[k], r));
        }
        bins_out[p] = static_cast<uint32_t>((h >> shift) & static_cast<uint64_t>(mask));
        pids_out[p] = static_cast<uint32_t>(p);
    }
}

template <int = 0>
__global__ void GatherPartLensAndBinFirstKernel(const uint32_t *bins_sorted,
                                                const uint32_t *pids_sorted,
                                                const uint32_t *part_starts, uint64_t num_parts,
                                                uint32_t *lens_sorted, uint32_t *bin_first) {
    TENZZA_WIN_GRID_STRIDE(i, num_parts) {
        const uint32_t orig_p = pids_sorted[i];
        lens_sorted[i] = part_starts[orig_p + 1u] - part_starts[orig_p];
        if (i == 0ULL || bins_sorted[i] != bins_sorted[i - 1ULL]) {
            bin_first[bins_sorted[i]] = static_cast<uint32_t>(i);
        }
    }
}

template <int = 0>
__global__ void ScatterPartTreeOffsetsKernel(const uint32_t *bins_sorted,
                                             const uint32_t *pids_sorted, const uint32_t *pref,
                                             const uint32_t *bin_first, uint64_t num_parts,
                                             uint32_t *part_tree_offsets_out) {
    TENZZA_WIN_GRID_STRIDE(i, num_parts) {
        const uint32_t orig_p = pids_sorted[i];
        const uint32_t first_i = bin_first[bins_sorted[i]];
        part_tree_offsets_out[orig_p] = pref[i] - pref[first_i];
    }
}

} // namespace detail

inline int32_t ComputeDuckDbPartTreeOffsetsHost(
    const WinDeviceCol *d_keys, uint32_t num_part_keys, const uint32_t *rows,
    const uint32_t *parts, const uint32_t *part_starts, uint64_t n,
    tenzza::runtime::StreamScopedDeviceBuf &out_buf, hipStream_t stream, int32_t device_id) {
    out_buf.Reset();
    if (num_part_keys == 0u || d_keys == nullptr || rows == nullptr || parts == nullptr ||
        part_starts == nullptr || n == 0ULL) {
        return TENZZA_WIN_OK;
    }
    uint32_t last_part = 0u;
    if (detail::HipFailTreeOff(hipMemcpyAsync(&last_part, parts + (n - 1ULL), sizeof(uint32_t),
                                              hipMemcpyDeviceToHost, stream)) ||
        detail::HipFailTreeOff(hipStreamSynchronize(stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    const uint64_t num_parts = static_cast<uint64_t>(last_part) + 1ULL;
    if (num_parts <= 1ULL) {
        return TENZZA_WIN_OK;
    }
    uint32_t radix_bits = 4u;
    while (radix_bits < 10u && (n / (1ULL << radix_bits)) > 122880ULL) {
        ++radix_bits;
    }
    const uint32_t num_bins = 1u << radix_bits;
    const uint32_t shift = 48u - radix_bits;
    const uint32_t mask = num_bins - 1u;

    size_t sort_temp = 0u;
    size_t scan_temp = 0u;
    if (detail::HipFailTreeOff(tenzza::runtime::prim::RadixSortPairsBits(
            nullptr, sort_temp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(num_parts), false, radix_bits,
            stream)) ||
        detail::HipFailTreeOff(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_temp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(num_parts), stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }
    const size_t cub_bytes = detail::AlignUpTreeOff(std::max(sort_temp, scan_temp) + kScratchAlign);
    const size_t arr_bytes = detail::AlignUpTreeOff(static_cast<size_t>(num_parts) * sizeof(uint32_t));
    const size_t bin_bytes = detail::AlignUpTreeOff(static_cast<size_t>(num_bins) * sizeof(uint32_t));
    const size_t tmp_total = 6u * arr_bytes + bin_bytes + cub_bytes;

    tenzza::runtime::StreamScopedDeviceBuf res_buf(device_id, stream);
    if (!res_buf.Alloc(static_cast<uint64_t>(num_parts) * sizeof(uint32_t), device_id, stream)) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }
    tenzza::runtime::StreamScopedDeviceBuf tmp_buf(device_id, stream);
    if (!tmp_buf.Alloc(static_cast<uint64_t>(tmp_total), device_id, stream)) {
        return TENZZA_WIN_ERR_DEVICE_ALLOC;
    }

    auto *base = tmp_buf.As<uint8_t>();
    auto *d_bins_in = reinterpret_cast<uint32_t *>(base + 0u * arr_bytes);
    auto *d_bins_out = reinterpret_cast<uint32_t *>(base + 1u * arr_bytes);
    auto *d_pids_in = reinterpret_cast<uint32_t *>(base + 2u * arr_bytes);
    auto *d_pids_out = reinterpret_cast<uint32_t *>(base + 3u * arr_bytes);
    auto *d_lens_sorted = reinterpret_cast<uint32_t *>(base + 4u * arr_bytes);
    auto *d_pref = reinterpret_cast<uint32_t *>(base + 5u * arr_bytes);
    auto *d_bin_first = reinterpret_cast<uint32_t *>(base + 6u * arr_bytes);
    void *d_cub_temp = base + 6u * arr_bytes + bin_bytes;

    const uint32_t grid_p = detail::GridBlocksTreeOff(num_parts);
    detail::ComputePartHashBinsKernel<0><<<grid_p, kBlockThreads, 0, stream>>>(
        d_keys, num_part_keys, rows, part_starts, num_parts, shift, mask, d_bins_in, d_pids_in);
    if (detail::HipFailTreeOff(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    size_t sort_avail = cub_bytes;
    if (detail::HipFailTreeOff(tenzza::runtime::prim::RadixSortPairsBits(
            d_cub_temp, sort_avail, d_bins_in, d_bins_out, d_pids_in, d_pids_out,
            static_cast<size_t>(num_parts), false, radix_bits, stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }

    detail::GatherPartLensAndBinFirstKernel<0><<<grid_p, kBlockThreads, 0, stream>>>(
        d_bins_out, d_pids_out, part_starts, num_parts, d_lens_sorted, d_bin_first);
    if (detail::HipFailTreeOff(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;

    size_t scan_avail = cub_bytes;
    if (detail::HipFailTreeOff(tenzza::runtime::prim::ExclusiveSum(
            d_cub_temp, scan_avail, d_lens_sorted, d_pref, static_cast<size_t>(num_parts),
            stream))) {
        return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    }

    detail::ScatterPartTreeOffsetsKernel<0><<<grid_p, kBlockThreads, 0, stream>>>(
        d_bins_out, d_pids_out, d_pref, d_bin_first, num_parts, res_buf.As<uint32_t>());
    if (detail::HipFailTreeOff(hipGetLastError())) return TENZZA_WIN_ERR_KERNEL_LAUNCH;
    out_buf = std::move(res_buf);
    return TENZZA_WIN_OK;
}

}  // namespace tenzza::window::ext
