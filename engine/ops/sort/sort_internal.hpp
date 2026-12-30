// SPDX-License-Identifier: Apache-2.0
// Shared internal descriptors, device key encoders, and cross-TU launchers for
// multi-key GPU sort, Top-K sample-threshold cascade, and long-VARCHAR run resolution.
#pragma once

#include "expr/expr_vm_device_eval.hpp"
#include "tenzza_sort_api.h"
#include "runtime/cancellation.hpp"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::sort {


inline constexpr uint32_t kBlockThreads = 256u;
inline constexpr uint32_t kMaxGridBlocks = 65535u;
inline constexpr size_t kScratchAlign = 256u;
inline constexpr uint64_t kRadix257Base = 257ULL;
inline constexpr uint32_t kRadix257Bytes = 7u;
inline constexpr uint64_t kRadix257Mask57 = (1ULL << 57u) - 1ULL;
inline constexpr uint64_t kValMask62 = (1ULL << 62u) - 1ULL;
inline constexpr uint64_t kValidTag62 = (1ULL << 62u);
inline constexpr uint64_t kFlexNullSentinel = (1ULL << 63u);
inline constexpr uint64_t kTopKMinRows = 65536ULL;
inline constexpr uint64_t kTopKMaxCompactCap = 1048576ULL;
inline constexpr uint64_t kTopKMaxTargetK = kTopKMaxCompactCap / 2ULL;

inline bool FitsTopKWindow(uint64_t rows, uint64_t offset, uint64_t limit) {
    const uint64_t capacity = std::min<uint64_t>(kTopKMaxTargetK, rows / 2ULL);
    return rows > kTopKMinRows && limit > 0ULL && offset < capacity && limit <= capacity - offset;
}

inline constexpr int kTopKHistBits = 16;
inline constexpr uint32_t kTopKHistBins = 1u << kTopKHistBits;

// ---------------------------------------------------------------------------
// Host Utilities & Validation
// ---------------------------------------------------------------------------

inline size_t AlignUp(size_t n, size_t align = kScratchAlign) {
    return (n + align - 1u) & ~(align - 1u);
}

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddOverflow(size_t a, size_t b, size_t *out) {
    if (b > (std::numeric_limits<size_t>::max() - a)) return true;
    *out = a + b;
    return false;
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

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_SORT_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_SORT_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_SORT_ERR_INVALID_ARG;
    return TENZZA_SORT_OK;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

using tenzza::runtime::DefaultStreamFence;
using tenzza::runtime::StreamSyncGuard;

struct ScopedSortDevBufs {
    std::vector<tenzza::runtime::StreamScopedDeviceBuf> bufs;
    int32_t unbound_dev = -1;
    bool has_unbound = false;

    ScopedSortDevBufs() = default;
    ScopedSortDevBufs(const ScopedSortDevBufs &) = delete;
    ScopedSortDevBufs &operator=(const ScopedSortDevBufs &) = delete;
    ~ScopedSortDevBufs() noexcept {
        // Legacy unbound callers (e.g. giant_bufs in ResolveLongVarcharFullSort /
        // ResolveGermanLongVarcharFullSort) launch async MergeSortPairs on non-blocking
        // streams without passing `stream` or syncing before return. Synchronize before
        // StreamScopedDeviceBuf returns slabs to DevicePool (preserving prior hipFree safety).
        if (has_unbound && !bufs.empty()) {
            tenzza::runtime::ScopedFenceDeviceGuard dev_guard(unbound_dev);
            if (dev_guard.ok) {
                (void)hipDeviceSynchronize();
            }
        }
    }

    void *AllocBytes(size_t bytes) {
        int cur_dev = 0;
        if (HipFail(hipGetDevice(&cur_dev)) || cur_dev < 0) cur_dev = 0;
        const uint64_t req = (bytes == 0u) ? 16ULL : static_cast<uint64_t>(bytes);
        tenzza::runtime::StreamScopedDeviceBuf buf;
        if (!buf.Alloc(req, static_cast<int32_t>(cur_dev))) return nullptr;
        void *p = buf.ptr;
        bufs.push_back(std::move(buf));
        has_unbound = true;
        unbound_dev = static_cast<int32_t>(cur_dev);
        return p;
    }

    void *AllocBytes(size_t bytes, hipStream_t stream) {
        int cur_dev = 0;
        if (HipFail(hipGetDevice(&cur_dev)) || cur_dev < 0) cur_dev = 0;
        const uint64_t req = (bytes == 0u) ? 16ULL : static_cast<uint64_t>(bytes);
        tenzza::runtime::StreamScopedDeviceBuf buf;
        if (!buf.Alloc(req, static_cast<int32_t>(cur_dev), stream)) return nullptr;
        void *p = buf.ptr;
        bufs.push_back(std::move(buf));
        return p;
    }

    template <typename T>
    T *Alloc(size_t count) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr
                                                     : static_cast<T *>(AllocBytes(bytes));
    }

    template <typename T>
    T *Alloc(size_t count, hipStream_t stream) {
        size_t bytes = 0u;
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr
                                                     : static_cast<T *>(AllocBytes(bytes, stream));
    }
};

inline size_t FixedWidthForSortDType(int32_t dt) {
    switch (dt) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_BOOL:
        return 1u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16:
        return 2u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
        return 4u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64:
        return 8u;
    default:
        return 0u;
    }
}

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;

    BumpAlloc(uint8_t *ptr, size_t capacity) : base(ptr), cap(capacity), off(0u) {}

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
    return dt >= TENZZA_DTYPE_I8 && dt <= TENZZA_DTYPE_I128;
}

__host__ __device__ inline bool FitsIn62Bits(int32_t dtype, uint8_t use_exact_lex_dict) {
    if (use_exact_lex_dict != 0u) return true;
    switch (dtype) {
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U8:
    case TENZZA_DTYPE_U16:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32:
    case TENZZA_DTYPE_BOOL:
    case TENZZA_DTYPE_VARCHAR:
        return true;
    default:
        return false;
    }
}

struct PreparedSortExprKey {
    TenzzaExprProgramDesc prog{};
    tenzza::expr::ExprProgramMeta meta{};
    tenzza::expr::ExprDeviceCol inputs[tenzza::expr::inlined::kInlineMaxInputs]{};
    uint32_t num_inputs = 0u;
    uint32_t key_idx = 0u;
    uint8_t out_dtype = 0u;
};


inline constexpr uint32_t kBpGroupRows = 2048u;
inline constexpr uint64_t kFlexGt12Flag = (1ULL << 60u);
inline constexpr uint64_t kFlexLongFlag = (1ULL << 62u);
inline constexpr uint32_t kMaxPackedKeysPerPass = 8u;
inline constexpr uint32_t kSmallRunMaxLen = 32u;
inline constexpr uint32_t kMedRunMaxLen = 1024u;

// ---------------------------------------------------------------------------
// 1. Direct TENZZA_COL_FIXED_COMP Device View & In-Register Decoder
// ---------------------------------------------------------------------------

struct FixedCompColView {
    const tenzza::storage::internal::FixedCompSegDesc *d_segs;
    const uint8_t *d_payload;
    const uint64_t *d_valid_bits;
    const uint32_t *d_rle_prefix;
    uint32_t num_segs;
    uint32_t _pad;
};

struct FcBpGroupHeader {
    uint8_t mode;
    uint8_t bit_width;
    uint32_t payload_off;
    uint64_t frame_raw;
    uint64_t const_raw;
};

struct TopKKeyCursor {
    uint32_t vn_seg_idx = 0xFFFFFFFFu;
    uint64_t vn_row_start = 0ULL;
    uint64_t vn_row_end = 0ULL;
    uint32_t fc_seg_idx = 0xFFFFFFFFu;
    uint64_t fc_row_start = 0ULL;
    uint64_t fc_row_end = 0ULL;
    uint32_t fc_rle_run = 0xFFFFFFFFu;
    uint32_t fc_rle_start = 0u;
    uint32_t fc_rle_end = 0u;
    uint32_t fc_bp_group = 0xFFFFFFFFu;
    FcBpGroupHeader fc_bp_hdr{};
};

__host__ __device__ __forceinline__ uint16_t FcReadU16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u);
}
__host__ __device__ __forceinline__ uint32_t FcReadU32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}
__host__ __device__ __forceinline__ uint64_t FcReadU64(const uint8_t *p) {
    return static_cast<uint64_t>(FcReadU32(p)) | (static_cast<uint64_t>(FcReadU32(p + 4)) << 32u);
}
__host__ __device__ __forceinline__ uint64_t FcReadRawU(const uint8_t *p, uint8_t w) {
    if (w == 1u) return static_cast<uint64_t>(p[0]);
    if (w == 2u) return static_cast<uint64_t>(FcReadU16(p));
    if (w == 4u) return static_cast<uint64_t>(FcReadU32(p));
    return FcReadU64(p);
}

__host__ __device__ __forceinline__ int64_t FcExtendRaw(uint64_t raw, uint8_t w, uint8_t is_signed) {
    if (w == 1u) return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw)) : static_cast<int64_t>(static_cast<uint8_t>(raw));
    if (w == 2u) return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw)) : static_cast<int64_t>(static_cast<uint16_t>(raw));
    if (w == 4u) return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw)) : static_cast<int64_t>(static_cast<uint32_t>(raw));
    return static_cast<int64_t>(raw);
}

__host__ __device__ __forceinline__ uint32_t FcFindSeg(
    const tenzza::storage::internal::FixedCompSegDesc *d_segs, uint32_t num_segs, uint64_t row) {
    uint32_t lo = 0u, hi = num_segs;
    while (lo + 1u < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (d_segs[mid].row_start <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

__host__ __device__ __forceinline__ uint32_t FcFindRleRun(const uint32_t *prefix,
                                                          uint32_t entry_count, uint32_t local_row) {
    uint32_t lo = 1u, hi = entry_count;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (prefix[mid] <= local_row) lo = mid + 1u;
        else hi = mid;
    }
    return (lo > 0u) ? (lo - 1u) : 0u;
}

__host__ __device__ __forceinline__ FcBpGroupHeader FcDecodeBpHeader(
    const uint8_t *seg_base, const tenzza::storage::internal::FixedCompSegDesc &seg, uint32_t g) {
    FcBpGroupHeader h{};
    const uint32_t enc = FcReadU32(seg_base + (seg.aux_off - (g + 1u) * 4u));
    h.mode = static_cast<uint8_t>(enc >> 24u);
    const uint32_t off = enc & 0x00FFFFFFu;
    const uint8_t *gptr = seg_base + off;
    const uint8_t w = seg.src_width;
    if (h.mode == TENZZA_BP_CONSTANT) {
        h.const_raw = FcReadRawU(gptr, w);
        h.payload_off = off + w;
    } else if (h.mode == TENZZA_BP_CONSTANT_DELTA) {
        h.frame_raw = FcReadRawU(gptr, w);
        h.const_raw = FcReadRawU(gptr + w, w);
        h.payload_off = off + 2u * w;
    } else if (h.mode == TENZZA_BP_FOR) {
        h.frame_raw = FcReadRawU(gptr, w);
        uint32_t bw = static_cast<uint32_t>(FcReadRawU(gptr + w, w));
        const uint32_t max_bits = static_cast<uint32_t>(w) * 8u;
        h.bit_width = static_cast<uint8_t>(bw > max_bits ? max_bits : bw);
        h.payload_off = off + 2u * w;
    }
    return h;
}

__host__ __device__ __forceinline__ uint64_t FcExtractBpU64(const uint8_t *packed, uint32_t gi,
                                                            uint32_t bw) {
    if (bw == 0u) return 0ULL;
    const uint8_t *sub_ptr = packed + static_cast<size_t>(gi >> 5u) * 4u * bw;
    const uint32_t bit_pos = (gi & 31u) * bw;
    const uint32_t widx = bit_pos >> 5u;
    const uint32_t shift = bit_pos & 31u;
    uint64_t val = static_cast<uint64_t>(FcReadU32(sub_ptr + widx * 4u)) >> shift;
    if (shift + bw > 32u) val |= static_cast<uint64_t>(FcReadU32(sub_ptr + (widx + 1u) * 4u)) << (32u - shift);
    if (shift + bw > 64u) val |= static_cast<uint64_t>(FcReadU32(sub_ptr + (widx + 2u) * 4u)) << (64u - shift);
    if (bw < 64u) val &= (1ULL << bw) - 1ULL;
    return val;
}

__host__ __device__ __forceinline__ uint64_t CanonicalOrderFromScalar(uint64_t raw, int64_t sv,
                                                                      int32_t dtype) {
    switch (dtype) {
    case TENZZA_DTYPE_F32: return static_cast<uint64_t>(tenzza::runtime::semantics::FloatTotalOrderKey(tenzza::runtime::semantics::BitsToFloat(static_cast<uint32_t>(raw))));
    case TENZZA_DTYPE_F64: return tenzza::runtime::semantics::DoubleTotalOrderKey(tenzza::runtime::semantics::BitsToDouble(raw));
    case TENZZA_DTYPE_I8: return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(sv)) ^ 0x80u);
    case TENZZA_DTYPE_I16: return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(sv)) ^ 0x8000u);
    case TENZZA_DTYPE_I32: return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(sv)) ^ 0x80000000u);
    case TENZZA_DTYPE_I64: return static_cast<uint64_t>(sv) ^ 0x8000000000000000ULL;
    case TENZZA_DTYPE_U8: return static_cast<uint64_t>(sv) & 0xFFULL;
    case TENZZA_DTYPE_U16: return static_cast<uint64_t>(sv) & 0xFFFFULL;
    case TENZZA_DTYPE_U32: return static_cast<uint64_t>(sv) & 0xFFFFFFFFULL;
    case TENZZA_DTYPE_U64: return static_cast<uint64_t>(sv);
    case TENZZA_DTYPE_BOOL: return (sv != 0LL) ? 1ULL : 0ULL;
    default: return 0ULL;
    }
}

__host__ __device__ __forceinline__ bool ReadFixedCompRowWithCursor(
    const FixedCompColView &fc, int32_t dtype, uint64_t row, TopKKeyCursor *cur, uint64_t &canon_out) {
    if (fc.num_segs == 0u || fc.d_segs == nullptr) return false;
    uint32_t sidx = 0u;
    if (cur != nullptr && cur->fc_seg_idx != 0xFFFFFFFFu &&
        row >= cur->fc_row_start && row < cur->fc_row_end) {
        sidx = cur->fc_seg_idx;
    } else {
        sidx = FcFindSeg(fc.d_segs, fc.num_segs, row);
        if (cur != nullptr) {
            const auto &s = fc.d_segs[sidx];
            cur->fc_seg_idx = sidx;
            cur->fc_row_start = s.row_start;
            cur->fc_row_end = s.row_start + static_cast<uint64_t>(s.row_count);
            cur->fc_rle_run = 0xFFFFFFFFu;
            cur->fc_bp_group = 0xFFFFFFFFu;
        }
    }
    const auto &seg = fc.d_segs[sidx];
    if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
        seg.valid_kind == TENZZA_VALID_ALL_NULL) {
        return false;
    }
    const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
    if (seg.valid_kind == TENZZA_VALID_BITMASK) {
        const uint64_t *vw = fc.d_valid_bits + (seg.valid_off >> 3u);
        if (((vw[lr >> 6u] >> (lr & 63u)) & 1ULL) == 0ULL) return false;
    }
    uint64_t raw = 0ULL;
    int64_t sv = 0LL;
    if (seg.encoding == TENZZA_FIXED_SEG_CONST_VAL) {
        sv = seg.const_val;
        raw = static_cast<uint64_t>(seg.const_val);
    } else if (seg.encoding == TENZZA_FIXED_SEG_UNCOMPRESSED) {
        const uint8_t w = seg.src_width;
        raw = FcReadRawU(fc.d_payload + seg.payload_off + static_cast<size_t>(lr) * w, w);
        sv = FcExtendRaw(raw, w, seg.is_signed);
    } else if (seg.encoding == TENZZA_FIXED_SEG_RLE) {
        const uint32_t *prefix = fc.d_rle_prefix + seg.rle_prefix_off;
        uint32_t rk = 0u;
        if (cur != nullptr && cur->fc_rle_run != 0xFFFFFFFFu &&
            lr >= cur->fc_rle_start && lr < cur->fc_rle_end) {
            rk = cur->fc_rle_run;
        } else {
            rk = FcFindRleRun(prefix, seg.entry_count, lr);
            if (cur != nullptr) {
                cur->fc_rle_run = rk;
                cur->fc_rle_start = prefix[rk];
                cur->fc_rle_end = prefix[rk + 1u];
            }
        }
        const uint8_t w = seg.src_width;
        raw = FcReadRawU(fc.d_payload + seg.payload_off + 8u + static_cast<size_t>(rk) * w, w);
        sv = FcExtendRaw(raw, w, seg.is_signed);
    } else if (seg.encoding == TENZZA_FIXED_SEG_BITPACKING) {
        const uint32_t g = lr / kBpGroupRows;
        const uint32_t gi = lr - g * kBpGroupRows;
        const uint8_t *seg_base = fc.d_payload + seg.payload_off;
        FcBpGroupHeader gh{};
        if (cur != nullptr && cur->fc_bp_group == g) {
            gh = cur->fc_bp_hdr;
        } else {
            gh = FcDecodeBpHeader(seg_base, seg, g);
            if (cur != nullptr) {
                cur->fc_bp_group = g;
                cur->fc_bp_hdr = gh;
            }
        }
        if (gh.mode == TENZZA_BP_CONSTANT) raw = gh.const_raw;
        else if (gh.mode == TENZZA_BP_CONSTANT_DELTA) raw = gh.const_raw * static_cast<uint64_t>(gi) + gh.frame_raw;
        else raw = FcExtractBpU64(seg_base + gh.payload_off, gi, gh.bit_width) + gh.frame_raw;
        sv = FcExtendRaw(raw, seg.src_width, seg.is_signed);
    } else {
        return false;
    }
    canon_out = CanonicalOrderFromScalar(raw, sv, dtype);
    return true;
}

__host__ __device__ __forceinline__ bool FixedCompRowValidDev(const FixedCompColView &fc,
                                                              uint64_t row,
                                                              TopKKeyCursor *cur = nullptr) {
    if (fc.num_segs == 0u || fc.d_segs == nullptr) return false;
    uint32_t sidx = 0u;
    if (cur != nullptr && cur->fc_seg_idx != 0xFFFFFFFFu &&
        row >= cur->fc_row_start && row < cur->fc_row_end) {
        sidx = cur->fc_seg_idx;
    } else {
        sidx = FcFindSeg(fc.d_segs, fc.num_segs, row);
        if (cur != nullptr) {
            const auto &sc = fc.d_segs[sidx];
            cur->fc_seg_idx = sidx;
            cur->fc_row_start = sc.row_start;
            cur->fc_row_end = sc.row_start + static_cast<uint64_t>(sc.row_count);
            cur->fc_rle_run = 0xFFFFFFFFu;
            cur->fc_bp_group = 0xFFFFFFFFu;
        }
    }
    const auto &seg = fc.d_segs[sidx];
    if (seg.encoding == TENZZA_FIXED_SEG_CONST_ALL_NULL ||
        seg.valid_kind == TENZZA_VALID_ALL_NULL) return false;
    if (seg.valid_kind == TENZZA_VALID_BITMASK) {
        const uint32_t lr = static_cast<uint32_t>(row - seg.row_start);
        const uint64_t *vw = fc.d_valid_bits + (seg.valid_off >> 3u);
        return ((vw[lr >> 6u] >> (lr & 63u)) & 1ULL) != 0ULL;
    }
    return true;
}


// ---------------------------------------------------------------------------
// 2. Device Sort Key Descriptor & Canonical / Multi-Chunk Base-257 Encoders
// ---------------------------------------------------------------------------

struct SortKeyColDev {
    const void *data;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    const uint8_t *valid_u8;
    const uint64_t *radix257_keys;
    const uint32_t *compact_to_row;
    uint64_t byte_count;
    int32_t dtype;
    uint8_t has_nulls;
    uint8_t descending;
    uint8_t nulls_last;
    uint8_t use_exact_lex_dict;
    uint8_t fixed_width;
    uint8_t valid_is_u8;
    uint8_t is_flex_str;
    uint8_t is_fixed_comp;
    uint8_t is_transient_dict;
    uint8_t _pad_td[3];
    uint32_t tdict_cardinality;
    const uint32_t *tdict_codes;
    const uint64_t *tdict_valid_bits;
    const int32_t *tdict_row_ids;
    tenzza::storage::internal::FlexStrColDev flex_str;
    FixedCompColView fixed_comp;
};

__host__ __device__ __forceinline__ uint32_t ResolveSlotRow(const SortKeyColDev &col, uint32_t slot) {
    return (col.compact_to_row != nullptr) ? col.compact_to_row[slot] : slot;
}
__host__ __device__ __forceinline__ bool RowValidFlat(const uint64_t *vb, uint8_t hn, uint64_t row) {
    return (hn == 0u || vb == nullptr) || (((vb[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL);
}
__host__ __device__ __forceinline__ bool FilterBitTest(const uint64_t *fm, uint64_t row) {
    return (fm == nullptr) || (((fm[row >> 6u] >> (row & 63u)) & 1ULL) != 0ULL);
}
__device__ __forceinline__ uint64_t BitmaskTailMask(uint64_t n) {
    const uint32_t rem = static_cast<uint32_t>(n & 63ULL);
    return (rem == 0u) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__host__ __device__ __forceinline__ bool ResolveTransientDictCode(
    const SortKeyColDev &col, uint64_t row, uint32_t &code_out) {
    if (col.valid_bits != nullptr && !RowValidFlat(col.valid_bits, 1u, row)) return false;
    uint64_t eff_row = row;
    if (col.tdict_row_ids != nullptr) {
        const int32_t mapped = col.tdict_row_ids[row];
        if (mapped < 0) return false;
        eff_row = static_cast<uint64_t>(mapped);
    }
    if (col.tdict_codes == nullptr) return false;
    const uint32_t code = col.tdict_codes[eff_row];
    if (code == 0xFFFFFFFFu || code >= col.tdict_cardinality) return false;
    if (col.tdict_valid_bits != nullptr && !RowValidFlat(col.tdict_valid_bits, 1u, code)) {
        return false;
    }
    code_out = code;
    return true;
}

__host__ __device__ __forceinline__ bool RowValidCol(const SortKeyColDev &col, uint32_t slot,
                                                     uint64_t row, TopKKeyCursor *cur = nullptr) {
    if (col.is_transient_dict != 0u) {
        uint32_t c_tmp = 0u;
        return ResolveTransientDictCode(col, row, c_tmp);
    }
    if (col.is_flex_str != 0u) return (col.radix257_keys == nullptr) || ((col.radix257_keys[slot] & kFlexNullSentinel) == 0ULL);
    if (col.is_fixed_comp != 0u) return (col.has_nulls == 0u) || FixedCompRowValidDev(col.fixed_comp, row, cur);
    if (col.has_nulls == 0u) return true;
    if (col.valid_is_u8 != 0u) return (col.valid_u8 == nullptr) || (col.valid_u8[row] != 0u);
    return RowValidFlat(col.valid_bits, col.has_nulls, row);
}

__host__ __device__ __forceinline__ void ResolveVarcharSpan(const SortKeyColDev &col, uint64_t row,
                                                            const uint8_t *&ptr_out, uint32_t &len_out) {
    uint64_t entry_idx = row;
    if (col.is_transient_dict != 0u) {
        uint32_t c = 0u;
        if (!ResolveTransientDictCode(col, row, c)) {
            ptr_out = nullptr;
            len_out = 0u;
            return;
        }
        entry_idx = static_cast<uint64_t>(c);
    }
    const uint32_t off = col.offsets[entry_idx];
    const uint32_t len = (col.lengths != nullptr) ? col.lengths[entry_idx] : (col.offsets[entry_idx + 1u] - off);
    ptr_out = (len > 0u && col.data != nullptr) ? (static_cast<const uint8_t *>(col.data) + off) : nullptr;
    len_out = len;
}

__device__ __forceinline__ tenzza::tl::VarcharNativeRowSpan ReadFlexStrRowWithCursor(
    const tenzza::storage::internal::FlexStrColDev &flex, uint64_t row, TopKKeyCursor *cur,
    const uint64_t *&sym, const uint8_t *&slen) {
    sym = nullptr;
    slen = nullptr;
    if (flex.kind == 1 && cur != nullptr) {
        uint64_t eff_row = row;
        if (flex.d_row_ids != nullptr) {
            const int32_t mapped = flex.d_row_ids[row];
            if (mapped < 0) {
                tenzza::tl::VarcharNativeRowSpan nul{};
                nul.is_null = 1u;
                return nul;
            }
            eff_row = static_cast<uint64_t>(mapped);
        }
        if (cur->vn_seg_idx == 0xFFFFFFFFu || eff_row < cur->vn_row_start || eff_row >= cur->vn_row_end) {
            uint32_t r_tmp = 0u;
            const uint32_t sidx = tenzza::storage::internal::FindVNativeSegDev(flex.vn, eff_row, r_tmp);
            if (sidx == 0xFFFFFFFFu) {
                tenzza::tl::VarcharNativeRowSpan nul{};
                nul.is_null = 1u;
                return nul;
            }
            const auto &seg = flex.vn.d_segs[sidx];
            cur->vn_seg_idx = sidx;
            cur->vn_row_start = seg.row_start;
            cur->vn_row_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
        }
        return tenzza::storage::internal::ReadVNativeSegRowDev(
            flex.vn, cur->vn_seg_idx, static_cast<uint32_t>(eff_row - cur->vn_row_start), sym, slen);
    }
    return tenzza::storage::internal::ReadFlexStrRowDev(flex, row, sym, slen);
}

__host__ __device__ __forceinline__ uint64_t EncodeRadix257AtOffset(const uint8_t *bytes, uint32_t len,
                                                                    uint32_t byte_off, bool &has_more_out) {
    uint64_t key = 0ULL;
    has_more_out = (len > byte_off + kRadix257Bytes);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
#endif
    for (uint32_t k = 0u; k < kRadix257Bytes; ++k) {
        const uint32_t pos = byte_off + k;
        key = key * kRadix257Base + ((pos < len) ? (static_cast<uint64_t>(bytes[pos]) + 1ULL) : 0ULL);
    }
    return key;
}

__host__ __device__ __forceinline__ uint64_t EncodeRadix257(const uint8_t *bytes, uint32_t len) {
    bool dummy = false;
    return EncodeRadix257AtOffset(bytes, len, 0u, dummy);
}

__device__ __forceinline__ uint64_t EncodeRadix257FsstAtOffset(const uint8_t *cbytes, uint32_t clen,
                                                               const uint64_t *sym, const uint8_t *slen,
                                                               uint32_t byte_off, bool &has_more_out) {
    uint64_t key = 0ULL;
    uint32_t filled = 0u, pos = 0u;
    const uint32_t stop = byte_off + kRadix257Bytes;
    has_more_out = false;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = cbytes[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if (pos >= stop) { has_more_out = true; return key; }
                if (pos >= byte_off) { key = key * kRadix257Base + (static_cast<uint64_t>(cbytes[i + 1u]) + 1ULL); ++filled; }
                ++pos;
            }
            i += 2u;
        } else {
            const uint32_t L = static_cast<uint32_t>(slen[c]);
            if (pos + L <= byte_off) {
                pos += L;
            } else {
                uint64_t w = sym[c];
                for (uint32_t k = 0u; k < L; ++k) {
                    if (pos >= stop) { has_more_out = true; return key; }
                    if (pos >= byte_off) { key = key * kRadix257Base + (static_cast<uint64_t>(w & 0xFFu) + 1ULL); ++filled; }
                    w >>= 8u;
                    ++pos;
                }
            }
            ++i;
        }
    }
    while (filled < kRadix257Bytes) { key *= kRadix257Base; ++filled; }
    return key;
}

__device__ __forceinline__ uint64_t EncodeRadix257Fsst(const uint8_t *cbytes, uint32_t clen,
                                                       const uint64_t *sym, const uint8_t *slen,
                                                       bool &is_long_out) {
    return EncodeRadix257FsstAtOffset(cbytes, clen, sym, slen, 0u, is_long_out);
}

__host__ __device__ __forceinline__ uint64_t CanonicalOrderU64(const SortKeyColDev &col,
                                                               uint32_t slot, uint64_t row,
                                                               TopKKeyCursor *cur = nullptr) {
    if (col.use_exact_lex_dict != 0u) {
        if (col.is_transient_dict != 0u) {
            uint32_t c = 0u;
            return ResolveTransientDictCode(col, row, c) ? static_cast<uint64_t>(c) : 0ULL;
        }
        return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    }
    if (col.dtype == TENZZA_DTYPE_VARCHAR) return col.radix257_keys[slot] & kRadix257Mask57;
    if (col.is_fixed_comp != 0u) {
        uint64_t canon = 0ULL;
        (void)ReadFixedCompRowWithCursor(col.fixed_comp, col.dtype, row, cur, canon);
        return canon;
    }
    if (col.fixed_width != 0u) {
        if (col.dtype == TENZZA_DTYPE_F32) return static_cast<uint64_t>(tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
        if (col.dtype == TENZZA_DTYPE_F64) return tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
        int64_t sv = 0LL;
        if (col.fixed_width == 1u) sv = static_cast<int64_t>(static_cast<const int8_t *>(col.data)[row]);
        else if (col.fixed_width == 2u) sv = static_cast<int64_t>(static_cast<const int16_t *>(col.data)[row]);
        else if (col.fixed_width == 4u) sv = static_cast<int64_t>(static_cast<const int32_t *>(col.data)[row]);
        else sv = static_cast<const int64_t *>(col.data)[row];
        return CanonicalOrderFromScalar(static_cast<uint64_t>(sv), sv, col.dtype);
    }
    switch (col.dtype) {
    case TENZZA_DTYPE_I8: return static_cast<uint64_t>(static_cast<uint8_t>(static_cast<const int8_t *>(col.data)[row]) ^ 0x80u);
    case TENZZA_DTYPE_I16: return static_cast<uint64_t>(static_cast<uint16_t>(static_cast<const int16_t *>(col.data)[row]) ^ 0x8000u);
    case TENZZA_DTYPE_I32: return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<const int32_t *>(col.data)[row]) ^ 0x80000000u);
    case TENZZA_DTYPE_I64: return static_cast<uint64_t>(static_cast<const int64_t *>(col.data)[row]) ^ 0x8000000000000000ULL;
    case TENZZA_DTYPE_U8: return static_cast<uint64_t>(static_cast<const uint8_t *>(col.data)[row]);
    case TENZZA_DTYPE_U16: return static_cast<uint64_t>(static_cast<const uint16_t *>(col.data)[row]);
    case TENZZA_DTYPE_U32: return static_cast<uint64_t>(static_cast<const uint32_t *>(col.data)[row]);
    case TENZZA_DTYPE_U64: return static_cast<const uint64_t *>(col.data)[row];
    case TENZZA_DTYPE_BOOL: return (static_cast<const uint8_t *>(col.data)[row] != 0u) ? 1ULL : 0ULL;
    case TENZZA_DTYPE_F32: return static_cast<uint64_t>(tenzza::runtime::semantics::FloatTotalOrderKey(static_cast<const float *>(col.data)[row]));
    case TENZZA_DTYPE_F64: return tenzza::runtime::semantics::DoubleTotalOrderKey(static_cast<const double *>(col.data)[row]);
    default: return 0ULL;
    }
}


enum class TopKFastStatus {
    kFallback = 0,
    kCompacted = 1,
    kEmptyResult = 2,
    kExprOverflow = 3,
    kFinalized = 4
};

struct TopKFastResult {
    TopKFastStatus status = TopKFastStatus::kFallback;
    uint32_t *d_cand_rows = nullptr;
    uint64_t cand_cnt = 0ULL;
    uint64_t active_cnt = 0ULL;
    uint64_t out_count = 0ULL;
    bool has_active_cnt = false;
    size_t lease_used_prefix_bytes = 0u;
};

// ---------------------------------------------------------------------------
// Exact Bit-Range Widths, Tight Key Encoding, & Adjacent Narrow-Key Packing
// ---------------------------------------------------------------------------

__host__ __device__ inline uint32_t ExactRadixValBits(int32_t dtype, uint8_t use_exact_lex_dict) {
    if (use_exact_lex_dict != 0u) return 32u;
    switch (dtype) {
    case TENZZA_DTYPE_BOOL: return 1u;
    case TENZZA_DTYPE_I8:
    case TENZZA_DTYPE_U8: return 8u;
    case TENZZA_DTYPE_I16:
    case TENZZA_DTYPE_U16: return 16u;
    case TENZZA_DTYPE_I32:
    case TENZZA_DTYPE_U32:
    case TENZZA_DTYPE_F32: return 32u;
    case TENZZA_DTYPE_I64:
    case TENZZA_DTYPE_U64:
    case TENZZA_DTYPE_F64: return 64u;
    case TENZZA_DTYPE_VARCHAR: return 57u;
    default: return 0u;
    }
}

__host__ __device__ inline uint32_t ExactRadixKeyBits(const SortKeyColDev &col) {
    const uint32_t vb = ExactRadixValBits(col.dtype, col.use_exact_lex_dict);
    if (vb == 0u) return 0u;
    if (vb == 64u) return (col.has_nulls != 0u) ? 65u : 64u;
    return vb + ((col.has_nulls != 0u) ? 1u : 0u);
}

inline bool CanPackFixedRadixKey(const SortKeyColDev &col) {
    if (col.dtype == TENZZA_DTYPE_I128) return false;
    if (col.dtype == TENZZA_DTYPE_VARCHAR && col.use_exact_lex_dict == 0u) return false;
    const uint32_t bits = ExactRadixKeyBits(col);
    return bits > 0u && bits <= 64u;
}

__host__ __device__ inline uint32_t ExactSuffixMBits(uint32_t m) {
    // ceil(log2(257^m)): m=1..5 -> 9, 17, 25, 33, 41 bits (257^5 > 2^40, requires 41 bits).
    switch (m) {
    case 1u: return 9u;
    case 2u: return 17u;
    case 3u: return 25u;
    case 4u: return 33u;
    default: return 41u;
    }
}

__host__ __device__ __forceinline__ uint64_t EncodeTightFixedKey(
    const SortKeyColDev &col, uint32_t slot, uint32_t row, uint32_t vb, TopKKeyCursor *cur) {
    const uint64_t mask = (vb >= 64u) ? ~0ULL : ((1ULL << vb) - 1ULL);
    if (col.has_nulls == 0u) {
        const uint64_t v = CanonicalOrderU64(col, slot, row, cur) & mask;
        return (col.descending != 0u) ? (mask - v) : v;
    }
    const uint64_t null_bit = 1ULL << vb;
    if (!RowValidCol(col, slot, row, cur)) {
        return (col.nulls_last != 0u) ? null_bit : 0ULL;
    }
    const uint64_t v = CanonicalOrderU64(col, slot, row, cur) & mask;
    const uint64_t ord = (col.descending != 0u) ? (mask - v) : v;
    return (col.nulls_last != 0u) ? ord : (null_bit | ord);
}

__host__ __device__ __forceinline__ uint64_t EncodeRadix257SuffixM(const uint8_t *bytes,
                                                                   uint32_t len, uint32_t m) {
    if (len <= kRadix257Bytes || bytes == nullptr || m == 0u) return 0ULL;
    uint64_t key = 0ULL;
    for (uint32_t j = 0u; j < m; ++j) {
        const uint32_t pos = kRadix257Bytes + j;
        key = key * kRadix257Base +
              ((pos < len) ? (static_cast<uint64_t>(bytes[pos]) + 1ULL) : 0ULL);
    }
    return key;
}

struct PackedRadixPassPlan {
    uint8_t key_idxs[kMaxPackedKeysPerPass]{};
    uint8_t val_bits[kMaxPackedKeysPerPass]{};
    uint8_t shifts[kMaxPackedKeysPerPass]{};
    uint32_t num_cols = 0u;
    uint32_t total_bits = 0u;
};

__device__ __forceinline__ void BlockReduceMaxToGlobalU32(uint32_t local_max, uint32_t *s_max,
                                                          uint32_t *d_max_out) {
    const uint32_t tid = threadIdx.x;
    s_max[tid] = local_max;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s && s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_max[0] > 0u) atomicMax(d_max_out, s_max[0]);
}

template <typename KeyT>
__global__ void ExtractTightSingleKeyKernel(SortKeyColDev col, uint32_t vb,
                                            const uint32_t *__restrict__ d_slots, uint64_t n,
                                            KeyT *__restrict__ d_keys_out,
                                            const volatile uint32_t *d_abort_flag = nullptr) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    TopKKeyCursor cur{};
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t slot = d_slots[i];
        const uint32_t row = ResolveSlotRow(col, slot);
        d_keys_out[i] = static_cast<KeyT>(EncodeTightFixedKey(col, slot, row, vb, &cur));
    }
}

template <typename KeyT>
__global__ void ExtractPackedKeysKernel(const SortKeyColDev *__restrict__ d_keys_desc,
                                        PackedRadixPassPlan plan,
                                        const uint32_t *__restrict__ d_slots, uint64_t n,
                                        KeyT *__restrict__ d_keys_out,
                                        const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ SortKeyColDev s_cols[kMaxPackedKeysPerPass];
    const uint32_t nc = plan.num_cols;
    if (threadIdx.x < nc) s_cols[threadIdx.x] = d_keys_desc[plan.key_idxs[threadIdx.x]];
    __syncthreads();
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t slot = d_slots[i];
        uint64_t packed = 0ULL;
        for (uint32_t c = 0u; c < nc; ++c) {
            const SortKeyColDev &col = s_cols[c];
            const uint32_t row = ResolveSlotRow(col, slot);
            packed |= (EncodeTightFixedKey(col, slot, row, plan.val_bits[c], nullptr)
                       << plan.shifts[c]);
        }
        d_keys_out[i] = static_cast<KeyT>(packed);
    }
}

template <typename KeyT>
__global__ void ExtractVarcharSuffixMKeyKernel(
    SortKeyColDev col, uint32_t m, uint32_t sbits, const uint32_t *__restrict__ d_slots, uint64_t n,
    KeyT *__restrict__ d_keys_out, const volatile uint32_t *d_abort_flag = nullptr) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const uint64_t mask = (1ULL << sbits) - 1ULL;
    const bool desc = (col.descending != 0u);
    TopKKeyCursor cur{};
    uint32_t cancel_iter = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x; i < n;
         i += stride, ++cancel_iter) {
        if (cancel_iter > 0u && (cancel_iter & 1023u) == 0u &&
            tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag)) {
            return;
        }
        const uint32_t slot = d_slots[i];
        const uint32_t row = ResolveSlotRow(col, slot);
        if (col.is_flex_str != 0u) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp = ReadFlexStrRowWithCursor(col.flex_str, row, &cur, sym, slen);
            if (sp.is_null != 0u) {
                d_keys_out[i] = static_cast<KeyT>(0ULL);
            } else {
                const uint64_t v = EncodeRadix257SuffixM(sp.ptr, sp.len, m);
                d_keys_out[i] = static_cast<KeyT>(desc ? (mask - v) : v);
            }
        } else if (!RowValidCol(col, slot, row, &cur)) {
            d_keys_out[i] = static_cast<KeyT>(0ULL);
        } else {
            const uint8_t *ptr = nullptr;
            uint32_t len = 0u;
            ResolveVarcharSpan(col, row, ptr, len);
            const uint64_t v = EncodeRadix257SuffixM(ptr, len, m);
            d_keys_out[i] = static_cast<KeyT>(desc ? (mask - v) : v);
        }
    }
}

template <typename KeyT>
inline bool QueryRadixPairsDoubleBufferTemp(size_t n_sz, uint32_t end_bit, size_t &max_temp_inout) {
    int ks = 0, vs = 0;
    size_t tb = 0u;
    if (HipFail(tenzza::runtime::prim::RadixSortPairsBitsDoubleBuffer(
            nullptr, tb, static_cast<KeyT *>(nullptr), static_cast<KeyT *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), ks, vs, n_sz, false,
            0u, end_bit, nullptr))) {
        return false;
    }
    if (tb > max_temp_inout) max_temp_inout = tb;
    return true;
}

enum class RadixPassKind : uint8_t {
    kPackedFixed = 0,
    kNullableFull64 = 1,
    kRawVarchar = 2
};

struct RadixPassStep {
    RadixPassKind kind = RadixPassKind::kPackedFixed;
    uint32_t key_idx = 0u;
    PackedRadixPassPlan packed{};
};

inline void BuildRadixPassSchedule(const SortKeyColDev *keys_host, uint32_t num_keys,
                                   std::vector<RadixPassStep> &out) {
    out.clear();
    int32_t k = static_cast<int32_t>(num_keys) - 1;
    while (k >= 0) {
        if (CanPackFixedRadixKey(keys_host[k])) {
            int32_t lo = k;
            uint32_t sum_bits = ExactRadixKeyBits(keys_host[k]);
            uint32_t cnt = 1u;
            while (lo > 0 && cnt < kMaxPackedKeysPerPass && CanPackFixedRadixKey(keys_host[lo - 1])) {
                const uint32_t nb = ExactRadixKeyBits(keys_host[lo - 1]);
                if (sum_bits + nb > 64u) break;
                sum_bits += nb;
                --lo;
                ++cnt;
            }
            RadixPassStep step{};
            step.kind = RadixPassKind::kPackedFixed;
            step.key_idx = static_cast<uint32_t>(lo);
            step.packed.num_cols = cnt;
            step.packed.total_bits = sum_bits;
            uint32_t shift = 0u;
            for (int32_t idx = k; idx >= lo; --idx) {
                const uint32_t pos = static_cast<uint32_t>(idx - lo);
                step.packed.key_idxs[pos] = static_cast<uint8_t>(idx);
                step.packed.val_bits[pos] = static_cast<uint8_t>(
                    ExactRadixValBits(keys_host[idx].dtype, keys_host[idx].use_exact_lex_dict));
                step.packed.shifts[pos] = static_cast<uint8_t>(shift);
                shift += ExactRadixKeyBits(keys_host[idx]);
            }
            out.push_back(step);
            k = lo - 1;
        } else if (keys_host[k].dtype == TENZZA_DTYPE_VARCHAR &&
                   keys_host[k].use_exact_lex_dict == 0u) {
            RadixPassStep step{};
            step.kind = RadixPassKind::kRawVarchar;
            step.key_idx = static_cast<uint32_t>(k);
            out.push_back(step);
            --k;
        } else {
            RadixPassStep step{};
            step.kind = RadixPassKind::kNullableFull64;
            step.key_idx = static_cast<uint32_t>(k);
            out.push_back(step);
            --k;
        }
    }
}

struct DirectMultiKeyRowCompare {
    const SortKeyColDev *keys;
    uint32_t num_keys;
    uint8_t stable_tiebreak;

    __device__ inline int CompareKeyDirect(const SortKeyColDev &col, uint32_t row_a,
                                           uint32_t row_b, uint32_t str_start_off = 0u) const {
        if (col.use_exact_lex_dict != 0u) {
            uint32_t a = 0u, b = 0u;
            if (col.is_transient_dict != 0u) {
                (void)ResolveTransientDictCode(col, row_a, a);
                (void)ResolveTransientDictCode(col, row_b, b);
            } else {
                a = static_cast<const uint32_t *>(col.data)[row_a];
                b = static_cast<const uint32_t *>(col.data)[row_b];
            }
            return (a < b) ? -1 : ((a > b) ? 1 : 0);
        }
        if (col.dtype == TENZZA_DTYPE_I128) {
            const TenzzaI128 a = static_cast<const TenzzaI128 *>(col.data)[row_a];
            const TenzzaI128 b = static_cast<const TenzzaI128 *>(col.data)[row_b];
            return tenzza::runtime::semantics::CmpI128(
                tenzza::runtime::semantics::SignedI128{a.lo, a.hi},
                tenzza::runtime::semantics::SignedI128{b.lo, b.hi});
        }
        if (col.dtype == TENZZA_DTYPE_VARCHAR) {
            if (col.is_flex_str != 0u) {
                const uint64_t *sym_a = nullptr, *sym_b = nullptr;
                const uint8_t *slen_a = nullptr, *slen_b = nullptr;
                const auto sa =
                    tenzza::storage::internal::ReadFlexStrRowDev(col.flex_str, row_a, sym_a, slen_a);
                const auto sb =
                    tenzza::storage::internal::ReadFlexStrRowDev(col.flex_str, row_b, sym_b, slen_b);
                if (!sa.is_fsst && !sb.is_fsst) {
                    const uint32_t min_len = (sa.len < sb.len) ? sa.len : sb.len;
                    for (uint32_t i = str_start_off; i < min_len; ++i) {
                        if (sa.ptr[i] != sb.ptr[i]) return (sa.ptr[i] < sb.ptr[i]) ? -1 : 1;
                    }
                    return (sa.len < sb.len) ? -1 : ((sa.len > sb.len) ? 1 : 0);
                }
                if (sa.is_fsst && !sb.is_fsst) {
                    return tenzza::tl::FsstCompareFlat(sa.ptr, 0u, sa.len, sym_a, slen_a, sb.ptr,
                                                       sb.len);
                }
                if (!sa.is_fsst && sb.is_fsst) {
                    return -tenzza::tl::FsstCompareFlat(sb.ptr, 0u, sb.len, sym_b, slen_b, sa.ptr,
                                                        sa.len);
                }
                return tenzza::tl::FsstCompareFsst(sa.ptr, 0u, sa.len, sym_a, slen_a, sb.ptr, 0u,
                                                   sb.len, sym_b, slen_b);
            }
            const uint8_t *pa = nullptr, *pb = nullptr;
            uint32_t la = 0u, lb = 0u;
            ResolveVarcharSpan(col, row_a, pa, la);
            ResolveVarcharSpan(col, row_b, pb, lb);
            const uint32_t min_len = (la < lb) ? la : lb;
            for (uint32_t i = str_start_off; i < min_len; ++i) {
                if (pa[i] != pb[i]) return (pa[i] < pb[i]) ? -1 : 1;
            }
            return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
        }
        const uint64_t ka = CanonicalOrderU64(col, row_a, row_a);
        const uint64_t kb = CanonicalOrderU64(col, row_b, row_b);
        return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
    }

    __device__ inline bool LessAfterKey0Prefix(uint32_t row_a, uint32_t row_b,
                                               bool k0_valid_tie_long) const {
        if (k0_valid_tie_long) {
            const SortKeyColDev &col0 = keys[0];
            const int cmp0 = CompareKeyDirect(col0, row_a, row_b, kRadix257Bytes);
            if (cmp0 != 0) return (col0.descending != 0u) ? (cmp0 > 0) : (cmp0 < 0);
        }
        for (uint32_t k = 1u; k < num_keys; ++k) {
            const SortKeyColDev &col = keys[k];
            if (col.dtype == TENZZA_DTYPE_VARCHAR && col.use_exact_lex_dict == 0u &&
                col.is_flex_str != 0u) {
                const uint64_t *sym_a = nullptr, *sym_b = nullptr;
                const uint8_t *slen_a = nullptr, *slen_b = nullptr;
                const auto sa =
                    tenzza::storage::internal::ReadFlexStrRowDev(col.flex_str, row_a, sym_a, slen_a);
                const auto sb =
                    tenzza::storage::internal::ReadFlexStrRowDev(col.flex_str, row_b, sym_b, slen_b);
                const bool va = (sa.is_null == 0u);
                const bool vb = (sb.is_null == 0u);
                if (va != vb) return (col.nulls_last != 0u) ? va : !va;
                if (!va) continue;
                int cmp = 0;
                if (!sa.is_fsst && !sb.is_fsst) {
                    const uint32_t min_len = (sa.len < sb.len) ? sa.len : sb.len;
                    for (uint32_t i = 0u; i < min_len; ++i) {
                        if (sa.ptr[i] != sb.ptr[i]) {
                            cmp = (sa.ptr[i] < sb.ptr[i]) ? -1 : 1;
                            break;
                        }
                    }
                    if (cmp == 0) cmp = (sa.len < sb.len) ? -1 : ((sa.len > sb.len) ? 1 : 0);
                } else if (sa.is_fsst && !sb.is_fsst) {
                    cmp = tenzza::tl::FsstCompareFlat(sa.ptr, 0u, sa.len, sym_a, slen_a, sb.ptr,
                                                      sb.len);
                } else if (!sa.is_fsst && sb.is_fsst) {
                    cmp = -tenzza::tl::FsstCompareFlat(sb.ptr, 0u, sb.len, sym_b, slen_b, sa.ptr,
                                                       sa.len);
                } else {
                    cmp = tenzza::tl::FsstCompareFsst(sa.ptr, 0u, sa.len, sym_a, slen_a, sb.ptr, 0u,
                                                      sb.len, sym_b, slen_b);
                }
                if (cmp != 0) return (col.descending != 0u) ? (cmp > 0) : (cmp < 0);
            } else {
                const bool va = RowValidCol(col, row_a, row_a);
                const bool vb = RowValidCol(col, row_b, row_b);
                if (va != vb) return (col.nulls_last != 0u) ? va : !va;
                if (!va) continue;
                const int cmp = CompareKeyDirect(col, row_a, row_b, 0u);
                if (cmp != 0) return (col.descending != 0u) ? (cmp > 0) : (cmp < 0);
            }
        }
        return (stable_tiebreak != 0u) ? (row_a < row_b) : false;
    }
};


struct MultiKeyRowCompare {
    const SortKeyColDev *keys;
    uint32_t num_keys;
    uint8_t stable_tiebreak;

    __host__ __device__ __noinline__ int CompareKeyValue(const SortKeyColDev &col, uint32_t slot_a,
                                                   uint32_t slot_b, uint32_t row_a,
                                                   uint32_t row_b) const {
        if (col.use_exact_lex_dict != 0u) {
            uint32_t a = 0u;
            uint32_t b = 0u;
            if (col.is_transient_dict != 0u) {
                (void)ResolveTransientDictCode(col, row_a, a);
                (void)ResolveTransientDictCode(col, row_b, b);
            } else {
                a = static_cast<const uint32_t *>(col.data)[row_a];
                b = static_cast<const uint32_t *>(col.data)[row_b];
            }
            return (a < b) ? -1 : ((a > b) ? 1 : 0);
        }
        if (col.dtype == TENZZA_DTYPE_I128) {
            const TenzzaI128 a = static_cast<const TenzzaI128 *>(col.data)[row_a];
            const TenzzaI128 b = static_cast<const TenzzaI128 *>(col.data)[row_b];
            return tenzza::runtime::semantics::CmpI128(tenzza::runtime::semantics::SignedI128{a.lo, a.hi},
                                           tenzza::runtime::semantics::SignedI128{b.lo, b.hi});
        }
        if (col.dtype == TENZZA_DTYPE_VARCHAR) {
            const uint64_t ra = col.radix257_keys[slot_a] & kRadix257Mask57;
            const uint64_t rb = col.radix257_keys[slot_b] & kRadix257Mask57;
            if (ra != rb) return (ra < rb) ? -1 : 1;
            if (col.is_flex_str != 0u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                const uint64_t *sym_a = nullptr, *sym_b = nullptr;
                const uint8_t *slen_a = nullptr, *slen_b = nullptr;
                const auto sa =
                    tenzza::storage::internal::ReadFlexStrRowDev(col.flex_str, row_a, sym_a, slen_a);
                const auto sb =
                    tenzza::storage::internal::ReadFlexStrRowDev(col.flex_str, row_b, sym_b, slen_b);
                if (!sa.is_fsst && !sb.is_fsst) {
                    if (sa.len <= kRadix257Bytes && sb.len <= kRadix257Bytes) return 0;
                    const uint32_t min_len = (sa.len < sb.len) ? sa.len : sb.len;
                    for (uint32_t i = kRadix257Bytes; i < min_len; ++i) {
                        if (sa.ptr[i] != sb.ptr[i]) return (sa.ptr[i] < sb.ptr[i]) ? -1 : 1;
                    }
                    return (sa.len < sb.len) ? -1 : ((sa.len > sb.len) ? 1 : 0);
                }
                if (sa.is_fsst && !sb.is_fsst) {
                    return tenzza::tl::FsstCompareFlat(sa.ptr, 0u, sa.len, sym_a, slen_a, sb.ptr,
                                                    sb.len);
                }
                if (!sa.is_fsst && sb.is_fsst) {
                    return -tenzza::tl::FsstCompareFlat(sb.ptr, 0u, sb.len, sym_b, slen_b, sa.ptr,
                                                     sa.len);
                }
                return tenzza::tl::FsstCompareFsst(sa.ptr, 0u, sa.len, sym_a, slen_a, sb.ptr, 0u,
                                                sb.len, sym_b, slen_b);
#else
                return 0;
#endif
            }
            const uint8_t *pa = nullptr;
            const uint8_t *pb = nullptr;
            uint32_t la = 0u, lb = 0u;
            ResolveVarcharSpan(col, row_a, pa, la);
            ResolveVarcharSpan(col, row_b, pb, lb);
            if (la <= kRadix257Bytes && lb <= kRadix257Bytes) return 0;
            const uint32_t min_len = (la < lb) ? la : lb;
            for (uint32_t i = kRadix257Bytes; i < min_len; ++i) {
                if (pa[i] != pb[i]) return (pa[i] < pb[i]) ? -1 : 1;
            }
            return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
        }
        const uint64_t ka = CanonicalOrderU64(col, slot_a, row_a);
        const uint64_t kb = CanonicalOrderU64(col, slot_b, row_b);
        return (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
    }

    __host__ __device__ __noinline__ bool Less(uint32_t slot_a, uint32_t slot_b) const {
        for (uint32_t k = 0u; k < num_keys; ++k) {
            const SortKeyColDev &col = keys[k];
            const uint32_t row_a = ResolveSlotRow(col, slot_a);
            const uint32_t row_b = ResolveSlotRow(col, slot_b);
            const bool va = RowValidCol(col, slot_a, row_a);
            const bool vb = RowValidCol(col, slot_b, row_b);
            if (va != vb) return (col.nulls_last != 0u) ? va : !va;
            if (!va) continue;
            const int cmp = CompareKeyValue(col, slot_a, slot_b, row_a, row_b);
            if (cmp != 0) return (col.descending != 0u) ? (cmp > 0) : (cmp < 0);
        }
        if (stable_tiebreak != 0u) {
            return slot_a < slot_b;
        }
        return false;
    }

    __host__ __device__ inline bool operator()(uint32_t slot_a, uint32_t slot_b) const {
        return Less(slot_a, slot_b);
    }
};

// ---------------------------------------------------------------------------
// Cross-TU Entry Points (sort_topk_fast.hip & sort_run_resolve.hip)
// ---------------------------------------------------------------------------

bool TryBuildFixedCompDirectView(
    const std::shared_ptr<tenzza::storage::internal::GpuFixedCompCol> &fc, int32_t dtype,
    uint64_t n, int32_t device_id, FixedCompColView &view_out, uint8_t &has_nulls_out);

TopKFastResult TryTopKFastAndCascade(
    const SortKeyColDev *keys_host, uint32_t num_keys,
    const std::vector<PreparedSortExprKey> &expr_keys, const int32_t *key_to_expr_idx, uint64_t n,
    const uint64_t *d_filter_mask, uint64_t offset_m, uint64_t limit_k, uint8_t stable_tiebreak,
    int32_t device_id, tenzza::runtime::arena_pool::ExecSlotLease &sc_out,
    uint32_t *d_direct_out_row_ids = nullptr);

int32_t ResolveLongVarcharFullSort(
    uint32_t *&d_cur, uint32_t *&d_nxt, uint64_t *d_rad_in, uint64_t *d_rad_out, void *d_temp,
    size_t temp_alloc, uint32_t *d_aux_flags, uint8_t *h_meta, size_t h_meta_cap,
    const SortKeyColDev *keys_host, SortKeyColDev *d_keys_desc, uint32_t num_keys,
    const uint32_t *h_has_long_per_key, uint64_t sort_n, uint64_t slice_begin, uint64_t slice_end,
    MultiKeyRowCompare cmp, hipStream_t stream, const uint32_t *h_suffix12_done = nullptr);

hipError_t QueryMultiKeyMergeSortTempBytes(size_t n_sz, uint32_t num_keys, uint8_t stable_tiebreak,
                                           size_t &temp_bytes_out);

hipError_t RunMultiKeyFallbackMergeSort(void *d_temp, size_t &temp_bytes, uint32_t *d_rows_a,
                                        uint32_t *d_rows_b, size_t n_sz, MultiKeyRowCompare cmp,
                                        hipStream_t stream);

} // namespace tenzza::sort
