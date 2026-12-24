// SPDX-License-Identifier: Apache-2.0
// Shared device/host helpers and input resolvers for string_extended_ops.hip.
#pragma once

#include "tenzza_string_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"
#include "string/string_unicode_case_lut.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tenzza::string::ext {



using tenzza::storage::internal::GpuColEntry;
using tenzza::storage::internal::GpuVarcharDictCol;
using tenzza::storage::internal::GpuVarcharNativeCompCol;
using tenzza::storage::internal::VarcharNativeSegDesc;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
constexpr uint64_t kMaxExtOutBytes = 0xF0000000ULL; // 3.75 GiB cap before allocating b_data
constexpr uint32_t kFsstStreamMatchMax = 64u;       // power-of-2 ring buffer for REPLACE/SPLIT_PART
constexpr uint32_t kFsstStackBufBytes = 4096u;      // stack fallback for REGEXP / >64B pattern
constexpr uint32_t kExtFlagOvf = 1u;
constexpr uint32_t kExtFlagUnsup = 2u;

inline size_t AlignUp(size_t n) { return (n + kScratchAlign - 1u) & ~(kScratchAlign - 1u); }

inline bool MulOverflow(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (std::numeric_limits<size_t>::max() / a)) return true;
    *out = a * b;
    return false;
}

inline bool AddAligned(size_t &total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    const size_t min_raw = (raw == 0u) ? kScratchAlign : raw;
    if (min_raw > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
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
    if (items == 0u) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1u) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0 || device_id < 0 || device_id >= count ||
        HipFail(hipSetDevice(device_id))) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    return TENZZA_STRING_OK;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need > tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes) ? tenzza::runtime::arena_pool::ExecLane::HEAVY
                                                               : tenzza::runtime::arena_pool::ExecLane::FAST;
}

struct DefaultStreamFence {
    hipEvent_t ev = nullptr;
    bool Wait(hipStream_t stream) {
        return !HipFail(hipEventCreateWithFlags(&ev, hipEventDisableTiming)) &&
               !HipFail(hipEventRecord(ev, nullptr)) &&
               !HipFail(hipStreamWaitEvent(stream, ev, 0u));
    }
    ~DefaultStreamFence() {
        if (ev) (void)hipEventDestroy(ev);
    }
};

struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t s) : stream(s) {}
    ~StreamSyncGuard() {
        if (dirty && stream) (void)hipStreamSynchronize(stream);
    }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;
    BumpAlloc(uint8_t *p, size_t c) : base(p), cap(c) {}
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
        return MulOverflow(count, sizeof(T), &bytes) ? nullptr
                                                     : static_cast<T *>(AllocBytes(bytes));
    }
};

struct ScopedDeviceBuf {
    void *ptr = nullptr;
    int32_t dev = 0;
    hipStream_t stream = nullptr;
    bool stream_bound = false;
    bool synced = false;
    ScopedDeviceBuf() noexcept = default;
    explicit ScopedDeviceBuf(int32_t d) noexcept : dev(d) {}
    ScopedDeviceBuf(int32_t d, hipStream_t s) noexcept
        : dev(d), stream(s), stream_bound(true) {}
    ScopedDeviceBuf(const ScopedDeviceBuf &) = delete;
    ScopedDeviceBuf &operator=(const ScopedDeviceBuf &) = delete;
    ScopedDeviceBuf(ScopedDeviceBuf &&o) noexcept
        : ptr(o.ptr),
          dev(o.dev),
          stream(o.stream),
          stream_bound(o.stream_bound),
          synced(o.synced) {
        o.ptr = nullptr;
        o.stream = nullptr;
        o.stream_bound = false;
        o.synced = false;
    }
    ScopedDeviceBuf &operator=(ScopedDeviceBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            dev = o.dev;
            stream = o.stream;
            stream_bound = o.stream_bound;
            synced = o.synced;
            o.ptr = nullptr;
            o.stream = nullptr;
            o.stream_bound = false;
            o.synced = false;
        }
        return *this;
    }
    void BindStream(hipStream_t s) noexcept {
        if (ptr != nullptr && stream_bound && !synced && stream != s) {
            tenzza::runtime::SyncStreamOnDevice(dev, stream);
        }
        stream = s;
        stream_bound = true;
        synced = false;
    }
    void MarkSynced() noexcept { synced = true; }
    bool Alloc(uint64_t bytes) {
        Reset();
        synced = false;
        if (bytes == 0ULL) return true;
        return tenzza_device_alloc(bytes, &ptr, dev) == TENZZA_PRIM_OK && ptr != nullptr;
    }
    bool Alloc(uint64_t bytes, hipStream_t s) {
        Reset();
        stream = s;
        stream_bound = true;
        synced = false;
        if (bytes == 0ULL) return true;
        return tenzza_device_alloc(bytes, &ptr, dev) == TENZZA_PRIM_OK && ptr != nullptr;
    }
    void Reset() noexcept {
        if (ptr) {
            void *p = ptr;
            ptr = nullptr;
            if (synced || !stream_bound) {
                (void)tenzza_device_free(p, dev);
            } else {
                (void)tenzza::runtime::DeviceFreeOnStream(p, dev, stream);
            }
        }
        synced = false;
    }
    void *Release() noexcept {
        void *p = ptr;
        ptr = nullptr;
        synced = false;
        return p;
    }
    template <typename T>
    T *As() const noexcept {
        return static_cast<T *>(ptr);
    }
    ~ScopedDeviceBuf() { Reset(); }
};

inline void ResetOutView(TenzzaColumnView *dst, int32_t dtype) {
    *dst = TenzzaColumnView{};
    dst->dtype = dtype;
    dst->storage_kind = TENZZA_STORAGE_FLAT;
}

__host__ __device__ __forceinline__ uint64_t NumBitmaskWords(uint64_t rows) {
    return (rows + 63ULL) >> 6u;
}

// ---------------------------------------------------------------------------
// Unified Device String Column Reader (FLAT, VARCHAR_DICT, VARCHAR_NATIVE_REF)
// ---------------------------------------------------------------------------

enum ExtStrKind : uint8_t {
    kInFlat = 0u,
    kInGlobalDict = 1u,
    kInVNativeNoFsst = 2u,
    kInConstNull = 3u,
    kInVNativeFsst = 4u,
    kInTransientDict = 5u,
};

struct ExtStrInputDev {
    uint8_t kind = kInConstNull;
    uint8_t _pad[3]{};
    uint32_t num_segs_or_unique = 0u;
    uint64_t row_count = 0ULL;
    uint64_t byte_count = 0ULL;
    // Flat / GlobalDict / VNative / TransientDict shared pointers
    const uint8_t *d_bytes = nullptr;
    const uint32_t *d_offsets = nullptr;   // flat offsets, dict_off, or vnative d_idx
    const uint32_t *d_lengths = nullptr;   // flat lengths, dict_len, or nullptr
    const uint32_t *d_codes = nullptr;     // global or transient dict row codes
    const uint64_t *d_valid_bits = nullptr;
    const uint64_t *d_dict_valid_bits = nullptr;
    const int32_t *d_indexed_row_ids = nullptr;
    const VarcharNativeSegDesc *d_segs = nullptr;
    const uint8_t *d_packed = nullptr;
    // Inline FSST pointers (populated when kind == kInVNativeFsst)
    const uint64_t *d_fsst_syms = nullptr;
    const uint8_t *d_fsst_slens = nullptr;
    const uint32_t *d_fsst_coffs = nullptr;
    const uint32_t *d_fsst_clens = nullptr;
    // Contiguous row-range slice base offset (0 for full column).
    uint64_t row_offset = 0ULL;
};

struct BlockVNativeSegCache {
    VarcharNativeSegDesc seg{};
    uint32_t seg_idx = 0xFFFFFFFFu;
    uint32_t uniform = 0u;
};

struct ExtStrRowRawOrFsst {
    const uint8_t *ptr = nullptr;
    const uint64_t *fsst_syms = nullptr;
    const uint8_t *fsst_slens = nullptr;
    uint32_t len = 0u;
    uint8_t is_fsst = 0u;
    uint8_t _pad[3]{};
};

struct ExtBoolInputDev {
    const uint8_t *d_data = nullptr;
    const uint64_t *d_valid_bits = nullptr;
    uint64_t row_count = 0ULL;
    uint8_t const_null = 0u;
    uint8_t _pad[7]{};
};

__device__ __forceinline__ bool EvalBoolInputDev(const ExtBoolInputDev &c, uint64_t row) {
    if (c.const_null != 0u) return false;
    const uint64_t r = (c.row_count == 1ULL) ? 0ULL : row;
    if (!tenzza::runtime::prim::BitmaskRowValid(c.d_valid_bits, r)) return false;
    return c.d_data != nullptr && c.d_data[r] != 0u;
}

__device__ __forceinline__ uint32_t FindVNativeSegDev(const VarcharNativeSegDesc *d_segs,
                                                      uint32_t num_segs, uint64_t abs_row) {
    uint32_t lo = 0u;
    uint32_t hi = num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t rs = d_segs[mid].row_start;
        if (abs_row < rs) {
            hi = mid;
        } else if (abs_row >= rs + static_cast<uint64_t>(d_segs[mid].row_count)) {
            lo = mid + 1u;
        } else {
            return mid;
        }
    }
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ bool ReadVNativeRowWithSegDev(const ExtStrInputDev &in,
                                                         const VarcharNativeSegDesc &seg,
                                                         uint64_t abs_row,
                                                         ExtStrRowRawOrFsst &out) {
    const uint32_t local_r = static_cast<uint32_t>(abs_row - seg.row_start);
    const uint64_t *vwords = (seg.valid_kind == TENZZA_VALID_BITMASK && in.d_valid_bits)
                                 ? (in.d_valid_bits + (seg.valid_off >> 3u))
                                 : nullptr;
    if (seg.encoding == TENZZA_VNATIVE_SEG_FSST) {
        if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, local_r)) return false;
        if (!seg.has_symtable || !in.d_fsst_coffs || !in.d_fsst_clens || !in.d_fsst_syms ||
            !in.d_fsst_slens || !in.d_bytes) {
            return true; // valid empty string ""
        }
        const uint32_t clen = in.d_fsst_clens[seg.fsst_row_off + static_cast<uint64_t>(local_r)];
        if (clen == 0u) return true; // valid empty string ""
        const uint32_t coff = in.d_fsst_coffs[seg.fsst_row_off + static_cast<uint64_t>(local_r)];
        const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
        out.ptr = in.d_bytes + seg.bytes_off + static_cast<size_t>(coff);
        out.fsst_syms = in.d_fsst_syms + fbase;
        out.fsst_slens = in.d_fsst_slens + fbase;
        out.len = clen;
        out.is_fsst = 1u;
        return true;
    }
    const uint8_t *seg_bytes = in.d_bytes ? (in.d_bytes + seg.bytes_off) : nullptr;
    const uint32_t *seg_idx_buf = in.d_offsets ? (in.d_offsets + seg.idx_off) : nullptr;
    if (seg.encoding == TENZZA_VNATIVE_SEG_LOCAL_DICT ||
        seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST) {
        if (!tenzza::tl::ValidityBitIsValid(seg.valid_kind, vwords, local_r)) return false;
        const uint8_t *seg_packed = in.d_packed ? (in.d_packed + seg.packed_off) : nullptr;
        const uint32_t code = tenzza::tl::UnpackBitpackedU32(seg_packed, local_r, seg.bit_width);
        if (code == 0u || code >= seg.num_entries) return false;
        const auto sp = tenzza::tl::VarcharNativeReadLocalDictEntry(
            code, seg.num_entries, seg.empty_code, seg.bytes_len, seg_idx_buf, seg_bytes);
        if (sp.is_null) return false;
        out.ptr = sp.ptr;
        out.len = sp.len;
        if (seg.encoding == TENZZA_VNATIVE_SEG_DICT_FSST && sp.len > 0u && seg.has_symtable &&
            in.d_fsst_syms != nullptr && in.d_fsst_slens != nullptr) {
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            out.fsst_syms = in.d_fsst_syms + fbase;
            out.fsst_slens = in.d_fsst_slens + fbase;
            out.is_fsst = 1u;
        }
        return true;
    }
    const auto sp = tenzza::tl::VarcharNativeReadBackwards(
        seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
        seg.empty_code, seg.bytes_len, nullptr, seg_idx_buf, seg_bytes, nullptr, nullptr, vwords,
        local_r);
    if (sp.is_null) return false;
    out.ptr = sp.ptr;
    out.len = sp.len;
    return true;
}

__device__ __forceinline__ void LoadBlockVNativeSegCache(const ExtStrInputDev &in,
                                                         uint64_t block_row,
                                                         uint64_t total_rows,
                                                         BlockVNativeSegCache &s_cache) {
    __syncthreads();
    if ((in.kind == kInVNativeNoFsst || in.kind == kInVNativeFsst) &&
        in.num_segs_or_unique > 0u && block_row < total_rows) {
        if (threadIdx.x == 0u) {
            const uint64_t r0 = in.row_offset + block_row;
            const uint64_t block_end =
                (block_row + kBlockThreads < total_rows) ? (block_row + kBlockThreads) : total_rows;
            const uint64_t r_last = in.row_offset + block_end - 1ULL;
            const uint32_t si = FindVNativeSegDev(in.d_segs, in.num_segs_or_unique, r0);
            if (si != 0xFFFFFFFFu) {
                const VarcharNativeSegDesc seg = in.d_segs[si];
                if (r_last < seg.row_start + static_cast<uint64_t>(seg.row_count)) {
                    s_cache.seg = seg;
                    s_cache.seg_idx = si;
                    s_cache.uniform = 1u;
                } else {
                    s_cache.seg_idx = 0xFFFFFFFFu;
                    s_cache.uniform = 0u;
                }
            } else {
                s_cache.seg_idx = 0xFFFFFFFFu;
                s_cache.uniform = 0u;
            }
        }
    } else if (threadIdx.x == 0u) {
        s_cache.seg_idx = 0xFFFFFFFFu;
        s_cache.uniform = 0u;
    }
    __syncthreads();
}

__device__ __forceinline__ bool ReadExtStrRowSpanCachedDev(const ExtStrInputDev &in, uint64_t row,
                                                           const BlockVNativeSegCache *cache_opt,
                                                           ExtStrRowRawOrFsst &out) {
    out = ExtStrRowRawOrFsst{};
    if (in.kind == kInConstNull || in.row_count == 0ULL) return false;
    const uint64_t r = (in.row_count == 1ULL && in.row_offset == 0ULL) ? 0ULL : (in.row_offset + row);
    if (in.kind == kInFlat) {
        if (!tenzza::runtime::prim::BitmaskRowValid(in.d_valid_bits, r)) return false;
        const uint32_t off = in.d_offsets[r];
        const uint32_t len = in.d_lengths ? in.d_lengths[r] : (in.d_offsets[r + 1ULL] - off);
        out.ptr = (len > 0u) ? (in.d_bytes + off) : nullptr;
        out.len = len;
        return true;
    }
    if (in.kind == kInGlobalDict) {
        const uint32_t code = in.d_codes[r];
        if (code == 0xFFFFFFFFu) return false;
        if (code == 0u || code > in.num_segs_or_unique) return true;
        const uint32_t len = in.d_lengths[code];
        out.ptr = (len > 0u) ? (in.d_bytes + in.d_offsets[code]) : nullptr;
        out.len = len;
        return true;
    }
    if (in.kind == kInTransientDict) {
        uint64_t src_r = r;
        if (in.d_indexed_row_ids != nullptr) {
            const int32_t mapped = in.d_indexed_row_ids[r];
            if (mapped < 0) return false;
            src_r = static_cast<uint64_t>(mapped);
        }
        if (!tenzza::runtime::prim::BitmaskRowValid(in.d_valid_bits, src_r)) return false;
        const uint32_t code = in.d_codes[src_r];
        if (code == 0xFFFFFFFFu || code >= in.num_segs_or_unique) return false;
        if (!tenzza::runtime::prim::BitmaskRowValid(in.d_dict_valid_bits, code)) return false;
        const uint32_t off = in.d_offsets[code];
        const uint32_t len = in.d_lengths ? in.d_lengths[code] : (in.d_offsets[code + 1u] - off);
        out.ptr = (len > 0u) ? (in.d_bytes + off) : nullptr;
        out.len = len;
        return true;
    }
    if (cache_opt != nullptr && cache_opt->uniform != 0u) {
        return ReadVNativeRowWithSegDev(in, cache_opt->seg, r, out);
    }
    const uint32_t seg_idx = FindVNativeSegDev(in.d_segs, in.num_segs_or_unique, r);
    if (seg_idx == 0xFFFFFFFFu) return false;
    return ReadVNativeRowWithSegDev(in, in.d_segs[seg_idx], r, out);
}

__device__ __forceinline__ bool ReadExtStrRowSpanDev(const ExtStrInputDev &in, uint64_t row,
                                                     ExtStrRowRawOrFsst &out) {
    return ReadExtStrRowSpanCachedDev(in, row, nullptr, out);
}

__device__ __forceinline__ void PackBlockValidBits(uint8_t *s_valid, uint8_t vf, uint64_t block_row,
                                                   uint64_t total_rows, uint64_t *dst_valid) {
    if (!dst_valid) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = vf;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t word_idx = (block_row >> 6u) + static_cast<uint64_t>(tid);
        if ((word_idx << 6u) < total_rows) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (s_valid[base + b] != 0u) word |= (1ULL << b);
            }
            dst_valid[word_idx] = word;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void BlockAccumBytes(uint64_t *s_bytes, uint64_t local_bytes,
                                                unsigned long long *d_total_bytes) {
    const uint32_t tid = threadIdx.x;
    s_bytes[tid] = local_bytes;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
}

__device__ __forceinline__ void CopyBytesSimple(uint8_t *dp, const uint8_t *sp, uint32_t len) {
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, sp + i, 8u);
        __builtin_memcpy(dp + i, &w, 8u);
    }
    for (; i < len; ++i) dp[i] = sp[i];
}

__device__ __forceinline__ bool BytesEqDev(const uint8_t *a, const uint8_t *b, uint32_t len) {
    uint32_t i = 0u;
    for (; i + 4u <= len; i += 4u) {
        uint32_t wa = 0u, wb = 0u;
        __builtin_memcpy(&wa, a + i, 4u);
        __builtin_memcpy(&wb, b + i, 4u);
        if (wa != wb) return false;
    }
    for (; i < len; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Zero-Allocation Inline Streaming FSST Device Helpers
// ---------------------------------------------------------------------------

struct ExtFsstCursor {
    uint32_t ci = 0u;
    uint32_t rem = 0u;
    uint32_t byte_pos = 0u;
    uint64_t word = 0ULL;

    __device__ __forceinline__ bool NextByte(const uint8_t *p, uint32_t clen,
                                             const uint64_t *syms, const uint8_t *slens,
                                             uint8_t &out_b) {
        while (rem == 0u) {
            if (ci >= clen) return false;
            const uint8_t c = p[ci];
            if (c == 255u) {
                if (ci + 1u < clen) {
                    out_b = p[ci + 1u];
                    ci += 2u;
                    ++byte_pos;
                    return true;
                }
                ci += 2u;
                return false;
            }
            word = syms[c];
            rem = static_cast<uint32_t>(slens[c]);
            ++ci;
        }
        out_b = static_cast<uint8_t>(word & 0xFFu);
        word >>= 8u;
        --rem;
        ++byte_pos;
        return true;
    }

    __device__ __forceinline__ bool SkipTo(uint32_t target, const uint8_t *p, uint32_t clen,
                                           const uint64_t *syms, const uint8_t *slens) {
        if (byte_pos > target) return false;
        if (rem > 0u) {
            const uint32_t need = target - byte_pos;
            if (need < rem) {
                word >>= (need << 3u);
                rem -= need;
                byte_pos = target;
                return true;
            }
            byte_pos += rem;
            rem = 0u;
            word = 0ULL;
        }
        while (byte_pos < target) {
            if (ci >= clen) return false;
            const uint8_t c = p[ci];
            if (c == 255u) {
                if (ci + 1u >= clen) {
                    ci += 2u;
                    return false;
                }
                ++byte_pos;
                ci += 2u;
            } else {
                const uint32_t L = static_cast<uint32_t>(slens[c]);
                if (byte_pos + L <= target) {
                    byte_pos += L;
                    ++ci;
                } else {
                    const uint32_t drop = target - byte_pos;
                    word = syms[c] >> (drop << 3u);
                    rem = L - drop;
                    byte_pos = target;
                    ++ci;
                    return true;
                }
            }
        }
        return byte_pos == target;
    }
};

__device__ __forceinline__ uint64_t ExtFsstMeasureLen64(const uint8_t *p, uint32_t clen,
                                                        const uint8_t *slens) {
    uint64_t out = 0ULL;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) ++out;
            i += 2u;
        } else {
            out += static_cast<uint64_t>(slens[c]);
            ++i;
        }
    }
    return out;
}

__device__ __forceinline__ void ExtFsstDecodeSliceTo(const uint8_t *p, uint32_t clen,
                                                     const uint64_t *syms, const uint8_t *slens,
                                                     uint32_t sbegin, uint32_t slen, uint8_t *dst) {
    if (slen == 0u || clen == 0u) return;
    ExtFsstCursor cur{};
    if (!cur.SkipTo(sbegin, p, clen, syms, slens)) return;
    uint32_t k = 0u;
    while (k < slen && cur.rem > 0u) {
        dst[k++] = static_cast<uint8_t>(cur.word & 0xFFu);
        cur.word >>= 8u;
        --cur.rem;
    }
    while (k < slen && cur.ci < clen) {
        const uint8_t c = p[cur.ci];
        if (c == 255u) {
            if (cur.ci + 1u < clen) {
                dst[k++] = p[cur.ci + 1u];
            } else {
                break;
            }
            cur.ci += 2u;
        } else {
            uint64_t w = syms[c];
            const uint32_t L = static_cast<uint32_t>(slens[c]);
            const uint32_t take = (L <= slen - k) ? L : (slen - k);
            for (uint32_t j = 0u; j < take; ++j) {
                dst[k++] = static_cast<uint8_t>(w & 0xFFu);
                w >>= 8u;
            }
            ++cur.ci;
        }
    }
}

__device__ __forceinline__ bool MeasureExtStrRowLenDev(const ExtStrInputDev &in, uint64_t row,
                                                       uint64_t &out_len) {
    ExtStrRowRawOrFsst sp{};
    if (!ReadExtStrRowSpanDev(in, row, sp)) {
        out_len = 0ULL;
        return false;
    }
    out_len = sp.is_fsst ? ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens)
                         : static_cast<uint64_t>(sp.len);
    return true;
}

__device__ __forceinline__ uint32_t CopyExtStrRowSpanDev(const ExtStrRowRawOrFsst &sp,
                                                         uint8_t *dp) {
    if (sp.len == 0u) return 0u;
    if (!sp.is_fsst) {
        CopyBytesSimple(dp, sp.ptr, sp.len);
        return sp.len;
    }
    return tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dp, 0u);
}

__device__ __forceinline__ void CopyExtStrRowBytesDev(const ExtStrInputDev &in, uint64_t row,
                                                      uint8_t *dp) {
    ExtStrRowRawOrFsst sp{};
    if (!ReadExtStrRowSpanDev(in, row, sp)) return;
    (void)CopyExtStrRowSpanDev(sp, dp);
}

__device__ __forceinline__ void CopyExtStrRowSliceDev(const ExtStrInputDev &in, uint64_t row,
                                                      uint32_t rel_off, uint32_t slice_len,
                                                      uint8_t *dp) {
    if (slice_len == 0u) return;
    ExtStrRowRawOrFsst sp{};
    if (!ReadExtStrRowSpanDev(in, row, sp)) return;
    if (sp.is_fsst) {
        ExtFsstDecodeSliceTo(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, rel_off, slice_len, dp);
    } else if (sp.ptr != nullptr) {
        CopyBytesSimple(dp, sp.ptr + rel_off, slice_len);
    }
}

// ---------------------------------------------------------------------------
// Unified REPLACE & SPLIT_PART Device Helpers (Raw + Inline Streaming FSST)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool MeasureReplaceLenDev(const uint8_t *p, uint32_t len,
                                                     const uint8_t *from_p, uint32_t from_len,
                                                     uint32_t to_len, uint32_t &out_len) {
    if (from_len == 0u || len < from_len) {
        out_len = len;
        return true;
    }
    uint32_t pos = 0u;
    uint32_t matches = 0u;
    const uint8_t f0 = from_p[0];
    while (pos + from_len <= len) {
        if (p[pos] == f0 && (from_len == 1u || BytesEqDev(p + pos, from_p, from_len))) {
            ++matches;
            pos += from_len;
        } else {
            ++pos;
        }
    }
    const uint64_t rem = static_cast<uint64_t>(len) -
                         static_cast<uint64_t>(matches) * static_cast<uint64_t>(from_len);
    const uint64_t add = static_cast<uint64_t>(matches) * static_cast<uint64_t>(to_len);
    if (add > kMaxU32 - rem) {
        out_len = 0u;
        return false;
    }
    out_len = static_cast<uint32_t>(rem + add);
    return true;
}

__device__ __forceinline__ void CopyReplaceDev(uint8_t *dp, const uint8_t *p, uint32_t len,
                                               const uint8_t *from_p, uint32_t from_len,
                                               const uint8_t *to_p, uint32_t to_len) {
    if (from_len == 0u || len < from_len) {
        if (len > 0u) CopyBytesSimple(dp, p, len);
        return;
    }
    uint32_t pos = 0u;
    const uint8_t f0 = from_p[0];
    while (pos < len) {
        if (pos + from_len <= len && p[pos] == f0 &&
            (from_len == 1u || BytesEqDev(p + pos, from_p, from_len))) {
            if (to_len > 0u) {
                CopyBytesSimple(dp, to_p, to_len);
                dp += to_len;
            }
            pos += from_len;
        } else {
            *dp++ = p[pos++];
        }
    }
}

template <bool AllowLargeBuf>
__device__ __forceinline__ bool MeasureReplaceFsstDev(const ExtStrRowRawOrFsst &sp,
                                                      const uint8_t *from_p, uint32_t from_len,
                                                      uint32_t to_len, uint32_t &out_len,
                                                      bool &unsup_out) {
    unsup_out = false;
    out_len = 0u;
    if (from_len == 0u) {
        const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
        if (dlen > kMaxU32) return false;
        out_len = static_cast<uint32_t>(dlen);
        return true;
    }
    if (from_len == 1u) {
        const uint8_t f0 = from_p[0];
        ExtFsstCursor cur{};
        uint64_t out64 = 0ULL;
        uint8_t b = 0u;
        while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
            out64 += (b == f0) ? static_cast<uint64_t>(to_len) : 1ULL;
            if (out64 > kMaxU32) return false;
        }
        out_len = static_cast<uint32_t>(out64);
        return true;
    }
    if (from_len <= kFsstStreamMatchMax) {
        uint8_t win[kFsstStreamMatchMax];
        uint32_t head = 0u;
        uint32_t count = 0u;
        uint64_t out64 = 0ULL;
        const uint8_t f0 = from_p[0];
        ExtFsstCursor cur{};
        uint8_t b = 0u;
        while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
            win[(head + count) & (kFsstStreamMatchMax - 1u)] = b;
            ++count;
            if (count == from_len) {
                bool match = (win[head] == f0);
                if (match) {
                    for (uint32_t j = 1u; j < from_len; ++j) {
                        if (win[(head + j) & (kFsstStreamMatchMax - 1u)] != from_p[j]) {
                            match = false;
                            break;
                        }
                    }
                }
                if (match) {
                    out64 += static_cast<uint64_t>(to_len);
                    head = 0u;
                    count = 0u;
                } else {
                    ++out64;
                    head = (head + 1u) & (kFsstStreamMatchMax - 1u);
                    --count;
                }
                if (out64 > kMaxU32) return false;
            }
        }
        out64 += static_cast<uint64_t>(count);
        if (out64 > kMaxU32) return false;
        out_len = static_cast<uint32_t>(out64);
        return true;
    }
    const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
    if (dlen < static_cast<uint64_t>(from_len)) {
        if (dlen > kMaxU32) return false;
        out_len = static_cast<uint32_t>(dlen);
        return true;
    }
    if constexpr (AllowLargeBuf) {
        if (dlen <= kFsstStackBufBytes) {
            uint8_t dec_buf[kFsstStackBufBytes];
            const uint32_t dec_len = tenzza::tl::FsstDecompressTo(
                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
            return MeasureReplaceLenDev(dec_buf, dec_len, from_p, from_len, to_len, out_len);
        }
    }
    unsup_out = true;
    return true;
}

template <bool AllowLargeBuf>
__device__ __forceinline__ void CopyReplaceFsstDev(uint8_t *dp, const ExtStrRowRawOrFsst &sp,
                                                   const uint8_t *from_p, uint32_t from_len,
                                                   const uint8_t *to_p, uint32_t to_len) {
    if (from_len == 0u) {
        (void)tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dp, 0u);
        return;
    }
    if (from_len == 1u) {
        const uint8_t f0 = from_p[0];
        ExtFsstCursor cur{};
        uint8_t b = 0u;
        while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
            if (b == f0) {
                if (to_len > 0u) {
                    CopyBytesSimple(dp, to_p, to_len);
                    dp += to_len;
                }
            } else {
                *dp++ = b;
            }
        }
        return;
    }
    if (from_len <= kFsstStreamMatchMax) {
        uint8_t win[kFsstStreamMatchMax];
        uint32_t head = 0u;
        uint32_t count = 0u;
        const uint8_t f0 = from_p[0];
        ExtFsstCursor cur{};
        uint8_t b = 0u;
        while (cur.NextByte(sp.ptr, sp.len, sp.fsst_syms, sp.fsst_slens, b)) {
            win[(head + count) & (kFsstStreamMatchMax - 1u)] = b;
            ++count;
            if (count == from_len) {
                bool match = (win[head] == f0);
                if (match) {
                    for (uint32_t j = 1u; j < from_len; ++j) {
                        if (win[(head + j) & (kFsstStreamMatchMax - 1u)] != from_p[j]) {
                            match = false;
                            break;
                        }
                    }
                }
                if (match) {
                    if (to_len > 0u) {
                        CopyBytesSimple(dp, to_p, to_len);
                        dp += to_len;
                    }
                    head = 0u;
                    count = 0u;
                } else {
                    *dp++ = win[head];
                    head = (head + 1u) & (kFsstStreamMatchMax - 1u);
                    --count;
                }
            }
        }
        for (uint32_t j = 0u; j < count; ++j) {
            *dp++ = win[(head + j) & (kFsstStreamMatchMax - 1u)];
        }
        return;
    }
    const uint64_t dlen = ExtFsstMeasureLen64(sp.ptr, sp.len, sp.fsst_slens);
    if (dlen < static_cast<uint64_t>(from_len)) {
        (void)tenzza::tl::FsstDecompressTo(sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dp, 0u);
        return;
    }
    if constexpr (AllowLargeBuf) {
        if (dlen <= kFsstStackBufBytes) {
            uint8_t dec_buf[kFsstStackBufBytes];
            const uint32_t dec_len = tenzza::tl::FsstDecompressTo(
                sp.ptr, 0u, sp.len, sp.fsst_syms, sp.fsst_slens, dec_buf, 0u);
            CopyReplaceDev(dp, dec_buf, dec_len, from_p, from_len, to_p, to_len);
        }
    }
}

template <bool AllowLargeBuf>
__device__ __forceinline__ bool MeasureReplaceRowDev(const ExtStrRowRawOrFsst &sp,
                                                     const uint8_t *from_p, uint32_t from_len,
                                                     uint32_t to_len, uint32_t &out_len,
                                                     bool &unsup_out) {
    unsup_out = false;
    if (!sp.is_fsst) {
        return MeasureReplaceLenDev(sp.ptr, sp.len, from_p, from_len, to_len, out_len);
    }
    return MeasureReplaceFsstDev<AllowLargeBuf>(sp, from_p, from_len, to_len, out_len, unsup_out);
}

template <bool AllowLargeBuf>
__device__ __forceinline__ void CopyReplaceRowDev(uint8_t *dp, const ExtStrRowRawOrFsst &sp,
                                                  const uint8_t *from_p, uint32_t from_len,
                                                  const uint8_t *to_p, uint32_t to_len) {
    if (!sp.is_fsst) {
        CopyReplaceDev(dp, sp.ptr, sp.len, from_p, from_len, to_p, to_len);
        return;
    }
    CopyReplaceFsstDev<AllowLargeBuf>(dp, sp, from_p, from_len, to_p, to_len);
}

__device__ __forceinline__ void ComputeSplitPartSpanDev(const uint8_t *p, uint32_t len,
                                                        const uint8_t *delim, uint32_t delim_len,
                                                        int64_t part_idx, uint32_t &rel_off,
                                                        uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    if (len == 0u || part_idx == 0) return;

    if (delim_len == 0u) {
        // DuckDB 1.3.0: empty delimiter splits into individual UTF-8 codepoints.
        if (part_idx > 0) {
            const uint64_t target = static_cast<uint64_t>(part_idx) - 1ULL;
            if (target >= static_cast<uint64_t>(len)) return;
            uint64_t cp = 0ULL;
            for (uint32_t i = 0u; i < len; ++i) {
                if ((p[i] & 0xC0u) != 0x80u) {
                    if (cp == target) {
                        uint32_t end = i + 1u;
                        while (end < len && (p[end] & 0xC0u) == 0x80u) ++end;
                        rel_off = i;
                        out_len = end - i;
                        return;
                    }
                    ++cp;
                }
            }
            return;
        }
        const uint64_t k = static_cast<uint64_t>(-(part_idx + 1)) + 1ULL;
        if (k > static_cast<uint64_t>(len)) return;
        uint64_t cp = 0ULL;
        uint32_t end = len;
        for (uint32_t i = len; i > 0u;) {
            --i;
            if ((p[i] & 0xC0u) != 0x80u) {
                ++cp;
                if (cp == k) {
                    rel_off = i;
                    out_len = end - i;
                    return;
                }
                end = i;
            }
        }
        return;
    }

    uint64_t target_part = 0ULL;
    const uint8_t d0 = delim[0];
    if (part_idx > 0) {
        target_part = static_cast<uint64_t>(part_idx) - 1ULL;
    } else {
        const uint64_t k = static_cast<uint64_t>(-(part_idx + 1)) + 1ULL;
        uint64_t num_delims = 0ULL;
        uint32_t pos = 0u;
        while (pos + delim_len <= len) {
            if (p[pos] == d0 && (delim_len == 1u || BytesEqDev(p + pos, delim, delim_len))) {
                ++num_delims;
                pos += delim_len;
            } else {
                ++pos;
            }
        }
        const uint64_t num_parts = num_delims + 1ULL;
        if (k > num_parts) return;
        target_part = num_parts - k;
    }

    uint64_t cur_part = 0ULL;
    uint32_t part_start = 0u;
    uint32_t pos = 0u;
    while (pos + delim_len <= len) {
        if (p[pos] == d0 && (delim_len == 1u || BytesEqDev(p + pos, delim, delim_len))) {
            if (cur_part == target_part) {
                rel_off = part_start;
                out_len = pos - part_start;
                return;
            }
            ++cur_part;
            pos += delim_len;
            part_start = pos;
        } else {
            ++pos;
        }
    }
    if (cur_part == target_part) {
        rel_off = part_start;
        out_len = len - part_start;
    }
}

template <bool AllowLargeBuf>
__device__ __forceinline__ void ComputeSplitPartFsstDev(const ExtStrRowRawOrFsst &sp,
                                                        const uint8_t *delim, uint32_t delim_len,
                                                        int64_t part_idx, uint32_t &rel_off,
                                                        uint32_t &out_len, bool &unsup_out,
                                                        bool &ovf_out) {
    rel_off = 0u;
    out_len = 0u;
    unsup_out = false;
    ovf_out = false;
    if (sp.len == 0u || part_idx == 0) return;

    const uint8_t *p = sp.ptr;
    const uint32_t clen = sp.len;
    const uint64_t *syms = sp.fsst_syms;
    const uint8_t *slens = sp.fsst_slens;

    if (delim_len == 0u) {
        uint64_t target = 0ULL;
        if (part_idx > 0) {
            target = static_cast<uint64_t>(part_idx) - 1ULL;
        } else {
            const uint64_t k = static_cast<uint64_t>(-(part_idx + 1)) + 1ULL;
            uint64_t total_cp = 0ULL;
            ExtFsstCursor c0{};
            uint8_t b0 = 0u;
            while (c0.NextByte(p, clen, syms, slens, b0)) {
                if ((b0 & 0xC0u) != 0x80u) ++total_cp;
            }
            if (k > total_cp) return;
            target = total_cp - k;
        }
        ExtFsstCursor cur{};
        uint64_t cp = 0ULL;
        uint32_t start_off = 0u;
        bool found = false;
        uint8_t b = 0u;
        while (cur.NextByte(p, clen, syms, slens, b)) {
            const uint32_t pos = cur.byte_pos - 1u;
            if ((b & 0xC0u) != 0x80u) {
                if (found) {
                    rel_off = start_off;
                    out_len = pos - start_off;
                    return;
                }
                if (cp == target) {
                    start_off = pos;
                    found = true;
                }
                ++cp;
            }
        }
        if (found) {
            rel_off = start_off;
            out_len = cur.byte_pos - start_off;
        }
        return;
    }

    if (delim_len == 1u) {
        const uint8_t d0 = delim[0];
        uint64_t target_part = 0ULL;
        if (part_idx > 0) {
            target_part = static_cast<uint64_t>(part_idx) - 1ULL;
        } else {
            const uint64_t k = static_cast<uint64_t>(-(part_idx + 1)) + 1ULL;
            uint64_t num_delims = 0ULL;
            ExtFsstCursor c0{};
            uint8_t b0 = 0u;
            while (c0.NextByte(p, clen, syms, slens, b0)) {
                if (b0 == d0) ++num_delims;
            }
            const uint64_t num_parts = num_delims + 1ULL;
            if (k > num_parts) return;
            target_part = num_parts - k;
        }
        ExtFsstCursor cur{};
        uint64_t cur_part = 0ULL;
        uint32_t part_start = 0u;
        uint8_t b = 0u;
        while (cur.NextByte(p, clen, syms, slens, b)) {
            const uint32_t pos = cur.byte_pos - 1u;
            if (b == d0) {
                if (cur_part == target_part) {
                    rel_off = part_start;
                    out_len = pos - part_start;
                    return;
                }
                ++cur_part;
                part_start = cur.byte_pos;
            }
        }
        if (cur_part == target_part) {
            rel_off = part_start;
            out_len = cur.byte_pos - part_start;
        }
        return;
    }

    if (delim_len <= kFsstStreamMatchMax) {
        const uint8_t d0 = delim[0];
        uint8_t win[kFsstStreamMatchMax];
        uint64_t target_part = 0ULL;
        if (part_idx > 0) {
            target_part = static_cast<uint64_t>(part_idx) - 1ULL;
        } else {
            const uint64_t k = static_cast<uint64_t>(-(part_idx + 1)) + 1ULL;
            uint32_t head = 0u;
            uint32_t count = 0u;
            uint64_t num_delims = 0ULL;
            ExtFsstCursor c0{};
            uint8_t b0 = 0u;
            while (c0.NextByte(p, clen, syms, slens, b0)) {
                win[(head + count) & (kFsstStreamMatchMax - 1u)] = b0;
                ++count;
                if (count == delim_len) {
                    bool match = (win[head] == d0);
                    if (match) {
                        for (uint32_t j = 1u; j < delim_len; ++j) {
                            if (win[(head + j) & (kFsstStreamMatchMax - 1u)] != delim[j]) {
                                match = false;
                                break;
                            }
                        }
                    }
                    if (match) {
                        ++num_delims;
                        head = 0u;
                        count = 0u;
                    } else {
                        head = (head + 1u) & (kFsstStreamMatchMax - 1u);
                        --count;
                    }
                }
            }
            const uint64_t num_parts = num_delims + 1ULL;
            if (k > num_parts) return;
            target_part = num_parts - k;
        }
        uint32_t head = 0u;
        uint32_t count = 0u;
        uint32_t pos = 0u;
        uint32_t part_start = 0u;
        uint64_t cur_part = 0ULL;
        ExtFsstCursor cur{};
        uint8_t b = 0u;
        while (cur.NextByte(p, clen, syms, slens, b)) {
            win[(head + count) & (kFsstStreamMatchMax - 1u)] = b;
            ++count;
            if (count == delim_len) {
                bool match = (win[head] == d0);
                if (match) {
                    for (uint32_t j = 1u; j < delim_len; ++j) {
                        if (win[(head + j) & (kFsstStreamMatchMax - 1u)] != delim[j]) {
                            match = false;
                            break;
                        }
                    }
                }
                if (match) {
                    if (cur_part == target_part) {
                        rel_off = part_start;
                        out_len = pos - part_start;
                        return;
                    }
                    ++cur_part;
                    pos += delim_len;
                    part_start = pos;
                    head = 0u;
                    count = 0u;
                } else {
                    head = (head + 1u) & (kFsstStreamMatchMax - 1u);
                    --count;
                    ++pos;
                }
            }
        }
        if (cur_part == target_part) {
            rel_off = part_start;
            out_len = cur.byte_pos - part_start;
        }
        return;
    }

    const uint64_t dlen = ExtFsstMeasureLen64(p, clen, slens);
    if (dlen < static_cast<uint64_t>(delim_len)) {
        if (dlen == 0ULL) return;
        if (part_idx == 1 || part_idx == -1) {
            if (dlen > kMaxU32) {
                ovf_out = true;
                return;
            }
            rel_off = 0u;
            out_len = static_cast<uint32_t>(dlen);
        }
        return;
    }
    if constexpr (AllowLargeBuf) {
        if (dlen <= kFsstStackBufBytes) {
            uint8_t dec_buf[kFsstStackBufBytes];
            const uint32_t dec_len =
                tenzza::tl::FsstDecompressTo(p, 0u, clen, syms, slens, dec_buf, 0u);
            ComputeSplitPartSpanDev(dec_buf, dec_len, delim, delim_len, part_idx, rel_off, out_len);
            return;
        }
    }
    unsup_out = true;
}

template <bool AllowLargeBuf>
__device__ __forceinline__ void ComputeSplitPartRowDev(const ExtStrRowRawOrFsst &sp,
                                                       const uint8_t *delim, uint32_t delim_len,
                                                       int64_t part_idx, uint32_t &rel_off,
                                                       uint32_t &out_len, bool &unsup_out,
                                                       bool &ovf_out) {
    unsup_out = false;
    ovf_out = false;
    if (!sp.is_fsst) {
        ComputeSplitPartSpanDev(sp.ptr, sp.len, delim, delim_len, part_idx, rel_off, out_len);
        return;
    }
    ComputeSplitPartFsstDev<AllowLargeBuf>(sp, delim, delim_len, part_idx, rel_off, out_len,
                                           unsup_out, ovf_out);
}

// ---------------------------------------------------------------------------
// Zero-Allocation Input Column Resolver (FLAT / DICT / VNative incl. Inline FSST)
// ---------------------------------------------------------------------------

inline int32_t ResolveStringInput(const TenzzaColumnView &col, ExtStrInputDev &dev_out,
                                  std::vector<std::shared_ptr<GpuColEntry>> &pinned,
                                  std::shared_ptr<GpuVarcharNativeCompCol> *vnative_opt = nullptr,
                                  std::shared_ptr<GpuVarcharDictCol> *vdict_opt = nullptr) {
    dev_out = ExtStrInputDev{};
    if (vnative_opt) vnative_opt->reset();
    if (vdict_opt) vdict_opt->reset();
    if (col.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;

    if (col.storage_kind == TENZZA_STORAGE_FLAT) {
        if (col.row_count == 1ULL && col.has_nulls != 0u && !col.d_offs && !col.d_valid_bits) {
            dev_out.kind = kInConstNull;
            dev_out.row_count = 1ULL;
            return TENZZA_STRING_OK;
        }
        if (col.row_count > 0ULL && !col.d_offs) return TENZZA_STRING_ERR_INVALID_ARG;
        if (col.row_count > 0ULL && col.byte_count > 0ULL && !col.d_data) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        dev_out.kind = kInFlat;
        dev_out.row_count = col.row_count;
        dev_out.byte_count = col.byte_count;
        dev_out.d_bytes = static_cast<const uint8_t *>(col.d_data);
        dev_out.d_offsets = col.d_offs;
        dev_out.d_lengths = col.d_lens;
        dev_out.d_valid_bits = col.d_valid_bits;
        return TENZZA_STRING_OK;
    }

    if (col.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        TenzzaColKey key{col.store_table_hash,
                   (col.store_table_rows != 0ULL) ? col.store_table_rows : col.row_count,
                   col.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(key);
        if (!entry) return TENZZA_STRING_ERR_INVALID_ARG;
        pinned.push_back(entry);
        if (entry->layout == TENZZA_COL_VARCHAR_DICT && entry->vdict) {
            const auto &vc = *entry->vdict;
            if (col.row_count != 0ULL && col.row_count != vc.total_rows) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            if (!vc.d_row_codes) return TENZZA_STRING_ERR_INVALID_ARG;
            if (vdict_opt) *vdict_opt = entry->vdict;
            dev_out.kind = kInGlobalDict;
            dev_out.num_segs_or_unique = vc.num_unique;
            dev_out.row_count = vc.total_rows;
            dev_out.byte_count = vc.dict_nbytes;
            dev_out.d_bytes = vc.d_dict_bytes;
            dev_out.d_offsets = vc.d_dict_off;
            dev_out.d_lengths = vc.d_dict_len;
            dev_out.d_codes = vc.d_row_codes;
            return TENZZA_STRING_OK;
        }
        if (entry->layout == TENZZA_COL_VARCHAR_NATIVE_COMP && entry->vnative) {
            const auto &vn = *entry->vnative;
            if (col.row_count != 0ULL && col.row_count != vn.total_rows) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            if (vn.num_segs > 0u && !vn.d_segs) return TENZZA_STRING_ERR_INVALID_ARG;
            if (vnative_opt) *vnative_opt = entry->vnative;
            dev_out.kind = (vn.num_fsst_segs == 0u) ? kInVNativeNoFsst : kInVNativeFsst;
            dev_out.num_segs_or_unique = vn.num_segs;
            dev_out.row_count = vn.total_rows;
            dev_out.d_bytes = vn.d_bytes;
            dev_out.d_offsets = vn.d_idx;
            dev_out.d_valid_bits = vn.d_valid_bits;
            dev_out.d_segs = vn.d_segs;
            dev_out.d_packed = vn.d_packed;
            if (vn.num_fsst_segs > 0u) {
                dev_out.d_fsst_syms = vn.d_fsst_syms;
                dev_out.d_fsst_slens = vn.d_fsst_slens;
                dev_out.d_fsst_coffs = vn.d_fsst_coffs;
                dev_out.d_fsst_clens = vn.d_fsst_clens;
            }
            return TENZZA_STRING_OK;
        }
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (col.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (col.row_count > 0ULL && !col.d_dict_codes) return TENZZA_STRING_ERR_INVALID_ARG;
        if (col.dict_cardinality > 0u &&
            (!col.d_offs || (col.byte_count > 0ULL && !col.d_data))) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        dev_out.kind = kInTransientDict;
        dev_out.num_segs_or_unique = col.dict_cardinality;
        dev_out.row_count = col.row_count;
        dev_out.byte_count = col.byte_count;
        dev_out.d_bytes = static_cast<const uint8_t *>(col.d_data);
        dev_out.d_offsets = col.d_offs;
        dev_out.d_lengths = col.d_lens;
        dev_out.d_codes = col.d_dict_codes;
        dev_out.d_valid_bits = col.d_valid_bits;
        dev_out.d_dict_valid_bits = col.d_dict_valid_bits;
        dev_out.d_indexed_row_ids = col.d_indexed_row_ids;
        return TENZZA_STRING_OK;
    }
    return TENZZA_STRING_ERR_INVALID_ARG;
}

inline int32_t ApplySliceToExtStrInput(ExtStrInputDev &dev, uint64_t slice_row_offset,
                                       uint64_t slice_row_count, uint64_t &eff_rows_out) {
    if (slice_row_count == 0ULL) {
        if (slice_row_offset != 0ULL) return TENZZA_STRING_ERR_INVALID_ARG;
        dev.row_offset = 0ULL;
        eff_rows_out = dev.row_count;
        return TENZZA_STRING_OK;
    }
    if (slice_row_offset > dev.row_count || slice_row_count > dev.row_count - slice_row_offset) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    dev.row_offset = slice_row_offset;
    eff_rows_out = slice_row_count;
    return TENZZA_STRING_OK;
}

}  // namespace tenzza::string::ext
