// SPDX-License-Identifier: Apache-2.0
// Shared device/host helpers and input resolvers for string_extended_ops.hip.
#pragma once

#include "include/tqex_string_engine_c_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "src/tqex_gpu_column_store_internal.hpp"
#include "string_engine/string_unicode_case_lut.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace tqex_string_ext {


using tqex_gpu_store::COL_VARCHAR_DICT;
using tqex_gpu_store::COL_VARCHAR_NATIVE_COMP;
using tqex_gpu_store::ColKey;
using tqex_gpu_store::TQEX_VALID_ALL_NULL;
using tqex_gpu_store::TQEX_VALID_BITMASK;
using tqex_gpu_store::TQEX_VNATIVE_SEG_FSST;
using tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT;
using tqex_gpu_store_internal::GpuColEntry;
using tqex_gpu_store_internal::GpuVarcharDictCol;
using tqex_gpu_store_internal::GpuVarcharNativeCompCol;
using tqex_gpu_store_internal::VarcharNativeSegDesc;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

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
        return TQEX_STRING_ERR_INVALID_ARG;
    }
    return TQEX_STRING_OK;
}

inline tqex_arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need > tqex_arena_pool::kFastSlotMaxResidentBytes) ? tqex_arena_pool::ExecLane::HEAVY
                                                               : tqex_arena_pool::ExecLane::FAST;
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

struct ScopedTcrBuf {
    void *ptr = nullptr;
    int32_t dev = 0;
    explicit ScopedTcrBuf(int32_t d = 0) : dev(d) {}
    ScopedTcrBuf(const ScopedTcrBuf &) = delete;
    ScopedTcrBuf &operator=(const ScopedTcrBuf &) = delete;
    ScopedTcrBuf(ScopedTcrBuf &&o) noexcept : ptr(o.ptr), dev(o.dev) { o.ptr = nullptr; }
    ScopedTcrBuf &operator=(ScopedTcrBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            dev = o.dev;
            o.ptr = nullptr;
        }
        return *this;
    }
    bool Alloc(uint64_t bytes) {
        Reset();
        if (bytes == 0ULL) return true;
        return tqex_tcr_device_alloc_v1(bytes, &ptr, dev) == TQEX_TCR_OK && ptr != nullptr;
    }
    void Reset() {
        if (ptr) {
            (void)tqex_tcr_device_free_v1(ptr, dev);
            ptr = nullptr;
        }
    }
    void *Release() {
        void *p = ptr;
        ptr = nullptr;
        return p;
    }
    ~ScopedTcrBuf() { Reset(); }
};

struct OwnedFlatTemp {
    ScopedTcrBuf data;
    ScopedTcrBuf offsets;
    ScopedTcrBuf lengths;
    ScopedTcrBuf valid_bits;
    TqexTcrColumnView view{};
    explicit OwnedFlatTemp(int32_t dev = 0) : data(dev), offsets(dev), lengths(dev), valid_bits(dev) {}
};

inline void ResetOutView(TqexTcrColumnView *dst, int32_t dtype) {
    *dst = TqexTcrColumnView{};
    dst->dtype = dtype;
    dst->storage_kind = TQEX_TCR_STORAGE_FLAT;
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
};

struct ExtStrInputDev {
    uint8_t kind = kInConstNull;
    uint8_t _pad[3]{};
    uint32_t num_segs_or_unique = 0u;
    uint64_t row_count = 0ULL;
    uint64_t byte_count = 0ULL;
    // Flat / GlobalDict / VNative shared pointers
    const uint8_t *d_bytes = nullptr;
    const uint32_t *d_offsets = nullptr;   // flat offsets, dict_off, or vnative d_idx
    const uint32_t *d_lengths = nullptr;   // flat lengths, dict_len, or nullptr
    const uint32_t *d_codes = nullptr;     // global dict d_row_codes
    const uint64_t *d_valid_bits = nullptr;
    const VarcharNativeSegDesc *d_segs = nullptr;
    const uint8_t *d_packed = nullptr;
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
    if (!tqex_tcr_prim::BitmaskRowValid(c.d_valid_bits, r)) return false;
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

__device__ __forceinline__ bool ReadExtStrRowDev(const ExtStrInputDev &in, uint64_t row,
                                                 const uint8_t *&ptr_out, uint32_t &len_out) {
    ptr_out = nullptr;
    len_out = 0u;
    if (in.kind == kInConstNull || in.row_count == 0ULL) return false;
    const uint64_t r = (in.row_count == 1ULL) ? 0ULL : row;
    if (in.kind == kInFlat) {
        if (!tqex_tcr_prim::BitmaskRowValid(in.d_valid_bits, r)) return false;
        const uint32_t off = in.d_offsets[r];
        const uint32_t len = in.d_lengths ? in.d_lengths[r] : (in.d_offsets[r + 1ULL] - off);
        ptr_out = (len > 0u) ? (in.d_bytes + off) : nullptr;
        len_out = len;
        return true;
    }
    if (in.kind == kInGlobalDict) {
        const uint32_t code = in.d_codes[r];
        if (code == 0xFFFFFFFFu) return false;
        if (code == 0u || code > in.num_segs_or_unique) {
            ptr_out = nullptr;
            len_out = 0u;
            return true;
        }
        const uint32_t len = in.d_lengths[code];
        ptr_out = (len > 0u) ? (in.d_bytes + in.d_offsets[code]) : nullptr;
        len_out = len;
        return true;
    }
    // kInVNativeNoFsst
    const uint32_t seg_idx = FindVNativeSegDev(in.d_segs, in.num_segs_or_unique, r);
    if (seg_idx == 0xFFFFFFFFu) return false;
    const VarcharNativeSegDesc seg = in.d_segs[seg_idx];
    const uint32_t local_r = static_cast<uint32_t>(r - seg.row_start);
    const uint64_t *vwords = (seg.valid_kind == TQEX_VALID_BITMASK && in.d_valid_bits)
                                 ? (in.d_valid_bits + (seg.valid_off >> 3u))
                                 : nullptr;
    if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
        if (!tqex_tl::ValidityBitIsValid(seg.valid_kind, vwords, local_r)) {
            return false;
        }
        const uint32_t code =
            tqex_tl::UnpackBitpackedU32(in.d_packed + seg.packed_off, local_r, seg.bit_width);
        if (code == 0u || code >= seg.num_entries) return false;
        const auto sp = tqex_tl::VarcharNativeReadLocalDictEntry(
            code, seg.num_entries, seg.empty_code, seg.bytes_len, in.d_offsets + seg.idx_off,
            in.d_bytes + seg.bytes_off);
        if (sp.is_null) return false;
        ptr_out = sp.ptr;
        len_out = sp.len;
        return true;
    }
    const auto sp = tqex_tl::VarcharNativeReadBackwards(
        seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
        seg.empty_code, seg.bytes_len, nullptr, in.d_offsets + seg.idx_off,
        in.d_bytes + seg.bytes_off, nullptr, nullptr, vwords, local_r);
    if (sp.is_null) return false;
    ptr_out = sp.ptr;
    len_out = sp.len;
    return true;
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
// FSST-Aware Native Column Materialization Helper (used ONLY when num_fsst_segs > 0)
// ---------------------------------------------------------------------------

inline int32_t MaterializeNativeWithFsstToFlat(const TqexTcrColumnView &ref_view, uint64_t row_count,
                                        OwnedFlatTemp &out_tmp, int32_t device_id) {
    out_tmp = OwnedFlatTemp(device_id);
    if (row_count == 0ULL) {
        ResetOutView(&out_tmp.view, TQEX_TCR_VARCHAR);
        return TQEX_STRING_OK;
    }
    const uint64_t valid_words = NumBitmaskWords(row_count);
    if (!out_tmp.offsets.Alloc((row_count + 1ULL) * sizeof(uint32_t)) ||
        !out_tmp.lengths.Alloc(row_count * sizeof(uint32_t)) ||
        !out_tmp.valid_bits.Alloc(valid_words * sizeof(uint64_t))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    TqexStringSliceDesc full_slice{};
    full_slice.start_pos = 1;
    full_slice.slice_len = -1;
    full_slice.is_utf8 = 0u;
    full_slice.collation_is_non_binary = 0u;

    TqexTcrColumnView dst{};
    dst.dtype = TQEX_TCR_VARCHAR;
    dst.storage_kind = TQEX_TCR_STORAGE_FLAT;
    dst.data = nullptr;
    dst.offsets = static_cast<uint32_t *>(out_tmp.offsets.ptr);
    dst.lengths = static_cast<uint32_t *>(out_tmp.lengths.ptr);
    dst.valid_bits = static_cast<uint64_t *>(out_tmp.valid_bits.ptr);
    dst.row_count = row_count;
    dst.byte_count = 0ULL;

    int32_t rc = tqex_string_eval_compressed_v2(&ref_view, TQEX_STR_OP_SUBSTRING_UTF8, nullptr,
                                                &full_slice, nullptr, &dst, device_id);
    if (rc == TQEX_STRING_ERR_BUFFER_TOO_SMALL && dst.byte_count > 0ULL) {
        if (dst.byte_count > kMaxU32) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
        if (!out_tmp.data.Alloc(dst.byte_count)) return TQEX_STRING_ERR_DEVICE_ALLOC;
        dst.data = out_tmp.data.ptr;
        rc = tqex_string_eval_compressed_v2(&ref_view, TQEX_STR_OP_SUBSTRING_UTF8, nullptr,
                                            &full_slice, nullptr, &dst, device_id);
    }
    if (rc != TQEX_STRING_OK) return rc;
    if (dst.has_nulls == 0u) {
        out_tmp.valid_bits.Reset();
        dst.valid_bits = nullptr;
    }
    out_tmp.view = dst;
    return TQEX_STRING_OK;
}

inline int32_t ResolveStringInput(const TqexTcrColumnView &col, ExtStrInputDev &dev_out,
                           std::vector<std::shared_ptr<GpuColEntry>> &pinned,
                           std::vector<OwnedFlatTemp> &temps, int32_t device_id,
                           std::shared_ptr<GpuVarcharNativeCompCol> *vnative_opt = nullptr,
                           std::shared_ptr<GpuVarcharDictCol> *vdict_opt = nullptr) {
    dev_out = ExtStrInputDev{};
    if (vnative_opt) vnative_opt->reset();
    if (vdict_opt) vdict_opt->reset();
    if (col.dtype != TQEX_TCR_VARCHAR) return TQEX_STRING_ERR_INVALID_ARG;

    if (col.storage_kind == TQEX_TCR_STORAGE_FLAT) {
        if (col.row_count == 1ULL && col.has_nulls != 0u && !col.offsets && !col.valid_bits) {
            dev_out.kind = kInConstNull;
            dev_out.row_count = 1ULL;
            return TQEX_STRING_OK;
        }
        if (col.row_count > 0ULL && !col.offsets) return TQEX_STRING_ERR_INVALID_ARG;
        if (col.row_count > 0ULL && col.byte_count > 0ULL && !col.data) {
            return TQEX_STRING_ERR_INVALID_ARG;
        }
        dev_out.kind = kInFlat;
        dev_out.row_count = col.row_count;
        dev_out.byte_count = col.byte_count;
        dev_out.d_bytes = static_cast<const uint8_t *>(col.data);
        dev_out.d_offsets = col.offsets;
        dev_out.d_lengths = col.lengths;
        dev_out.d_valid_bits = col.valid_bits;
        return TQEX_STRING_OK;
    }

    if (col.storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
        col.storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) {
        ColKey key{col.ref_table_hash,
                   (col.ref_table_rows != 0ULL) ? col.ref_table_rows : col.row_count,
                   col.ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(key);
        if (!entry) return TQEX_STRING_ERR_INVALID_ARG;
        pinned.push_back(entry);
        if (entry->layout == COL_VARCHAR_DICT && entry->vdict) {
            const auto &vc = *entry->vdict;
            if (col.row_count != 0ULL && col.row_count != vc.total_rows) {
                return TQEX_STRING_ERR_INVALID_ARG;
            }
            if (!vc.d_row_codes) return TQEX_STRING_ERR_INVALID_ARG;
            if (vdict_opt) *vdict_opt = entry->vdict;
            dev_out.kind = kInGlobalDict;
            dev_out.num_segs_or_unique = vc.num_unique;
            dev_out.row_count = vc.total_rows;
            dev_out.byte_count = vc.dict_nbytes;
            dev_out.d_bytes = vc.d_dict_bytes;
            dev_out.d_offsets = vc.d_dict_off;
            dev_out.d_lengths = vc.d_dict_len;
            dev_out.d_codes = vc.d_row_codes;
            return TQEX_STRING_OK;
        }
        if (entry->layout == COL_VARCHAR_NATIVE_COMP && entry->vnative) {
            const auto &vn = *entry->vnative;
            if (col.row_count != 0ULL && col.row_count != vn.total_rows) {
                return TQEX_STRING_ERR_INVALID_ARG;
            }
            if (vn.num_fsst_segs == 0u) {
                if (vnative_opt) *vnative_opt = entry->vnative;
                dev_out.kind = kInVNativeNoFsst;
                dev_out.num_segs_or_unique = vn.num_segs;
                dev_out.row_count = vn.total_rows;
                dev_out.d_bytes = vn.d_bytes;
                dev_out.d_offsets = vn.d_idx;
                dev_out.d_valid_bits = vn.d_valid_bits;
                dev_out.d_segs = vn.d_segs;
                dev_out.d_packed = vn.d_packed;
                return TQEX_STRING_OK;
            }
            temps.emplace_back(device_id);
            const int32_t mrc =
                MaterializeNativeWithFsstToFlat(col, vn.total_rows, temps.back(), device_id);
            if (mrc != TQEX_STRING_OK) return mrc;
            const auto &fv = temps.back().view;
            dev_out.kind = kInFlat;
            dev_out.row_count = fv.row_count;
            dev_out.byte_count = fv.byte_count;
            dev_out.d_bytes = static_cast<const uint8_t *>(fv.data);
            dev_out.d_offsets = fv.offsets;
            dev_out.d_lengths = fv.lengths;
            dev_out.d_valid_bits = fv.valid_bits;
            return TQEX_STRING_OK;
        }
        return TQEX_STRING_ERR_INVALID_ARG;
    }
    return TQEX_STRING_ERR_INVALID_ARG;
}

}  // namespace tqex_string_ext
