// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch GPU String Engine Layer S1:
// Direct evaluation on native compressed LocalDict / FSST / backwards-uncompressed / flat
// VARCHAR segments (TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF) and flat VARCHAR views
// (TQEX_TCR_STORAGE_FLAT). Portable across NVIDIA CUDA & AMD ROCm HIP (wave32/wave64 safe).

#include "include/tqex_string_engine_c_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/tcr_prim_compat.hpp"
#include "src/tqex_gpu_column_store_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace tqex_string_s1 {
namespace {

using tqex_gpu_store::COL_VARCHAR_NATIVE_COMP;
using tqex_gpu_store::ColKey;
using tqex_gpu_store::TQEX_VALID_BITMASK;
using tqex_gpu_store::TQEX_VNATIVE_SEG_FSST;
using tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT;
using tqex_gpu_store_internal::GpuVarcharNativeCompCol;
using tqex_gpu_store_internal::VarcharNativeSegDesc;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kNativeRowTile = 1024u;
constexpr uint32_t kDictEntryTile = 256u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
constexpr int kModePred = 0;
constexpr int kModeLen = 1;
constexpr int kModeXform = 2;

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

inline uint32_t TileGrid(size_t cnt) {
    return static_cast<uint32_t>(cnt > kMaxGridBlocks ? kMaxGridBlocks : cnt);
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
    ~DefaultStreamFence() { if (ev) (void)hipEventDestroy(ev); }
};

struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t s) : stream(s) {}
    ~StreamSyncGuard() { if (dirty && stream) (void)hipStreamSynchronize(stream); }
};

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u, off = 0u;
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

inline bool IsPredOp(int32_t op) { return op >= TQEX_STR_OP_EQ && op <= TQEX_STR_OP_LIKE_MULTI_PERCENT; }
inline bool IsOrderOp(int32_t op) { return op >= TQEX_STR_OP_EQ && op <= TQEX_STR_OP_GE; }
inline bool IsLenOp(int32_t op) { return op == TQEX_STR_OP_STRLEN_BYTES || op == TQEX_STR_OP_LENGTH_UTF8; }
inline bool IsXformOp(int32_t op) { return op == TQEX_STR_OP_HOST_EXTRACT || op == TQEX_STR_OP_SUBSTRING_UTF8; }
inline bool IsLenDType(int32_t dt) {
    return dt == TQEX_TCR_I64 || dt == TQEX_TCR_U64 || dt == TQEX_TCR_I32 || dt == TQEX_TCR_U32;
}

// ---------------------------------------------------------------------------
// Pattern, Slice, and Native Column Descriptors
// ---------------------------------------------------------------------------

struct CompiledPatternDev {
    const uint8_t *d_pat = nullptr, *d_wmask = nullptr;
    const uint32_t *d_kmp_pi = nullptr;
    const uint64_t *d_char_mask = nullptr;
    uint32_t total_len = 0u, num_segments = 0u;
    uint32_t seg_offsets[TQEX_STRING_LIKE_MAX_SEGMENTS]{};
    uint32_t seg_lengths[TQEX_STRING_LIKE_MAX_SEGMENTS]{};
    uint32_t seg_pi_base[TQEX_STRING_LIKE_MAX_SEGMENTS]{};
    uint8_t seg_bit_base[TQEX_STRING_LIKE_MAX_SEGMENTS]{};
    uint8_t anchored_start = 0u, anchored_end = 0u, negated = 0u;
    uint8_t has_wildcard = 0u, use_shift_and = 0u, _pad[3]{};
};

struct HostPreparedPattern {
    CompiledPatternDev dev{};
    std::vector<uint8_t> pat_bytes, wmask_bytes;
    std::vector<uint32_t> kmp_pi;
    uint64_t char_mask[256]{};
    bool need_char_mask = false;
};

struct SliceParamsDev {
    int64_t start_pos = 1, slice_len = -1;
    uint8_t is_utf8 = 1u, is_default_url = 1u, _pad[6]{};
    TqexDelimitedCaptureSpec capture{};
};

struct NativeS1View {
    const VarcharNativeSegDesc *d_segs;
    const uint8_t *d_packed, *d_bytes, *d_fsst_slens, *d_fsst_utf8_lens;
    const uint32_t *d_idx, *d_fsst_coffs, *d_fsst_clens;
    const uint64_t *d_fsst_syms, *d_fsst_has_nl, *d_valid_bits;
    uint32_t num_segs, _pad;
};

struct SegTile { uint32_t seg_idx, start, count, _pad; };

inline NativeS1View MakeNativeS1View(const GpuVarcharNativeCompCol &c) {
    return NativeS1View{c.d_segs,       c.d_packed,         c.d_bytes,       c.d_fsst_slens,
                        c.d_fsst_utf8_lens, c.d_idx,        c.d_fsst_coffs,  c.d_fsst_clens,
                        c.d_fsst_syms,  c.d_fsst_has_nl,    c.d_valid_bits,  c.num_segs, 0u};
}

int32_t PreparePatternHost(int32_t op_kind, const TqexLikePatternDesc *pat,
                           HostPreparedPattern &out) {
    out = HostPreparedPattern{};
    if (!pat) return TQEX_STRING_ERR_INVALID_ARG;
    if (pat->collation_is_non_binary != 0u) return TQEX_STRING_ERR_NON_BINARY_COLLATION;
    if (pat->total_pattern_bytes > 0u && !pat->pattern_bytes) return TQEX_STRING_ERR_INVALID_ARG;

    auto copy_wmask = [&](const uint8_t *src, uint32_t len) {
        if (!src || len == 0u) return;
        out.wmask_bytes.resize(len, 0u);
        for (uint32_t i = 0u; i < len; ++i) {
            out.wmask_bytes[i] = src[i] ? 1u : 0u;
            if (out.wmask_bytes[i]) out.dev.has_wildcard = 1u;
        }
    };

    if (op_kind == TQEX_STR_OP_LIKE_MULTI_PERCENT) {
        if (pat->num_segments > TQEX_STRING_LIKE_MAX_SEGMENTS) return TQEX_STRING_ERR_INVALID_ARG;
        out.dev.num_segments = pat->num_segments;
        out.dev.total_len = pat->total_pattern_bytes;
        out.dev.anchored_start = pat->anchored_start ? 1u : 0u;
        out.dev.anchored_end = pat->anchored_end ? 1u : 0u;
        out.dev.negated = pat->negated ? 1u : 0u;
        for (uint32_t s = 0u; s < pat->num_segments; ++s) {
            if (static_cast<uint64_t>(pat->seg_offsets[s]) + pat->seg_lengths[s] >
                pat->total_pattern_bytes) {
                return TQEX_STRING_ERR_INVALID_ARG;
            }
            out.dev.seg_offsets[s] = pat->seg_offsets[s];
            out.dev.seg_lengths[s] = pat->seg_lengths[s];
        }
        if (pat->total_pattern_bytes > 0u) {
            out.pat_bytes.assign(pat->pattern_bytes, pat->pattern_bytes + pat->total_pattern_bytes);
            copy_wmask(pat->wildcard_mask, pat->total_pattern_bytes);
        }
    } else {
        uint32_t off = 0u, len = pat->total_pattern_bytes;
        if (pat->num_segments == 1u) {
            if (static_cast<uint64_t>(pat->seg_offsets[0]) + pat->seg_lengths[0] >
                pat->total_pattern_bytes) {
                return TQEX_STRING_ERR_INVALID_ARG;
            }
            off = pat->seg_offsets[0];
            len = pat->seg_lengths[0];
        } else if (pat->num_segments > 1u) {
            return TQEX_STRING_ERR_INVALID_ARG;
        }
        out.dev.total_len = len;
        out.dev.num_segments = 1u;
        out.dev.seg_offsets[0] = 0u;
        out.dev.seg_lengths[0] = len;
        out.dev.negated = IsOrderOp(op_kind) ? 0u : (pat->negated ? 1u : 0u);
        if (len > 0u) {
            out.pat_bytes.assign(pat->pattern_bytes + off, pat->pattern_bytes + off + len);
            if (!IsOrderOp(op_kind) && pat->wildcard_mask) copy_wmask(pat->wildcard_mask + off, len);
        }
    }

    if (op_kind == TQEX_STR_OP_CONTAINS || op_kind == TQEX_STR_OP_LIKE_MULTI_PERCENT) {
        uint64_t sum_seg = 0ULL;
        for (uint32_t s = 0u; s < out.dev.num_segments; ++s) sum_seg += out.dev.seg_lengths[s];
        if (sum_seg > 0ULL && sum_seg <= 64ULL) {
            std::memset(out.char_mask, 0, sizeof(out.char_mask));
            uint32_t bit = 0u;
            for (uint32_t s = 0u; s < out.dev.num_segments; ++s) {
                out.dev.seg_bit_base[s] = static_cast<uint8_t>(bit);
                const uint32_t off = out.dev.seg_offsets[s], len = out.dev.seg_lengths[s];
                for (uint32_t j = 0u; j < len; ++j) {
                    const uint64_t m = 1ULL << (bit + j);
                    if (!out.wmask_bytes.empty() && out.wmask_bytes[off + j]) {
                        for (uint32_t b = 0u; b < 256u; ++b) out.char_mask[b] |= m;
                    } else {
                        out.char_mask[out.pat_bytes[off + j]] |= m;
                    }
                }
                bit += len;
            }
            out.dev.use_shift_and = 1u;
            out.need_char_mask = true;
        } else if (sum_seg > 64ULL && out.dev.has_wildcard == 0u) {
            out.kmp_pi.resize(static_cast<size_t>(sum_seg), 0u);
            uint32_t base = 0u;
            for (uint32_t s = 0u; s < out.dev.num_segments; ++s) {
                out.dev.seg_pi_base[s] = base;
                const uint32_t off = out.dev.seg_offsets[s], len = out.dev.seg_lengths[s];
                for (uint32_t j = 1u; j < len; ++j) {
                    uint32_t k = out.kmp_pi[base + j - 1u];
                    while (k > 0u && out.pat_bytes[off + k] != out.pat_bytes[off + j]) {
                        k = out.kmp_pi[base + k - 1u];
                    }
                    if (out.pat_bytes[off + k] == out.pat_bytes[off + j]) ++k;
                    out.kmp_pi[base + j] = k;
                }
                base += len;
            }
        }
    }
    return TQEX_STRING_OK;
}

inline bool AddPatternScratch(size_t &need, const HostPreparedPattern &hp) {
    return (hp.pat_bytes.empty() || AddAligned(need, hp.pat_bytes.size(), 1u)) &&
           (hp.wmask_bytes.empty() || AddAligned(need, hp.wmask_bytes.size(), 1u)) &&
           (hp.kmp_pi.empty() || AddAligned(need, hp.kmp_pi.size(), sizeof(uint32_t))) &&
           (!hp.need_char_mask || AddAligned(need, 256u, sizeof(uint64_t)));
}

inline int32_t UploadPattern(HostPreparedPattern &hp, BumpAlloc &ba, hipStream_t stream) {
    auto up = [&](const void *src, size_t bytes, const void *&dst) -> int32_t {
        if (bytes == 0u) return TQEX_STRING_OK;
        void *p = ba.AllocBytes(bytes);
        if (!p) return TQEX_STRING_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpyAsync(p, src, bytes, hipMemcpyHostToDevice, stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        dst = p;
        return TQEX_STRING_OK;
    };
    const void *dp = nullptr, *dw = nullptr, *dpi = nullptr, *dcm = nullptr;
    int32_t rc = up(hp.pat_bytes.data(), hp.pat_bytes.size(), dp);
    if (rc == TQEX_STRING_OK) rc = up(hp.wmask_bytes.data(), hp.wmask_bytes.size(), dw);
    if (rc == TQEX_STRING_OK) rc = up(hp.kmp_pi.data(), hp.kmp_pi.size() * sizeof(uint32_t), dpi);
    if (rc == TQEX_STRING_OK && hp.need_char_mask) rc = up(hp.char_mask, sizeof(hp.char_mask), dcm);
    hp.dev.d_pat = static_cast<const uint8_t *>(dp);
    hp.dev.d_wmask = static_cast<const uint8_t *>(dw);
    hp.dev.d_kmp_pi = static_cast<const uint32_t *>(dpi);
    hp.dev.d_char_mask = static_cast<const uint64_t *>(dcm);
    return rc;
}

// ---------------------------------------------------------------------------
// Portable Device Helpers: Validity, Ints, SWAR UTF-8, DuckDB Slicing
// ---------------------------------------------------------------------------

__device__ __forceinline__ void PackBlockValidBits(uint8_t *s_valid, uint8_t vf, uint64_t br,
                                                   uint64_t total_rows, uint64_t *dst_valid) {
    if (!dst_valid) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = vf;
    __syncthreads();
    if (tid < 4u) {
        const uint64_t wi = (br >> 6u) + static_cast<uint64_t>(tid);
        if ((wi << 6u) < total_rows) {
            uint64_t word = 0ULL;
            const uint32_t base = tid * 64u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (s_valid[base + b]) word |= (1ULL << b);
            }
            dst_valid[wi] = word;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void BlockAccumBytes(uint64_t *s_bytes, uint64_t tbytes,
                                                unsigned long long *d_total) {
    const uint32_t tid = threadIdx.x;
    s_bytes[tid] = tbytes;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_bytes[tid] += s_bytes[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) atomicAdd(d_total, static_cast<unsigned long long>(s_bytes[0]));
}

__device__ __forceinline__ void WriteLenTyped(void *dst, int32_t dt, uint64_t row, uint32_t v) {
    if (dt == TQEX_TCR_I64) static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(v);
    else if (dt == TQEX_TCR_U64) static_cast<uint64_t *>(dst)[row] = static_cast<uint64_t>(v);
    else if (dt == TQEX_TCR_I32) static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(v);
    else if (dt == TQEX_TCR_U32) static_cast<uint32_t *>(dst)[row] = v;
}

__device__ __forceinline__ bool ReadFlatRowSpan(const uint32_t *offsets, const uint32_t *lengths,
                                                uint64_t byte_count, uint64_t row,
                                                uint32_t &out_off, uint32_t &out_len) {
    const uint32_t off = offsets[row];
    uint32_t len = 0u;
    if (lengths) {
        len = lengths[row];
    } else {
        const uint32_t end_off = offsets[row + 1u];
        if (end_off < off) return false;
        len = end_off - off;
    }
    if (byte_count > 0u && static_cast<uint64_t>(off) + len > byte_count) return false;
    out_off = off;
    out_len = len;
    return true;
}

__device__ __forceinline__ const uint64_t *SegValidPtr(const NativeS1View &v,
                                                       const VarcharNativeSegDesc &seg) {
    return (seg.valid_kind == TQEX_VALID_BITMASK && v.d_valid_bits)
               ? (v.d_valid_bits + (seg.valid_off >> 3u))
               : nullptr;
}

__device__ __forceinline__ bool ReadLocalDictCode(const NativeS1View &v,
                                                  const VarcharNativeSegDesc &seg, uint32_t r,
                                                  uint32_t &code_out) {
    if (!ValidityBitIsValid(seg.valid_kind, SegValidPtr(v, seg), r)) {
        code_out = 0u;
        return false;
    }
    const uint32_t c = UnpackBitpackedU32(v.d_packed + seg.packed_off, r, seg.bit_width);
    if (c == 0u || c >= seg.num_entries) {
        code_out = 0u;
        return false;
    }
    code_out = c;
    return true;
}

__device__ __forceinline__ VarcharNativeRowSpan ReadUncompRow(const NativeS1View &v,
                                                              const VarcharNativeSegDesc &seg,
                                                              uint32_t r) {
    return VarcharNativeReadBackwards(
        seg.encoding, seg.bit_width, seg.has_symtable, seg.valid_kind, seg.num_entries,
        seg.empty_code, seg.bytes_len, nullptr, v.d_idx + seg.idx_off, v.d_bytes + seg.bytes_off,
        nullptr, nullptr, SegValidPtr(v, seg), r);
}

__device__ __forceinline__ uint32_t CountUtf8Swar(const uint8_t *bytes, uint32_t len) {
    uint32_t cont = 0u, pos = 0u;
    while (pos < len && (reinterpret_cast<uintptr_t>(bytes + pos) & 7u) != 0u) {
        cont += ((bytes[pos++] & 0xC0u) == 0x80u) ? 1u : 0u;
    }
    while (pos + 8u <= len) {
        const uint64_t w = *reinterpret_cast<const uint64_t *>(bytes + pos);
        cont += static_cast<uint32_t>(
            __popcll(static_cast<unsigned long long>(w & ~(w << 1u) & 0x8080808080808080ULL)));
        pos += 8u;
    }
    while (pos < len) cont += ((bytes[pos++] & 0xC0u) == 0x80u) ? 1u : 0u;
    return len - cont;
}

__device__ __forceinline__ void ComputeDuckDbSliceRange(uint32_t unit_count, int64_t start_pos,
                                                        int64_t slice_len, uint32_t &out_start,
                                                        uint32_t &out_end) {
    out_start = out_end = 0u;
    if (unit_count == 0u || slice_len == 0) return;
    const int64_t n = static_cast<int64_t>(unit_count);
    const int64_t pos0 = (start_pos > 0) ? (start_pos - 1) : ((start_pos == 0) ? -1 : (n + start_pos));
    if (pos0 >= n) return;
    if (slice_len < 0) {
        out_start = (pos0 > 0) ? static_cast<uint32_t>(pos0) : 0u;
        out_end = unit_count;
        return;
    }
    if (pos0 < 0) {
        const uint64_t neg_mag = static_cast<uint64_t>(-1 - pos0) + 1ULL;
        const uint64_t ulen = static_cast<uint64_t>(slice_len);
        if (ulen <= neg_mag) return;
        const uint64_t rem = ulen - neg_mag;
        out_end = (rem >= unit_count) ? unit_count : static_cast<uint32_t>(rem);
        return;
    }
    const uint32_t s = static_cast<uint32_t>(pos0);
    out_start = s;
    out_end = (static_cast<uint64_t>(slice_len) >= unit_count - s)
                  ? unit_count
                  : (s + static_cast<uint32_t>(slice_len));
}

__device__ __forceinline__ void FlatTransformSlice(int32_t op_kind, const uint8_t *bytes,
                                                   uint32_t byte_len, const SliceParamsDev &sp,
                                                   uint32_t &rel_off, uint32_t &out_len) {
    rel_off = out_len = 0u;
    if (byte_len == 0u) return;
    if (op_kind == TQEX_STR_OP_HOST_EXTRACT) {
        const uint64_t span =
            sp.is_default_url
                ? ExtractHostSpan(bytes, 0u, byte_len)
                : tqex_tl::ExtractDelimitedCaptureSpan(bytes, 0u, byte_len, sp.capture);
        const uint32_t b = static_cast<uint32_t>(span >> 32u);
        const uint32_t e = static_cast<uint32_t>(span & 0xFFFFFFFFULL);
        rel_off = b;
        out_len = (e >= b) ? (e - b) : 0u;
        return;
    }
    if (sp.slice_len == 0) return;
    if (!sp.is_utf8) {
        uint32_t bs = 0u, be = 0u;
        ComputeDuckDbSliceRange(byte_len, sp.start_pos, sp.slice_len, bs, be);
        rel_off = bs;
        out_len = be - bs;
        return;
    }
    const uint32_t cp_total = CountUtf8Swar(bytes, byte_len);
    uint32_t cs = 0u, ce = 0u;
    ComputeDuckDbSliceRange(cp_total, sp.start_pos, sp.slice_len, cs, ce);
    if (cs >= ce) return;
    uint32_t cp = 0u, bstart = 0u, bend = byte_len;
    bool got_start = false;
    for (uint32_t i = 0u; i < byte_len; ++i) {
        if ((bytes[i] & 0xC0u) != 0x80u) {
            if (!got_start && cp == cs) { bstart = i; got_start = true; }
            if (cp == ce) { bend = i; break; }
            ++cp;
        }
    }
    if (got_start && bend >= bstart) {
        rel_off = bstart;
        out_len = bend - bstart;
    }
}

// ---------------------------------------------------------------------------
// Unified Predicate Evaluator (Flat & Register-Only Streaming FSST)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool EvalOrderCmp(int32_t op, int cmp) {
    return (op == TQEX_STR_OP_EQ) ? (cmp == 0) : (op == TQEX_STR_OP_NEQ) ? (cmp != 0)
         : (op == TQEX_STR_OP_LT) ? (cmp < 0)  : (op == TQEX_STR_OP_LE)  ? (cmp <= 0)
         : (op == TQEX_STR_OP_GT) ? (cmp > 0)  : (cmp >= 0);
}

// Generic multi-% ordered LIKE engine parameterized by zero-overhead lambdas.
template <typename ExactFn, typename StartFn, typename FindFn, typename EndFn>
__device__ __forceinline__ bool EvalMultiLikeGeneric(const CompiledPatternDev &cp, bool is_empty,
                                                     ExactFn exact_single, StartFn match_start,
                                                     FindFn find_next, EndFn match_end) {
    const uint32_t K = cp.num_segments;
    if (K == 0u) return (cp.anchored_start && cp.anchored_end) ? is_empty : true;
    if (K == 1u && cp.anchored_start && cp.anchored_end) return exact_single();
    uint32_t first_mid = 0u;
    if (cp.anchored_start) {
        if (!match_start()) return false;
        first_mid = 1u;
    }
    const uint32_t last_mid = cp.anchored_end ? (K - 1u) : K;
    for (uint32_t s = first_mid; s < last_mid; ++s) {
        if (!find_next(s)) return false;
    }
    return !cp.anchored_end || match_end();
}

__device__ __forceinline__ bool MatchFlatAt(const uint8_t *str, uint32_t pos, const uint8_t *pat,
                                            const uint8_t *wmask, uint32_t len) {
    for (uint32_t i = 0u; i < len; ++i) {
        if ((!wmask || wmask[i] == 0u) && str[pos + i] != pat[i]) return false;
    }
    return true;
}

__device__ __forceinline__ bool FindEarliestFlat(const uint8_t *str, uint32_t &pos, uint32_t slen,
                                                 const CompiledPatternDev &cp, uint32_t s,
                                                 const uint64_t *s_cm) {
    const uint32_t L = cp.seg_lengths[s];
    if (L == 0u) return true;
    if (pos > slen || slen - pos < L) return false;
    if (cp.use_shift_and && s_cm) {
        const uint32_t bbase = static_cast<uint32_t>(cp.seg_bit_base[s]);
        const uint64_t accept = 1ULL << (L - 1u);
        uint64_t state = 0ULL;
        for (uint32_t i = pos; i < slen; ++i) {
            state = ((state << 1u) | 1ULL) & (s_cm[str[i]] >> bbase);
            if (state & accept) { pos = i + 1u; return true; }
        }
        return false;
    }
    const uint32_t off = cp.seg_offsets[s];
    const uint8_t *seg_pat = cp.d_pat + off;
    if (!cp.has_wildcard && cp.d_kmp_pi) {
        const uint32_t *pi = cp.d_kmp_pi + cp.seg_pi_base[s];
        uint32_t q = 0u;
        for (uint32_t i = pos; i < slen; ++i) {
            const uint8_t b = str[i];
            while (q > 0u && seg_pat[q] != b) q = pi[q - 1u];
            if (seg_pat[q] == b) ++q;
            if (q == L) { pos = i + 1u; return true; }
        }
        return false;
    }
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    for (uint32_t i = pos; i + L <= slen; ++i) {
        if (MatchFlatAt(str, i, seg_pat, seg_wm, L)) { pos = i + L; return true; }
    }
    return false;
}

__device__ __forceinline__ bool FlatEvalPredicate(int32_t op_kind, const uint8_t *str, uint32_t slen,
                                                  const CompiledPatternDev &cp,
                                                  const uint64_t *s_cm) {
    if (op_kind >= TQEX_STR_OP_EQ && op_kind <= TQEX_STR_OP_GE) {
        const uint32_t plen = cp.total_len, common = slen < plen ? slen : plen;
        int cmp = 0;
        for (uint32_t i = 0u; i < common; ++i) {
            if (str[i] != cp.d_pat[i]) {
                cmp = static_cast<int>(str[i]) - static_cast<int>(cp.d_pat[i]);
                break;
            }
        }
        if (cmp == 0) cmp = (slen > plen) - (slen < plen);
        return EvalOrderCmp(op_kind, cmp);
    }
    uint32_t pos = 0u;
    bool matched = false;
    if (op_kind == TQEX_STR_OP_PREFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (slen >= L) && (L == 0u || MatchFlatAt(str, 0u, cp.d_pat, cp.d_wmask, L));
    } else if (op_kind == TQEX_STR_OP_SUFFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (slen >= L) && (L == 0u || MatchFlatAt(str, slen - L, cp.d_pat, cp.d_wmask, L));
    } else if (op_kind == TQEX_STR_OP_CONTAINS) {
        matched = FindEarliestFlat(str, pos, slen, cp, 0u, s_cm);
    } else {
        auto seg_at = [&](uint32_t s, uint32_t at) {
            const uint32_t off = cp.seg_offsets[s], L = cp.seg_lengths[s];
            return L == 0u || MatchFlatAt(str, at, cp.d_pat + off,
                                          cp.d_wmask ? (cp.d_wmask + off) : nullptr, L);
        };
        matched = EvalMultiLikeGeneric(
            cp, slen == 0u,
            [&]() { return slen == cp.seg_lengths[0] && seg_at(0u, 0u); },
            [&]() {
                const uint32_t L = cp.seg_lengths[0];
                if (slen < L || !seg_at(0u, 0u)) return false;
                pos = L;
                return true;
            },
            [&](uint32_t s) { return FindEarliestFlat(str, pos, slen, cp, s, s_cm); },
            [&]() {
                const uint32_t k = cp.num_segments - 1u, L = cp.seg_lengths[k];
                return slen >= L && slen - L >= pos && seg_at(k, slen - L);
            });
    }
    return cp.negated ? !matched : matched;
}

struct FsstCursor {
    uint32_t ci = 0u, rem = 0u, byte_pos = 0u;
    uint64_t word = 0ULL;

    __device__ __forceinline__ bool NextByte(const uint8_t *p, uint32_t clen,
                                             const uint64_t *s_sym, const uint8_t *s_slen,
                                             uint8_t &out_b) {
        while (rem == 0u) {
            if (ci >= clen) return false;
            const uint8_t c = p[ci];
            if (c == 255u) {
                if (ci + 1u < clen) { out_b = p[ci + 1u]; ci += 2u; ++byte_pos; return true; }
                ci += 2u;
                return false;
            }
            word = s_sym[c];
            rem = static_cast<uint32_t>(s_slen[c]);
            ++ci;
        }
        out_b = static_cast<uint8_t>(word & 0xFFu);
        word >>= 8u;
        --rem;
        ++byte_pos;
        return true;
    }

    __device__ __forceinline__ bool SkipTo(uint32_t target, const uint8_t *p, uint32_t clen,
                                           const uint64_t *s_sym, const uint8_t *s_slen) {
        if (byte_pos > target) return false;
        if (rem > 0u) {
            const uint32_t need = target - byte_pos;
            if (need < rem) { word >>= (need << 3u); rem -= need; byte_pos = target; return true; }
            byte_pos += rem;
            rem = 0u;
            word = 0ULL;
        }
        while (byte_pos < target) {
            if (ci >= clen) return false;
            const uint8_t c = p[ci];
            if (c == 255u) {
                if (ci + 1u >= clen) { ci += 2u; return false; }
                ++byte_pos;
                ci += 2u;
            } else {
                const uint32_t L = static_cast<uint32_t>(s_slen[c]);
                if (byte_pos + L <= target) { byte_pos += L; ++ci; }
                else {
                    const uint32_t drop = target - byte_pos;
                    word = s_sym[c] >> (drop << 3u);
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

__device__ __forceinline__ bool FsstMatchExact(FsstCursor &cur, const uint8_t *p, uint32_t clen,
                                               const uint64_t *s_sym, const uint8_t *s_slen,
                                               const uint8_t *pat, const uint8_t *wmask, uint32_t L) {
    for (uint32_t j = 0u; j < L; ++j) {
        uint8_t b = 0u;
        if (!cur.NextByte(p, clen, s_sym, s_slen, b)) return false;
        if ((!wmask || wmask[j] == 0u) && b != pat[j]) return false;
    }
    return true;
}

__device__ __forceinline__ bool FsstFindEarliestSeg(FsstCursor &cur, const uint8_t *p,
                                                    uint32_t clen, const uint64_t *s_sym,
                                                    const uint8_t *s_slen,
                                                    const CompiledPatternDev &cp, uint32_t s,
                                                    const uint64_t *s_cm) {
    const uint32_t L = cp.seg_lengths[s];
    if (L == 0u) return true;
    if (cp.use_shift_and && s_cm) {
        const uint32_t bbase = static_cast<uint32_t>(cp.seg_bit_base[s]);
        const uint64_t accept = 1ULL << (L - 1u);
        uint64_t state = 0ULL;
        uint8_t b = 0u;
        while (cur.NextByte(p, clen, s_sym, s_slen, b)) {
            state = ((state << 1u) | 1ULL) & (s_cm[b] >> bbase);
            if (state & accept) return true;
        }
        return false;
    }
    const uint32_t off = cp.seg_offsets[s];
    const uint8_t *seg_pat = cp.d_pat + off;
    if (!cp.has_wildcard && cp.d_kmp_pi) {
        const uint32_t *pi = cp.d_kmp_pi + cp.seg_pi_base[s];
        uint32_t q = 0u;
        uint8_t b = 0u;
        while (cur.NextByte(p, clen, s_sym, s_slen, b)) {
            while (q > 0u && seg_pat[q] != b) q = pi[q - 1u];
            if (seg_pat[q] == b) ++q;
            if (q == L) return true;
        }
        return false;
    }
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    while (true) {
        FsstCursor probe = cur;
        if (FsstMatchExact(probe, p, clen, s_sym, s_slen, seg_pat, seg_wm, L)) {
            cur = probe;
            return true;
        }
        uint8_t dummy = 0u;
        if (!cur.NextByte(p, clen, s_sym, s_slen, dummy)) return false;
    }
}

__device__ __forceinline__ bool FsstEvalPredicate(int32_t op_kind, const uint8_t *seg_bytes,
                                                  uint32_t coff, uint32_t clen,
                                                  const uint64_t *s_sym, const uint8_t *s_slen,
                                                  const CompiledPatternDev &cp,
                                                  const uint64_t *s_cm) {
    if (clen == 0u) return FlatEvalPredicate(op_kind, nullptr, 0u, cp, s_cm);
    if (op_kind >= TQEX_STR_OP_EQ && op_kind <= TQEX_STR_OP_GE) {
        return EvalOrderCmp(op_kind,
                            FsstCompareFlat(seg_bytes, coff, clen, s_sym, s_slen, cp.d_pat, cp.total_len));
    }
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    bool matched = false;
    if (op_kind == TQEX_STR_OP_PREFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (L == 0u) || FsstMatchExact(cur, p, clen, s_sym, s_slen, cp.d_pat, cp.d_wmask, L);
    } else if (op_kind == TQEX_STR_OP_SUFFIX) {
        const uint32_t L = cp.seg_lengths[0];
        if (L == 0u) matched = true;
        else {
            const uint32_t dlen = FsstMeasureLen(seg_bytes, coff, clen, s_slen);
            matched = (dlen >= L) && cur.SkipTo(dlen - L, p, clen, s_sym, s_slen) &&
                      FsstMatchExact(cur, p, clen, s_sym, s_slen, cp.d_pat, cp.d_wmask, L);
        }
    } else if (op_kind == TQEX_STR_OP_CONTAINS) {
        matched = FsstFindEarliestSeg(cur, p, clen, s_sym, s_slen, cp, 0u, s_cm);
    } else {
        auto seg_cur = [&](uint32_t s) {
            const uint32_t off = cp.seg_offsets[s], L = cp.seg_lengths[s];
            return L == 0u || FsstMatchExact(cur, p, clen, s_sym, s_slen, cp.d_pat + off,
                                             cp.d_wmask ? (cp.d_wmask + off) : nullptr, L);
        };
        matched = EvalMultiLikeGeneric(
            cp, false,
            [&]() { uint8_t x = 0u; return seg_cur(0u) && !cur.NextByte(p, clen, s_sym, s_slen, x); },
            [&]() { return seg_cur(0u); },
            [&](uint32_t s) { return FsstFindEarliestSeg(cur, p, clen, s_sym, s_slen, cp, s, s_cm); },
            [&]() {
                const uint32_t k = cp.num_segments - 1u, L = cp.seg_lengths[k];
                if (L == 0u) return true;
                const uint32_t dlen = FsstMeasureLen(seg_bytes, coff, clen, s_slen);
                return dlen >= L && dlen - L >= cur.byte_pos &&
                       cur.SkipTo(dlen - L, p, clen, s_sym, s_slen) && seg_cur(k);
            });
    }
    return cp.negated ? !matched : matched;
}

__device__ __forceinline__ void AdvanceHostState(uint8_t b, uint32_t &phase, uint32_t &sp,
                                                 uint32_t &hstart, uint32_t &hlen,
                                                 uint32_t &hfirst4, uint32_t &bpos) {
    if (phase == 0u) {
        if (sp == 0u) { phase = (b == 'h') ? 0u : 3u; sp = 1u; }
        else if (sp == 1u) { phase = (b == 't') ? 0u : 3u; sp = 2u; }
        else if (sp == 2u) { phase = (b == 't') ? 0u : 3u; sp = 3u; }
        else if (sp == 3u) { phase = (b == 'p') ? 0u : 3u; sp = 4u; }
        else if (sp == 4u) { if (b == 's') sp = 5u; else if (b == ':') sp = 6u; else phase = 3u; }
        else if (sp == 5u) { if (b == ':') sp = 6u; else phase = 3u; }
        else if (sp == 6u) { if (b == '/') sp = 7u; else phase = 3u; }
        else { if (b == '/') { phase = 1u; hstart = bpos + 1u; } else phase = 3u; }
    } else if (phase == 1u) {
        if (b == '/') phase = (hlen > 0u) ? 2u : 3u;
        else {
            if (hlen < 4u) hfirst4 |= static_cast<uint32_t>(b) << (hlen << 3u);
            ++hlen;
        }
    } else if (phase == 2u && b == '\n') {
        phase = 3u;
    }
    ++bpos;
}

// Streaming FSST host slice finder using 32B s_has_nl[4] early-exit check (zero path decode).
__device__ __forceinline__ void FsstFindHostSlice(const uint8_t *seg_bytes, uint32_t coff,
                                                  uint32_t clen, const uint64_t *s_sym,
                                                  const uint8_t *s_slen, const uint64_t *s_has_nl,
                                                  uint32_t &out_begin, uint32_t &out_len) {
    out_begin = out_len = 0u;
    if (clen == 0u) return;
    uint32_t phase = 0u, sp = 0u, hstart = 0u, hlen = 0u, hfirst4 = 0u, bpos = 0u, i = 0u;
    const uint8_t *p = seg_bytes + coff;
    while (i < clen && phase < 2u) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) AdvanceHostState(p[i + 1u], phase, sp, hstart, hlen, hfirst4, bpos);
            i += 2u;
        } else {
            uint64_t w = s_sym[c];
            for (uint32_t k = 0u, L = s_slen[c]; k < L; ++k, w >>= 8u) {
                AdvanceHostState(static_cast<uint8_t>(w & 0xFFu), phase, sp, hstart, hlen, hfirst4, bpos);
            }
            ++i;
        }
    }
    while (i < clen) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) { if (phase == 2u && p[i + 1u] == '\n') phase = 3u; ++bpos; }
            i += 2u;
        } else {
            if (phase == 2u && ((s_has_nl[c >> 6u] >> (c & 63u)) & 1ULL)) phase = 3u;
            bpos += static_cast<uint32_t>(s_slen[c]);
            ++i;
        }
    }
    constexpr uint32_t kWwwDot =
        static_cast<uint32_t>('w') | (static_cast<uint32_t>('w') << 8u) |
        (static_cast<uint32_t>('w') << 16u) | (static_cast<uint32_t>('.') << 24u);
    if (phase == 2u) {
        const bool strip = (hlen > 4u && hfirst4 == kWwwDot);
        out_begin = strip ? (hstart + 4u) : hstart;
        out_len = strip ? (hlen - 4u) : hlen;
    } else {
        out_begin = 0u;
        out_len = bpos;
    }
}

__device__ __forceinline__ void FsstFindSubstrSlice(const uint8_t *seg_bytes, uint32_t coff,
                                                    uint32_t clen, const uint64_t *s_sym,
                                                    const uint8_t *s_slen, const uint8_t *s_utf8,
                                                    const SliceParamsDev &sp, uint32_t &out_begin,
                                                    uint32_t &out_len) {
    out_begin = out_len = 0u;
    if (clen == 0u || sp.slice_len == 0) return;
    const uint32_t total = sp.is_utf8 ? FsstMeasureUtf8Len(seg_bytes, coff, clen, s_utf8)
                                      : FsstMeasureLen(seg_bytes, coff, clen, s_slen);
    uint32_t us = 0u, ue = 0u;
    ComputeDuckDbSliceRange(total, sp.start_pos, sp.slice_len, us, ue);
    if (us >= ue) return;
    if (!sp.is_utf8) { out_begin = us; out_len = ue - us; return; }

    const uint8_t *p = seg_bytes + coff;
    uint32_t cp = 0u, bpos = 0u, bstart = 0u, bend = 0u;
    bool got_s = false, got_e = false;
    auto step = [&](uint8_t b) {
        if ((b & 0xC0u) != 0x80u) {
            if (!got_s && cp == us) { bstart = bpos; got_s = true; }
            if (cp == ue) { bend = bpos; got_e = true; return; }
            ++cp;
        }
        ++bpos;
    };
    for (uint32_t i = 0u; i < clen && !got_e;) {
        const uint8_t c = p[i];
        if (c == 255u) { if (i + 1u < clen) step(p[i + 1u]); i += 2u; }
        else {
            const uint32_t L = s_slen[c], U = s_utf8[c];
            if ((!got_s && cp + U <= us) || (got_s && ue < total && cp + U <= ue)) {
                cp += U;
                bpos += L;
            } else if (got_s && ue == total) {
                bpos += L;
            } else {
                uint64_t w = s_sym[c];
                for (uint32_t k = 0u; k < L && !got_e; ++k, w >>= 8u) {
                    step(static_cast<uint8_t>(w & 0xFFu));
                }
            }
            ++i;
        }
    }
    if (!got_s) return;
    if (!got_e) bend = bpos;
    out_begin = bstart;
    out_len = (bend >= bstart) ? (bend - bstart) : 0u;
}

__device__ __forceinline__ void FsstDecodeSliceTo(const uint8_t *seg_bytes, uint32_t coff,
                                                  uint32_t clen, const uint64_t *s_sym,
                                                  const uint8_t *s_slen, uint32_t sbegin,
                                                  uint32_t slen, uint8_t *dst) {
    if (slen == 0u || clen == 0u) return;
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    if (!cur.SkipTo(sbegin, p, clen, s_sym, s_slen)) return;
    for (uint32_t k = 0u; k < slen; ++k) {
        uint8_t b = 0u;
        if (!cur.NextByte(p, clen, s_sym, s_slen, b)) break;
        dst[k] = b;
    }
}

// ---------------------------------------------------------------------------
// Templated Kernels: Flat, LocalDict O(|dict|), FSST, Uncomp/Flat, Copy
// ---------------------------------------------------------------------------

struct EmptySmem { uint32_t _unused; };
struct FlatSmemPred { uint64_t cm[256]; };
struct FlatSmemXform { uint64_t bytes[kBlockThreads]; };

template <int Mode>
__global__ void FlatEvalKernel(const uint8_t *__restrict__ chars, const uint32_t *__restrict__ offs,
                               const uint32_t *__restrict__ lens, const uint64_t *__restrict__ sv,
                               uint64_t n, uint64_t bcnt, int32_t op_kind, int32_t out_dtype,
                               CompiledPatternDev cp, SliceParamsDev sp_desc,
                               void *__restrict__ dst_data, uint32_t *__restrict__ d_slice_off,
                               uint32_t *__restrict__ d_row_len, uint32_t *__restrict__ dst_lens,
                               uint64_t *__restrict__ dst_valid, uint32_t *__restrict__ d_flags,
                               unsigned long long *__restrict__ d_total_bytes) {
    using ExtraSmem = std::conditional_t<Mode == kModePred, FlatSmemPred,
                      std::conditional_t<Mode == kModeXform, FlatSmemXform, EmptySmem>>;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred) {
        if (cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    } else if constexpr (Mode == kModeXform) {
        if (blockIdx.x == 0u && tid == 0u) d_row_len[n] = 0u;
    }
    uint32_t l_err = 0u, l_null = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < n; br += stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < n) {
            uint32_t off = 0u, len = 0u;
            const bool is_valid = tqex_tcr_prim::BitmaskRowValid(sv, row);
            const bool span_ok = is_valid && ReadFlatRowSpan(offs, lens, bcnt, row, off, len);
            if (!is_valid) l_null = 1u;
            else if (!span_ok) l_err = 1u;
            else vf = 1u;
            const uint8_t *ptr = (span_ok && len > 0u) ? (chars + off) : nullptr;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[row] =
                    (span_ok && FlatEvalPredicate(op_kind, ptr, len, cp, cm_ptr)) ? 1u : 0u;
            } else if constexpr (Mode == kModeLen) {
                const uint32_t res = !span_ok ? 0u
                    : ((op_kind == TQEX_STR_OP_LENGTH_UTF8 && len > 0u) ? CountUtf8Swar(ptr, len)
                                                                        : len);
                WriteLenTyped(dst_data, out_dtype, row, res);
            } else {
                uint32_t rel = 0u, out_l = 0u;
                if (span_ok) {
                    FlatTransformSlice(op_kind, ptr, len, sp_desc, rel, out_l);
                    tbytes += static_cast<uint64_t>(out_l);
                }
                d_slice_off[row] = span_ok ? (off + rel) : 0u;
                d_row_len[row] = out_l;
                if (dst_lens) dst_lens[row] = out_l;
            }
        }
        PackBlockValidBits(s_valid, vf, br, n, dst_valid);
    }
    if constexpr (Mode == kModeXform) BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
    if (l_err) atomicOr(&d_flags[0], 1u);
    if (l_null) atomicOr(&d_flags[1], 1u);
}

__global__ void FlatTransformCopyKernel(const uint8_t *__restrict__ src_chars,
                                        const uint32_t *__restrict__ d_slice_off,
                                        const uint32_t *__restrict__ dst_offsets,
                                        const uint32_t *__restrict__ d_row_len, uint64_t n,
                                        uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t r = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < n; r += stride) {
        const uint32_t len = d_row_len[r];
        if (len == 0u) continue;
        const uint8_t *sp = src_chars + d_slice_off[r];
        uint8_t *dp = dst_chars + dst_offsets[r];
        for (uint32_t k = 0u; k < len; ++k) dp[k] = sp[k];
    }
}

__global__ void PackValidBytesToBitmaskKernel(const uint8_t *__restrict__ d_vb, uint64_t n,
                                              uint64_t *__restrict__ dst_valid,
                                              uint32_t *__restrict__ d_any_null) {
    const uint64_t nw = (n + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t l_null = 0u;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < nw; w += stride) {
        const uint64_t base = w << 6u, lim = (n - base < 64ULL) ? (n - base) : 64ULL;
        uint64_t word = 0ULL;
        for (uint64_t b = 0u; b < lim; ++b) {
            if (d_vb[base + b]) word |= (1ULL << b);
            else l_null = 1u;
        }
        dst_valid[w] = word;
    }
    if (l_null) atomicOr(d_any_null, 1u);
}

// LocalDict O(|dict|) entry evaluator (Mode 0=Pred, 1=Len, 2=Xform)
template <int Mode>
__global__ void LocalDictEntryKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                     uint32_t num_tiles, int32_t op_kind, CompiledPatternDev cp,
                                     SliceParamsDev sp_desc, uint8_t *__restrict__ d_epred,
                                     uint32_t *__restrict__ d_eoff, uint32_t *__restrict__ d_elen) {
    using ExtraSmem = std::conditional_t<Mode == kModePred, FlatSmemPred, EmptySmem>;
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred) {
        if (cp.use_shift_and && cp.d_char_mask) { smem.cm[tid] = cp.d_char_mask[tid]; cm_ptr = smem.cm; }
        __syncthreads();
    }
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint32_t *idx = v.d_idx + seg.idx_off;
        const uint8_t *bytes = v.d_bytes + seg.bytes_off;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t code = tile.start + k;
            const auto sp = VarcharNativeReadLocalDictEntry(code, seg.num_entries, seg.empty_code,
                                                            seg.bytes_len, idx, bytes);
            if constexpr (Mode == kModePred) {
                d_epred[seg.weights_off + code] =
                    (!sp.is_null && FlatEvalPredicate(op_kind, sp.ptr, sp.len, cp, cm_ptr)) ? 1u : 0u;
            } else if constexpr (Mode == kModeLen) {
                d_elen[seg.weights_off + code] =
                    (!sp.is_null && sp.len > 0u)
                        ? ((op_kind == TQEX_STR_OP_LENGTH_UTF8) ? CountUtf8Swar(sp.ptr, sp.len) : sp.len)
                        : 0u;
            } else {
                uint32_t rel = 0u, ol = 0u;
                if (!sp.is_null && sp.len > 0u) FlatTransformSlice(op_kind, sp.ptr, sp.len, sp_desc, rel, ol);
                d_eoff[seg.weights_off + code] = (ol > 0u) ? (static_cast<uint32_t>(sp.ptr - bytes) + rel) : 0u;
                d_elen[seg.weights_off + code] = ol;
            }
        }
    }
}

// LocalDict O(N) row broadcast by bitpacked code lookup
template <int Mode>
__global__ void LocalDictBroadcastKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                         uint32_t num_tiles, int32_t out_dtype,
                                         const uint8_t *__restrict__ d_epred,
                                         const uint32_t *__restrict__ d_eoff,
                                         const uint32_t *__restrict__ d_elen,
                                         void *__restrict__ dst_data,
                                         uint32_t *__restrict__ d_row_off,
                                         uint32_t *__restrict__ d_row_len,
                                         uint32_t *__restrict__ dst_lens,
                                         uint8_t *__restrict__ d_row_valid,
                                         uint32_t *__restrict__ d_any_null,
                                         unsigned long long *__restrict__ d_total_bytes) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, FlatSmemXform, EmptySmem>;
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            uint32_t code = 0u;
            const bool valid = ReadLocalDictCode(v, seg, r, code);
            if (!valid) l_null = 1u;
            if (d_row_valid) d_row_valid[abs_row] = valid ? 1u : 0u;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[abs_row] =
                    valid ? d_epred[seg.weights_off + code] : 0u;
            } else if constexpr (Mode == kModeLen) {
                WriteLenTyped(dst_data, out_dtype, abs_row,
                              valid ? d_elen[seg.weights_off + code] : 0u);
            } else {
                const uint32_t so = valid ? d_eoff[seg.weights_off + code] : 0u;
                const uint32_t sl = valid ? d_elen[seg.weights_off + code] : 0u;
                d_row_off[abs_row] = so;
                d_row_len[abs_row] = sl;
                if (dst_lens) dst_lens[abs_row] = sl;
                tbytes += static_cast<uint64_t>(sl);
            }
        }
    }
    if constexpr (Mode == kModeXform) BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(d_any_null, 1u);
}

struct FsstSmemPred { uint64_t sym[256], cm[256]; uint8_t slen[256]; };
struct FsstSmemLen { uint8_t lut[256]; };
struct FsstSmemXform {
    uint64_t sym[256], has_nl[4], bytes[kBlockThreads];
    uint8_t slen[256], utf8[256];
};

// FSST segment evaluator (2KB shared symbol table, zero global scratch per row)
template <int Mode>
__global__ void FsstEvalKernel(NativeS1View v, const SegTile *__restrict__ tiles, uint32_t num_tiles,
                               int32_t op_kind, int32_t out_dtype, CompiledPatternDev cp,
                               SliceParamsDev sp_desc, void *__restrict__ dst_data,
                               uint32_t *__restrict__ d_row_off, uint32_t *__restrict__ d_row_len,
                               uint32_t *__restrict__ dst_lens, uint8_t *__restrict__ d_row_valid,
                               uint32_t *__restrict__ d_any_null,
                               unsigned long long *__restrict__ d_total_bytes) {
    using SmemT = std::conditional_t<Mode == kModePred, FsstSmemPred,
                  std::conditional_t<Mode == kModeLen, FsstSmemLen, FsstSmemXform>>;
    __shared__ SmemT smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred) {
        if (cp.use_shift_and && cp.d_char_mask) { smem.cm[tid] = cp.d_char_mask[tid]; cm_ptr = smem.cm; }
        __syncthreads();
    }
    const bool is_utf8 = (op_kind == TQEX_STR_OP_LENGTH_UTF8);
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.has_symtable) {
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            if constexpr (Mode == kModePred) {
                smem.sym[tid] = v.d_fsst_syms[fbase + tid];
                smem.slen[tid] = v.d_fsst_slens[fbase + tid];
            } else if constexpr (Mode == kModeLen) {
                smem.lut[tid] = is_utf8 ? v.d_fsst_utf8_lens[fbase + tid] : v.d_fsst_slens[fbase + tid];
            } else {
                smem.sym[tid] = v.d_fsst_syms[fbase + tid];
                smem.slen[tid] = v.d_fsst_slens[fbase + tid];
                smem.utf8[tid] = v.d_fsst_utf8_lens[fbase + tid];
                if (tid < 4u) {
                    smem.has_nl[tid] = v.d_fsst_has_nl[static_cast<size_t>(seg.fsst_seg_id) * 4u + tid];
                }
            }
        }
        __syncthreads();
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *coffs = v.d_fsst_coffs + seg.fsst_row_off;
        const uint32_t *clens = v.d_fsst_clens + seg.fsst_row_off;
        const uint64_t *vwords = SegValidPtr(v, seg);
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            const bool valid = ValidityBitIsValid(seg.valid_kind, vwords, r);
            if (!valid) l_null = 1u;
            if (d_row_valid) d_row_valid[abs_row] = valid ? 1u : 0u;
            const uint32_t cl = (valid && seg.has_symtable) ? clens[r] : 0u;
            const uint32_t co = (cl > 0u) ? coffs[r] : 0u;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[abs_row] =
                    (valid && FsstEvalPredicate(op_kind, seg_bytes, co, cl, smem.sym, smem.slen,
                                                cp, cm_ptr))
                        ? 1u
                        : 0u;
            } else if constexpr (Mode == kModeLen) {
                const uint32_t res = (cl == 0u) ? 0u
                    : (is_utf8 ? FsstMeasureUtf8Len(seg_bytes, co, cl, smem.lut)
                               : FsstMeasureLen(seg_bytes, co, cl, smem.lut));
                WriteLenTyped(dst_data, out_dtype, abs_row, res);
            } else {
                uint32_t so = 0u, sl = 0u;
                if (cl > 0u) {
                    if (op_kind == TQEX_STR_OP_HOST_EXTRACT) {
                        if (sp_desc.is_default_url) {
                            FsstFindHostSlice(seg_bytes, co, cl, smem.sym, smem.slen, smem.has_nl,
                                              so, sl);
                        } else {
                            uint32_t dec_bytes_unused = 0u;
                            (void)tqex_tl::FsstFindDelimitedCaptureSlice(
                                seg_bytes, co, cl, smem.sym, smem.slen, smem.has_nl,
                                sp_desc.capture, so, sl, dec_bytes_unused);
                        }
                    } else {
                        FsstFindSubstrSlice(seg_bytes, co, cl, smem.sym, smem.slen, smem.utf8,
                                            sp_desc, so, sl);
                    }
                    tbytes += static_cast<uint64_t>(sl);
                }
                d_row_off[abs_row] = so;
                d_row_len[abs_row] = sl;
                if (dst_lens) dst_lens[abs_row] = sl;
            }
        }
        __syncthreads();
    }
    if constexpr (Mode == kModeXform) BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(d_any_null, 1u);
}

// UNCOMPRESSED_INBLOCK & FALLBACK_FLAT segment evaluator
template <int Mode>
__global__ void UncompFlatEvalKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                     uint32_t num_tiles, int32_t op_kind, int32_t out_dtype,
                                     CompiledPatternDev cp, SliceParamsDev sp_desc,
                                     void *__restrict__ dst_data, uint32_t *__restrict__ d_row_off,
                                     uint32_t *__restrict__ d_row_len,
                                     uint32_t *__restrict__ dst_lens,
                                     uint8_t *__restrict__ d_row_valid,
                                     uint32_t *__restrict__ d_any_null,
                                     unsigned long long *__restrict__ d_total_bytes) {
    using ExtraSmem = std::conditional_t<Mode == kModePred, FlatSmemPred,
                      std::conditional_t<Mode == kModeXform, FlatSmemXform, EmptySmem>>;
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred) {
        if (cp.use_shift_and && cp.d_char_mask) { smem.cm[tid] = cp.d_char_mask[tid]; cm_ptr = smem.cm; }
        __syncthreads();
    }
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            const auto sp = ReadUncompRow(v, seg, r);
            if (sp.is_null) l_null = 1u;
            if (d_row_valid) d_row_valid[abs_row] = sp.is_null ? 0u : 1u;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[abs_row] =
                    (!sp.is_null && FlatEvalPredicate(op_kind, sp.ptr, sp.len, cp, cm_ptr)) ? 1u : 0u;
            } else if constexpr (Mode == kModeLen) {
                const uint32_t res = sp.is_null ? 0u
                    : ((op_kind == TQEX_STR_OP_LENGTH_UTF8 && sp.len > 0u)
                           ? CountUtf8Swar(sp.ptr, sp.len)
                           : sp.len);
                WriteLenTyped(dst_data, out_dtype, abs_row, res);
            } else {
                uint32_t rel = 0u, sl = 0u;
                if (!sp.is_null && sp.len > 0u) {
                    FlatTransformSlice(op_kind, sp.ptr, sp.len, sp_desc, rel, sl);
                    tbytes += static_cast<uint64_t>(sl);
                }
                d_row_off[abs_row] = (sl > 0u) ? (static_cast<uint32_t>(sp.ptr - seg_bytes) + rel) : 0u;
                d_row_len[abs_row] = sl;
                if (dst_lens) dst_lens[abs_row] = sl;
            }
        }
    }
    if constexpr (Mode == kModeXform) BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(d_any_null, 1u);
}

__global__ void SegSliceCopyKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                   uint32_t num_tiles, const uint32_t *__restrict__ d_row_off,
                                   const uint32_t *__restrict__ d_row_len,
                                   const uint32_t *__restrict__ dst_offsets,
                                   uint8_t *__restrict__ dst_chars) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(tile.start + k);
            const uint32_t len = d_row_len[abs_row];
            if (len == 0u) continue;
            const uint8_t *sp = seg_bytes + d_row_off[abs_row];
            uint8_t *dp = dst_chars + dst_offsets[abs_row];
            for (uint32_t j = 0u; j < len; ++j) dp[j] = sp[j];
        }
    }
}

__global__ void FsstTransformCopyKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                        uint32_t num_tiles, const uint32_t *__restrict__ d_row_off,
                                        const uint32_t *__restrict__ d_row_len,
                                        const uint32_t *__restrict__ dst_offsets,
                                        uint8_t *__restrict__ dst_chars) {
    __shared__ uint64_t s_sym[256];
    __shared__ uint8_t s_slen[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.has_symtable) {
            const size_t fbase = static_cast<size_t>(seg.fsst_seg_id) * 256u;
            s_sym[tid] = v.d_fsst_syms[fbase + tid];
            s_slen[tid] = v.d_fsst_slens[fbase + tid];
        }
        __syncthreads();
        const uint8_t *seg_bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *coffs = v.d_fsst_coffs + seg.fsst_row_off;
        const uint32_t *clens = v.d_fsst_clens + seg.fsst_row_off;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            const uint32_t sl = d_row_len[abs_row];
            if (sl == 0u || !seg.has_symtable) continue;
            FsstDecodeSliceTo(seg_bytes, coffs[r], clens[r], s_sym, s_slen, d_row_off[abs_row], sl,
                              dst_chars + dst_offsets[abs_row]);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Dispatchers: Direct Flat & Resident Native Compressed Column
// ---------------------------------------------------------------------------

int32_t HandleEmptyOutput(int32_t op_kind, TqexTcrColumnView *dst_out, int32_t device_id) {
    if (IsXformOp(op_kind) && dst_out->offsets) {
        DefaultStreamFence fence;
        auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST,
                                                       kScratchAlign, device_id);
        if (!sc) return TQEX_STRING_ERR_DEVICE_ALLOC;
        StreamSyncGuard guard(sc.stream());
        if (!fence.Wait(sc.stream())) return TQEX_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(dst_out->offsets, 0, sizeof(uint32_t), sc.stream())) ||
            HipFail(hipStreamSynchronize(sc.stream()))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    dst_out->row_count = dst_out->byte_count = 0u;
    dst_out->has_nulls = 0u;
    return TQEX_STRING_OK;
}

inline int32_t CheckOutCap(uint64_t total_bytes, uint64_t n, TqexTcrColumnView *dst_out) {
    if (total_bytes > kMaxU32 ||
        (total_bytes > 0u &&
         (!dst_out->data || (dst_out->byte_count != 0u && total_bytes > dst_out->byte_count)))) {
        dst_out->byte_count = total_bytes;
        dst_out->row_count = n;
        return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    }
    return TQEX_STRING_OK;
}

int32_t EvalFlatView(const TqexTcrColumnView *str_col, int32_t op_kind, HostPreparedPattern &hp,
                     const SliceParamsDev &sp_desc, TqexTcrColumnView *dst_out, int32_t device_id) {
    const uint64_t n = str_col->row_count;
    if (n == 0u) return HandleEmptyOutput(op_kind, dst_out, device_id);
    if (!str_col->offsets || (str_col->byte_count > 0u && !str_col->data)) {
        return TQEX_STRING_ERR_INVALID_ARG;
    }
    const bool is_pred = IsPredOp(op_kind), is_xform = IsXformOp(op_kind);
    if (!is_xform && !dst_out->data) return TQEX_STRING_ERR_INVALID_ARG;
    if (is_xform && !dst_out->offsets) return TQEX_STRING_ERR_INVALID_ARG;

    size_t scan_count = 0u, scan_temp = 0u;
    if (is_xform) {
        if (n >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
        }
        scan_count = static_cast<size_t>(n) + 1u;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), scan_count,
                                                nullptr))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    size_t need = kScratchAlign * 2u;
    if ((is_pred && !AddPatternScratch(need, hp)) ||
        (is_xform && (!AddAligned(need, static_cast<size_t>(n), sizeof(uint32_t)) ||
                      !AddAligned(need, scan_count, sizeof(uint32_t)) ||
                      !AddAligned(need, scan_temp, 1u)))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    auto *d_total_bytes = is_xform ? ba.Alloc<unsigned long long>(1u) : nullptr;
    uint32_t *d_off = is_xform ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_len = is_xform ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    const size_t temp_alloc = is_xform ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;
    void *d_temp = is_xform ? ba.AllocBytes(temp_alloc) : nullptr;
    if (!d_flags || (is_xform && (!d_total_bytes || !d_off || !d_len || !d_temp))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        (is_xform && HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (is_pred) {
        const int32_t prc = UploadPattern(hp, ba, stream);
        if (prc != TQEX_STRING_OK) return prc;
    }

    const uint32_t grid = GridBlocksFor(n);
    const auto *chars = static_cast<const uint8_t *>(str_col->data);
    if (is_pred) {
        FlatEvalKernel<kModePred><<<grid, kBlockThreads, 0, stream>>>(
            chars, str_col->offsets, str_col->lengths, str_col->valid_bits, n, str_col->byte_count,
            op_kind, dst_out->dtype, hp.dev, sp_desc, dst_out->data, nullptr, nullptr, nullptr,
            dst_out->valid_bits, d_flags, nullptr);
    } else if (IsLenOp(op_kind)) {
        FlatEvalKernel<kModeLen><<<grid, kBlockThreads, 0, stream>>>(
            chars, str_col->offsets, str_col->lengths, str_col->valid_bits, n, str_col->byte_count,
            op_kind, dst_out->dtype, hp.dev, sp_desc, dst_out->data, nullptr, nullptr, nullptr,
            dst_out->valid_bits, d_flags, nullptr);
    } else {
        FlatEvalKernel<kModeXform><<<grid, kBlockThreads, 0, stream>>>(
            chars, str_col->offsets, str_col->lengths, str_col->valid_bits, n, str_col->byte_count,
            op_kind, dst_out->dtype, hp.dev, sp_desc, nullptr, d_off, d_len, dst_out->lengths,
            dst_out->valid_bits, d_flags, d_total_bytes);
    }

    struct HostMeta { uint32_t err, any_null; unsigned long long total_bytes; };
    auto *hm = reinterpret_cast<HostMeta *>(sc.h_meta());
    hm->total_bytes = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&hm->err, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        (is_xform && HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes,
                                            sizeof(unsigned long long), hipMemcpyDeviceToHost,
                                            stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (hm->err != 0u) return TQEX_STRING_ERR_INVALID_ARG;

    if (is_xform) {
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        const int32_t crc = CheckOutCap(total_bytes, n, dst_out);
        if (crc != TQEX_STRING_OK) return crc;
        guard.dirty = true;
        size_t exec_temp = temp_alloc;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_len, dst_out->offsets,
                                                scan_count, stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        if (total_bytes > 0u) {
            FlatTransformCopyKernel<<<grid, kBlockThreads, 0, stream>>>(
                chars, d_off, dst_out->offsets, d_len, n, static_cast<uint8_t *>(dst_out->data));
            if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        dst_out->byte_count = total_bytes;
    }
    dst_out->row_count = n;
    dst_out->has_nulls = (hm->any_null != 0u) ? 1u : 0u;
    return TQEX_STRING_OK;
}

int32_t EvalNativeCompCol(const GpuVarcharNativeCompCol &col, int32_t op_kind,
                          HostPreparedPattern &hp, const SliceParamsDev &sp_desc,
                          TqexTcrColumnView *dst_out, int32_t device_id) {
    const uint64_t n = col.total_rows;
    if (n == 0u) return HandleEmptyOutput(op_kind, dst_out, device_id);
    const bool is_pred = IsPredOp(op_kind), is_len = IsLenOp(op_kind), is_xform = IsXformOp(op_kind);
    if (!is_xform && !dst_out->data) return TQEX_STRING_ERR_INVALID_ARG;
    if (is_xform && !dst_out->offsets) return TQEX_STRING_ERR_INVALID_ARG;

    std::vector<SegTile> dict_et, dict_rt, fsst_rt, uncomp_rt;
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        auto push_rows = [&](std::vector<SegTile> &dst) {
            for (uint32_t o = 0u; o < seg.row_count; o += kNativeRowTile) {
                dst.push_back({s, o, std::min(kNativeRowTile, seg.row_count - o), 0u});
            }
        };
        if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            for (uint32_t o = 0u; o < seg.num_entries; o += kDictEntryTile) {
                dict_et.push_back({s, o, std::min(kDictEntryTile, seg.num_entries - o), 0u});
            }
            push_rows(dict_rt);
        } else if (seg.encoding == TQEX_VNATIVE_SEG_FSST) {
            push_rows(fsst_rt);
        } else {
            push_rows(uncomp_rt);
        }
    }

    const bool need_vbytes = (dst_out->valid_bits != nullptr);
    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    size_t scan_count = 0u, scan_temp = 0u;
    if (is_xform) {
        if (n >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
        }
        scan_count = static_cast<size_t>(n) + 1u;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), scan_count,
                                                nullptr))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    size_t need = kScratchAlign * 2u;
    if ((is_pred && !AddPatternScratch(need, hp)) ||
        (!dict_et.empty() && !AddAligned(need, dict_et.size(), sizeof(SegTile))) ||
        (!dict_rt.empty() && !AddAligned(need, dict_rt.size(), sizeof(SegTile))) ||
        (!fsst_rt.empty() && !AddAligned(need, fsst_rt.size(), sizeof(SegTile))) ||
        (!uncomp_rt.empty() && !AddAligned(need, uncomp_rt.size(), sizeof(SegTile))) ||
        (need_vbytes && !AddAligned(need, static_cast<size_t>(n), 1u)) ||
        (total_dict > 0u && is_pred && !AddAligned(need, total_dict, 1u)) ||
        (total_dict > 0u && is_len && !AddAligned(need, total_dict, sizeof(uint32_t))) ||
        (total_dict > 0u && is_xform &&
         (!AddAligned(need, total_dict, sizeof(uint32_t)) ||
          !AddAligned(need, total_dict, sizeof(uint32_t)))) ||
        (is_xform && (!AddAligned(need, static_cast<size_t>(n), sizeof(uint32_t)) ||
                      !AddAligned(need, scan_count, sizeof(uint32_t)) ||
                      !AddAligned(need, scan_temp, 1u)))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
    auto *d_total_bytes = is_xform ? ba.Alloc<unsigned long long>(1u) : nullptr;
    uint32_t *d_row_off = is_xform ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_row_len = is_xform ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    const size_t temp_alloc = is_xform ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;
    void *d_temp = is_xform ? ba.AllocBytes(temp_alloc) : nullptr;
    uint8_t *d_row_valid = need_vbytes ? ba.Alloc<uint8_t>(static_cast<size_t>(n)) : nullptr;
    if (!d_any_null || (need_vbytes && !d_row_valid) ||
        (is_xform && (!d_total_bytes || !d_row_off || !d_row_len || !d_temp))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream)) ||
        (is_xform &&
         (HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)) ||
          HipFail(hipMemsetAsync(d_row_len + n, 0, sizeof(uint32_t), stream))))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (is_pred) {
        const int32_t prc = UploadPattern(hp, ba, stream);
        if (prc != TQEX_STRING_OK) return prc;
    }

    auto up_tiles = [&](const std::vector<SegTile> &ht, SegTile *&dt) -> bool {
        dt = nullptr;
        if (ht.empty()) return true;
        dt = ba.Alloc<SegTile>(ht.size());
        return dt && !HipFail(hipMemcpyAsync(dt, ht.data(), ht.size() * sizeof(SegTile),
                                             hipMemcpyHostToDevice, stream));
    };
    SegTile *d_det = nullptr, *d_drt = nullptr, *d_frt = nullptr, *d_urt = nullptr;
    if (!up_tiles(dict_et, d_det) || !up_tiles(dict_rt, d_drt) || !up_tiles(fsst_rt, d_frt) ||
        !up_tiles(uncomp_rt, d_urt)) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    const NativeS1View nv = MakeNativeS1View(col);
    auto dispatch_mode = [&](auto mode_tag) -> int32_t {
        constexpr int M = decltype(mode_tag)::value;
        if (!dict_et.empty()) {
            uint8_t *d_ep = (M == kModePred) ? ba.Alloc<uint8_t>(total_dict) : nullptr;
            uint32_t *d_eo = (M == kModeXform) ? ba.Alloc<uint32_t>(total_dict) : nullptr;
            uint32_t *d_el = (M != kModePred) ? ba.Alloc<uint32_t>(total_dict) : nullptr;
            if ((M == kModePred && !d_ep) || (M == kModeXform && !d_eo) || (M != kModePred && !d_el)) {
                return TQEX_STRING_ERR_DEVICE_ALLOC;
            }
            LocalDictEntryKernel<M><<<TileGrid(dict_et.size()), kBlockThreads, 0, stream>>>(
                nv, d_det, static_cast<uint32_t>(dict_et.size()), op_kind, hp.dev, sp_desc, d_ep,
                d_eo, d_el);
            if (!dict_rt.empty()) {
                LocalDictBroadcastKernel<M><<<TileGrid(dict_rt.size()), kBlockThreads, 0, stream>>>(
                    nv, d_drt, static_cast<uint32_t>(dict_rt.size()), dst_out->dtype, d_ep, d_eo,
                    d_el, dst_out->data, d_row_off, d_row_len, dst_out->lengths, d_row_valid,
                    d_any_null, d_total_bytes);
            }
        }
        if (!fsst_rt.empty()) {
            FsstEvalKernel<M><<<TileGrid(fsst_rt.size()), kBlockThreads, 0, stream>>>(
                nv, d_frt, static_cast<uint32_t>(fsst_rt.size()), op_kind, dst_out->dtype, hp.dev,
                sp_desc, dst_out->data, d_row_off, d_row_len, dst_out->lengths, d_row_valid,
                d_any_null, d_total_bytes);
        }
        if (!uncomp_rt.empty()) {
            UncompFlatEvalKernel<M><<<TileGrid(uncomp_rt.size()), kBlockThreads, 0, stream>>>(
                nv, d_urt, static_cast<uint32_t>(uncomp_rt.size()), op_kind, dst_out->dtype, hp.dev,
                sp_desc, dst_out->data, d_row_off, d_row_len, dst_out->lengths, d_row_valid,
                d_any_null, d_total_bytes);
        }
        return TQEX_STRING_OK;
    };

    const int32_t mrc = is_pred ? dispatch_mode(std::integral_constant<int, kModePred>{})
                      : is_len  ? dispatch_mode(std::integral_constant<int, kModeLen>{})
                                : dispatch_mode(std::integral_constant<int, kModeXform>{});
    if (mrc != TQEX_STRING_OK) return mrc;

    if (need_vbytes) {
        PackValidBytesToBitmaskKernel<<<GridBlocksFor((n + 63ULL) >> 6u), kBlockThreads, 0, stream>>>(
            d_row_valid, n, dst_out->valid_bits, d_any_null);
    }

    struct XMeta { uint32_t any_null, _pad; unsigned long long total_bytes; };
    auto *hm = reinterpret_cast<XMeta *>(sc.h_meta());
    hm->total_bytes = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&hm->any_null, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        (is_xform && HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes,
                                            sizeof(unsigned long long), hipMemcpyDeviceToHost,
                                            stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if (is_xform) {
        const uint64_t total_bytes = static_cast<uint64_t>(hm->total_bytes);
        const int32_t crc = CheckOutCap(total_bytes, n, dst_out);
        if (crc != TQEX_STRING_OK) return crc;
        guard.dirty = true;
        size_t exec_temp = temp_alloc;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(d_temp, exec_temp, d_row_len, dst_out->offsets,
                                                scan_count, stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        if (total_bytes > 0u) {
            auto *d_chars = static_cast<uint8_t *>(dst_out->data);
            if (!dict_rt.empty()) {
                SegSliceCopyKernel<<<TileGrid(dict_rt.size()), kBlockThreads, 0, stream>>>(
                    nv, d_drt, static_cast<uint32_t>(dict_rt.size()), d_row_off, d_row_len,
                    dst_out->offsets, d_chars);
            }
            if (!fsst_rt.empty()) {
                FsstTransformCopyKernel<<<TileGrid(fsst_rt.size()), kBlockThreads, 0, stream>>>(
                    nv, d_frt, static_cast<uint32_t>(fsst_rt.size()), d_row_off, d_row_len,
                    dst_out->offsets, d_chars);
            }
            if (!uncomp_rt.empty()) {
                SegSliceCopyKernel<<<TileGrid(uncomp_rt.size()), kBlockThreads, 0, stream>>>(
                    nv, d_urt, static_cast<uint32_t>(uncomp_rt.size()), d_row_off, d_row_len,
                    dst_out->offsets, d_chars);
            }
            if (HipFail(hipGetLastError())) return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        if (HipFail(hipStreamSynchronize(stream))) return TQEX_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = false;
        dst_out->byte_count = total_bytes;
    }

    dst_out->row_count = n;
    dst_out->has_nulls = (hm->any_null != 0u) ? 1u : 0u;
    return TQEX_STRING_OK;
}

} // namespace
} // namespace tqex_string_s1

extern "C" {

uint32_t tqex_string_engine_abi_version_v1(void) { return TQEX_STRING_ENGINE_ABI_VERSION; }

int32_t tqex_string_eval_compressed_v2(const TqexTcrColumnView *str_col, int32_t op_kind,
                                       const TqexLikePatternDesc *pattern_or_null,
                                       const TqexStringSliceDesc *slice_or_null,
                                       const TqexDelimitedCaptureSpec *capture_spec,
                                       TqexTcrColumnView *dst_out, int32_t device_id) {
    using namespace tqex_string_s1;
    if ((pattern_or_null && pattern_or_null->collation_is_non_binary != 0u) ||
        (slice_or_null && slice_or_null->collation_is_non_binary != 0u)) {
        return TQEX_STRING_ERR_NON_BINARY_COLLATION;
    }
    if (!str_col || !dst_out || str_col->dtype != TQEX_TCR_VARCHAR ||
        dst_out->storage_kind != TQEX_TCR_STORAGE_FLAT) {
        return TQEX_STRING_ERR_INVALID_ARG;
    }
    const bool is_pred = IsPredOp(op_kind), is_len = IsLenOp(op_kind), is_xform = IsXformOp(op_kind);
    if (!is_pred && !is_len && !is_xform) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if ((is_pred && dst_out->dtype != TQEX_TCR_BOOL && dst_out->dtype != TQEX_TCR_U8) ||
        (is_len && !IsLenDType(dst_out->dtype)) ||
        (is_xform && dst_out->dtype != TQEX_TCR_VARCHAR)) {
        return TQEX_STRING_ERR_INVALID_ARG;
    }

    HostPreparedPattern hp;
    if (is_pred) {
        const int32_t prc = PreparePatternHost(op_kind, pattern_or_null, hp);
        if (prc != TQEX_STRING_OK) return prc;
    }
    SliceParamsDev sp_desc{};
    if (op_kind == TQEX_STR_OP_SUBSTRING_UTF8) {
        if (!slice_or_null) return TQEX_STRING_ERR_INVALID_ARG;
        sp_desc.start_pos = slice_or_null->start_pos;
        sp_desc.slice_len = slice_or_null->slice_len;
        sp_desc.is_utf8 = slice_or_null->is_utf8 ? 1u : 0u;
    } else if (op_kind == TQEX_STR_OP_HOST_EXTRACT) {
        if (capture_spec != nullptr) {
            if (!tqex_tl::IsValidDelimitedCaptureSpec(*capture_spec)) {
                return TQEX_STRING_ERR_INVALID_ARG;
            }
            sp_desc.capture = *capture_spec;
            sp_desc.is_default_url = tqex_tl::IsDefaultUrlCaptureSpec(*capture_spec) ? 1u : 0u;
        } else {
            sp_desc.capture = tqex_tl::MakeDefaultUrlCaptureSpec();
            sp_desc.is_default_url = 1u;
        }
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_STRING_OK) return drc;

    if (str_col->storage_kind == TQEX_TCR_STORAGE_FLAT) {
        return EvalFlatView(str_col, op_kind, hp, sp_desc, dst_out, device_id);
    }
    if (str_col->storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF) {
        ColKey key{str_col->ref_table_hash,
                   (str_col->ref_table_rows != 0u) ? str_col->ref_table_rows : str_col->row_count,
                   str_col->ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(key);
        if (!entry || entry->layout != COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
            return TQEX_STRING_ERR_INVALID_ARG;
        }
        if (str_col->row_count != 0u && str_col->row_count != entry->vnative->total_rows) {
            return TQEX_STRING_ERR_INVALID_ARG;
        }
        return EvalNativeCompCol(*entry->vnative, op_kind, hp, sp_desc, dst_out, device_id);
    }
    return TQEX_STRING_ERR_INVALID_ARG;
}

int32_t tqex_string_eval_compressed_v1(const TqexTcrColumnView *str_col, int32_t op_kind,
                                       const TqexLikePatternDesc *pattern_or_null,
                                       const TqexStringSliceDesc *slice_or_null,
                                       TqexTcrColumnView *dst_out, int32_t device_id) {
    return tqex_string_eval_compressed_v2(str_col, op_kind, pattern_or_null, slice_or_null,
                                          nullptr, dst_out, device_id);
}

} // extern "C"
