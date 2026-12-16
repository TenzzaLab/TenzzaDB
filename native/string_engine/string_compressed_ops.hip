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

using tqex_gpu_store::COL_VARCHAR_DICT;
using tqex_gpu_store::COL_VARCHAR_NATIVE_COMP;
using tqex_gpu_store::ColKey;
using tqex_gpu_store::TQEX_VALID_ALL_NULL;
using tqex_gpu_store::TQEX_VALID_BITMASK;
using tqex_gpu_store::TQEX_VNATIVE_SEG_FSST;
using tqex_gpu_store::TQEX_VNATIVE_SEG_LOCAL_DICT;
using tqex_gpu_store_internal::GpuVarcharDictCol;
using tqex_gpu_store_internal::GpuVarcharNativeCompCol;
using tqex_gpu_store_internal::VarcharNativeSegDesc;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kNativeRowTile = 1024u;
constexpr uint32_t kDictEntryTile = 256u;
constexpr uint32_t kSwarChunkBytes = 8192u;
constexpr uint32_t kSwarMaxNeedle = 64u;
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
inline bool IsStrposOp(int32_t op) { return op == TQEX_STR_OP_STRPOS; }
inline bool IsLenOp(int32_t op) {
    return op == TQEX_STR_OP_STRLEN_BYTES || op == TQEX_STR_OP_LENGTH_UTF8 || IsStrposOp(op);
}
inline bool IsTrimOp(int32_t op) {
    return op == TQEX_STR_OP_TRIM_WS || op == TQEX_STR_OP_LTRIM_WS || op == TQEX_STR_OP_RTRIM_WS;
}
inline bool IsCaseFoldOp(int32_t op) {
    return op == TQEX_STR_OP_LOWER_ASCII || op == TQEX_STR_OP_UPPER_ASCII;
}
inline bool IsSliceXformOp(int32_t op) {
    return op == TQEX_STR_OP_HOST_EXTRACT || op == TQEX_STR_OP_SUBSTRING_UTF8 || IsTrimOp(op);
}
inline bool IsXformOp(int32_t op) { return IsSliceXformOp(op) || IsCaseFoldOp(op); }
inline bool NeedsPatternOp(int32_t op) { return IsPredOp(op) || IsStrposOp(op); }
inline int CaseFoldModeForOp(int32_t op) {
    return (op == TQEX_STR_OP_LOWER_ASCII) ? 1 : ((op == TQEX_STR_OP_UPPER_ASCII) ? 2 : 0);
}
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
    uint8_t has_wildcard = 0u, use_shift_and = 0u, case_insensitive = 0u, _pad[2]{};
};

__host__ __device__ __forceinline__ uint8_t AsciiToLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

struct HostPreparedPattern {
    CompiledPatternDev dev{};
    std::vector<uint8_t> pat_bytes, wmask_bytes;
    std::vector<uint32_t> kmp_pi;
    uint64_t char_mask[256]{};
    bool need_char_mask = false;
};

struct SliceParamsDev {
    int64_t start_pos = 1, slice_len = -1;
    uint64_t cap_stop_lo = 0ULL, cap_stop_hi = 0ULL, cap_stop_splat = 0ULL;
    uint8_t is_utf8 = 1u, cap_use_stop_set = 0u, cap_stop_char = 0u, cap_np = 0u;
    uint8_t cap_opt_len = 0u, _pad[3]{};
    TqexDelimitedCaptureSpec capture{};
};

struct NativeS1View {
    const VarcharNativeSegDesc *d_segs;
    const uint8_t *d_packed, *d_bytes, *d_fsst_slens, *d_fsst_utf8_lens;
    const uint32_t *d_idx, *d_local_weights, *d_fsst_coffs, *d_fsst_clens;
    const uint64_t *d_fsst_syms, *d_fsst_has_nl, *d_valid_bits;
    uint32_t num_segs, _pad;
};

struct SegTile { uint32_t seg_idx, start, count, _pad; };

inline NativeS1View MakeNativeS1View(const GpuVarcharNativeCompCol &c) {
    return NativeS1View{c.d_segs,          c.d_packed,       c.d_bytes,      c.d_fsst_slens,
                        c.d_fsst_utf8_lens, c.d_idx,         c.d_local_weights, c.d_fsst_coffs,
                        c.d_fsst_clens,    c.d_fsst_syms,    c.d_fsst_has_nl,   c.d_valid_bits,
                        c.num_segs,        0u};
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
        if (IsStrposOp(op_kind)) {
            if (pat->negated != 0u || pat->case_insensitive != 0u) {
                return TQEX_STRING_ERR_UNSUPPORTED_OP;
            }
            if (len > 0u && pat->wildcard_mask) {
                for (uint32_t i = 0u; i < len; ++i) {
                    if (pat->wildcard_mask[off + i] != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
                }
            }
        }
        out.dev.total_len = len;
        out.dev.num_segments = 1u;
        out.dev.seg_offsets[0] = 0u;
        out.dev.seg_lengths[0] = len;
        out.dev.negated = (IsOrderOp(op_kind) || IsStrposOp(op_kind)) ? 0u : (pat->negated ? 1u : 0u);
        if (len > 0u) {
            out.pat_bytes.assign(pat->pattern_bytes + off, pat->pattern_bytes + off + len);
            if (!IsOrderOp(op_kind) && !IsStrposOp(op_kind) && pat->wildcard_mask) {
                copy_wmask(pat->wildcard_mask + off, len);
            }
        }
    }

    out.dev.case_insensitive =
        (!IsOrderOp(op_kind) && !IsStrposOp(op_kind) && pat->case_insensitive != 0u) ? 1u : 0u;
    if (out.dev.case_insensitive != 0u) {
        for (size_t i = 0u; i < out.pat_bytes.size(); ++i) {
            out.pat_bytes[i] = AsciiToLower(out.pat_bytes[i]);
        }
    }

    if (op_kind == TQEX_STR_OP_CONTAINS || op_kind == TQEX_STR_OP_LIKE_MULTI_PERCENT ||
        IsStrposOp(op_kind)) {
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
                        const uint8_t pb = out.pat_bytes[off + j];
                        out.char_mask[pb] |= m;
                        if (out.dev.case_insensitive != 0u &&
                            pb >= static_cast<uint8_t>('a') && pb <= static_cast<uint8_t>('z')) {
                            out.char_mask[pb ^ 0x20u] |= m;
                        }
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

__device__ __forceinline__ uint64_t LoadU64Unaligned(const uint8_t *p) {
    uint64_t w = 0ULL;
    __builtin_memcpy(&w, p, 8u);
    return w;
}

__device__ __forceinline__ uint32_t LoadU32Unaligned(const uint8_t *p) {
    uint32_t w = 0u;
    __builtin_memcpy(&w, p, 4u);
    return w;
}

// Exact lane-independent SWAR zero-byte mask (bit 7 of byte lane i == 1 iff lane i == 0x00).
__device__ __forceinline__ uint64_t SwarEqZeroMask(uint64_t x) {
    return ~(((x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x | 0x7F7F7F7F7F7F7F7FULL);
}

__device__ __forceinline__ bool BytesEqFast(const uint8_t *a, const uint8_t *b, uint32_t len) {
    if (len == 0u) return true;
    if (a[0] != b[0]) return false;
    uint32_t k = 0u;
    for (; k + 4u <= len; k += 4u) {
        if (LoadU32Unaligned(a + k) != LoadU32Unaligned(b + k)) return false;
    }
    for (; k < len; ++k) {
        if (a[k] != b[k]) return false;
    }
    return true;
}

__device__ __forceinline__ void FastExtractDelimitedCapture(const uint8_t *bytes, uint32_t byte_len,
                                                            const SliceParamsDev &sp,
                                                            uint32_t &rel_off, uint32_t &out_len) {
    constexpr uint64_t kNlSplat = 0x0A0A0A0A0A0A0A0AULL;
    const uint8_t np = sp.cap_np;
    const uint32_t opt_len = static_cast<uint32_t>(sp.cap_opt_len);
    const bool use_stop_set = (sp.cap_use_stop_set != 0u);
    const uint8_t stop_char = sp.cap_stop_char;
    const uint64_t stop_splat = sp.cap_stop_splat;
    const uint64_t stop_lo = sp.cap_stop_lo;
    const uint64_t stop_hi = sp.cap_stop_hi;

    for (uint8_t p = 0u; p < np; ++p) {
        const uint32_t plen =
            (sp.capture.prefix_lens[p] <= 32u) ? static_cast<uint32_t>(sp.capture.prefix_lens[p])
                                               : 32u;
        if (byte_len < plen) continue;
        if (plen > 0u && !BytesEqFast(bytes, sp.capture.prefixes[p], plen)) continue;

        const uint32_t first = plen;
        uint32_t delim = first;
        if (!use_stop_set) {
            bool found = false;
            while (delim + 8u <= byte_len) {
                const uint64_t hit = SwarEqZeroMask(LoadU64Unaligned(bytes + delim) ^ stop_splat);
                if (hit != 0ULL) {
                    delim += static_cast<uint32_t>(__ffsll(static_cast<long long>(hit)) - 1) >> 3u;
                    found = true;
                    break;
                }
                delim += 8u;
            }
            if (!found) {
                while (delim < byte_len && bytes[delim] != stop_char) ++delim;
            }
        } else {
            while (delim < byte_len) {
                const uint8_t b = bytes[delim];
                const bool is_stop = (b < 64u) ? (((stop_lo >> b) & 1ULL) != 0ULL)
                                               : ((b < 128u) && (((stop_hi >> (b - 64u)) & 1ULL) != 0ULL));
                if (is_stop) break;
                ++delim;
            }
        }

        if (delim > first && delim < byte_len) {
            bool has_nl = false;
            uint32_t path = delim + 1u;
            while (path + 8u <= byte_len) {
                if (SwarEqZeroMask(LoadU64Unaligned(bytes + path) ^ kNlSplat) != 0ULL) {
                    has_nl = true;
                    break;
                }
                path += 8u;
            }
            if (!has_nl) {
                while (path < byte_len) {
                    if (bytes[path] == static_cast<uint8_t>('\n')) {
                        has_nl = true;
                        break;
                    }
                    ++path;
                }
            }
            if (!has_nl) {
                uint32_t cap_begin = first;
                if (opt_len > 0u && (delim - first) > opt_len &&
                    BytesEqFast(bytes + first, sp.capture.opt_prefix, opt_len)) {
                    cap_begin = first + opt_len;
                }
                rel_off = cap_begin;
                out_len = delim - cap_begin;
                return;
            }
        }
    }
    rel_off = 0u;
    out_len = byte_len;
}

// Exact DuckDB 1.3.0 default 1-arg trim/ltrim/rtrim whitespace matchers (all 17 Unicode Zs
// codepoints: U+0020, U+00A0, U+1680, U+2000..U+200A, U+202F, U+205F, U+3000).
__device__ __forceinline__ uint32_t MatchUtf8ZsLeft(const uint8_t *p, uint32_t len) {
    const uint8_t b0 = p[0];
    if (b0 == 0x20u) return 1u;
    if (b0 < 0xC2u || b0 > 0xE3u) return 0u;
    if (b0 == 0xC2u) return (len >= 2u && p[1] == 0xA0u) ? 2u : 0u;
    if (len < 3u) return 0u;
    const uint8_t b1 = p[1], b2 = p[2];
    if (b0 == 0xE1u) return (b1 == 0x9Au && b2 == 0x80u) ? 3u : 0u;
    if (b0 == 0xE2u) {
        if (b1 == 0x80u && ((b2 >= 0x80u && b2 <= 0x8Au) || b2 == 0xAFu)) return 3u;
        if (b1 == 0x81u && b2 == 0x9Fu) return 3u;
        return 0u;
    }
    if (b0 == 0xE3u) return (b1 == 0x80u && b2 == 0x80u) ? 3u : 0u;
    return 0u;
}

__device__ __forceinline__ uint32_t MatchUtf8ZsRight(const uint8_t *p, uint32_t end_pos) {
    const uint8_t bl = p[end_pos - 1u];
    if (bl == 0x20u) return 1u;
    if (bl < 0x80u) return 0u;
    if (bl == 0xA0u && end_pos >= 2u && p[end_pos - 2u] == 0xC2u) return 2u;
    if (end_pos < 3u) return 0u;
    const uint8_t b0 = p[end_pos - 3u], b1 = p[end_pos - 2u];
    if (b0 == 0xE1u && b1 == 0x9Au && bl == 0x80u) return 3u;
    if (b0 == 0xE2u) {
        if (b1 == 0x80u && ((bl >= 0x80u && bl <= 0x8Au) || bl == 0xAFu)) return 3u;
        if (b1 == 0x81u && bl == 0x9Fu) return 3u;
        return 0u;
    }
    if (b0 == 0xE3u && b1 == 0x80u && bl == 0x80u) return 3u;
    return 0u;
}

__device__ __forceinline__ bool HasNonAsciiSwar(const uint8_t *p, uint32_t len) {
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        if ((LoadU64Unaligned(p + i) & 0x8080808080808080ULL) != 0ULL) return true;
    }
    if (i + 4u <= len) {
        if ((LoadU32Unaligned(p + i) & 0x80808080u) != 0u) return true;
        i += 4u;
    }
    for (; i < len; ++i) {
        if ((p[i] & 0x80u) != 0u) return true;
    }
    return false;
}

template <int CaseMode>
__device__ __forceinline__ uint8_t CaseFoldByte(uint8_t c) {
    if constexpr (CaseMode == 1) {
        return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
                   ? static_cast<uint8_t>(c | 0x20u)
                   : c;
    } else if constexpr (CaseMode == 2) {
        return (c >= static_cast<uint8_t>('a') && c <= static_cast<uint8_t>('z'))
                   ? static_cast<uint8_t>(c ^ 0x20u)
                   : c;
    }
    return c;
}

template <int CaseMode>
__device__ __forceinline__ uint32_t SwarCaseFoldU32(uint32_t w) {
    if constexpr (CaseMode == 1) {
        const uint32_t ge_A = w + 0x3F3F3F3Fu;
        const uint32_t gt_Z = w + 0x25252525u;
        const uint32_t m = (ge_A & ~gt_Z) & 0x80808080u;
        return w | (m >> 2u);
    } else if constexpr (CaseMode == 2) {
        const uint32_t ge_a = w + 0x1F1F1F1Fu;
        const uint32_t gt_z = w + 0x05050505u;
        const uint32_t m = (ge_a & ~gt_z) & 0x80808080u;
        return w ^ (m >> 2u);
    }
    return w;
}

template <int CaseMode>
__device__ __forceinline__ uint64_t SwarCaseFoldU64(uint64_t w) {
    if constexpr (CaseMode == 1) {
        const uint64_t ge_A = w + 0x3F3F3F3F3F3F3F3FULL;
        const uint64_t gt_Z = w + 0x2525252525252525ULL;
        const uint64_t m = (ge_A & ~gt_Z) & 0x8080808080808080ULL;
        return w | (m >> 2u);
    } else if constexpr (CaseMode == 2) {
        const uint64_t ge_a = w + 0x1F1F1F1F1F1F1F1FULL;
        const uint64_t gt_z = w + 0x0505050505050505ULL;
        const uint64_t m = (ge_a & ~gt_z) & 0x8080808080808080ULL;
        return w ^ (m >> 2u);
    }
    return w;
}

__device__ __forceinline__ void FlatTransformSlice(int32_t op_kind, const uint8_t *bytes,
                                                   uint32_t byte_len, const SliceParamsDev &sp,
                                                   uint32_t &rel_off, uint32_t &out_len) {
    rel_off = out_len = 0u;
    if (byte_len == 0u) return;
    if (op_kind == TQEX_STR_OP_HOST_EXTRACT) {
        FastExtractDelimitedCapture(bytes, byte_len, sp, rel_off, out_len);
        return;
    }
    if (op_kind == TQEX_STR_OP_TRIM_WS || op_kind == TQEX_STR_OP_LTRIM_WS ||
        op_kind == TQEX_STR_OP_RTRIM_WS) {
        uint32_t s = 0u, e = byte_len;
        if (op_kind == TQEX_STR_OP_TRIM_WS || op_kind == TQEX_STR_OP_LTRIM_WS) {
            while (s < e) {
                const uint32_t adv = MatchUtf8ZsLeft(bytes + s, e - s);
                if (adv == 0u) break;
                s += adv;
            }
        }
        if (op_kind == TQEX_STR_OP_TRIM_WS || op_kind == TQEX_STR_OP_RTRIM_WS) {
            while (e > s) {
                const uint32_t dec = MatchUtf8ZsRight(bytes + s, e - s);
                if (dec == 0u) break;
                e -= dec;
            }
        }
        rel_off = s;
        out_len = e - s;
        return;
    }
    if (op_kind == TQEX_STR_OP_LOWER_ASCII || op_kind == TQEX_STR_OP_UPPER_ASCII) {
        rel_off = 0u;
        out_len = byte_len;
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
    // Single-pass early-exit UTF-8 slice for positive 1-based start_pos (avoids full CountUtf8Swar).
    if (sp.start_pos > 0) {
        const uint64_t target_cs = static_cast<uint64_t>(sp.start_pos - 1);
        if (target_cs >= static_cast<uint64_t>(byte_len)) return;
        const uint32_t cs = static_cast<uint32_t>(target_cs);
        if (sp.slice_len < 0) {
            uint32_t cp = 0u;
            for (uint32_t i = 0u; i < byte_len; ++i) {
                if ((bytes[i] & 0xC0u) != 0x80u) {
                    if (cp == cs) {
                        rel_off = i;
                        out_len = byte_len - i;
                        return;
                    }
                    ++cp;
                }
            }
            return;
        }
        const uint64_t ulen = static_cast<uint64_t>(sp.slice_len);
        const uint32_t ce = (ulen >= static_cast<uint64_t>(byte_len - cs))
                                ? byte_len
                                : (cs + static_cast<uint32_t>(ulen));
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
                                            const uint8_t *wmask, uint32_t len, uint8_t ci) {
    for (uint32_t i = 0u; i < len; ++i) {
        if (!wmask || wmask[i] == 0u) {
            const uint8_t sb = ci ? AsciiToLower(str[pos + i]) : str[pos + i];
            if (sb != pat[i]) return false;
        }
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
            const uint8_t b = cp.case_insensitive ? AsciiToLower(str[i]) : str[i];
            while (q > 0u && seg_pat[q] != b) q = pi[q - 1u];
            if (seg_pat[q] == b) ++q;
            if (q == L) { pos = i + 1u; return true; }
        }
        return false;
    }
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    for (uint32_t i = pos; i + L <= slen; ++i) {
        if (MatchFlatAt(str, i, seg_pat, seg_wm, L, cp.case_insensitive)) { pos = i + L; return true; }
    }
    return false;
}

__device__ __forceinline__ bool FlatEvalPredicate(int32_t op_kind, const uint8_t *str, uint32_t slen,
                                                  const CompiledPatternDev &cp,
                                                  const uint64_t *s_cm) {
    if (op_kind == TQEX_STR_OP_EQ) {
        return (slen == cp.total_len) && (slen == 0u || BytesEqFast(str, cp.d_pat, slen));
    }
    if (op_kind == TQEX_STR_OP_NEQ) {
        return (slen != cp.total_len) || (slen > 0u && !BytesEqFast(str, cp.d_pat, slen));
    }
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
        matched = (slen >= L) && (L == 0u || MatchFlatAt(str, 0u, cp.d_pat, cp.d_wmask, L, cp.case_insensitive));
    } else if (op_kind == TQEX_STR_OP_SUFFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (slen >= L) && (L == 0u || MatchFlatAt(str, slen - L, cp.d_pat, cp.d_wmask, L, cp.case_insensitive));
    } else if (op_kind == TQEX_STR_OP_CONTAINS) {
        matched = FindEarliestFlat(str, pos, slen, cp, 0u, s_cm);
    } else {
        auto seg_at = [&](uint32_t s, uint32_t at) {
            const uint32_t off = cp.seg_offsets[s], L = cp.seg_lengths[s];
            return L == 0u || MatchFlatAt(str, at, cp.d_pat + off,
                                          cp.d_wmask ? (cp.d_wmask + off) : nullptr, L,
                                          cp.case_insensitive);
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

__device__ __forceinline__ uint32_t FlatEvalStrpos(const uint8_t *str, uint32_t slen,
                                                   const CompiledPatternDev &cp,
                                                   const uint64_t *s_cm) {
    const uint32_t L = cp.seg_lengths[0];
    if (L == 0u) return 1u;
    if (slen < L || !str) return 0u;
    uint32_t pos = 0u;
    if (!FindEarliestFlat(str, pos, slen, cp, 0u, s_cm)) return 0u;
    const uint32_t match_start = pos - L;
    return 1u + ((match_start > 0u) ? CountUtf8Swar(str, match_start) : 0u);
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
                                               const uint8_t *pat, const uint8_t *wmask, uint32_t L,
                                               uint8_t ci) {
    for (uint32_t j = 0u; j < L; ++j) {
        uint8_t b = 0u;
        if (!cur.NextByte(p, clen, s_sym, s_slen, b)) return false;
        if (!wmask || wmask[j] == 0u) {
            const uint8_t mb = ci ? AsciiToLower(b) : b;
            if (mb != pat[j]) return false;
        }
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
            const uint8_t mb = cp.case_insensitive ? AsciiToLower(b) : b;
            while (q > 0u && seg_pat[q] != mb) q = pi[q - 1u];
            if (seg_pat[q] == mb) ++q;
            if (q == L) return true;
        }
        return false;
    }
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    while (true) {
        FsstCursor probe = cur;
        if (FsstMatchExact(probe, p, clen, s_sym, s_slen, seg_pat, seg_wm, L,
                           cp.case_insensitive)) {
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
        matched = (L == 0u) || FsstMatchExact(cur, p, clen, s_sym, s_slen, cp.d_pat, cp.d_wmask, L,
                                              cp.case_insensitive);
    } else if (op_kind == TQEX_STR_OP_SUFFIX) {
        const uint32_t L = cp.seg_lengths[0];
        if (L == 0u) matched = true;
        else {
            const uint32_t dlen = FsstMeasureLen(seg_bytes, coff, clen, s_slen);
            matched = (dlen >= L) && cur.SkipTo(dlen - L, p, clen, s_sym, s_slen) &&
                      FsstMatchExact(cur, p, clen, s_sym, s_slen, cp.d_pat, cp.d_wmask, L,
                                     cp.case_insensitive);
        }
    } else if (op_kind == TQEX_STR_OP_CONTAINS) {
        matched = FsstFindEarliestSeg(cur, p, clen, s_sym, s_slen, cp, 0u, s_cm);
    } else {
        auto seg_cur = [&](uint32_t s) {
            const uint32_t off = cp.seg_offsets[s], L = cp.seg_lengths[s];
            return L == 0u || FsstMatchExact(cur, p, clen, s_sym, s_slen, cp.d_pat + off,
                                             cp.d_wmask ? (cp.d_wmask + off) : nullptr, L,
                                             cp.case_insensitive);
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

__device__ __forceinline__ uint32_t FsstEvalStrpos(
    const uint8_t *seg_bytes, uint32_t coff, uint32_t clen, const uint64_t *s_sym,
    const uint8_t *s_slen, const uint8_t *s_utf8, const CompiledPatternDev &cp,
    const uint64_t *s_cm) {
    const uint32_t L = cp.seg_lengths[0];
    if (L == 0u) return 1u;
    if (clen == 0u) return 0u;
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    if (!FsstFindEarliestSeg(cur, p, clen, s_sym, s_slen, cp, 0u, s_cm)) return 0u;
    const uint32_t match_start = cur.byte_pos - L;
    if (match_start == 0u) return 1u;
    uint32_t cp_cnt = 0u, bpos = 0u;
    for (uint32_t i = 0u; i < clen && bpos < match_start;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if ((p[i + 1u] & 0xC0u) != 0x80u) ++cp_cnt;
                ++bpos;
            }
            i += 2u;
        } else {
            const uint32_t sl = static_cast<uint32_t>(s_slen[c]);
            if (bpos + sl <= match_start) {
                cp_cnt += static_cast<uint32_t>(s_utf8[c]);
                bpos += sl;
            } else {
                uint64_t w = s_sym[c];
                for (uint32_t k = 0u; k < sl && bpos < match_start; ++k, w >>= 8u) {
                    if ((static_cast<uint8_t>(w & 0xFFu) & 0xC0u) != 0x80u) ++cp_cnt;
                    ++bpos;
                }
            }
            ++i;
        }
    }
    return 1u + cp_cnt;
}

__device__ __forceinline__ void FsstFindTrimSlice(
    const uint8_t *seg_bytes, uint32_t coff, uint32_t clen, const uint64_t *s_sym,
    const uint8_t *s_slen, int32_t op_kind, uint32_t &out_begin, uint32_t &out_len) {
    out_begin = 0u;
    out_len = 0u;
    if (clen == 0u) return;
    const uint8_t *p = seg_bytes + coff;
    FsstCursor cur{};
    bool seen_non_ws = false;
    uint32_t first_non_ws = 0u, last_non_ws_end = 0u;
    uint8_t b0 = 0u;
    while (cur.NextByte(p, clen, s_sym, s_slen, b0)) {
        const uint32_t cp_start = cur.byte_pos - 1u;
        bool is_zs = false;
        if (b0 == 0x20u) {
            is_zs = true;
        } else if (b0 == 0xC2u) {
            FsstCursor probe = cur;
            uint8_t b1 = 0u;
            if (probe.NextByte(p, clen, s_sym, s_slen, b1) && b1 == 0xA0u) {
                cur = probe;
                is_zs = true;
            }
        } else if (b0 == 0xE1u || b0 == 0xE2u || b0 == 0xE3u) {
            FsstCursor probe = cur;
            uint8_t b1 = 0u, b2 = 0u;
            if (probe.NextByte(p, clen, s_sym, s_slen, b1) &&
                probe.NextByte(p, clen, s_sym, s_slen, b2)) {
                if ((b0 == 0xE1u && b1 == 0x9Au && b2 == 0x80u) ||
                    (b0 == 0xE2u &&
                     ((b1 == 0x80u && ((b2 >= 0x80u && b2 <= 0x8Au) || b2 == 0xAFu)) ||
                      (b1 == 0x81u && b2 == 0x9Fu))) ||
                    (b0 == 0xE3u && b1 == 0x80u && b2 == 0x80u)) {
                    cur = probe;
                    is_zs = true;
                }
            }
        }
        if (!is_zs) {
            if (!seen_non_ws) {
                first_non_ws = cp_start;
                seen_non_ws = true;
            }
            last_non_ws_end = cur.byte_pos;
        }
    }
    if (!seen_non_ws) return;
    const uint32_t total = cur.byte_pos;
    if (op_kind == TQEX_STR_OP_LTRIM_WS) {
        out_begin = first_non_ws;
        out_len = total - first_non_ws;
    } else if (op_kind == TQEX_STR_OP_RTRIM_WS) {
        out_begin = 0u;
        out_len = last_non_ws_end;
    } else {
        out_begin = first_non_ws;
        out_len = last_non_ws_end - first_non_ws;
    }
}

__device__ __forceinline__ uint32_t FsstMeasureLenAndCheckAscii(
    const uint8_t *seg_bytes, uint32_t coff, uint32_t clen, const uint8_t *s_slen,
    const uint8_t *s_non_ascii, bool &has_non_ascii) {
    uint32_t out = 0u;
    bool non_ascii = false;
    const uint8_t *p = seg_bytes + coff;
    for (uint32_t i = 0u; i < clen;) {
        const uint8_t c = p[i];
        if (c == 255u) {
            if (i + 1u < clen) {
                if ((p[i + 1u] & 0x80u) != 0u) non_ascii = true;
                out += 1u;
            }
            i += 2u;
        } else {
            if (s_non_ascii[c] != 0u) non_ascii = true;
            out += static_cast<uint32_t>(s_slen[c]);
            i += 1u;
        }
    }
    has_non_ascii = non_ascii;
    return out;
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

template <int CaseMode = 0>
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
        dst[k] = CaseFoldByte<CaseMode>(b);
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
    using ExtraSmem = std::conditional_t<Mode == kModeXform, FlatSmemXform, FlatSmemPred>;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if ((Mode == kModePred || op_kind == TQEX_STR_OP_STRPOS) &&
            cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    } else if constexpr (Mode == kModeXform) {
        if (blockIdx.x == 0u && tid == 0u) d_row_len[n] = 0u;
    }
    const bool check_ascii = (Mode == kModeXform) &&
                             (op_kind == TQEX_STR_OP_LOWER_ASCII || op_kind == TQEX_STR_OP_UPPER_ASCII);
    uint32_t l_err = 0u, l_null = 0u, l_non_ascii = 0u;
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
                uint32_t res = 0u;
                if (span_ok) {
                    if (op_kind == TQEX_STR_OP_STRPOS) {
                        res = FlatEvalStrpos(ptr, len, cp, cm_ptr);
                    } else if (op_kind == TQEX_STR_OP_LENGTH_UTF8 && len > 0u) {
                        res = CountUtf8Swar(ptr, len);
                    } else {
                        res = len;
                    }
                }
                WriteLenTyped(dst_data, out_dtype, row, res);
            } else {
                uint32_t rel = 0u, out_l = 0u;
                if (span_ok) {
                    if (check_ascii) {
                        if (len > 0u && HasNonAsciiSwar(ptr, len)) l_non_ascii = 1u;
                        rel = 0u;
                        out_l = len;
                    } else {
                        FlatTransformSlice(op_kind, ptr, len, sp_desc, rel, out_l);
                    }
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
    if (l_non_ascii) atomicOr(&d_flags[2], 1u);
}

// Aligned 8-byte / 4-byte bulk device byte copy with optional SWAR ASCII case-folding
// (coalesced STG.E.64 / STG.E.32 stores, zero out-of-bounds source reads, portable CUDA & ROCm HIP).
template <int CaseMode = 0>
__device__ __forceinline__ void CopyBytesBulk(uint8_t *__restrict__ dp,
                                              const uint8_t *__restrict__ sp,
                                              uint32_t len,
                                              const uint8_t *src_buf_base) {
    uint32_t j = 0u;
    if (len >= 16u) {
        const uint32_t dst_mis4 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dp) & 3u);
        if (dst_mis4 != 0u) {
            const uint32_t head4 = 4u - dst_mis4;
            for (; j < head4; ++j) dp[j] = CaseFoldByte<CaseMode>(sp[j]);
        }
        if ((reinterpret_cast<uintptr_t>(dp + j) & 7u) != 0u) {
            uint32_t w4 = 0u;
            __builtin_memcpy(&w4, sp + j, 4u);
            *reinterpret_cast<uint32_t *>(dp + j) = SwarCaseFoldU32<CaseMode>(w4);
            j += 4u;
        }
        // (dp + j) is now 8-byte aligned and (len - j) >= 9.
        const uint32_t src_mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sp + j) & 7u);
        if (src_mis == 0u) {
            for (; j + 8u <= len; j += 8u) {
                const uint64_t w8 = *reinterpret_cast<const uint64_t *>(sp + j);
                *reinterpret_cast<uint64_t *>(dp + j) = SwarCaseFoldU64<CaseMode>(w8);
            }
        } else if (j + 16u <= len &&
                   static_cast<size_t>((sp + j) - src_buf_base) >= 8u) {
            const uint32_t rsh = src_mis << 3u;
            const uint32_t lsh = 64u - rsh;
            const uint64_t *sa = reinterpret_cast<const uint64_t *>(sp + j - src_mis);
            uint64_t cur = sa[0];
            uint32_t wi = 1u;
            for (; j + 16u <= len; j += 8u, ++wi) {
                const uint64_t nxt = sa[wi];
                const uint64_t w8 = (cur >> rsh) | (nxt << lsh);
                *reinterpret_cast<uint64_t *>(dp + j) = SwarCaseFoldU64<CaseMode>(w8);
                cur = nxt;
            }
        }
        for (; j + 8u <= len; j += 8u) {
            uint64_t w8 = 0ULL;
            __builtin_memcpy(&w8, sp + j, 8u);
            *reinterpret_cast<uint64_t *>(dp + j) = SwarCaseFoldU64<CaseMode>(w8);
        }
    } else if (len >= 4u) {
        const uint32_t dst_mis4 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dp) & 3u);
        if (dst_mis4 != 0u) {
            const uint32_t head4 = 4u - dst_mis4;
            const uint32_t lim = (head4 < len) ? head4 : len;
            for (; j < lim; ++j) dp[j] = CaseFoldByte<CaseMode>(sp[j]);
        }
        const uint32_t src_mis4 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sp + j) & 3u);
        if (src_mis4 == 0u) {
            for (; j + 4u <= len; j += 4u) {
                const uint32_t w4 = *reinterpret_cast<const uint32_t *>(sp + j);
                *reinterpret_cast<uint32_t *>(dp + j) = SwarCaseFoldU32<CaseMode>(w4);
            }
        } else if (j + 8u <= len &&
                   static_cast<size_t>((sp + j) - src_buf_base) >= 4u) {
            const uint32_t rsh = src_mis4 << 3u;
            const uint32_t lsh = 32u - rsh;
            const uint32_t *sa = reinterpret_cast<const uint32_t *>(sp + j - src_mis4);
            uint32_t cur = sa[0];
            uint32_t wi = 1u;
            for (; j + 8u <= len; j += 4u, ++wi) {
                const uint32_t nxt = sa[wi];
                const uint32_t w4 = (cur >> rsh) | (nxt << lsh);
                *reinterpret_cast<uint32_t *>(dp + j) = SwarCaseFoldU32<CaseMode>(w4);
                cur = nxt;
            }
        }
    }
    if ((reinterpret_cast<uintptr_t>(dp + j) & 3u) == 0u) {
        for (; j + 4u <= len; j += 4u) {
            uint32_t w4 = 0u;
            __builtin_memcpy(&w4, sp + j, 4u);
            *reinterpret_cast<uint32_t *>(dp + j) = SwarCaseFoldU32<CaseMode>(w4);
        }
    }
    for (; j < len; ++j) dp[j] = CaseFoldByte<CaseMode>(sp[j]);
}

template <int CaseMode = 0>
__launch_bounds__(256)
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
        CopyBytesBulk<CaseMode>(dp, sp, len, src_chars);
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

template <bool CaseInsensitive>
__device__ __forceinline__ void SwarVerifyAndMarkHit(
    const uint8_t *__restrict__ seg_bytes, const uint32_t *__restrict__ idx_buf,
    const uint8_t *__restrict__ s_pat, uint32_t bytes_len, uint32_t num_entries,
    uint32_t empty_code, uint64_t weights_off, uint32_t gpos, uint32_t m, uint8_t bL,
    uint8_t match_val, uint8_t *__restrict__ d_epred) {
    if (m > 1u) {
        const uint8_t last_ch =
            CaseInsensitive ? AsciiToLower(seg_bytes[gpos + m - 1u]) : seg_bytes[gpos + m - 1u];
        if (last_ch != bL) return;
        for (uint32_t j = 1u; j + 1u < m; ++j) {
            const uint8_t ch =
                CaseInsensitive ? AsciiToLower(seg_bytes[gpos + j]) : seg_bytes[gpos + j];
            if (ch != s_pat[j]) return;
        }
    }
    const uint32_t rev = bytes_len - gpos;
    uint32_t lo = 1u;
    uint32_t hi = num_entries;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (idx_buf[mid] < rev) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < num_entries && lo != empty_code) {
        const uint32_t end_off = idx_buf[lo];
        const uint32_t prev_off = idx_buf[lo - 1u];
        if (end_off <= bytes_len && end_off >= rev && rev >= prev_off && (rev - prev_off) >= m) {
            const uint64_t slot = weights_off + static_cast<uint64_t>(lo);
            if (d_epred[slot] != match_val) {
                d_epred[slot] = match_val;
            }
        }
    }
}

template <bool CaseInsensitive>
__device__ __forceinline__ void SwarScanVec16(
    uint4 vec, uint64_t vec_abs_byte, uint64_t seg_bytes_off, uint64_t abs_start,
    uint64_t abs_end_start, const uint8_t *__restrict__ seg_bytes,
    const uint32_t *__restrict__ idx_buf, const uint8_t *__restrict__ s_pat,
    uint32_t bytes_len, uint32_t num_entries, uint32_t empty_code, uint64_t weights_off,
    uint32_t m, uint8_t bL, uint64_t splat0, uint64_t splat1, uint64_t splat2,
    uint64_t mask_case0, uint64_t mask_case1, uint64_t mask_case2, uint8_t match_val,
    uint8_t *__restrict__ d_epred) {
    const uint64_t wa = (static_cast<uint64_t>(vec.y) << 32u) | static_cast<uint64_t>(vec.x);
    const uint64_t wb = (static_cast<uint64_t>(vec.w) << 32u) | static_cast<uint64_t>(vec.z);

    uint64_t ha = CaseInsensitive ? SwarEqZeroMask((wa | mask_case0) ^ splat0)
                                  : SwarEqZeroMask(wa ^ splat0);
    uint64_t hb = CaseInsensitive ? SwarEqZeroMask((wb | mask_case0) ^ splat0)
                                  : SwarEqZeroMask(wb ^ splat0);

    if (m >= 2u) {
        const uint64_t wa1 = (wa >> 8u) | (wb << 56u);
        ha &= CaseInsensitive ? SwarEqZeroMask((wa1 | mask_case1) ^ splat1)
                              : SwarEqZeroMask(wa1 ^ splat1);
        const uint64_t wb1 = wb >> 8u;
        hb &= (CaseInsensitive ? SwarEqZeroMask((wb1 | mask_case1) ^ splat1)
                               : SwarEqZeroMask(wb1 ^ splat1)) |
              0x8000000000000000ULL;
    }

    if (ha != 0ULL) {
        if (m >= 3u) {
            const uint64_t wa2 = (wa >> 16u) | (wb << 48u);
            ha &= CaseInsensitive ? SwarEqZeroMask((wa2 | mask_case2) ^ splat2)
                                  : SwarEqZeroMask(wa2 ^ splat2);
        }
        while (ha != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(ha)) - 1);
            ha &= (ha - 1ULL);
            const uint64_t abs_pos = vec_abs_byte + static_cast<uint64_t>(bit >> 3u);
            if (abs_pos < abs_start || abs_pos >= abs_end_start) continue;
            SwarVerifyAndMarkHit<CaseInsensitive>(
                seg_bytes, idx_buf, s_pat, bytes_len, num_entries, empty_code, weights_off,
                static_cast<uint32_t>(abs_pos - seg_bytes_off), m, bL, match_val, d_epred);
        }
    }

    if (hb != 0ULL) {
        if (m >= 3u) {
            const uint64_t wb2 = wb >> 16u;
            hb &= (CaseInsensitive ? SwarEqZeroMask((wb2 | mask_case2) ^ splat2)
                                   : SwarEqZeroMask(wb2 ^ splat2)) |
                  0x8080000000000000ULL;
        }
        while (hb != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(hb)) - 1);
            hb &= (hb - 1ULL);
            const uint64_t abs_pos = vec_abs_byte + 8ULL + static_cast<uint64_t>(bit >> 3u);
            if (abs_pos < abs_start || abs_pos >= abs_end_start) continue;
            SwarVerifyAndMarkHit<CaseInsensitive>(
                seg_bytes, idx_buf, s_pat, bytes_len, num_entries, empty_code, weights_off,
                static_cast<uint32_t>(abs_pos - seg_bytes_off), m, bL, match_val, d_epred);
        }
    }
}

// High-bandwidth register-streaming uint4 + 64-bit SWAR literal substring scanner for LOCAL_DICT.
// Streams contiguous backwards byte pools with 16-byte aligned uint4 (LDG.E.128) loads (aligning
// down arbitrary segment offsets so no scalar fallback occurs), filters needle[0..2] purely in
// registers with zero chunk SMEM copy or per-chunk barriers, and binary-searches idx_buf only on
// verified hits.
template <bool CaseInsensitive>
__launch_bounds__(256)
__global__ void LocalDictSwarContainsKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                            uint32_t num_tiles, const uint8_t *__restrict__ d_needle,
                                            uint32_t needle_len, uint8_t negated,
                                            uint8_t *__restrict__ d_epred) {
    __shared__ uint8_t s_pat[kSwarMaxNeedle];
    const uint32_t tid = threadIdx.x;
    if (tid < needle_len && tid < kSwarMaxNeedle) {
        s_pat[tid] = d_needle[tid];
    }
    __syncthreads();

    const uint32_t m = needle_len;
    if (m == 0u || m > kSwarMaxNeedle || !v.d_bytes || !v.d_idx) return;

    const uint8_t b0 = s_pat[0];
    const uint8_t b1 = (m >= 2u) ? s_pat[1] : 0u;
    const uint8_t b2 = (m >= 3u) ? s_pat[2] : 0u;
    const uint8_t bL = s_pat[m - 1u];
    const bool b0_alpha = CaseInsensitive && (b0 >= static_cast<uint8_t>('a') && b0 <= static_cast<uint8_t>('z'));
    const bool b1_alpha = CaseInsensitive && (m >= 2u) && (b1 >= static_cast<uint8_t>('a') && b1 <= static_cast<uint8_t>('z'));
    const bool b2_alpha = CaseInsensitive && (m >= 3u) && (b2 >= static_cast<uint8_t>('a') && b2 <= static_cast<uint8_t>('z'));
    const uint64_t splat0 = static_cast<uint64_t>(b0) * 0x0101010101010101ULL;
    const uint64_t splat1 = static_cast<uint64_t>(b1) * 0x0101010101010101ULL;
    const uint64_t splat2 = static_cast<uint64_t>(b2) * 0x0101010101010101ULL;
    const uint64_t mask_case0 = b0_alpha ? 0x2020202020202020ULL : 0ULL;
    const uint64_t mask_case1 = b1_alpha ? 0x2020202020202020ULL : 0ULL;
    const uint64_t mask_case2 = b2_alpha ? 0x2020202020202020ULL : 0ULL;
    const uint8_t match_val = negated ? 0u : 1u;
    const uint8_t *__restrict__ g_bytes = v.d_bytes;
    const bool base_aligned16 = ((reinterpret_cast<uintptr_t>(g_bytes) & 15u) == 0u);

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        if (tile.count == 0u) continue;
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.num_entries <= 1u || seg.bytes_len < m) continue;
        const uint32_t max_valid_start = seg.bytes_len - m + 1u;
        if (tile.start >= max_valid_start) continue;
        const uint32_t tile_end_start = (tile.count < max_valid_start - tile.start)
                                            ? (tile.start + tile.count)
                                            : max_valid_start;

        const uint8_t *__restrict__ seg_bytes = g_bytes + seg.bytes_off;
        const uint32_t *__restrict__ idx_buf = v.d_idx + seg.idx_off;
        const uint64_t abs_start = seg.bytes_off + static_cast<uint64_t>(tile.start);
        const uint64_t abs_end_start = seg.bytes_off + static_cast<uint64_t>(tile_end_start);
        const uint64_t abs_seg_end = seg.bytes_off + static_cast<uint64_t>(seg.bytes_len);

        uint64_t tail_start = abs_start;
        if (base_aligned16) {
            const uint64_t vec_start_byte = abs_start & ~15ULL;
            const uint64_t vec_safe_end = abs_seg_end & ~15ULL;
            const uint64_t vec_stop_byte =
                (abs_end_start <= vec_safe_end) ? ((abs_end_start + 15ULL) & ~15ULL) : vec_safe_end;
            if (vec_stop_byte > vec_start_byte) {
                const uint32_t n_vecs =
                    static_cast<uint32_t>((vec_stop_byte - vec_start_byte) >> 4u);
                const uint4 *__restrict__ src_v =
                    reinterpret_cast<const uint4 *>(g_bytes + vec_start_byte);
                uint32_t vi = tid;
#pragma unroll 2
                for (; vi + kBlockThreads < n_vecs; vi += (kBlockThreads << 1u)) {
                    const uint4 v0 = src_v[vi];
                    const uint4 v1 = src_v[vi + kBlockThreads];
                    SwarScanVec16<CaseInsensitive>(
                        v0, vec_start_byte + (static_cast<uint64_t>(vi) << 4u), seg.bytes_off,
                        abs_start, abs_end_start, seg_bytes, idx_buf, s_pat, seg.bytes_len,
                        seg.num_entries, seg.empty_code, seg.weights_off, m, bL, splat0, splat1,
                        splat2, mask_case0, mask_case1, mask_case2, match_val, d_epred);
                    SwarScanVec16<CaseInsensitive>(
                        v1, vec_start_byte + (static_cast<uint64_t>(vi + kBlockThreads) << 4u),
                        seg.bytes_off, abs_start, abs_end_start, seg_bytes, idx_buf, s_pat,
                        seg.bytes_len, seg.num_entries, seg.empty_code, seg.weights_off, m, bL,
                        splat0, splat1, splat2, mask_case0, mask_case1, mask_case2, match_val,
                        d_epred);
                }
                if (vi < n_vecs) {
                    const uint4 v0 = src_v[vi];
                    SwarScanVec16<CaseInsensitive>(
                        v0, vec_start_byte + (static_cast<uint64_t>(vi) << 4u), seg.bytes_off,
                        abs_start, abs_end_start, seg_bytes, idx_buf, s_pat, seg.bytes_len,
                        seg.num_entries, seg.empty_code, seg.weights_off, m, bL, splat0, splat1,
                        splat2, mask_case0, mask_case1, mask_case2, match_val, d_epred);
                }
                tail_start = (vec_stop_byte > abs_start) ? vec_stop_byte : abs_start;
            }
        }
        for (uint64_t abs_pos = tail_start + tid; abs_pos < abs_end_start;
             abs_pos += kBlockThreads) {
            const uint32_t gpos = static_cast<uint32_t>(abs_pos - seg.bytes_off);
            const uint8_t ch0 = CaseInsensitive ? AsciiToLower(seg_bytes[gpos]) : seg_bytes[gpos];
            if (ch0 == b0) {
                SwarVerifyAndMarkHit<CaseInsensitive>(
                    seg_bytes, idx_buf, s_pat, seg.bytes_len, seg.num_entries, seg.empty_code,
                    seg.weights_off, gpos, m, bL, match_val, d_epred);
            }
        }
    }
}

// LocalDict O(|dict|) entry evaluator (Mode 0=Pred, 1=Len/Strpos, 2=Xform)
template <int Mode>
__global__ void LocalDictEntryKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                     uint32_t num_tiles, int32_t op_kind, CompiledPatternDev cp,
                                     SliceParamsDev sp_desc, uint8_t *__restrict__ d_epred,
                                     uint32_t *__restrict__ d_eoff, uint32_t *__restrict__ d_elen,
                                     uint32_t *__restrict__ d_non_ascii) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, EmptySmem, FlatSmemPred>;
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    const bool is_empty_order_pred =
        (Mode == kModePred) && (cp.total_len == 0u) &&
        (op_kind >= TQEX_STR_OP_EQ && op_kind <= TQEX_STR_OP_GE);
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if (((Mode == kModePred && !is_empty_order_pred) ||
             (Mode == kModeLen && op_kind == TQEX_STR_OP_STRPOS)) &&
            cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    }
    const bool check_ascii = (Mode == kModeXform) &&
                             (op_kind == TQEX_STR_OP_LOWER_ASCII || op_kind == TQEX_STR_OP_UPPER_ASCII);
    uint32_t l_non_ascii = 0u;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint32_t *idx = v.d_idx + seg.idx_off;
        const uint8_t *bytes = v.d_bytes + seg.bytes_off;
        const uint32_t *weights = v.d_local_weights ? (v.d_local_weights + seg.weights_off) : nullptr;
        const bool seg_all_null = (seg.valid_kind == TQEX_VALID_ALL_NULL);
        if constexpr (Mode == kModePred) {
            if (is_empty_order_pred) {
                const bool has_unique_empty = (seg.empty_code != 0xFFFFFFFFu);
                const bool want_empty =
                    (op_kind == TQEX_STR_OP_EQ || op_kind == TQEX_STR_OP_LE);
                for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
                    const uint32_t code = tile.start + k;
                    uint8_t res = 0u;
                    if (code != 0u && code < seg.num_entries) {
                        if (op_kind == TQEX_STR_OP_LT) {
                            res = 0u;
                        } else if (op_kind == TQEX_STR_OP_GE) {
                            res = 1u;
                        } else {
                            const bool is_empty = has_unique_empty
                                                      ? (code == seg.empty_code)
                                                      : (idx[code] <= idx[code - 1u]);
                            res = (want_empty ? is_empty : !is_empty) ? 1u : 0u;
                        }
                    }
                    d_epred[seg.weights_off + code] = res;
                }
                continue;
            }
        }
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t code = tile.start + k;
            if constexpr (Mode == kModeXform) {
                if (code == 0u || code >= seg.num_entries || code == seg.empty_code || seg_all_null) {
                    d_eoff[seg.weights_off + code] = 0u;
                    d_elen[seg.weights_off + code] = 0u;
                    continue;
                }
            }
            const auto sp = VarcharNativeReadLocalDictEntry(code, seg.num_entries, seg.empty_code,
                                                            seg.bytes_len, idx, bytes);
            if constexpr (Mode == kModePred) {
                d_epred[seg.weights_off + code] =
                    (!sp.is_null && FlatEvalPredicate(op_kind, sp.ptr, sp.len, cp, cm_ptr)) ? 1u : 0u;
            } else if constexpr (Mode == kModeLen) {
                uint32_t res = 0u;
                if (!sp.is_null) {
                    if (op_kind == TQEX_STR_OP_STRPOS) {
                        res = FlatEvalStrpos(sp.ptr, sp.len, cp, cm_ptr);
                    } else if (op_kind == TQEX_STR_OP_LENGTH_UTF8 && sp.len > 0u) {
                        res = CountUtf8Swar(sp.ptr, sp.len);
                    } else {
                        res = sp.len;
                    }
                }
                d_elen[seg.weights_off + code] = res;
            } else {
                uint32_t rel = 0u, ol = 0u;
                if (!sp.is_null && sp.len > 0u) {
                    if (check_ascii) {
                        const bool active = (!weights) || (weights[code] > 0u);
                        if (active && HasNonAsciiSwar(sp.ptr, sp.len)) l_non_ascii = 1u;
                        rel = 0u;
                        ol = sp.len;
                    } else {
                        FlatTransformSlice(op_kind, sp.ptr, sp.len, sp_desc, rel, ol);
                    }
                }
                d_eoff[seg.weights_off + code] = (ol > 0u) ? (static_cast<uint32_t>(sp.ptr - bytes) + rel) : 0u;
                d_elen[seg.weights_off + code] = ol;
            }
        }
    }
    if constexpr (Mode == kModeXform) {
        if (l_non_ascii && d_non_ascii) atomicOr(d_non_ascii, 1u);
    }
}

// LocalDict O(N) row broadcast by bitpacked code lookup
template <int Mode>
__launch_bounds__(256)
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
        const uint64_t w_off = seg.weights_off;
        const uint32_t empty_code = seg.empty_code;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t r = tile.start + k;
            const uint64_t abs_row = seg.row_start + static_cast<uint64_t>(r);
            uint32_t code = 0u;
            const bool valid = ReadLocalDictCode(v, seg, r, code);
            if (!valid) l_null = 1u;
            if (d_row_valid) d_row_valid[abs_row] = valid ? 1u : 0u;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[abs_row] =
                    valid ? d_epred[w_off + code] : 0u;
            } else if constexpr (Mode == kModeLen) {
                const uint32_t len_v = valid ? d_elen[w_off + code] : 0u;
                WriteLenTyped(dst_data, out_dtype, abs_row, len_v);
            } else {
                const bool non_empty = valid && (code != empty_code);
                const uint32_t so = non_empty ? d_eoff[w_off + code] : 0u;
                const uint32_t sl = non_empty ? d_elen[w_off + code] : 0u;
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
struct FsstSmemLen { uint64_t sym[256], cm[256]; uint8_t lut[256], utf8[256]; };
struct FsstSmemXform {
    uint64_t sym[256], has_nl[4], bytes[kBlockThreads];
    uint8_t slen[256], utf8[256], non_ascii[256];
};

// FSST segment evaluator (shared symbol table, zero global scratch per row)
template <int Mode>
__global__ void FsstEvalKernel(NativeS1View v, const SegTile *__restrict__ tiles, uint32_t num_tiles,
                               int32_t op_kind, int32_t out_dtype, CompiledPatternDev cp,
                               SliceParamsDev sp_desc, void *__restrict__ dst_data,
                               uint32_t *__restrict__ d_row_off, uint32_t *__restrict__ d_row_len,
                               uint32_t *__restrict__ dst_lens, uint8_t *__restrict__ d_row_valid,
                               uint32_t *__restrict__ d_any_null,
                               uint32_t *__restrict__ d_non_ascii,
                               unsigned long long *__restrict__ d_total_bytes) {
    using SmemT = std::conditional_t<Mode == kModePred, FsstSmemPred,
                  std::conditional_t<Mode == kModeLen, FsstSmemLen, FsstSmemXform>>;
    __shared__ SmemT smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    const bool is_strpos = (Mode == kModeLen) && (op_kind == TQEX_STR_OP_STRPOS);
    const bool check_ascii = (Mode == kModeXform) &&
                             (op_kind == TQEX_STR_OP_LOWER_ASCII || op_kind == TQEX_STR_OP_UPPER_ASCII);
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if ((Mode == kModePred || is_strpos) && cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    }
    const bool is_utf8 = (op_kind == TQEX_STR_OP_LENGTH_UTF8);
    uint32_t l_null = 0u, l_non_ascii = 0u;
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
                if (is_strpos) {
                    smem.sym[tid] = v.d_fsst_syms[fbase + tid];
                    smem.lut[tid] = v.d_fsst_slens[fbase + tid];
                    smem.utf8[tid] = v.d_fsst_utf8_lens[fbase + tid];
                } else {
                    smem.lut[tid] = is_utf8 ? v.d_fsst_utf8_lens[fbase + tid]
                                            : v.d_fsst_slens[fbase + tid];
                }
            } else {
                const uint64_t sw = v.d_fsst_syms[fbase + tid];
                const uint8_t sl = v.d_fsst_slens[fbase + tid];
                smem.sym[tid] = sw;
                smem.slen[tid] = sl;
                smem.utf8[tid] = v.d_fsst_utf8_lens[fbase + tid];
                if (check_ascii) {
                    const uint32_t sl32 = static_cast<uint32_t>(sl);
                    const uint64_t lmask =
                        (sl32 >= 8u) ? ~0ULL : ((sl32 == 0u) ? 0ULL : ((1ULL << (sl32 << 3u)) - 1ULL));
                    smem.non_ascii[tid] =
                        ((sw & lmask & 0x8080808080808080ULL) != 0ULL) ? 1u : 0u;
                }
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
                uint32_t res = 0u;
                if (valid) {
                    if (is_strpos) {
                        res = FsstEvalStrpos(seg_bytes, co, cl, smem.sym, smem.lut, smem.utf8,
                                             cp, cm_ptr);
                    } else if (cl > 0u) {
                        res = is_utf8 ? FsstMeasureUtf8Len(seg_bytes, co, cl, smem.lut)
                                      : FsstMeasureLen(seg_bytes, co, cl, smem.lut);
                    }
                }
                WriteLenTyped(dst_data, out_dtype, abs_row, res);
            } else {
                uint32_t so = 0u, sl = 0u;
                if (cl > 0u) {
                    if (op_kind == TQEX_STR_OP_HOST_EXTRACT) {
                        uint32_t dec_bytes_unused = 0u;
                        (void)tqex_tl::FsstFindDelimitedCaptureSlice(
                            seg_bytes, co, cl, smem.sym, smem.slen, smem.has_nl,
                            sp_desc.capture, so, sl, dec_bytes_unused);
                    } else if (op_kind == TQEX_STR_OP_TRIM_WS || op_kind == TQEX_STR_OP_LTRIM_WS ||
                               op_kind == TQEX_STR_OP_RTRIM_WS) {
                        FsstFindTrimSlice(seg_bytes, co, cl, smem.sym, smem.slen, op_kind, so, sl);
                    } else if (check_ascii) {
                        bool na = false;
                        sl = FsstMeasureLenAndCheckAscii(seg_bytes, co, cl, smem.slen,
                                                         smem.non_ascii, na);
                        if (na) l_non_ascii = 1u;
                        so = 0u;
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
    if constexpr (Mode == kModeXform) {
        BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
        if (l_non_ascii && d_non_ascii) atomicOr(d_non_ascii, 1u);
    }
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
                                     uint32_t *__restrict__ d_non_ascii,
                                     unsigned long long *__restrict__ d_total_bytes) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, FlatSmemXform, FlatSmemPred>;
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if ((Mode == kModePred || op_kind == TQEX_STR_OP_STRPOS) &&
            cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    }
    const bool check_ascii = (Mode == kModeXform) &&
                             (op_kind == TQEX_STR_OP_LOWER_ASCII || op_kind == TQEX_STR_OP_UPPER_ASCII);
    uint32_t l_null = 0u, l_non_ascii = 0u;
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
                uint32_t res = 0u;
                if (!sp.is_null) {
                    if (op_kind == TQEX_STR_OP_STRPOS) {
                        res = FlatEvalStrpos(sp.ptr, sp.len, cp, cm_ptr);
                    } else if (op_kind == TQEX_STR_OP_LENGTH_UTF8 && sp.len > 0u) {
                        res = CountUtf8Swar(sp.ptr, sp.len);
                    } else {
                        res = sp.len;
                    }
                }
                WriteLenTyped(dst_data, out_dtype, abs_row, res);
            } else {
                uint32_t rel = 0u, sl = 0u;
                if (!sp.is_null && sp.len > 0u) {
                    if (check_ascii) {
                        if (HasNonAsciiSwar(sp.ptr, sp.len)) l_non_ascii = 1u;
                        rel = 0u;
                        sl = sp.len;
                    } else {
                        FlatTransformSlice(op_kind, sp.ptr, sp.len, sp_desc, rel, sl);
                    }
                    tbytes += static_cast<uint64_t>(sl);
                }
                d_row_off[abs_row] = (sl > 0u) ? (static_cast<uint32_t>(sp.ptr - seg_bytes) + rel) : 0u;
                d_row_len[abs_row] = sl;
                if (dst_lens) dst_lens[abs_row] = sl;
            }
        }
    }
    if constexpr (Mode == kModeXform) {
        BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
        if (l_non_ascii && d_non_ascii) atomicOr(d_non_ascii, 1u);
    }
    if (l_null) atomicOr(d_any_null, 1u);
}

template <int CaseMode = 0>
__launch_bounds__(256)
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
        const uint64_t base_row = seg.row_start + static_cast<uint64_t>(tile.start);
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint64_t abs_row = base_row + static_cast<uint64_t>(k);
            const uint32_t len = d_row_len[abs_row];
            if (len == 0u) continue;
            const uint8_t *sp = seg_bytes + d_row_off[abs_row];
            uint8_t *dp = dst_chars + dst_offsets[abs_row];
            CopyBytesBulk<CaseMode>(dp, sp, len, v.d_bytes);
        }
    }
}

template <int CaseMode = 0>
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
            FsstDecodeSliceTo<CaseMode>(seg_bytes, coffs[r], clens[r], s_sym, s_slen,
                                        d_row_off[abs_row], sl, dst_chars + dst_offsets[abs_row]);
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
    const bool needs_pat = NeedsPatternOp(op_kind);
    const int case_mode = CaseFoldModeForOp(op_kind);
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
    if ((needs_pat && !AddPatternScratch(need, hp)) ||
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
    uint32_t *d_flags = ba.Alloc<uint32_t>(3u);
    auto *d_total_bytes = is_xform ? ba.Alloc<unsigned long long>(1u) : nullptr;
    uint32_t *d_off = is_xform ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_len = is_xform ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    const size_t temp_alloc = is_xform ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;
    void *d_temp = is_xform ? ba.AllocBytes(temp_alloc) : nullptr;
    if (!d_flags || (is_xform && (!d_total_bytes || !d_off || !d_len || !d_temp))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream)) ||
        (is_xform && HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (needs_pat) {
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

    struct HostMeta { uint32_t err, any_null, non_ascii, _pad; unsigned long long total_bytes; };
    auto *hm = reinterpret_cast<HostMeta *>(sc.h_meta());
    hm->total_bytes = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&hm->err, d_flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                               stream)) ||
        (is_xform && HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes,
                                            sizeof(unsigned long long), hipMemcpyDeviceToHost,
                                            stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (hm->err != 0u) return TQEX_STRING_ERR_INVALID_ARG;
    if (case_mode != 0 && hm->non_ascii != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;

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
            auto *d_chars = static_cast<uint8_t *>(dst_out->data);
            if (case_mode == 1) {
                FlatTransformCopyKernel<1><<<grid, kBlockThreads, 0, stream>>>(
                    chars, d_off, dst_out->offsets, d_len, n, d_chars);
            } else if (case_mode == 2) {
                FlatTransformCopyKernel<2><<<grid, kBlockThreads, 0, stream>>>(
                    chars, d_off, dst_out->offsets, d_len, n, d_chars);
            } else {
                FlatTransformCopyKernel<0><<<grid, kBlockThreads, 0, stream>>>(
                    chars, d_off, dst_out->offsets, d_len, n, d_chars);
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

int32_t EvalNativeCompCol(const GpuVarcharNativeCompCol &col, int32_t op_kind,
                          HostPreparedPattern &hp, const SliceParamsDev &sp_desc,
                          TqexTcrColumnView *dst_out, int32_t device_id) {
    const uint64_t n = col.total_rows;
    if (n == 0u) return HandleEmptyOutput(op_kind, dst_out, device_id);
    const bool is_pred = IsPredOp(op_kind), is_len = IsLenOp(op_kind), is_xform = IsXformOp(op_kind);
    const bool needs_pat = NeedsPatternOp(op_kind);
    const int case_mode = CaseFoldModeForOp(op_kind);
    if (!is_xform && !dst_out->data) return TQEX_STRING_ERR_INVALID_ARG;
    if (is_xform && !dst_out->offsets) return TQEX_STRING_ERR_INVALID_ARG;

    const bool is_pure_literal_contains =
        is_pred && (hp.dev.has_wildcard == 0u) && (hp.dev.num_segments == 1u) &&
        (hp.dev.seg_lengths[0] >= 1u) && (hp.dev.seg_lengths[0] <= kSwarMaxNeedle) &&
        ((op_kind == TQEX_STR_OP_CONTAINS) ||
         (op_kind == TQEX_STR_OP_LIKE_MULTI_PERCENT && hp.dev.anchored_start == 0u &&
          hp.dev.anchored_end == 0u));
    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    const bool use_local_dict_swar = is_pure_literal_contains && (total_dict > 0u);

    uint64_t total_local_dict_bytes = 0ULL;
    if (use_local_dict_swar) {
        for (uint32_t s = 0u; s < col.num_segs; ++s) {
            const auto &seg = col.h_segs[s];
            if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT && seg.num_entries > 1u) {
                total_local_dict_bytes += static_cast<uint64_t>(seg.bytes_len);
            }
        }
    }
    const uint32_t swar_tile_bytes =
        (total_local_dict_bytes > (256ULL << 20u))   ? (kSwarChunkBytes * 8u)
        : (total_local_dict_bytes > (64ULL << 20u))  ? (kSwarChunkBytes * 4u)
                                                     : kSwarChunkBytes;
    const uint32_t swar_needle_len = use_local_dict_swar ? hp.dev.seg_lengths[0] : 0u;

    std::vector<SegTile> dict_et, dict_swar_t, dict_rt, fsst_rt, uncomp_rt;
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        auto push_rows = [&](std::vector<SegTile> &dst) {
            for (uint32_t o = 0u; o < seg.row_count; o += kNativeRowTile) {
                dst.push_back({s, o, std::min(kNativeRowTile, seg.row_count - o), 0u});
            }
        };
        if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            if (use_local_dict_swar) {
                if (seg.num_entries > 1u && seg.bytes_len >= swar_needle_len) {
                    for (uint32_t o = 0u; o < seg.bytes_len; o += swar_tile_bytes) {
                        if (seg.bytes_len - o < swar_needle_len) break;
                        dict_swar_t.push_back(
                            {s, o, std::min(swar_tile_bytes, seg.bytes_len - o), 0u});
                    }
                }
            } else {
                for (uint32_t o = 0u; o < seg.num_entries; o += kDictEntryTile) {
                    dict_et.push_back({s, o, std::min(kDictEntryTile, seg.num_entries - o), 0u});
                }
            }
            push_rows(dict_rt);
        } else if (seg.encoding == TQEX_VNATIVE_SEG_FSST) {
            push_rows(fsst_rt);
        } else {
            push_rows(uncomp_rt);
        }
    }

    const bool need_vbytes = (dst_out->valid_bits != nullptr);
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
    if ((needs_pat && !AddPatternScratch(need, hp)) ||
        (!dict_et.empty() && !AddAligned(need, dict_et.size(), sizeof(SegTile))) ||
        (!dict_swar_t.empty() && !AddAligned(need, dict_swar_t.size(), sizeof(SegTile))) ||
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
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    uint32_t *d_any_null = d_flags;
    uint32_t *d_non_ascii = d_flags ? (d_flags + 1u) : nullptr;
    auto *d_total_bytes = is_xform ? ba.Alloc<unsigned long long>(1u) : nullptr;
    uint32_t *d_row_off = is_xform ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_row_len = is_xform ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    const size_t temp_alloc = is_xform ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;
    void *d_temp = is_xform ? ba.AllocBytes(temp_alloc) : nullptr;
    uint8_t *d_row_valid = need_vbytes ? ba.Alloc<uint8_t>(static_cast<size_t>(n)) : nullptr;
    if (!d_flags || (need_vbytes && !d_row_valid) ||
        (is_xform && (!d_total_bytes || !d_row_off || !d_row_len || !d_temp))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        (is_xform &&
         (HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)) ||
          HipFail(hipMemsetAsync(d_row_len + n, 0, sizeof(uint32_t), stream))))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (needs_pat) {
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
    SegTile *d_det = nullptr, *d_dswar = nullptr, *d_drt = nullptr, *d_frt = nullptr, *d_urt = nullptr;
    if (!up_tiles(dict_et, d_det) || !up_tiles(dict_swar_t, d_dswar) || !up_tiles(dict_rt, d_drt) ||
        !up_tiles(fsst_rt, d_frt) || !up_tiles(uncomp_rt, d_urt)) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    const NativeS1View nv = MakeNativeS1View(col);
    const bool has_local_dict = (total_dict > 0u) && (!dict_et.empty() || !dict_rt.empty() || !dict_swar_t.empty());
    auto dispatch_mode = [&](auto mode_tag) -> int32_t {
        constexpr int M = decltype(mode_tag)::value;
        if (has_local_dict) {
            uint8_t *d_ep = (M == kModePred) ? ba.Alloc<uint8_t>(total_dict) : nullptr;
            uint32_t *d_eo = (M == kModeXform) ? ba.Alloc<uint32_t>(total_dict) : nullptr;
            uint32_t *d_el = (M != kModePred) ? ba.Alloc<uint32_t>(total_dict) : nullptr;
            if ((M == kModePred && !d_ep) || (M == kModeXform && !d_eo) || (M != kModePred && !d_el)) {
                return TQEX_STRING_ERR_DEVICE_ALLOC;
            }
            if constexpr (M == kModePred) {
                if (use_local_dict_swar) {
                    const int init_byte = (hp.dev.negated != 0u) ? 1 : 0;
                    if (HipFail(hipMemsetAsync(d_ep, init_byte, total_dict, stream))) {
                        return TQEX_STRING_ERR_KERNEL_LAUNCH;
                    }
                    if (!dict_swar_t.empty()) {
                        const uint8_t *d_needle = hp.dev.d_pat + hp.dev.seg_offsets[0];
                        if (hp.dev.case_insensitive != 0u) {
                            LocalDictSwarContainsKernel<true><<<TileGrid(dict_swar_t.size()), kBlockThreads, 0, stream>>>(
                                nv, d_dswar, static_cast<uint32_t>(dict_swar_t.size()), d_needle,
                                swar_needle_len, hp.dev.negated, d_ep);
                        } else {
                            LocalDictSwarContainsKernel<false><<<TileGrid(dict_swar_t.size()), kBlockThreads, 0, stream>>>(
                                nv, d_dswar, static_cast<uint32_t>(dict_swar_t.size()), d_needle,
                                swar_needle_len, hp.dev.negated, d_ep);
                        }
                    }
                } else if (!dict_et.empty()) {
                    LocalDictEntryKernel<M><<<TileGrid(dict_et.size()), kBlockThreads, 0, stream>>>(
                        nv, d_det, static_cast<uint32_t>(dict_et.size()), op_kind, hp.dev, sp_desc,
                        d_ep, d_eo, d_el, d_non_ascii);
                }
            } else if (!dict_et.empty()) {
                LocalDictEntryKernel<M><<<TileGrid(dict_et.size()), kBlockThreads, 0, stream>>>(
                    nv, d_det, static_cast<uint32_t>(dict_et.size()), op_kind, hp.dev, sp_desc, d_ep,
                    d_eo, d_el, d_non_ascii);
            }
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
                d_any_null, d_non_ascii, d_total_bytes);
        }
        if (!uncomp_rt.empty()) {
            UncompFlatEvalKernel<M><<<TileGrid(uncomp_rt.size()), kBlockThreads, 0, stream>>>(
                nv, d_urt, static_cast<uint32_t>(uncomp_rt.size()), op_kind, dst_out->dtype, hp.dev,
                sp_desc, dst_out->data, d_row_off, d_row_len, dst_out->lengths, d_row_valid,
                d_any_null, d_non_ascii, d_total_bytes);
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

    struct XMeta { uint32_t any_null, non_ascii; unsigned long long total_bytes; };
    auto *hm = reinterpret_cast<XMeta *>(sc.h_meta());
    hm->total_bytes = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&hm->any_null, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        (is_xform && HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes,
                                            sizeof(unsigned long long), hipMemcpyDeviceToHost,
                                            stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (case_mode != 0 && hm->non_ascii != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;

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
            auto launch_copy = [&](auto cm_tag) {
                constexpr int CM = decltype(cm_tag)::value;
                if (!dict_rt.empty()) {
                    SegSliceCopyKernel<CM><<<TileGrid(dict_rt.size()), kBlockThreads, 0, stream>>>(
                        nv, d_drt, static_cast<uint32_t>(dict_rt.size()), d_row_off, d_row_len,
                        dst_out->offsets, d_chars);
                }
                if (!fsst_rt.empty()) {
                    FsstTransformCopyKernel<CM><<<TileGrid(fsst_rt.size()), kBlockThreads, 0, stream>>>(
                        nv, d_frt, static_cast<uint32_t>(fsst_rt.size()), d_row_off, d_row_len,
                        dst_out->offsets, d_chars);
                }
                if (!uncomp_rt.empty()) {
                    SegSliceCopyKernel<CM><<<TileGrid(uncomp_rt.size()), kBlockThreads, 0, stream>>>(
                        nv, d_urt, static_cast<uint32_t>(uncomp_rt.size()), d_row_off, d_row_len,
                        dst_out->offsets, d_chars);
                }
            };
            if (case_mode == 1) launch_copy(std::integral_constant<int, 1>{});
            else if (case_mode == 2) launch_copy(std::integral_constant<int, 2>{});
            else launch_copy(std::integral_constant<int, 0>{});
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

// Global dictionary (COL_VARCHAR_DICT) O(|dict|) entry evaluator (codes 0..num_unique).
template <int Mode>
__global__ void GlobalDictEntryKernel(const uint8_t *__restrict__ dict_bytes,
                                      const uint32_t *__restrict__ dict_off,
                                      const uint32_t *__restrict__ dict_len,
                                      uint32_t num_unique, int32_t op_kind,
                                      CompiledPatternDev cp, SliceParamsDev sp_desc,
                                      uint8_t *__restrict__ d_epred,
                                      uint32_t *__restrict__ d_eoff,
                                      uint32_t *__restrict__ d_elen,
                                      uint32_t *__restrict__ d_non_ascii) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, EmptySmem, FlatSmemPred>;
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    const uint64_t *cm_ptr = nullptr;
    if constexpr (Mode == kModePred || Mode == kModeLen) {
        if ((Mode == kModePred || op_kind == TQEX_STR_OP_STRPOS) &&
            cp.use_shift_and && cp.d_char_mask) {
            smem.cm[tid] = cp.d_char_mask[tid];
            cm_ptr = smem.cm;
        }
        __syncthreads();
    }
    const bool check_ascii = (Mode == kModeXform) &&
                             (op_kind == TQEX_STR_OP_LOWER_ASCII || op_kind == TQEX_STR_OP_UPPER_ASCII);
    uint32_t l_non_ascii = 0u;
    const uint64_t num_entries = static_cast<uint64_t>(num_unique) + 1ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t c = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; c < num_entries;
         c += stride) {
        const uint32_t off = (c > 0ULL && dict_off) ? dict_off[c] : 0u;
        const uint32_t len = (c > 0ULL && dict_len) ? dict_len[c] : 0u;
        const uint8_t *ptr = (len > 0u && dict_bytes) ? (dict_bytes + off) : nullptr;
        if constexpr (Mode == kModePred) {
            d_epred[c] = FlatEvalPredicate(op_kind, ptr, len, cp, cm_ptr) ? 1u : 0u;
        } else if constexpr (Mode == kModeLen) {
            uint32_t res = 0u;
            if (op_kind == TQEX_STR_OP_STRPOS) {
                res = FlatEvalStrpos(ptr, len, cp, cm_ptr);
            } else if (len > 0u && op_kind == TQEX_STR_OP_LENGTH_UTF8) {
                res = CountUtf8Swar(ptr, len);
            } else {
                res = len;
            }
            d_elen[c] = res;
        } else {
            uint32_t rel = 0u, ol = 0u;
            if (len > 0u) {
                if (check_ascii) {
                    if (HasNonAsciiSwar(ptr, len)) l_non_ascii = 1u;
                    rel = 0u;
                    ol = len;
                } else {
                    FlatTransformSlice(op_kind, ptr, len, sp_desc, rel, ol);
                }
            }
            d_eoff[c] = (ol > 0u) ? (off + rel) : 0u;
            d_elen[c] = ol;
        }
    }
    if constexpr (Mode == kModeXform) {
        if (l_non_ascii && d_non_ascii) atomicOr(d_non_ascii, 1u);
    }
}

// Global dictionary (COL_VARCHAR_DICT) O(N) row broadcast by uint32 code lookup.
template <int Mode>
__global__ void GlobalDictBroadcastKernel(const uint32_t *__restrict__ d_row_codes, uint64_t n,
                                          uint32_t num_unique, int32_t out_dtype,
                                          const uint8_t *__restrict__ d_epred,
                                          const uint32_t *__restrict__ d_eoff,
                                          const uint32_t *__restrict__ d_elen,
                                          void *__restrict__ dst_data,
                                          uint32_t *__restrict__ d_row_off,
                                          uint32_t *__restrict__ d_row_len,
                                          uint32_t *__restrict__ dst_lens,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_any_null,
                                          unsigned long long *__restrict__ d_total_bytes) {
    using ExtraSmem = std::conditional_t<Mode == kModeXform, FlatSmemXform, EmptySmem>;
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ ExtraSmem smem;
    const uint32_t tid = threadIdx.x;
    if constexpr (Mode == kModeXform) {
        if (blockIdx.x == 0u && tid == 0u) d_row_len[n] = 0u;
    }
    uint32_t l_null = 0u;
    uint64_t tbytes = 0ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < n; br += stride) {
        const uint64_t row = br + tid;
        uint8_t vf = 0u;
        if (row < n) {
            const uint32_t code = d_row_codes[row];
            const bool valid = (code != 0xFFFFFFFFu);
            if (!valid) l_null = 1u;
            else vf = 1u;
            const uint32_t c = (valid && code <= num_unique) ? code : 0u;
            if constexpr (Mode == kModePred) {
                static_cast<uint8_t *>(dst_data)[row] = valid ? d_epred[c] : 0u;
            } else if constexpr (Mode == kModeLen) {
                WriteLenTyped(dst_data, out_dtype, row, valid ? d_elen[c] : 0u);
            } else {
                const uint32_t so = valid ? d_eoff[c] : 0u;
                const uint32_t sl = valid ? d_elen[c] : 0u;
                d_row_off[row] = so;
                d_row_len[row] = sl;
                if (dst_lens) dst_lens[row] = sl;
                tbytes += static_cast<uint64_t>(sl);
            }
        }
        PackBlockValidBits(s_valid, vf, br, n, dst_valid);
    }
    if constexpr (Mode == kModeXform) BlockAccumBytes(smem.bytes, tbytes, d_total_bytes);
    if (l_null) atomicOr(d_any_null, 1u);
}

int32_t EvalVarcharDictCol(const GpuVarcharDictCol &col, int32_t op_kind, HostPreparedPattern &hp,
                           const SliceParamsDev &sp_desc, TqexTcrColumnView *dst_out,
                           int32_t device_id) {
    const uint64_t n = col.total_rows;
    if (n == 0u) return HandleEmptyOutput(op_kind, dst_out, device_id);
    if (!col.d_row_codes) return TQEX_STRING_ERR_INVALID_ARG;
    const bool is_pred = IsPredOp(op_kind), is_len = IsLenOp(op_kind), is_xform = IsXformOp(op_kind);
    const bool needs_pat = NeedsPatternOp(op_kind);
    const int case_mode = CaseFoldModeForOp(op_kind);
    if (!is_xform && !dst_out->data) return TQEX_STRING_ERR_INVALID_ARG;
    if (is_xform && !dst_out->offsets) return TQEX_STRING_ERR_INVALID_ARG;

    const size_t dict_entries = static_cast<size_t>(col.num_unique) + 1u;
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
    if ((needs_pat && !AddPatternScratch(need, hp)) ||
        (is_pred && !AddAligned(need, dict_entries, 1u)) ||
        (is_len && !AddAligned(need, dict_entries, sizeof(uint32_t))) ||
        (is_xform && (!AddAligned(need, dict_entries, sizeof(uint32_t)) ||
                      !AddAligned(need, dict_entries, sizeof(uint32_t)) ||
                      !AddAligned(need, static_cast<size_t>(n), sizeof(uint32_t)) ||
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
    uint32_t *d_any_null = d_flags;
    uint32_t *d_non_ascii = d_flags ? (d_flags + 1u) : nullptr;
    auto *d_total_bytes = is_xform ? ba.Alloc<unsigned long long>(1u) : nullptr;
    uint8_t *d_epred = is_pred ? ba.Alloc<uint8_t>(dict_entries) : nullptr;
    uint32_t *d_eoff = is_xform ? ba.Alloc<uint32_t>(dict_entries) : nullptr;
    uint32_t *d_elen = !is_pred ? ba.Alloc<uint32_t>(dict_entries) : nullptr;
    uint32_t *d_row_off = is_xform ? ba.Alloc<uint32_t>(static_cast<size_t>(n)) : nullptr;
    uint32_t *d_row_len = is_xform ? ba.Alloc<uint32_t>(scan_count) : nullptr;
    const size_t temp_alloc = is_xform ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;
    void *d_temp = is_xform ? ba.AllocBytes(temp_alloc) : nullptr;
    if (!d_flags || (is_pred && !d_epred) || (!is_pred && !d_elen) ||
        (is_xform && (!d_total_bytes || !d_eoff || !d_row_off || !d_row_len || !d_temp))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        (is_xform && HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream)))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    if (needs_pat) {
        const int32_t prc = UploadPattern(hp, ba, stream);
        if (prc != TQEX_STRING_OK) return prc;
    }

    const uint32_t dict_grid = GridBlocksFor(dict_entries);
    const uint32_t row_grid = GridBlocksFor(n);
    if (is_pred) {
        GlobalDictEntryKernel<kModePred><<<dict_grid, kBlockThreads, 0, stream>>>(
            col.d_dict_bytes, col.d_dict_off, col.d_dict_len, col.num_unique, op_kind, hp.dev,
            sp_desc, d_epred, nullptr, nullptr, nullptr);
        GlobalDictBroadcastKernel<kModePred><<<row_grid, kBlockThreads, 0, stream>>>(
            col.d_row_codes, n, col.num_unique, dst_out->dtype, d_epred, nullptr, nullptr,
            dst_out->data, nullptr, nullptr, nullptr, dst_out->valid_bits, d_any_null, nullptr);
    } else if (is_len) {
        GlobalDictEntryKernel<kModeLen><<<dict_grid, kBlockThreads, 0, stream>>>(
            col.d_dict_bytes, col.d_dict_off, col.d_dict_len, col.num_unique, op_kind, hp.dev,
            sp_desc, nullptr, nullptr, d_elen, nullptr);
        GlobalDictBroadcastKernel<kModeLen><<<row_grid, kBlockThreads, 0, stream>>>(
            col.d_row_codes, n, col.num_unique, dst_out->dtype, nullptr, nullptr, d_elen,
            dst_out->data, nullptr, nullptr, nullptr, dst_out->valid_bits, d_any_null, nullptr);
    } else {
        GlobalDictEntryKernel<kModeXform><<<dict_grid, kBlockThreads, 0, stream>>>(
            col.d_dict_bytes, col.d_dict_off, col.d_dict_len, col.num_unique, op_kind, hp.dev,
            sp_desc, nullptr, d_eoff, d_elen, d_non_ascii);
        GlobalDictBroadcastKernel<kModeXform><<<row_grid, kBlockThreads, 0, stream>>>(
            col.d_row_codes, n, col.num_unique, dst_out->dtype, nullptr, d_eoff, d_elen, nullptr,
            d_row_off, d_row_len, dst_out->lengths, dst_out->valid_bits, d_any_null,
            d_total_bytes);
    }

    struct XMeta { uint32_t any_null, non_ascii; unsigned long long total_bytes; };
    auto *hm = reinterpret_cast<XMeta *>(sc.h_meta());
    hm->total_bytes = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&hm->any_null, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                               stream)) ||
        (is_xform && HipFail(hipMemcpyAsync(&hm->total_bytes, d_total_bytes,
                                            sizeof(unsigned long long), hipMemcpyDeviceToHost,
                                            stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (case_mode != 0 && hm->non_ascii != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;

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
            if (case_mode == 1) {
                FlatTransformCopyKernel<1><<<row_grid, kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, d_row_off, dst_out->offsets, d_row_len, n, d_chars);
            } else if (case_mode == 2) {
                FlatTransformCopyKernel<2><<<row_grid, kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, d_row_off, dst_out->offsets, d_row_len, n, d_chars);
            } else {
                FlatTransformCopyKernel<0><<<row_grid, kBlockThreads, 0, stream>>>(
                    col.d_dict_bytes, d_row_off, dst_out->offsets, d_row_len, n, d_chars);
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

// ---------------------------------------------------------------------------
// S1 LocalDict Weighted Predicate Counter & Zero-Copy Slice Group Aggregator
// ---------------------------------------------------------------------------

constexpr uint32_t kSliceAggEntryTile = 1024u;
constexpr uint64_t kEmptySliceDesc = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kEmptyStringDesc = 0ULL;
constexpr uint64_t kSliceOffMask = (1ULL << 40u) - 1ULL;
constexpr uint32_t kMaxSliceLen = 0xFFFFFEu;

inline uint32_t NextPow2U32(uint64_t x) {
    uint64_t p = 1ULL;
    while (p < x && p < (1ULL << 31u)) p <<= 1u;
    return static_cast<uint32_t>(p);
}

int32_t BuildSliceParams(int32_t op_kind, const TqexStringSliceDesc *slice_or_null,
                         const TqexDelimitedCaptureSpec *capture_spec, SliceParamsDev &sp_desc) {
    sp_desc = SliceParamsDev{};
    if (op_kind == TQEX_STR_OP_SUBSTRING_UTF8) {
        if (!slice_or_null) return TQEX_STRING_ERR_INVALID_ARG;
        if (slice_or_null->collation_is_non_binary != 0u) {
            return TQEX_STRING_ERR_NON_BINARY_COLLATION;
        }
        sp_desc.start_pos = slice_or_null->start_pos;
        sp_desc.slice_len = slice_or_null->slice_len;
        sp_desc.is_utf8 = slice_or_null->is_utf8 ? 1u : 0u;
    } else if (op_kind == TQEX_STR_OP_HOST_EXTRACT) {
        if (capture_spec == nullptr || !tqex_tl::IsValidDelimitedCaptureSpec(*capture_spec)) {
            return TQEX_STRING_ERR_INVALID_ARG;
        }
        sp_desc.capture = *capture_spec;
        bool use_stop_set = false;
        uint8_t single_stop = 0u;
        uint64_t stop_lo = 0ULL, stop_hi = 0ULL;
        tqex_tl::BuildStopCharMask128(sp_desc.capture, use_stop_set, single_stop, stop_lo, stop_hi);
        const uint8_t max_np = use_stop_set ? 3u : 4u;
        sp_desc.cap_use_stop_set = use_stop_set ? 1u : 0u;
        sp_desc.cap_stop_char = single_stop;
        sp_desc.cap_stop_lo = stop_lo;
        sp_desc.cap_stop_hi = stop_hi;
        sp_desc.cap_stop_splat = static_cast<uint64_t>(single_stop) * 0x0101010101010101ULL;
        sp_desc.cap_np =
            (sp_desc.capture.num_prefixes <= max_np) ? sp_desc.capture.num_prefixes : max_np;
        sp_desc.cap_opt_len =
            (sp_desc.capture.opt_prefix_len <= 16u) ? sp_desc.capture.opt_prefix_len : 0u;
    }
    return TQEX_STRING_OK;
}

struct ScopedTcrBuf {
    void *ptr = nullptr;
    int32_t dev = 0;
    explicit ScopedTcrBuf(int32_t d = 0) : dev(d) {}
    ScopedTcrBuf(const ScopedTcrBuf &) = delete;
    ScopedTcrBuf &operator=(const ScopedTcrBuf &) = delete;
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

struct LocalDictEligibility {
    bool eligible = false;
    bool has_any_local_dict = false;
    bool weights_dense = true;
    bool has_all_null_local_dict = false;
    uint64_t extra_all_null_rows = 0ULL;
};

LocalDictEligibility CheckAllLocalDictEligibility(const GpuVarcharNativeCompCol &col) {
    LocalDictEligibility out{};
    uint64_t expected_w_off = 0ULL;
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT) {
            out.has_any_local_dict = true;
            if (seg.valid_kind == TQEX_VALID_ALL_NULL) out.has_all_null_local_dict = true;
            if (static_cast<uint64_t>(seg.num_entries) > col.total_local_entries ||
                seg.weights_off > col.total_local_entries - static_cast<uint64_t>(seg.num_entries)) {
                return out;
            }
            if (seg.weights_off != expected_w_off) out.weights_dense = false;
            expected_w_off = seg.weights_off + static_cast<uint64_t>(seg.num_entries);
        } else if (seg.valid_kind == TQEX_VALID_ALL_NULL) {
            out.extra_all_null_rows += static_cast<uint64_t>(seg.row_count);
        } else {
            return out;
        }
    }
    if (expected_w_off != col.total_local_entries) out.weights_dense = false;
    if (out.has_any_local_dict && col.total_local_entries > 0ULL && !col.d_local_weights) {
        return out;
    }
    out.eligible = true;
    return out;
}

__device__ __forceinline__ uint64_t ReadOnlyLoadU64(const uint64_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t AtomicLoadU64(const uint64_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ uint64_t AtomicAddU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ __forceinline__ uint64_t AtomicCasU64(uint64_t *addr, uint64_t expected,
                                                 uint64_t desired) {
    return static_cast<uint64_t>(atomicCAS(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(expected),
                                           static_cast<unsigned long long>(desired)));
}

__device__ __forceinline__ void AtomicMinU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    if (val >= static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr))) {
        return;
    }
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMin(uaddr, static_cast<unsigned long long>(val));
#else
    unsigned long long old = *uaddr;
    while (val < static_cast<uint64_t>(old)) {
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) break;
        old = prev;
    }
#endif
}

__device__ __forceinline__ void AtomicMaxU64(uint64_t *addr, uint64_t val) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    if (val <= static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr))) {
        return;
    }
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350) || defined(__HIP_DEVICE_COMPILE__)
    atomicMax(uaddr, static_cast<unsigned long long>(val));
#else
    unsigned long long old = *uaddr;
    while (val > static_cast<uint64_t>(old)) {
        const unsigned long long prev =
            atomicCAS(uaddr, old, static_cast<unsigned long long>(val));
        if (prev == old) break;
        old = prev;
    }
#endif
}

__device__ __forceinline__ uint64_t PackSliceDesc(uint64_t abs_off, uint32_t len) {
    if (len == 0u) return kEmptyStringDesc;
    return (static_cast<uint64_t>(len) << 40u) | (abs_off & kSliceOffMask);
}

__device__ __forceinline__ uint64_t UnpackSliceOff(uint64_t desc) {
    return desc & kSliceOffMask;
}

__device__ __forceinline__ uint32_t UnpackSliceLen(uint64_t desc) {
    return static_cast<uint32_t>(desc >> 40u);
}

__device__ __forceinline__ uint64_t Bswap64Dev(uint64_t x) {
    x = ((x & 0x00FF00FF00FF00FFULL) << 8u) | ((x >> 8u) & 0x00FF00FF00FF00FFULL);
    x = ((x & 0x0000FFFF0000FFFFULL) << 16u) | ((x >> 16u) & 0x0000FFFF0000FFFFULL);
    return (x << 32u) | (x >> 32u);
}

__device__ __forceinline__ uint64_t ReadBe64Prefix(const uint8_t *p, uint32_t len) {
    if (len >= 8u) return Bswap64Dev(LoadU64Unaligned(p));
    uint64_t v = 0ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (56u - (i << 3u));
    }
    return v;
}

__device__ __forceinline__ bool BytesEqFast8(const uint8_t *a, const uint8_t *b, uint32_t len) {
    if (len == 0u) return true;
    if (a[0] != b[0]) return false;
    uint32_t k = 0u;
    for (; k + 8u <= len; k += 8u) {
        if (LoadU64Unaligned(a + k) != LoadU64Unaligned(b + k)) return false;
    }
    if (k + 4u <= len) {
        if (LoadU32Unaligned(a + k) != LoadU32Unaligned(b + k)) return false;
        k += 4u;
    }
    for (; k < len; ++k) {
        if (a[k] != b[k]) return false;
    }
    return true;
}

__device__ __forceinline__ int CompareBytesFast(const uint8_t *a, uint32_t la,
                                                const uint8_t *b, uint32_t lb) {
    const uint32_t common = (la < lb) ? la : lb;
    uint32_t i = 0u;
    for (; i + 8u <= common; i += 8u) {
        const uint64_t wa = LoadU64Unaligned(a + i);
        const uint64_t wb = LoadU64Unaligned(b + i);
        if (wa != wb) {
            const uint64_t ba = Bswap64Dev(wa);
            const uint64_t bb = Bswap64Dev(wb);
            return (ba < bb) ? -1 : 1;
        }
    }
    for (; i < common; ++i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
}

__device__ __forceinline__ uint64_t Mix64Dev(uint64_t x) {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return x;
}

__device__ __forceinline__ uint64_t HashBytes64(const uint8_t *p, uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        const uint64_t w = LoadU64Unaligned(p + i);
        h ^= w * 0x9E3779B97F4A7C15ULL;
        h = (h << 31u) | (h >> 33u);
        h *= 0x94D049BB133111EBULL;
    }
    if (i < len) {
        uint64_t tail = 0ULL;
        const uint32_t rem = len - i;
        if (rem >= 4u) {
            tail = static_cast<uint64_t>(LoadU32Unaligned(p + i));
            i += 4u;
            uint32_t sh = 32u;
            while (i < len) {
                tail |= static_cast<uint64_t>(p[i++]) << sh;
                sh += 8u;
            }
        } else {
            uint32_t sh = 0u;
            while (i < len) {
                tail |= static_cast<uint64_t>(p[i++]) << sh;
                sh += 8u;
            }
        }
        h ^= tail * 0x9E3779B97F4A7C15ULL;
        h = (h << 27u) | (h >> 37u);
        h *= 0xBF58476D1CE4E5B9ULL;
    }
    return Mix64Dev(h);
}

__device__ __forceinline__ void ReadKeyPrefix16(const uint8_t *p, uint32_t len,
                                                uint64_t &k0, uint64_t &k1) {
    k0 = 0ULL;
    k1 = 0ULL;
    if (len >= 8u) {
        k0 = LoadU64Unaligned(p);
        if (len >= 16u) {
            k1 = LoadU64Unaligned(p + 8u);
        } else {
            uint32_t i = 8u, sh = 0u;
            if (len >= 12u) {
                k1 = static_cast<uint64_t>(LoadU32Unaligned(p + 8u));
                i = 12u;
                sh = 32u;
            }
            while (i < len) {
                k1 |= static_cast<uint64_t>(p[i++]) << sh;
                sh += 8u;
            }
        }
    } else {
        uint32_t i = 0u, sh = 0u;
        if (len >= 4u) {
            k0 = static_cast<uint64_t>(LoadU32Unaligned(p));
            i = 4u;
            sh = 32u;
        }
        while (i < len) {
            k0 |= static_cast<uint64_t>(p[i++]) << sh;
            sh += 8u;
        }
    }
}

__device__ __forceinline__ int ComparePrefixedBytes(uint64_t cand_pref0, uint64_t cand_pref1,
                                                    const uint8_t *cand_ptr, uint32_t cand_len,
                                                    const uint8_t *cur_ptr, uint32_t cur_len) {
    const uint64_t cur_p0 = ReadBe64Prefix(cur_ptr, cur_len);
    if (cand_pref0 != cur_p0) return (cand_pref0 < cur_p0) ? -1 : 1;
    const uint64_t cur_p1 = (cur_len > 8u) ? ReadBe64Prefix(cur_ptr + 8u, cur_len - 8u) : 0ULL;
    if (cand_pref1 != cur_p1) return (cand_pref1 < cur_p1) ? -1 : 1;
    const int cmp = CompareBytesFast(
        (cand_len > 16u) ? (cand_ptr + 16u) : nullptr, (cand_len > 16u) ? (cand_len - 16u) : 0u,
        (cur_len > 16u) ? (cur_ptr + 16u) : nullptr, (cur_len > 16u) ? (cur_len - 16u) : 0u);
    if (cmp != 0) return cmp;
    return (cand_len < cur_len) ? -1 : ((cand_len > cur_len) ? 1 : 0);
}

template <bool IsMin>
__device__ __forceinline__ void AtomicMinMaxSlice(uint64_t *__restrict__ best_desc_ptr,
                                                  uint64_t *__restrict__ best_pref_ptr,
                                                  uint64_t cand_desc, uint64_t cand_pref0,
                                                  uint64_t cand_pref1,
                                                  const uint8_t *__restrict__ d_bytes,
                                                  const uint8_t *cand_ptr, uint32_t cand_len) {
    const uint64_t pref0 = ReadOnlyLoadU64(best_pref_ptr);
    if (IsMin ? (cand_pref0 > pref0) : (cand_pref0 < pref0)) return;
    uint64_t cur = AtomicLoadU64(best_desc_ptr);
    for (;;) {
        if (cur != kEmptySliceDesc) {
            if (cur == cand_desc) break;
            const uint64_t cur_pref =
                *reinterpret_cast<const volatile uint64_t *>(best_pref_ptr);
            if (IsMin ? (cand_pref0 > cur_pref) : (cand_pref0 < cur_pref)) return;
            const uint32_t cur_len = UnpackSliceLen(cur);
            const uint8_t *cur_ptr = (cur_len > 0u) ? (d_bytes + UnpackSliceOff(cur)) : nullptr;
            const int cmp =
                ComparePrefixedBytes(cand_pref0, cand_pref1, cand_ptr, cand_len, cur_ptr, cur_len);
            if (IsMin ? (cmp >= 0) : (cmp <= 0)) break;
        }
        const uint64_t prev = AtomicCasU64(best_desc_ptr, cur, cand_desc);
        if (prev == cur) {
            if (IsMin) AtomicMinU64(best_pref_ptr, cand_pref0);
            else AtomicMaxU64(best_pref_ptr, cand_pref0);
            break;
        }
        cur = prev;
    }
}

template <bool IsMin>
__device__ __forceinline__ bool AtomicMinMaxSliceSmem(uint64_t *s_best_desc, uint64_t cand_desc,
                                                      uint64_t cand_pref0, uint64_t cand_pref1,
                                                      const uint8_t *__restrict__ d_bytes,
                                                      const uint8_t *cand_ptr, uint32_t cand_len) {
    uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(s_best_desc);
    for (;;) {
        if (cur != kEmptySliceDesc) {
            if (cur == cand_desc) return false;
            const uint32_t cur_len = UnpackSliceLen(cur);
            const uint8_t *cur_ptr = (cur_len > 0u) ? (d_bytes + UnpackSliceOff(cur)) : nullptr;
            const int cmp =
                ComparePrefixedBytes(cand_pref0, cand_pref1, cand_ptr, cand_len, cur_ptr, cur_len);
            if (IsMin ? (cmp >= 0) : (cmp <= 0)) return false;
        }
        const uint64_t prev = AtomicCasU64(s_best_desc, cur, cand_desc);
        if (prev == cur) return true;
        cur = prev;
    }
}

__launch_bounds__(256)
__global__ void ZeroLocalDictNullPredKernel(const VarcharNativeSegDesc *__restrict__ d_segs,
                                            uint32_t num_segs,
                                            uint8_t *__restrict__ d_epred) {
    const uint32_t stride = gridDim.x * kBlockThreads;
    for (uint32_t s = blockIdx.x * kBlockThreads + threadIdx.x; s < num_segs; s += stride) {
        const auto seg = d_segs[s];
        if (seg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT || seg.num_entries == 0u) continue;
        d_epred[seg.weights_off] = 0u;
        if (seg.valid_kind == TQEX_VALID_ALL_NULL) {
            for (uint32_t c = 1u; c < seg.num_entries; ++c) {
                d_epred[seg.weights_off + c] = 0u;
            }
        }
    }
}

__launch_bounds__(256)
__global__ void SumMatchingLocalDictWeightsKernel(const uint8_t *__restrict__ d_epred,
                                                  const uint32_t *__restrict__ d_local_weights,
                                                  uint64_t total_dict,
                                                  unsigned long long *__restrict__ d_total) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    uint64_t local = 0ULL;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_epred) & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(d_local_weights) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = total_dict >> 2u;
        const auto *ep4 = reinterpret_cast<const uchar4 *>(d_epred);
        const auto *wt4 = reinterpret_cast<const uint4 *>(d_local_weights);
        for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; i < vec_n;
             i += stride) {
            const uchar4 p = ep4[i];
            if ((p.x | p.y | p.z | p.w) != 0u) {
                const uint4 w = wt4[i];
                if (p.x) local += static_cast<uint64_t>(w.x);
                if (p.y) local += static_cast<uint64_t>(w.y);
                if (p.z) local += static_cast<uint64_t>(w.z);
                if (p.w) local += static_cast<uint64_t>(w.w);
            }
        }
        for (uint64_t e = (vec_n << 2u) + static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid;
             e < total_dict; e += stride) {
            if (d_epred[e] != 0u) local += static_cast<uint64_t>(d_local_weights[e]);
        }
    } else {
        for (uint64_t e = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid; e < total_dict;
             e += stride) {
            if (d_epred[e] != 0u) local += static_cast<uint64_t>(d_local_weights[e]);
        }
    }
    BlockAccumBytes(s_sum, local, d_total);
}

__launch_bounds__(256)
__global__ void SumMatchingLocalDictWeightsTiledKernel(
    NativeS1View v, const SegTile *__restrict__ tiles, uint32_t num_tiles,
    const uint8_t *__restrict__ d_epred, unsigned long long *__restrict__ d_total) {
    __shared__ uint64_t s_sum[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t local = 0ULL;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        if (seg.valid_kind == TQEX_VALID_ALL_NULL) continue;
        const uint8_t *ep = d_epred + seg.weights_off;
        const uint32_t *wt = v.d_local_weights + seg.weights_off;
        for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
            const uint32_t code = tile.start + k;
            if (code != 0u && ep[code] != 0u) {
                local += static_cast<uint64_t>(wt[code]);
            }
        }
    }
    BlockAccumBytes(s_sum, local, d_total);
}

struct LocalDictPredPlan {
    bool use_swar = false;
    uint32_t swar_needle_len = 0u;
    std::vector<SegTile> dict_swar_t;
    std::vector<SegTile> dict_et;
};

void BuildLocalDictPredPlan(const GpuVarcharNativeCompCol &col, int32_t op_kind,
                            const HostPreparedPattern &hp, LocalDictPredPlan &plan) {
    plan = LocalDictPredPlan{};
    const bool is_pure_literal_contains =
        (hp.dev.has_wildcard == 0u) && (hp.dev.num_segments == 1u) &&
        (hp.dev.seg_lengths[0] >= 1u) && (hp.dev.seg_lengths[0] <= kSwarMaxNeedle) &&
        ((op_kind == TQEX_STR_OP_CONTAINS) ||
         (op_kind == TQEX_STR_OP_LIKE_MULTI_PERCENT && hp.dev.anchored_start == 0u &&
          hp.dev.anchored_end == 0u));
    plan.use_swar = is_pure_literal_contains && (col.total_local_entries > 0ULL);
    uint64_t total_local_dict_bytes = 0ULL;
    if (plan.use_swar) {
        for (uint32_t s = 0u; s < col.num_segs; ++s) {
            const auto &seg = col.h_segs[s];
            if (seg.encoding == TQEX_VNATIVE_SEG_LOCAL_DICT &&
                seg.valid_kind != TQEX_VALID_ALL_NULL && seg.num_entries > 1u) {
                total_local_dict_bytes += static_cast<uint64_t>(seg.bytes_len);
            }
        }
    }
    const uint32_t swar_tile_bytes =
        (total_local_dict_bytes > (256ULL << 20u))   ? (kSwarChunkBytes * 8u)
        : (total_local_dict_bytes > (64ULL << 20u))  ? (kSwarChunkBytes * 4u)
                                                     : kSwarChunkBytes;
    plan.swar_needle_len = plan.use_swar ? hp.dev.seg_lengths[0] : 0u;
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (seg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT) continue;
        if (plan.use_swar) {
            if (seg.valid_kind != TQEX_VALID_ALL_NULL && seg.num_entries > 1u &&
                seg.bytes_len >= plan.swar_needle_len) {
                for (uint32_t o = 0u; o < seg.bytes_len; o += swar_tile_bytes) {
                    if (seg.bytes_len - o < plan.swar_needle_len) break;
                    plan.dict_swar_t.push_back(
                        {s, o, std::min(swar_tile_bytes, seg.bytes_len - o), 0u});
                }
            }
        } else {
            for (uint32_t o = 0u; o < seg.num_entries; o += kDictEntryTile) {
                plan.dict_et.push_back({s, o, std::min(kDictEntryTile, seg.num_entries - o), 0u});
            }
        }
    }
}

int32_t LaunchLocalDictPredEval(const GpuVarcharNativeCompCol &col, const NativeS1View &nv,
                                int32_t op_kind, HostPreparedPattern &hp,
                                const LocalDictPredPlan &plan, bool has_all_null_local_dict,
                                BumpAlloc &ba, hipStream_t stream, uint8_t *d_epred) {
    const int32_t prc = UploadPattern(hp, ba, stream);
    if (prc != TQEX_STRING_OK) return prc;

    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    if (plan.use_swar) {
        const int init_byte = (hp.dev.negated != 0u) ? 1 : 0;
        if (HipFail(hipMemsetAsync(d_epred, init_byte, total_dict, stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        if (!plan.dict_swar_t.empty()) {
            SegTile *d_dswar = ba.Alloc<SegTile>(plan.dict_swar_t.size());
            if (!d_dswar ||
                HipFail(hipMemcpyAsync(d_dswar, plan.dict_swar_t.data(),
                                       plan.dict_swar_t.size() * sizeof(SegTile),
                                       hipMemcpyHostToDevice, stream))) {
                return TQEX_STRING_ERR_KERNEL_LAUNCH;
            }
            const uint8_t *d_needle = hp.dev.d_pat + hp.dev.seg_offsets[0];
            if (hp.dev.case_insensitive != 0u) {
                LocalDictSwarContainsKernel<true>
                    <<<TileGrid(plan.dict_swar_t.size()), kBlockThreads, 0, stream>>>(
                        nv, d_dswar, static_cast<uint32_t>(plan.dict_swar_t.size()), d_needle,
                        plan.swar_needle_len, hp.dev.negated, d_epred);
            } else {
                LocalDictSwarContainsKernel<false>
                    <<<TileGrid(plan.dict_swar_t.size()), kBlockThreads, 0, stream>>>(
                        nv, d_dswar, static_cast<uint32_t>(plan.dict_swar_t.size()), d_needle,
                        plan.swar_needle_len, hp.dev.negated, d_epred);
            }
        }
        if (hp.dev.negated != 0u || has_all_null_local_dict) {
            ZeroLocalDictNullPredKernel<<<GridBlocksFor(col.num_segs), kBlockThreads, 0, stream>>>(
                nv.d_segs, col.num_segs, d_epred);
        }
    } else {
        if (!plan.dict_et.empty()) {
            SegTile *d_det = ba.Alloc<SegTile>(plan.dict_et.size());
            if (!d_det ||
                HipFail(hipMemcpyAsync(d_det, plan.dict_et.data(),
                                       plan.dict_et.size() * sizeof(SegTile),
                                       hipMemcpyHostToDevice, stream))) {
                return TQEX_STRING_ERR_KERNEL_LAUNCH;
            }
            const SliceParamsDev empty_sp{};
            LocalDictEntryKernel<kModePred>
                <<<TileGrid(plan.dict_et.size()), kBlockThreads, 0, stream>>>(
                    nv, d_det, static_cast<uint32_t>(plan.dict_et.size()), op_kind, hp.dev,
                    empty_sp, d_epred, nullptr, nullptr, nullptr);
        }
        if (has_all_null_local_dict) {
            ZeroLocalDictNullPredKernel<<<GridBlocksFor(col.num_segs), kBlockThreads, 0, stream>>>(
                nv.d_segs, col.num_segs, d_epred);
        }
    }
    return HipFail(hipGetLastError()) ? TQEX_STRING_ERR_KERNEL_LAUNCH : TQEX_STRING_OK;
}

int32_t EvalLocalDictCountPred(const GpuVarcharNativeCompCol &col,
                               const LocalDictEligibility &elig, int32_t op_kind,
                               HostPreparedPattern &hp, uint64_t *h_count_out,
                               int32_t device_id) {
    if (col.total_rows == 0ULL || !elig.has_any_local_dict || col.total_local_entries == 0ULL) {
        *h_count_out = 0ULL;
        return TQEX_STRING_OK;
    }
    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    LocalDictPredPlan plan;
    BuildLocalDictPredPlan(col, op_kind, hp, plan);

    std::vector<SegTile> red_tiles;
    if (!elig.weights_dense) {
        for (uint32_t s = 0u; s < col.num_segs; ++s) {
            const auto &seg = col.h_segs[s];
            if (seg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT ||
                seg.valid_kind == TQEX_VALID_ALL_NULL) {
                continue;
            }
            for (uint32_t o = 0u; o < seg.num_entries; o += kSliceAggEntryTile) {
                red_tiles.push_back(
                    {s, o, std::min(kSliceAggEntryTile, seg.num_entries - o), 0u});
            }
        }
    }

    size_t need = kScratchAlign * 2u;
    if (!AddPatternScratch(need, hp) || !AddAligned(need, total_dict, 1u) ||
        (!plan.dict_swar_t.empty() && !AddAligned(need, plan.dict_swar_t.size(), sizeof(SegTile))) ||
        (!plan.dict_et.empty() && !AddAligned(need, plan.dict_et.size(), sizeof(SegTile))) ||
        (!red_tiles.empty() && !AddAligned(need, red_tiles.size(), sizeof(SegTile)))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TQEX_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_total = ba.Alloc<unsigned long long>(1u);
    uint8_t *d_epred = ba.Alloc<uint8_t>(total_dict);
    if (!d_total || !d_epred) return TQEX_STRING_ERR_DEVICE_ALLOC;

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_total, 0, sizeof(unsigned long long), stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    const NativeS1View nv = MakeNativeS1View(col);
    const int32_t prc = LaunchLocalDictPredEval(col, nv, op_kind, hp, plan,
                                                elig.has_all_null_local_dict, ba, stream, d_epred);
    if (prc != TQEX_STRING_OK) return prc;

    if (elig.weights_dense) {
        const uint32_t red_grid =
            std::max<uint32_t>(1u, std::min<uint32_t>(256u, GridBlocksFor((total_dict + 3u) >> 2u)));
        SumMatchingLocalDictWeightsKernel<<<red_grid, kBlockThreads, 0, stream>>>(
            d_epred, nv.d_local_weights, static_cast<uint64_t>(total_dict), d_total);
    } else if (!red_tiles.empty()) {
        SegTile *d_rt = ba.Alloc<SegTile>(red_tiles.size());
        if (!d_rt ||
            HipFail(hipMemcpyAsync(d_rt, red_tiles.data(), red_tiles.size() * sizeof(SegTile),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        SumMatchingLocalDictWeightsTiledKernel<<<TileGrid(red_tiles.size()), kBlockThreads, 0, stream>>>(
            nv, d_rt, static_cast<uint32_t>(red_tiles.size()), d_epred, d_total);
    }

    auto *h_total = reinterpret_cast<unsigned long long *>(sc.h_meta());
    *h_total = 0ULL;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_total, d_total, sizeof(unsigned long long), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    *h_count_out = static_cast<uint64_t>(*h_total);
    return TQEX_STRING_OK;
}

struct CompactMetaDev {
    unsigned long long num_groups;
    unsigned long long total_key_bytes;
    unsigned long long total_min_bytes;
    unsigned long long total_max_bytes;
    uint32_t has_null_group;
    uint32_t _pad;
};

constexpr uint32_t kAggSmemTileBytes = 8192u;
constexpr uint32_t kAggSmemCombSlots = 64u;
constexpr uint32_t kAggSmemCombMask = kAggSmemCombSlots - 1u;
constexpr uint32_t kAggSmemEmptySlot = 0xFFFFFFFFu;

struct AggSmemEmpty { uint32_t _unused; };
struct AggSmemSum { uint64_t sum[kAggSmemCombSlots]; };
struct AggSmemMinMax {
    uint64_t src[kAggSmemCombSlots];
    uint64_t pref0[kAggSmemCombSlots];
    uint64_t pref1[kAggSmemCombSlots];
    uint8_t dirty[kAggSmemCombSlots];
};

template <int SumLenMode, bool WantMin, bool WantMax>
__launch_bounds__(256)
__global__ void LocalDictSliceAggKernel(NativeS1View v, const SegTile *__restrict__ tiles,
                                        uint32_t num_tiles, int32_t xform_op_kind,
                                        SliceParamsDev sp_desc, uint8_t filter_neq_empty,
                                        const uint8_t *__restrict__ d_epred,
                                        uint64_t extra_all_null_rows, uint32_t ht_cap,
                                        uint64_t *__restrict__ d_ht_slice,
                                        uint64_t *__restrict__ d_ht_counts,
                                        uint64_t *__restrict__ d_ht_sum_len,
                                        uint64_t *__restrict__ d_ht_min_src,
                                        uint64_t *__restrict__ d_ht_min_pref,
                                        uint64_t *__restrict__ d_ht_max_src,
                                        uint64_t *__restrict__ d_ht_max_pref,
                                        uint32_t *__restrict__ d_overflow) {
    alignas(16) __shared__ uint8_t s_bytes[kAggSmemTileBytes + 32u];
    __shared__ uint32_t s_off[kBlockThreads + 1u];
    __shared__ uint64_t s_desc[kAggSmemCombSlots];
    __shared__ uint64_t s_k0[kAggSmemCombSlots];
    __shared__ uint64_t s_k1[kAggSmemCombSlots];
    __shared__ uint64_t s_cnt[kAggSmemCombSlots];
    __shared__ uint32_t s_gslot[kAggSmemCombSlots];
    __shared__ uint32_t s_stage_gslot[kAggSmemCombSlots];
    __shared__ uint32_t s_stop;
    __shared__ uint32_t s_abort;
    using SumSmemT = std::conditional_t<SumLenMode != 0, AggSmemSum, AggSmemEmpty>;
    using MinSmemT = std::conditional_t<WantMin, AggSmemMinMax, AggSmemEmpty>;
    using MaxSmemT = std::conditional_t<WantMax, AggSmemMinMax, AggSmemEmpty>;
    __shared__ SumSmemT s_sum_st;
    __shared__ MinSmemT s_min_st;
    __shared__ MaxSmemT s_max_st;

    const uint32_t tid = threadIdx.x;
    const uint32_t ht_mask = ht_cap - 1u;
    uint64_t loc_null_w = 0ULL;
    if (blockIdx.x == 0u && tid == 0u && extra_all_null_rows > 0ULL &&
        filter_neq_empty == 0u && d_epred == nullptr) {
        loc_null_w += extra_all_null_rows;
    }

    if (tid < kAggSmemCombSlots) {
        s_gslot[tid] = kAggSmemEmptySlot;
        s_stage_gslot[tid] = kAggSmemEmptySlot;
        s_cnt[tid] = 0ULL;
        if constexpr (SumLenMode != 0) s_sum_st.sum[tid] = 0ULL;
        if constexpr (WantMin) {
            s_min_st.src[tid] = kEmptySliceDesc;
            s_min_st.pref0[tid] = 0xFFFFFFFFFFFFFFFFULL;
            s_min_st.pref1[tid] = 0xFFFFFFFFFFFFFFFFULL;
            s_min_st.dirty[tid] = 0u;
        }
        if constexpr (WantMax) {
            s_max_st.src[tid] = kEmptySliceDesc;
            s_max_st.pref0[tid] = 0ULL;
            s_max_st.pref1[tid] = 0ULL;
            s_max_st.dirty[tid] = 0u;
        }
    }
    if (tid == 0u) s_abort = 0u;
    __syncthreads();

    auto sync_publish = [&](bool evict_cold) {
        if (tid < kAggSmemCombSlots) {
            if (evict_cold && s_gslot[tid] != kAggSmemEmptySlot && s_cnt[tid] == 0ULL) {
                s_gslot[tid] = kAggSmemEmptySlot;
            }
            const uint32_t st = s_stage_gslot[tid];
            if (st != kAggSmemEmptySlot) {
                s_gslot[tid] = st;
                s_stage_gslot[tid] = kAggSmemEmptySlot;
            }
            if constexpr (WantMin) {
                if (s_min_st.dirty[tid] != 0u) {
                    const uint64_t d = s_min_st.src[tid];
                    if (d != kEmptySliceDesc) {
                        const uint32_t ml = UnpackSliceLen(d);
                        const uint8_t *mp = (ml > 0u) ? (v.d_bytes + UnpackSliceOff(d)) : nullptr;
                        s_min_st.pref0[tid] = ReadBe64Prefix(mp, ml);
                        s_min_st.pref1[tid] =
                            (ml > 8u) ? ReadBe64Prefix(mp + 8u, ml - 8u) : 0ULL;
                    }
                    s_min_st.dirty[tid] = 0u;
                }
            }
            if constexpr (WantMax) {
                if (s_max_st.dirty[tid] != 0u) {
                    const uint64_t d = s_max_st.src[tid];
                    if (d != kEmptySliceDesc) {
                        const uint32_t xl = UnpackSliceLen(d);
                        const uint8_t *xp = (xl > 0u) ? (v.d_bytes + UnpackSliceOff(d)) : nullptr;
                        s_max_st.pref0[tid] = ReadBe64Prefix(xp, xl);
                        s_max_st.pref1[tid] =
                            (xl > 8u) ? ReadBe64Prefix(xp + 8u, xl - 8u) : 0ULL;
                    }
                    s_max_st.dirty[tid] = 0u;
                }
            }
        }
    };

    auto process_entry = [&](const uint8_t *src_ptr, uint32_t src_len, uint64_t src_abs_off,
                             uint32_t w) {
        uint32_t rel_off = 0u, key_len = 0u;
        if (src_len > 0u) {
            FlatTransformSlice(xform_op_kind, src_ptr, src_len, sp_desc, rel_off, key_len);
        }
        const uint64_t key_abs_off =
            (key_len > 0u) ? (src_abs_off + static_cast<uint64_t>(rel_off)) : 0ULL;
        const uint64_t key_desc = PackSliceDesc(key_abs_off, key_len);
        const uint8_t *key_ptr = (key_len > 0u) ? (src_ptr + rel_off) : nullptr;

        const uint64_t h = HashBytes64(key_ptr, key_len);
        uint64_t k0 = 0ULL, k1 = 0ULL;
        ReadKeyPrefix16(key_ptr, key_len, k0, k1);

        const uint32_t c = static_cast<uint32_t>(h) & kAggSmemCombMask;
        const uint32_t gs = s_gslot[c];
        bool smem_hit = false;
        uint32_t gslot = 0u;
        if (gs < ht_cap) {
            const uint64_t ex_desc = s_desc[c];
            if (UnpackSliceLen(ex_desc) == key_len && s_k0[c] == k0 && s_k1[c] == k1 &&
                (key_len <= 16u ||
                 BytesEqFast8(v.d_bytes + UnpackSliceOff(ex_desc) + 16u, key_ptr + 16u,
                              key_len - 16u))) {
                smem_hit = true;
                gslot = gs;
            }
        }

        if (smem_hit) {
            AtomicAddU64(&s_cnt[c], static_cast<uint64_t>(w));
            if constexpr (SumLenMode == 1) {
                const uint32_t ulen = (src_len > 0u) ? CountUtf8Swar(src_ptr, src_len) : 0u;
                const uint64_t add_len = static_cast<uint64_t>(ulen) * static_cast<uint64_t>(w);
                if (add_len > 0ULL) AtomicAddU64(&s_sum_st.sum[c], add_len);
            } else if constexpr (SumLenMode == 2) {
                const uint64_t add_len = static_cast<uint64_t>(src_len) * static_cast<uint64_t>(w);
                if (add_len > 0ULL) AtomicAddU64(&s_sum_st.sum[c], add_len);
            }
            if constexpr (WantMin || WantMax) {
                const uint64_t src_pref0 = ReadBe64Prefix(src_ptr, src_len);
                const uint64_t src_pref1 =
                    (src_len > 8u) ? ReadBe64Prefix(src_ptr + 8u, src_len - 8u) : 0ULL;
                const uint64_t src_desc = PackSliceDesc(src_abs_off, src_len);
                if constexpr (WantMin) {
                    const uint64_t sp0 = s_min_st.pref0[c];
                    if ((src_pref0 < sp0 ||
                         (src_pref0 == sp0 && src_pref1 <= s_min_st.pref1[c])) &&
                        src_pref0 <= ReadOnlyLoadU64(&d_ht_min_pref[gslot])) {
                        if (AtomicMinMaxSliceSmem<true>(&s_min_st.src[c], src_desc, src_pref0,
                                                        src_pref1, v.d_bytes, src_ptr, src_len)) {
                            s_min_st.dirty[c] = 1u;
                        }
                    }
                }
                if constexpr (WantMax) {
                    const uint64_t xp0 = s_max_st.pref0[c];
                    if ((src_pref0 > xp0 ||
                         (src_pref0 == xp0 && src_pref1 >= s_max_st.pref1[c])) &&
                        src_pref0 >= ReadOnlyLoadU64(&d_ht_max_pref[gslot])) {
                        if (AtomicMinMaxSliceSmem<false>(&s_max_st.src[c], src_desc, src_pref0,
                                                         src_pref1, v.d_bytes, src_ptr, src_len)) {
                            s_max_st.dirty[c] = 1u;
                        }
                    }
                }
            }
            return;
        }

        uint32_t slot = static_cast<uint32_t>(h) & ht_mask;
        bool found = false;
        constexpr uint32_t kMaxProbe = 256u;
        for (uint32_t probe = 0u; probe < kMaxProbe; ++probe) {
            uint64_t existing = AtomicLoadU64(&d_ht_slice[slot]);
            if (existing == kEmptySliceDesc) {
                const uint64_t prev =
                    AtomicCasU64(&d_ht_slice[slot], kEmptySliceDesc, key_desc);
                if (prev == kEmptySliceDesc) {
                    found = true;
                    break;
                }
                existing = prev;
            }
            if (existing == key_desc) {
                found = true;
                break;
            }
            if (UnpackSliceLen(existing) == key_len &&
                (key_len == 0u ||
                 BytesEqFast8(v.d_bytes + UnpackSliceOff(existing), key_ptr, key_len))) {
                found = true;
                break;
            }
            slot = (slot + 1u) & ht_mask;
        }
        if (!found) {
            atomicOr(d_overflow, 1u);
            return;
        }
        gslot = slot;
        if (gs == kAggSmemEmptySlot &&
            atomicCAS(&s_stage_gslot[c], kAggSmemEmptySlot, gslot) == kAggSmemEmptySlot) {
            s_desc[c] = key_desc;
            s_k0[c] = k0;
            s_k1[c] = k1;
        }
        AtomicAddU64(&d_ht_counts[gslot], static_cast<uint64_t>(w));
        if constexpr (SumLenMode == 1) {
            const uint32_t ulen = (src_len > 0u) ? CountUtf8Swar(src_ptr, src_len) : 0u;
            const uint64_t add_len = static_cast<uint64_t>(ulen) * static_cast<uint64_t>(w);
            if (add_len > 0ULL) AtomicAddU64(&d_ht_sum_len[gslot], add_len);
        } else if constexpr (SumLenMode == 2) {
            const uint64_t add_len = static_cast<uint64_t>(src_len) * static_cast<uint64_t>(w);
            if (add_len > 0ULL) AtomicAddU64(&d_ht_sum_len[gslot], add_len);
        }
        if constexpr (WantMin || WantMax) {
            const uint64_t src_pref0 = ReadBe64Prefix(src_ptr, src_len);
            const uint64_t src_pref1 =
                (src_len > 8u) ? ReadBe64Prefix(src_ptr + 8u, src_len - 8u) : 0ULL;
            const uint64_t src_desc = PackSliceDesc(src_abs_off, src_len);
            if constexpr (WantMin) {
                AtomicMinMaxSlice<true>(&d_ht_min_src[gslot], &d_ht_min_pref[gslot], src_desc,
                                        src_pref0, src_pref1, v.d_bytes, src_ptr, src_len);
            }
            if constexpr (WantMax) {
                AtomicMinMaxSlice<false>(&d_ht_max_src[gslot], &d_ht_max_pref[gslot], src_desc,
                                         src_pref0, src_pref1, v.d_bytes, src_ptr, src_len);
            }
        }
    };

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        if (tid == 0u) {
            s_abort = (*reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) ? 1u : 0u;
        }
        sync_publish(t != blockIdx.x);
        __syncthreads();
        if (s_abort != 0u) break;

        const SegTile tile = tiles[t];
        const auto seg = v.d_segs[tile.seg_idx];
        const uint32_t *idx = v.d_idx ? (v.d_idx + seg.idx_off) : nullptr;
        const uint8_t *seg_bytes = v.d_bytes ? (v.d_bytes + seg.bytes_off) : nullptr;
        const uint32_t eff_bytes_len = (idx && seg_bytes) ? seg.bytes_len : 0u;
        const uint32_t *weights = v.d_local_weights + seg.weights_off;
        const uint8_t *seg_epred = d_epred ? (d_epred + seg.weights_off) : nullptr;
        const bool seg_all_null = (seg.valid_kind == TQEX_VALID_ALL_NULL);

        if (seg_all_null) {
            if (filter_neq_empty == 0u && seg_epred == nullptr) {
                for (uint32_t k = tid; k < tile.count; k += kBlockThreads) {
                    loc_null_w += static_cast<uint64_t>(weights[tile.start + k]);
                }
            }
            continue;
        }

        for (uint32_t c_off = 0u; c_off < tile.count; c_off += kBlockThreads) {
            const uint32_t c0 = tile.start + c_off;
            const uint32_t batch =
                (tile.count - c_off > kBlockThreads) ? kBlockThreads : (tile.count - c_off);

            if (tid == 0u) s_off[0] = (eff_bytes_len > 0u && c0 > 0u) ? idx[c0 - 1u] : 0u;
            if (tid < batch) {
                const uint32_t code = c0 + tid;
                s_off[tid + 1u] =
                    (eff_bytes_len > 0u && code < seg.num_entries) ? idx[code] : eff_bytes_len;
            }
            __syncthreads();

            uint32_t sub_lo = 0u;
            if (c0 == 0u && batch > 0u) {
                if (tid == 0u && filter_neq_empty == 0u && seg_epred == nullptr) {
                    loc_null_w += static_cast<uint64_t>(weights[0]);
                }
                sub_lo = 1u;
            }

            while (sub_lo < batch) {
                const uint32_t off_lo = s_off[sub_lo];
                if (tid == 0u) {
                    s_stop = (off_lo <= eff_bytes_len) ? batch : sub_lo;
                    if (*reinterpret_cast<const volatile uint32_t *>(d_overflow) != 0u) {
                        s_abort = 1u;
                    }
                }
                sync_publish(false);
                __syncthreads();
                if (s_abort != 0u) break;

                if (tid >= sub_lo && tid < batch) {
                    const uint32_t prev_o = s_off[tid];
                    const uint32_t next_o = s_off[tid + 1u];
                    const uint32_t code = c0 + tid;
                    const bool ok = (code < seg.num_entries) && (next_o >= prev_o) &&
                                    (next_o <= eff_bytes_len) && (next_o >= off_lo) &&
                                    ((next_o - off_lo) <= kAggSmemTileBytes);
                    if (!ok) atomicMin(&s_stop, tid);
                }
                __syncthreads();
                const uint32_t sub_hi = s_stop;

                bool has_item = false;
                const uint8_t *item_ptr = nullptr;
                uint32_t item_len = 0u;
                uint32_t item_w = 0u;
                uint64_t item_abs_off = 0ULL;
                uint32_t next_sub_lo = sub_hi;

                if (sub_hi <= sub_lo) {
                    next_sub_lo = sub_lo + 1u;
                    if (tid == 0u) {
                        const uint32_t code = c0 + sub_lo;
                        const uint32_t w = weights[code];
                        if (w > 0u) {
                            if (code == 0u || code >= seg.num_entries) {
                                if (filter_neq_empty == 0u && seg_epred == nullptr) {
                                    loc_null_w += static_cast<uint64_t>(w);
                                }
                            } else if (seg_epred == nullptr || seg_epred[code] != 0u) {
                                const auto sp = VarcharNativeReadLocalDictEntry(
                                    code, seg.num_entries, seg.empty_code, eff_bytes_len, idx,
                                    seg_bytes);
                                if (sp.is_null) {
                                    if (filter_neq_empty == 0u && seg_epred == nullptr) {
                                        loc_null_w += static_cast<uint64_t>(w);
                                    }
                                } else if (!(filter_neq_empty != 0u && sp.len == 0u)) {
                                    if (sp.len > kMaxSliceLen || (sp.len > 0u && !sp.ptr)) {
                                        atomicOr(d_overflow, 2u);
                                    } else {
                                        has_item = true;
                                        item_ptr = sp.ptr;
                                        item_len = sp.len;
                                        item_w = w;
                                        item_abs_off =
                                            (sp.len > 0u)
                                                ? static_cast<uint64_t>(sp.ptr - v.d_bytes)
                                                : 0ULL;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    const uint32_t off_hi = s_off[sub_hi];
                    const uint32_t span_bytes = off_hi - off_lo;
                    uint32_t pad = 0u;
                    if (span_bytes > 0u) {
                        const uint8_t *base_ptr = seg_bytes + (eff_bytes_len - off_hi);
                        pad = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(base_ptr) & 15u);
                        const uint32_t lead_raw = (16u - pad) & 15u;
                        const uint32_t lead = (lead_raw < span_bytes) ? lead_raw : span_bytes;
                        if (tid < lead) {
                            s_bytes[pad + tid] = base_ptr[tid];
                        }
                        const uint32_t rem_bytes = span_bytes - lead;
                        const uint32_t n16 = rem_bytes >> 4u;
                        const uint4 *src16 = reinterpret_cast<const uint4 *>(base_ptr + lead);
                        uint4 *dst16 = reinterpret_cast<uint4 *>(s_bytes + pad + lead);
                        for (uint32_t wi = tid; wi < n16; wi += kBlockThreads) {
                            dst16[wi] = src16[wi];
                        }
                        const uint32_t tail_off = lead + (n16 << 4u);
                        const uint32_t tail_len = span_bytes - tail_off;
                        if (tid < tail_len) {
                            s_bytes[pad + tail_off + tid] = base_ptr[tail_off + tid];
                        }
                    }
                    __syncthreads();

                    const uint32_t k = sub_lo + tid;
                    if (k < sub_hi) {
                        const uint32_t code = c0 + k;
                        const uint32_t w = weights[code];
                        if (w > 0u && (seg_epred == nullptr || seg_epred[code] != 0u)) {
                            uint32_t src_len = 0u;
                            const uint8_t *src_ptr = nullptr;
                            uint64_t src_abs_off = 0ULL;
                            if (code != seg.empty_code) {
                                const uint32_t prev_o = s_off[k];
                                const uint32_t end_o = s_off[k + 1u];
                                src_len = end_o - prev_o;
                                if (src_len > 0u) {
                                    src_ptr = s_bytes + pad + (off_hi - end_o);
                                    src_abs_off =
                                        seg.bytes_off +
                                        static_cast<uint64_t>(eff_bytes_len - end_o);
                                }
                            }
                            if (!(filter_neq_empty != 0u && src_len == 0u)) {
                                has_item = true;
                                item_ptr = src_ptr;
                                item_len = src_len;
                                item_w = w;
                                item_abs_off = src_abs_off;
                            }
                        }
                    }
                }

                if (has_item) {
                    process_entry(item_ptr, item_len, item_abs_off, item_w);
                }
                __syncthreads();
                sub_lo = next_sub_lo;
            }
            if (s_abort != 0u) break;
        }
        if (s_abort != 0u) break;
    }

    __syncthreads();
    if (s_abort == 0u) {
        if (tid < kAggSmemCombSlots) {
            const uint32_t gs = s_gslot[tid];
            const uint64_t cnt = s_cnt[tid];
            if (gs < ht_cap && cnt > 0ULL) {
                AtomicAddU64(&d_ht_counts[gs], cnt);
                if constexpr (SumLenMode != 0) {
                    const uint64_t sl = s_sum_st.sum[tid];
                    if (sl > 0ULL) AtomicAddU64(&d_ht_sum_len[gs], sl);
                }
                if constexpr (WantMin) {
                    const uint64_t md = s_min_st.src[tid];
                    if (md != kEmptySliceDesc) {
                        const uint32_t ml = UnpackSliceLen(md);
                        const uint8_t *mp = (ml > 0u) ? (v.d_bytes + UnpackSliceOff(md)) : nullptr;
                        const uint64_t p0 = ReadBe64Prefix(mp, ml);
                        const uint64_t p1 = (ml > 8u) ? ReadBe64Prefix(mp + 8u, ml - 8u) : 0ULL;
                        AtomicMinMaxSlice<true>(&d_ht_min_src[gs], &d_ht_min_pref[gs], md, p0, p1,
                                                v.d_bytes, mp, ml);
                    }
                }
                if constexpr (WantMax) {
                    const uint64_t xd = s_max_st.src[tid];
                    if (xd != kEmptySliceDesc) {
                        const uint32_t xl = UnpackSliceLen(xd);
                        const uint8_t *xp = (xl > 0u) ? (v.d_bytes + UnpackSliceOff(xd)) : nullptr;
                        const uint64_t p0 = ReadBe64Prefix(xp, xl);
                        const uint64_t p1 = (xl > 8u) ? ReadBe64Prefix(xp + 8u, xl - 8u) : 0ULL;
                        AtomicMinMaxSlice<false>(&d_ht_max_src[gs], &d_ht_max_pref[gs], xd, p0, p1,
                                                 v.d_bytes, xp, xl);
                    }
                }
            }
        }
        auto *s_null_acc = reinterpret_cast<uint64_t *>(s_bytes);
        BlockAccumBytes(s_null_acc, loc_null_w,
                        reinterpret_cast<unsigned long long *>(&d_ht_counts[ht_cap]));
    }
}

__launch_bounds__(256)
__global__ void CompactSurvivingSlotsKernel(uint32_t ht_cap, uint64_t min_group_count,
                                            const uint32_t *__restrict__ d_overflow,
                                            const uint64_t *__restrict__ d_ht_counts,
                                            const uint64_t *__restrict__ d_ht_slice,
                                            const uint64_t *__restrict__ d_ht_min_src,
                                            const uint64_t *__restrict__ d_ht_max_src,
                                            uint32_t *__restrict__ d_surv_slots,
                                            CompactMetaDev *__restrict__ d_meta) {
    if (*d_overflow != 0u) return;
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_base;
    __shared__ uint64_t s_acc[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const uint64_t total_slots = static_cast<uint64_t>(ht_cap) + 1ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;

    uint64_t loc_key_bytes = 0ULL;
    uint64_t loc_min_bytes = 0ULL;
    uint64_t loc_max_bytes = 0ULL;
    uint32_t loc_has_null = 0u;

    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < total_slots;
         base += stride) {
        const uint64_t s = base + tid;
        uint32_t keep = 0u;
        if (s < total_slots) {
            const uint64_t cnt = d_ht_counts[s];
            if (cnt > 0ULL && cnt >= min_group_count) keep = 1u;
        }
        if (!__syncthreads_or(keep != 0u)) continue;

        s_scan[tid] = keep;
        __syncthreads();
        for (uint32_t off = 1u; off < kBlockThreads; off <<= 1u) {
            const uint32_t add = (tid >= off) ? s_scan[tid - off] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const uint32_t block_cnt = s_scan[kBlockThreads - 1u];
        if (tid == 0u) {
            s_base = static_cast<uint32_t>(
                atomicAdd(&d_meta->num_groups, static_cast<unsigned long long>(block_cnt)));
        }
        __syncthreads();
        if (keep != 0u) {
            const uint32_t out_idx = s_base + (s_scan[tid] - 1u);
            d_surv_slots[out_idx] = static_cast<uint32_t>(s);
            if (s == static_cast<uint64_t>(ht_cap)) {
                loc_has_null = 1u;
            } else {
                const uint64_t kdesc = d_ht_slice[s];
                if (kdesc != kEmptySliceDesc) {
                    loc_key_bytes += static_cast<uint64_t>(UnpackSliceLen(kdesc));
                }
                if (d_ht_min_src) {
                    const uint64_t mdesc = d_ht_min_src[s];
                    if (mdesc != kEmptySliceDesc) {
                        loc_min_bytes += static_cast<uint64_t>(UnpackSliceLen(mdesc));
                    }
                }
                if (d_ht_max_src) {
                    const uint64_t xdesc = d_ht_max_src[s];
                    if (xdesc != kEmptySliceDesc) {
                        loc_max_bytes += static_cast<uint64_t>(UnpackSliceLen(xdesc));
                    }
                }
            }
        }
        __syncthreads();
    }

    BlockAccumBytes(s_acc, loc_key_bytes, &d_meta->total_key_bytes);
    if (d_ht_min_src) {
        __syncthreads();
        BlockAccumBytes(s_acc, loc_min_bytes, &d_meta->total_min_bytes);
    }
    if (d_ht_max_src) {
        __syncthreads();
        BlockAccumBytes(s_acc, loc_max_bytes, &d_meta->total_max_bytes);
    }
    if (loc_has_null != 0u) {
        atomicOr(&d_meta->has_null_group, 1u);
    }
}

__launch_bounds__(256)
__global__ void GatherGroupMetaKernel(const uint32_t *__restrict__ d_surv_slots, uint64_t num_groups,
                                      uint32_t ht_cap, const uint64_t *__restrict__ d_ht_counts,
                                      const uint64_t *__restrict__ d_ht_sum_len,
                                      const uint64_t *__restrict__ d_ht_slice,
                                      const uint64_t *__restrict__ d_ht_min_src,
                                      const uint64_t *__restrict__ d_ht_max_src,
                                      uint64_t *__restrict__ d_out_counts,
                                      uint64_t *__restrict__ d_out_sum_len,
                                      uint32_t *__restrict__ d_key_lens,
                                      uint32_t *__restrict__ d_min_lens,
                                      uint32_t *__restrict__ d_max_lens) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         g < num_groups; g += stride) {
        const uint32_t s = d_surv_slots[g];
        d_out_counts[g] = d_ht_counts[s];
        if (d_out_sum_len) d_out_sum_len[g] = d_ht_sum_len[s];
        if (s < ht_cap) {
            const uint64_t kdesc = d_ht_slice[s];
            d_key_lens[g] = (kdesc != kEmptySliceDesc) ? UnpackSliceLen(kdesc) : 0u;
        } else {
            d_key_lens[g] = 0u;
        }
        if (d_min_lens) {
            const uint64_t mdesc = d_ht_min_src[s];
            d_min_lens[g] = (mdesc != kEmptySliceDesc) ? UnpackSliceLen(mdesc) : 0u;
        }
        if (d_max_lens) {
            const uint64_t xdesc = d_ht_max_src[s];
            d_max_lens[g] = (xdesc != kEmptySliceDesc) ? UnpackSliceLen(xdesc) : 0u;
        }
    }
}

__launch_bounds__(256)
__global__ void PackGroupValidBitsKernel(const uint32_t *__restrict__ d_surv_slots,
                                         uint64_t num_groups, uint32_t ht_cap,
                                         const uint64_t *__restrict__ d_ht_min_src,
                                         const uint64_t *__restrict__ d_ht_max_src,
                                         uint64_t *__restrict__ out_key_valid,
                                         uint64_t *__restrict__ out_min_valid,
                                         uint64_t *__restrict__ out_max_valid) {
    const uint64_t num_words = (num_groups + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         w < num_words; w += stride) {
        const uint64_t base = w << 6u;
        const uint64_t lim = (num_groups - base < 64ULL) ? (num_groups - base) : 64ULL;
        uint64_t kw = 0ULL, mw = 0ULL, xw = 0ULL;
        for (uint64_t b = 0u; b < lim; ++b) {
            const uint32_t s = d_surv_slots[base + b];
            const uint64_t bit = 1ULL << b;
            if (s < ht_cap) kw |= bit;
            if (out_min_valid && d_ht_min_src[s] != kEmptySliceDesc) mw |= bit;
            if (out_max_valid && d_ht_max_src[s] != kEmptySliceDesc) xw |= bit;
        }
        out_key_valid[w] = kw;
        if (out_min_valid) out_min_valid[w] = mw;
        if (out_max_valid) out_max_valid[w] = xw;
    }
}

__launch_bounds__(256)
__global__ void CopyGroupSlicesKernel(const uint8_t *__restrict__ v_d_bytes,
                                      const uint32_t *__restrict__ d_surv_slots,
                                      uint64_t num_groups, uint32_t ht_cap, uint8_t check_key_slot,
                                      const uint64_t *__restrict__ d_ht_desc,
                                      uint32_t *__restrict__ dst_offsets,
                                      uint32_t total_bytes, uint8_t *__restrict__ dst_chars) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        dst_offsets[num_groups] = total_bytes;
    }
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         g < num_groups; g += stride) {
        const uint32_t s = d_surv_slots[g];
        if (check_key_slot != 0u && s >= ht_cap) continue;
        const uint64_t desc = d_ht_desc[s];
        if (desc == kEmptySliceDesc) continue;
        const uint32_t len = UnpackSliceLen(desc);
        if (len == 0u) continue;
        const uint8_t *sp = v_d_bytes + UnpackSliceOff(desc);
        uint8_t *dp = dst_chars + dst_offsets[g];
        CopyBytesBulk(dp, sp, len, v_d_bytes);
    }
}

int32_t MaterializeSingleNullGroup(uint64_t null_count, bool want_sum_len, bool want_min,
                                   bool want_max, uint64_t *h_out_num_groups,
                                   TqexTcrColumnView *out_key_col, uint64_t **d_out_counts_u64,
                                   uint64_t **d_out_sum_len_u64_or_null,
                                   TqexTcrColumnView *out_min_col_or_null,
                                   TqexTcrColumnView *out_max_col_or_null, int32_t device_id) {
    ScopedTcrBuf b_key_off(device_id), b_key_len(device_id), b_key_val(device_id);
    ScopedTcrBuf b_cnt(device_id), b_sum(device_id);
    ScopedTcrBuf b_min_off(device_id), b_min_len(device_id), b_min_val(device_id);
    ScopedTcrBuf b_max_off(device_id), b_max_len(device_id), b_max_val(device_id);

    if (!b_key_off.Alloc(2u * sizeof(uint32_t)) || !b_key_len.Alloc(sizeof(uint32_t)) ||
        !b_key_val.Alloc(sizeof(uint64_t)) || !b_cnt.Alloc(sizeof(uint64_t)) ||
        (want_sum_len && !b_sum.Alloc(sizeof(uint64_t))) ||
        (want_min && (!b_min_off.Alloc(2u * sizeof(uint32_t)) || !b_min_len.Alloc(sizeof(uint32_t)) ||
                      !b_min_val.Alloc(sizeof(uint64_t)))) ||
        (want_max && (!b_max_off.Alloc(2u * sizeof(uint32_t)) || !b_max_len.Alloc(sizeof(uint32_t)) ||
                      !b_max_val.Alloc(sizeof(uint64_t))))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    guard.dirty = true;
    auto *h_cnt = reinterpret_cast<uint64_t *>(sc.h_meta());
    *h_cnt = null_count;
    if (HipFail(hipMemsetAsync(b_key_off.ptr, 0, 2u * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(b_key_len.ptr, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(b_key_val.ptr, 0, sizeof(uint64_t), stream)) ||
        HipFail(hipMemcpyAsync(b_cnt.ptr, h_cnt, sizeof(uint64_t), hipMemcpyHostToDevice, stream)) ||
        (want_sum_len && HipFail(hipMemsetAsync(b_sum.ptr, 0, sizeof(uint64_t), stream))) ||
        (want_min && (HipFail(hipMemsetAsync(b_min_off.ptr, 0, 2u * sizeof(uint32_t), stream)) ||
                      HipFail(hipMemsetAsync(b_min_len.ptr, 0, sizeof(uint32_t), stream)) ||
                      HipFail(hipMemsetAsync(b_min_val.ptr, 0, sizeof(uint64_t), stream)))) ||
        (want_max && (HipFail(hipMemsetAsync(b_max_off.ptr, 0, 2u * sizeof(uint32_t), stream)) ||
                      HipFail(hipMemsetAsync(b_max_len.ptr, 0, sizeof(uint32_t), stream)) ||
                      HipFail(hipMemsetAsync(b_max_val.ptr, 0, sizeof(uint64_t), stream)))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    out_key_col->data = nullptr;
    out_key_col->offsets = static_cast<uint32_t *>(b_key_off.Release());
    out_key_col->lengths = static_cast<uint32_t *>(b_key_len.Release());
    out_key_col->valid_bits = static_cast<uint64_t *>(b_key_val.Release());
    out_key_col->row_count = 1ULL;
    out_key_col->byte_count = 0ULL;
    out_key_col->dtype = TQEX_TCR_VARCHAR;
    out_key_col->storage_kind = TQEX_TCR_STORAGE_FLAT;
    out_key_col->has_nulls = 1u;
    *d_out_counts_u64 = static_cast<uint64_t *>(b_cnt.Release());
    if (want_sum_len) *d_out_sum_len_u64_or_null = static_cast<uint64_t *>(b_sum.Release());
    if (want_min) {
        out_min_col_or_null->data = nullptr;
        out_min_col_or_null->offsets = static_cast<uint32_t *>(b_min_off.Release());
        out_min_col_or_null->lengths = static_cast<uint32_t *>(b_min_len.Release());
        out_min_col_or_null->valid_bits = static_cast<uint64_t *>(b_min_val.Release());
        out_min_col_or_null->row_count = 1ULL;
        out_min_col_or_null->byte_count = 0ULL;
        out_min_col_or_null->dtype = TQEX_TCR_VARCHAR;
        out_min_col_or_null->storage_kind = TQEX_TCR_STORAGE_FLAT;
        out_min_col_or_null->has_nulls = 1u;
    }
    if (want_max) {
        out_max_col_or_null->data = nullptr;
        out_max_col_or_null->offsets = static_cast<uint32_t *>(b_max_off.Release());
        out_max_col_or_null->lengths = static_cast<uint32_t *>(b_max_len.Release());
        out_max_col_or_null->valid_bits = static_cast<uint64_t *>(b_max_val.Release());
        out_max_col_or_null->row_count = 1ULL;
        out_max_col_or_null->byte_count = 0ULL;
        out_max_col_or_null->dtype = TQEX_TCR_VARCHAR;
        out_max_col_or_null->storage_kind = TQEX_TCR_STORAGE_FLAT;
        out_max_col_or_null->has_nulls = 1u;
    }
    *h_out_num_groups = 1ULL;
    return TQEX_STRING_OK;
}

int32_t EvalLocalDictSliceGroupAgg(const GpuVarcharNativeCompCol &col,
                                   const LocalDictEligibility &elig,
                                   const TqexLocalDictSliceAggSpec *spec,
                                   const SliceParamsDev &sp_desc, bool has_pred,
                                   HostPreparedPattern &hp, uint64_t *h_out_num_groups,
                                   TqexTcrColumnView *out_key_col, uint64_t **d_out_counts_u64,
                                   uint64_t **d_out_sum_len_u64_or_null,
                                   TqexTcrColumnView *out_min_col_or_null,
                                   TqexTcrColumnView *out_max_col_or_null, int32_t device_id) {
    if (col.bytes_len > kSliceOffMask) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if (col.total_rows == 0ULL) return TQEX_STRING_OK;

    const bool want_sum_utf8 = ((spec->agg_flags & TQEX_LD_AGG_FLAG_SUM_LEN_UTF8) != 0u) &&
                               (d_out_sum_len_u64_or_null != nullptr);
    const bool want_sum_bytes = ((spec->agg_flags & TQEX_LD_AGG_FLAG_SUM_LEN_BYTES) != 0u) &&
                                (d_out_sum_len_u64_or_null != nullptr);
    const int sum_len_mode = want_sum_utf8 ? 1 : (want_sum_bytes ? 2 : 0);
    const bool want_sum_len = (sum_len_mode != 0);
    const bool want_min =
        ((spec->agg_flags & TQEX_LD_AGG_FLAG_MIN_SRC) != 0u) && (out_min_col_or_null != nullptr);
    const bool want_max =
        ((spec->agg_flags & TQEX_LD_AGG_FLAG_MAX_SRC) != 0u) && (out_max_col_or_null != nullptr);
    const bool filter_neq_empty = ((spec->agg_flags & TQEX_LD_AGG_FLAG_FILTER_NEQ_EMPTY) != 0u);

    if (!elig.has_any_local_dict || col.total_local_entries == 0ULL) {
        if (!filter_neq_empty && !has_pred && elig.extra_all_null_rows > 0ULL &&
            elig.extra_all_null_rows >= spec->min_group_count) {
            return MaterializeSingleNullGroup(elig.extra_all_null_rows, want_sum_len, want_min,
                                              want_max, h_out_num_groups, out_key_col,
                                              d_out_counts_u64, d_out_sum_len_u64_or_null,
                                              out_min_col_or_null, out_max_col_or_null, device_id);
        }
        return TQEX_STRING_OK;
    }

    const size_t total_dict = static_cast<size_t>(col.total_local_entries);
    std::vector<SegTile> agg_tiles;
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &seg = col.h_segs[s];
        if (seg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT) continue;
        for (uint32_t o = 0u; o < seg.num_entries; o += kSliceAggEntryTile) {
            agg_tiles.push_back({s, o, std::min(kSliceAggEntryTile, seg.num_entries - o), 0u});
        }
    }
    if (agg_tiles.empty()) {
        if (!filter_neq_empty && !has_pred && elig.extra_all_null_rows > 0ULL &&
            elig.extra_all_null_rows >= spec->min_group_count) {
            return MaterializeSingleNullGroup(elig.extra_all_null_rows, want_sum_len, want_min,
                                              want_max, h_out_num_groups, out_key_col,
                                              d_out_counts_u64, d_out_sum_len_u64_or_null,
                                              out_min_col_or_null, out_max_col_or_null, device_id);
        }
        return TQEX_STRING_OK;
    }

    LocalDictPredPlan pred_plan;
    if (has_pred) {
        BuildLocalDictPredPlan(col, spec->pred_op_kind, hp, pred_plan);
    }

    const uint64_t doubled = (col.total_local_entries >= 4194304ULL)
                                 ? 8388608ULL
                                 : (col.total_local_entries * 2ULL);
    const uint32_t ht_cap = NextPow2U32(std::max<uint64_t>(4096ULL, doubled));
    const size_t ht_slots_plus1 = static_cast<size_t>(ht_cap) + 1u;
    const bool alias_surv_from_pref = want_min || want_max;

    size_t ht_need = kScratchAlign * 2u;
    if (!AddAligned(ht_need, static_cast<size_t>(ht_cap), sizeof(uint64_t)) ||
        !AddAligned(ht_need, ht_slots_plus1, sizeof(uint64_t)) ||
        (want_sum_len && !AddAligned(ht_need, ht_slots_plus1, sizeof(uint64_t))) ||
        (want_min && (!AddAligned(ht_need, ht_slots_plus1, sizeof(uint64_t)) ||
                      !AddAligned(ht_need, ht_slots_plus1, sizeof(uint64_t)))) ||
        (want_max && (!AddAligned(ht_need, ht_slots_plus1, sizeof(uint64_t)) ||
                      !AddAligned(ht_need, ht_slots_plus1, sizeof(uint64_t)))) ||
        (!alias_surv_from_pref && !AddAligned(ht_need, ht_slots_plus1, sizeof(uint32_t))) ||
        !AddAligned(ht_need, agg_tiles.size(), sizeof(SegTile)) ||
        (has_pred &&
         (!AddPatternScratch(ht_need, hp) || !AddAligned(ht_need, total_dict, 1u) ||
          (!pred_plan.dict_swar_t.empty() &&
           !AddAligned(ht_need, pred_plan.dict_swar_t.size(), sizeof(SegTile))) ||
          (!pred_plan.dict_et.empty() &&
           !AddAligned(ht_need, pred_plan.dict_et.size(), sizeof(SegTile)))))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    // Allocate hash table scratch from TcrPool (hot slab reuse, zero WDDM spill)
    // BEFORE acquiring ExecContextSlot / StreamSyncGuard so LIFO destruction syncs stream first.
    ScopedTcrBuf ht_scratch(device_id);
    if (!ht_scratch.Alloc(static_cast<uint64_t>(ht_need))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    // Output buffers declared BEFORE StreamSyncGuard so error paths sync before freeing.
    ScopedTcrBuf b_key_off(device_id), b_key_len(device_id), b_key_data(device_id),
        b_key_val(device_id);
    ScopedTcrBuf b_counts(device_id), b_sum_len(device_id);
    ScopedTcrBuf b_min_off(device_id), b_min_len(device_id), b_min_data(device_id),
        b_min_val(device_id);
    ScopedTcrBuf b_max_off(device_id), b_max_len(device_id), b_max_data(device_id),
        b_max_val(device_id);
    ScopedTcrBuf b_scan_tmp(device_id);

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TQEX_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(static_cast<uint8_t *>(ht_scratch.ptr), ht_need);
    uint32_t *d_overflow = ba.Alloc<uint32_t>(1u);
    auto *d_meta = ba.Alloc<CompactMetaDev>(1u);
    uint64_t *d_ht_slice = ba.Alloc<uint64_t>(static_cast<size_t>(ht_cap));
    uint64_t *d_ht_counts = ba.Alloc<uint64_t>(ht_slots_plus1);
    uint64_t *d_ht_sum_len = want_sum_len ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
    uint64_t *d_ht_min_src = want_min ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
    uint64_t *d_ht_min_pref = want_min ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
    uint64_t *d_ht_max_src = want_max ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
    uint64_t *d_ht_max_pref = want_max ? ba.Alloc<uint64_t>(ht_slots_plus1) : nullptr;
    uint32_t *d_surv_slots =
        alias_surv_from_pref
            ? reinterpret_cast<uint32_t *>(d_ht_min_pref ? d_ht_min_pref : d_ht_max_pref)
            : ba.Alloc<uint32_t>(ht_slots_plus1);
    SegTile *d_agg_tiles = ba.Alloc<SegTile>(agg_tiles.size());
    uint8_t *d_epred = has_pred ? ba.Alloc<uint8_t>(total_dict) : nullptr;
    if (!d_overflow || !d_meta || !d_ht_slice || !d_ht_counts || !d_surv_slots || !d_agg_tiles ||
        (want_sum_len && !d_ht_sum_len) || (want_min && (!d_ht_min_src || !d_ht_min_pref)) ||
        (want_max && (!d_ht_max_src || !d_ht_max_pref)) || (has_pred && !d_epred)) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    const size_t ht_bytes = static_cast<size_t>(ht_cap) * sizeof(uint64_t);
    const size_t ht_p1_bytes = ht_slots_plus1 * sizeof(uint64_t);
    if (HipFail(hipMemsetAsync(d_overflow, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_meta, 0, sizeof(CompactMetaDev), stream)) ||
        HipFail(hipMemsetAsync(d_ht_slice, 0xFF, ht_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_ht_counts, 0, ht_p1_bytes, stream)) ||
        (want_sum_len && HipFail(hipMemsetAsync(d_ht_sum_len, 0, ht_p1_bytes, stream))) ||
        (want_min && (HipFail(hipMemsetAsync(d_ht_min_src, 0xFF, ht_p1_bytes, stream)) ||
                      HipFail(hipMemsetAsync(d_ht_min_pref, 0xFF, ht_p1_bytes, stream)))) ||
        (want_max && (HipFail(hipMemsetAsync(d_ht_max_src, 0xFF, ht_p1_bytes, stream)) ||
                      HipFail(hipMemsetAsync(d_ht_max_pref, 0, ht_p1_bytes, stream)))) ||
        HipFail(hipMemcpyAsync(d_agg_tiles, agg_tiles.data(), agg_tiles.size() * sizeof(SegTile),
                               hipMemcpyHostToDevice, stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }

    const NativeS1View nv = MakeNativeS1View(col);
    if (has_pred) {
        const int32_t prc = LaunchLocalDictPredEval(
            col, nv, spec->pred_op_kind, hp, pred_plan, elig.has_all_null_local_dict, ba, stream,
            d_epred);
        if (prc != TQEX_STRING_OK) return prc;
    }

    const uint32_t agg_grid = std::min<uint32_t>(TileGrid(agg_tiles.size()), 2048u);
    auto launch_agg = [&](auto sum_tag, auto min_tag, auto max_tag) {
        constexpr int kSumMode = decltype(sum_tag)::value;
        constexpr bool kMin = decltype(min_tag)::value;
        constexpr bool kMax = decltype(max_tag)::value;
        LocalDictSliceAggKernel<kSumMode, kMin, kMax>
            <<<agg_grid, kBlockThreads, 0, stream>>>(
                nv, d_agg_tiles, static_cast<uint32_t>(agg_tiles.size()), spec->xform_op_kind,
                sp_desc, filter_neq_empty ? 1u : 0u, d_epred, elig.extra_all_null_rows, ht_cap,
                d_ht_slice, d_ht_counts, d_ht_sum_len, d_ht_min_src, d_ht_min_pref, d_ht_max_src,
                d_ht_max_pref, d_overflow);
    };
    auto dispatch_mm = [&](auto sum_tag) {
        if (want_min) {
            if (want_max) launch_agg(sum_tag, std::true_type{}, std::true_type{});
            else launch_agg(sum_tag, std::true_type{}, std::false_type{});
        } else {
            if (want_max) launch_agg(sum_tag, std::false_type{}, std::true_type{});
            else launch_agg(sum_tag, std::false_type{}, std::false_type{});
        }
    };
    if (sum_len_mode == 1) dispatch_mm(std::integral_constant<int, 1>{});
    else if (sum_len_mode == 2) dispatch_mm(std::integral_constant<int, 2>{});
    else dispatch_mm(std::integral_constant<int, 0>{});

    const uint32_t cmp_grid =
        std::max<uint32_t>(1u, std::min<uint32_t>(512u, GridBlocksFor(ht_slots_plus1)));
    CompactSurvivingSlotsKernel<<<cmp_grid, kBlockThreads, 0, stream>>>(
        ht_cap, spec->min_group_count, d_overflow, d_ht_counts, d_ht_slice, d_ht_min_src,
        d_ht_max_src, d_surv_slots, d_meta);

    struct HostCompactOut {
        uint32_t overflow;
        uint32_t _pad;
        CompactMetaDev meta;
    };
    auto *h_out = reinterpret_cast<HostCompactOut *>(sc.h_meta());
    *h_out = HostCompactOut{};
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(&h_out->overflow, d_overflow, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_out->meta, d_meta, sizeof(CompactMetaDev), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    if ((h_out->overflow & 1u) != 0u) return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    if ((h_out->overflow & 2u) != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;

    const uint64_t G = static_cast<uint64_t>(h_out->meta.num_groups);
    if (G == 0ULL) return TQEX_STRING_OK;

    const uint64_t total_key_bytes = static_cast<uint64_t>(h_out->meta.total_key_bytes);
    const uint64_t total_min_bytes =
        want_min ? static_cast<uint64_t>(h_out->meta.total_min_bytes) : 0ULL;
    const uint64_t total_max_bytes =
        want_max ? static_cast<uint64_t>(h_out->meta.total_max_bytes) : 0ULL;
    if (total_key_bytes > kMaxU32 || total_min_bytes > kMaxU32 || total_max_bytes > kMaxU32) {
        return TQEX_STRING_ERR_BUFFER_TOO_SMALL;
    }
    const bool has_null_group = (h_out->meta.has_null_group != 0u);
    const uint64_t valid_bytes = has_null_group ? (((G + 63ULL) >> 6u) * sizeof(uint64_t)) : 0ULL;

    const bool need_scan = (total_key_bytes > 0ULL || total_min_bytes > 0ULL || total_max_bytes > 0ULL);
    size_t scan_temp = 0u;
    if (need_scan) {
        if (HipFail(tqex_tcr_prim::ExclusiveSum(nullptr, scan_temp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr),
                                                static_cast<size_t>(G), nullptr))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
    }
    const size_t scan_alloc = need_scan ? AlignUp(scan_temp == 0u ? kScratchAlign : scan_temp) : 0u;

    if (!b_key_off.Alloc((G + 1ULL) * sizeof(uint32_t)) ||
        !b_key_len.Alloc(G * sizeof(uint32_t)) ||
        (total_key_bytes > 0ULL && !b_key_data.Alloc(total_key_bytes)) ||
        (has_null_group && !b_key_val.Alloc(valid_bytes)) ||
        !b_counts.Alloc(G * sizeof(uint64_t)) ||
        (want_sum_len && !b_sum_len.Alloc(G * sizeof(uint64_t))) ||
        (want_min && (!b_min_off.Alloc((G + 1ULL) * sizeof(uint32_t)) ||
                      !b_min_len.Alloc(G * sizeof(uint32_t)) ||
                      (total_min_bytes > 0ULL && !b_min_data.Alloc(total_min_bytes)) ||
                      (has_null_group && !b_min_val.Alloc(valid_bytes)))) ||
        (want_max && (!b_max_off.Alloc((G + 1ULL) * sizeof(uint32_t)) ||
                      !b_max_len.Alloc(G * sizeof(uint32_t)) ||
                      (total_max_bytes > 0ULL && !b_max_data.Alloc(total_max_bytes)) ||
                      (has_null_group && !b_max_val.Alloc(valid_bytes)))) ||
        (scan_alloc > 0u && !b_scan_tmp.Alloc(static_cast<uint64_t>(scan_alloc)))) {
        return TQEX_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    const uint32_t g_grid = GridBlocksFor(G);
    GatherGroupMetaKernel<<<g_grid, kBlockThreads, 0, stream>>>(
        d_surv_slots, G, ht_cap, d_ht_counts, d_ht_sum_len, d_ht_slice, d_ht_min_src, d_ht_max_src,
        static_cast<uint64_t *>(b_counts.ptr), static_cast<uint64_t *>(b_sum_len.ptr),
        static_cast<uint32_t *>(b_key_len.ptr), static_cast<uint32_t *>(b_min_len.ptr),
        static_cast<uint32_t *>(b_max_len.ptr));

    if (has_null_group) {
        PackGroupValidBitsKernel<<<GridBlocksFor((G + 63ULL) >> 6u), kBlockThreads, 0, stream>>>(
            d_surv_slots, G, ht_cap, d_ht_min_src, d_ht_max_src,
            static_cast<uint64_t *>(b_key_val.ptr), static_cast<uint64_t *>(b_min_val.ptr),
            static_cast<uint64_t *>(b_max_val.ptr));
    }

    auto materialize_varchar = [&](const uint64_t *d_ht_desc, uint8_t check_key_slot,
                                   uint64_t total_b, uint32_t *d_lens, uint32_t *d_offs,
                                   uint8_t *d_chars) -> int32_t {
        if (total_b == 0ULL) {
            if (HipFail(hipMemsetAsync(d_offs, 0, static_cast<size_t>(G + 1ULL) * sizeof(uint32_t),
                                       stream))) {
                return TQEX_STRING_ERR_KERNEL_LAUNCH;
            }
            return TQEX_STRING_OK;
        }
        size_t exec_temp = scan_alloc;
        if (HipFail(tqex_tcr_prim::ExclusiveSum(b_scan_tmp.ptr, exec_temp, d_lens, d_offs,
                                                static_cast<size_t>(G), stream))) {
            return TQEX_STRING_ERR_KERNEL_LAUNCH;
        }
        CopyGroupSlicesKernel<<<g_grid, kBlockThreads, 0, stream>>>(
            nv.d_bytes, d_surv_slots, G, ht_cap, check_key_slot, d_ht_desc, d_offs,
            static_cast<uint32_t>(total_b), d_chars);
        return HipFail(hipGetLastError()) ? TQEX_STRING_ERR_KERNEL_LAUNCH : TQEX_STRING_OK;
    };

    int32_t mrc = materialize_varchar(d_ht_slice, 1u, total_key_bytes,
                                      static_cast<uint32_t *>(b_key_len.ptr),
                                      static_cast<uint32_t *>(b_key_off.ptr),
                                      static_cast<uint8_t *>(b_key_data.ptr));
    if (mrc == TQEX_STRING_OK && want_min) {
        mrc = materialize_varchar(d_ht_min_src, 0u, total_min_bytes,
                                  static_cast<uint32_t *>(b_min_len.ptr),
                                  static_cast<uint32_t *>(b_min_off.ptr),
                                  static_cast<uint8_t *>(b_min_data.ptr));
    }
    if (mrc == TQEX_STRING_OK && want_max) {
        mrc = materialize_varchar(d_ht_max_src, 0u, total_max_bytes,
                                  static_cast<uint32_t *>(b_max_len.ptr),
                                  static_cast<uint32_t *>(b_max_off.ptr),
                                  static_cast<uint8_t *>(b_max_data.ptr));
    }
    if (mrc != TQEX_STRING_OK) return mrc;

    if (HipFail(hipGetLastError()) || HipFail(hipStreamSynchronize(stream))) {
        return TQEX_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;

    out_key_col->data = b_key_data.Release();
    out_key_col->offsets = static_cast<uint32_t *>(b_key_off.Release());
    out_key_col->lengths = static_cast<uint32_t *>(b_key_len.Release());
    out_key_col->valid_bits = static_cast<uint64_t *>(b_key_val.Release());
    out_key_col->row_count = G;
    out_key_col->byte_count = total_key_bytes;
    out_key_col->dtype = TQEX_TCR_VARCHAR;
    out_key_col->storage_kind = TQEX_TCR_STORAGE_FLAT;
    out_key_col->has_nulls = has_null_group ? 1u : 0u;

    *d_out_counts_u64 = static_cast<uint64_t *>(b_counts.Release());
    if (want_sum_len) {
        *d_out_sum_len_u64_or_null = static_cast<uint64_t *>(b_sum_len.Release());
    }
    if (want_min) {
        out_min_col_or_null->data = b_min_data.Release();
        out_min_col_or_null->offsets = static_cast<uint32_t *>(b_min_off.Release());
        out_min_col_or_null->lengths = static_cast<uint32_t *>(b_min_len.Release());
        out_min_col_or_null->valid_bits = static_cast<uint64_t *>(b_min_val.Release());
        out_min_col_or_null->row_count = G;
        out_min_col_or_null->byte_count = total_min_bytes;
        out_min_col_or_null->dtype = TQEX_TCR_VARCHAR;
        out_min_col_or_null->storage_kind = TQEX_TCR_STORAGE_FLAT;
        out_min_col_or_null->has_nulls = has_null_group ? 1u : 0u;
    }
    if (want_max) {
        out_max_col_or_null->data = b_max_data.Release();
        out_max_col_or_null->offsets = static_cast<uint32_t *>(b_max_off.Release());
        out_max_col_or_null->lengths = static_cast<uint32_t *>(b_max_len.Release());
        out_max_col_or_null->valid_bits = static_cast<uint64_t *>(b_max_val.Release());
        out_max_col_or_null->row_count = G;
        out_max_col_or_null->byte_count = total_max_bytes;
        out_max_col_or_null->dtype = TQEX_TCR_VARCHAR;
        out_max_col_or_null->storage_kind = TQEX_TCR_STORAGE_FLAT;
        out_max_col_or_null->has_nulls = has_null_group ? 1u : 0u;
    }
    *h_out_num_groups = G;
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
    if (NeedsPatternOp(op_kind)) {
        const int32_t prc = PreparePatternHost(op_kind, pattern_or_null, hp);
        if (prc != TQEX_STRING_OK) return prc;
    }
    SliceParamsDev sp_desc{};
    if (is_xform) {
        const int32_t src = BuildSliceParams(op_kind, slice_or_null, capture_spec, sp_desc);
        if (src != TQEX_STRING_OK) return src;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_STRING_OK) return drc;

    if (str_col->storage_kind == TQEX_TCR_STORAGE_FLAT) {
        return EvalFlatView(str_col, op_kind, hp, sp_desc, dst_out, device_id);
    }
    if (str_col->storage_kind == TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF ||
        str_col->storage_kind == TQEX_TCR_STORAGE_VARCHAR_DICT_REF) {
        ColKey key{str_col->ref_table_hash,
                   (str_col->ref_table_rows != 0u) ? str_col->ref_table_rows : str_col->row_count,
                   str_col->ref_col_idx, 0u};
        auto entry = tqex_gpu_store_internal::Store().Find(key);
        if (!entry) return TQEX_STRING_ERR_INVALID_ARG;
        if (entry->layout == COL_VARCHAR_NATIVE_COMP && entry->vnative) {
            if (str_col->row_count != 0u && str_col->row_count != entry->vnative->total_rows) {
                return TQEX_STRING_ERR_INVALID_ARG;
            }
            return EvalNativeCompCol(*entry->vnative, op_kind, hp, sp_desc, dst_out, device_id);
        }
        if (entry->layout == COL_VARCHAR_DICT && entry->vdict) {
            if (str_col->row_count != 0u && str_col->row_count != entry->vdict->total_rows) {
                return TQEX_STRING_ERR_INVALID_ARG;
            }
            return EvalVarcharDictCol(*entry->vdict, op_kind, hp, sp_desc, dst_out, device_id);
        }
        return TQEX_STRING_ERR_INVALID_ARG;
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

int32_t tqex_string_s1_local_dict_count_pred_v1(const TqexTcrColumnView *str_col, int32_t op_kind,
                                                const TqexLikePatternDesc *pattern_or_null,
                                                uint64_t *h_count_out, int32_t device_id) {
    using namespace tqex_string_s1;
    if (!str_col || !h_count_out) return TQEX_STRING_ERR_INVALID_ARG;
    *h_count_out = 0ULL;
    if (str_col->dtype != TQEX_TCR_VARCHAR) return TQEX_STRING_ERR_INVALID_ARG;
    if (!IsPredOp(op_kind)) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if (!pattern_or_null) return TQEX_STRING_ERR_INVALID_ARG;
    if (pattern_or_null->collation_is_non_binary != 0u) {
        return TQEX_STRING_ERR_NON_BINARY_COLLATION;
    }
    if (str_col->storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF) {
        return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_STRING_OK) return drc;
    if (device_id != 0) return TQEX_STRING_ERR_UNSUPPORTED_OP;

    HostPreparedPattern hp;
    const int32_t prc = PreparePatternHost(op_kind, pattern_or_null, hp);
    if (prc != TQEX_STRING_OK) return prc;

    ColKey key{str_col->ref_table_hash,
               (str_col->ref_table_rows != 0u) ? str_col->ref_table_rows : str_col->row_count,
               str_col->ref_col_idx, 0u};
    auto entry = tqex_gpu_store_internal::Store().Find(key);
    if (!entry || entry->layout != COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
        return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }
    const GpuVarcharNativeCompCol &col = *entry->vnative;
    if (str_col->row_count != 0u && str_col->row_count != col.total_rows) {
        return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }
    const LocalDictEligibility elig = CheckAllLocalDictEligibility(col);
    if (!elig.eligible) return TQEX_STRING_ERR_UNSUPPORTED_OP;

    return EvalLocalDictCountPred(col, elig, op_kind, hp, h_count_out, device_id);
}

int32_t tqex_string_s1_local_dict_slice_group_agg_v1(
    const TqexTcrColumnView *str_col, const TqexLocalDictSliceAggSpec *spec,
    uint64_t *h_out_num_groups, TqexTcrColumnView *out_key_col, uint64_t **d_out_counts_u64,
    uint64_t **d_out_sum_len_u64_or_null, TqexTcrColumnView *out_min_col_or_null,
    TqexTcrColumnView *out_max_col_or_null, int32_t device_id) {
    using namespace tqex_string_s1;
    if (!str_col || !spec || !h_out_num_groups || !out_key_col || !d_out_counts_u64) {
        return TQEX_STRING_ERR_INVALID_ARG;
    }
    *h_out_num_groups = 0ULL;
    *out_key_col = TqexTcrColumnView{};
    out_key_col->dtype = TQEX_TCR_VARCHAR;
    out_key_col->storage_kind = TQEX_TCR_STORAGE_FLAT;
    *d_out_counts_u64 = nullptr;
    if (d_out_sum_len_u64_or_null) *d_out_sum_len_u64_or_null = nullptr;
    if (out_min_col_or_null) {
        *out_min_col_or_null = TqexTcrColumnView{};
        out_min_col_or_null->dtype = TQEX_TCR_VARCHAR;
        out_min_col_or_null->storage_kind = TQEX_TCR_STORAGE_FLAT;
    }
    if (out_max_col_or_null) {
        *out_max_col_or_null = TqexTcrColumnView{};
        out_max_col_or_null->dtype = TQEX_TCR_VARCHAR;
        out_max_col_or_null->storage_kind = TQEX_TCR_STORAGE_FLAT;
    }

    if (spec->collation_is_non_binary != 0u ||
        (spec->slice_or_null && spec->slice_or_null->collation_is_non_binary != 0u) ||
        (spec->pred_op_kind >= 0 && spec->pred_pattern_or_null &&
         spec->pred_pattern_or_null->collation_is_non_binary != 0u)) {
        return TQEX_STRING_ERR_NON_BINARY_COLLATION;
    }
    if (str_col->dtype != TQEX_TCR_VARCHAR) return TQEX_STRING_ERR_INVALID_ARG;
    if (!IsSliceXformOp(spec->xform_op_kind)) return TQEX_STRING_ERR_UNSUPPORTED_OP;

    constexpr uint32_t kAllAggFlags =
        TQEX_LD_AGG_FLAG_SUM_LEN_UTF8 | TQEX_LD_AGG_FLAG_SUM_LEN_BYTES |
        TQEX_LD_AGG_FLAG_MIN_SRC | TQEX_LD_AGG_FLAG_MAX_SRC | TQEX_LD_AGG_FLAG_FILTER_NEQ_EMPTY;
    if ((spec->agg_flags & ~kAllAggFlags) != 0u) return TQEX_STRING_ERR_UNSUPPORTED_OP;
    if ((spec->agg_flags & TQEX_LD_AGG_FLAG_SUM_LEN_UTF8) != 0u &&
        (spec->agg_flags & TQEX_LD_AGG_FLAG_SUM_LEN_BYTES) != 0u) {
        return TQEX_STRING_ERR_INVALID_ARG;
    }

    SliceParamsDev sp_desc{};
    const int32_t s_rc =
        BuildSliceParams(spec->xform_op_kind, spec->slice_or_null, spec->capture_or_null, sp_desc);
    if (s_rc != TQEX_STRING_OK) return s_rc;

    const bool has_pred = (spec->pred_op_kind >= 0);
    if (!has_pred && spec->pred_op_kind != -1) return TQEX_STRING_ERR_INVALID_ARG;
    HostPreparedPattern hp;
    if (has_pred) {
        if (!IsPredOp(spec->pred_op_kind)) return TQEX_STRING_ERR_UNSUPPORTED_OP;
        const int32_t p_rc = PreparePatternHost(spec->pred_op_kind, spec->pred_pattern_or_null, hp);
        if (p_rc != TQEX_STRING_OK) return p_rc;
    }

    if (str_col->storage_kind != TQEX_TCR_STORAGE_VARCHAR_NATIVE_REF) {
        return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }
    const int32_t drc = ValidateDevice(device_id);
    if (drc != TQEX_STRING_OK) return drc;
    if (device_id != 0) return TQEX_STRING_ERR_UNSUPPORTED_OP;

    ColKey key{str_col->ref_table_hash,
               (str_col->ref_table_rows != 0u) ? str_col->ref_table_rows : str_col->row_count,
               str_col->ref_col_idx, 0u};
    auto entry = tqex_gpu_store_internal::Store().Find(key);
    if (!entry || entry->layout != COL_VARCHAR_NATIVE_COMP || !entry->vnative) {
        return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }
    const GpuVarcharNativeCompCol &col = *entry->vnative;
    if (str_col->row_count != 0u && str_col->row_count != col.total_rows) {
        return TQEX_STRING_ERR_UNSUPPORTED_OP;
    }
    const LocalDictEligibility elig = CheckAllLocalDictEligibility(col);
    if (!elig.eligible) return TQEX_STRING_ERR_UNSUPPORTED_OP;

    return EvalLocalDictSliceGroupAgg(col, elig, spec, sp_desc, has_pred, hp, h_out_num_groups,
                                      out_key_col, d_out_counts_u64, d_out_sum_len_u64_or_null,
                                      out_min_col_or_null, out_max_col_or_null, device_id);
}

} // extern "C"
