// SPDX-License-Identifier: Apache-2.0
// Internal shared host utilities, pattern compiler, flat/UTF-8/SWAR/case-fold
// device helpers, and cross-TU contracts for compressed GPU string ops.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_string_api.h"
#include "tenzza_expr_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"
#include "storage/vnative_dict_view.hpp"
#include "string/string_unicode_case_lut.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace tenzza::string::s1 {

using tenzza::storage::internal::GpuVarcharDictCol;
using tenzza::storage::internal::GpuVarcharNativeCompCol;
using tenzza::storage::internal::VarcharNativeSegDesc;

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr uint32_t kNativeRowTile = 1024u;

using tenzza::runtime::DefaultStreamFence;
using tenzza::runtime::StreamSyncGuard;
using ScopedDeviceBuf = tenzza::runtime::StreamScopedDeviceBuf;

struct ScopedMaterializedFlatS1 {
    TenzzaColumnView view{};
    int32_t device_id = 0;
    ScopedDeviceBuf b_data;
    ScopedDeviceBuf b_offs;
    ScopedDeviceBuf b_lens;
    ScopedDeviceBuf b_valid;
    explicit ScopedMaterializedFlatS1(int32_t dev) noexcept : device_id(dev) {}
    ScopedMaterializedFlatS1(const ScopedMaterializedFlatS1 &) = delete;
    ScopedMaterializedFlatS1 &operator=(const ScopedMaterializedFlatS1 &) = delete;
    ~ScopedMaterializedFlatS1() = default;
    int32_t Materialize(const TenzzaColumnView *src) {
        b_data.Reset();
        b_offs.Reset();
        b_lens.Reset();
        b_valid.Reset();
        view = TenzzaColumnView{};
        if (!src || src->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;
        if (src->row_count == 0ULL) {
            view.dtype = TENZZA_DTYPE_VARCHAR;
            view.storage_kind = TENZZA_STORAGE_FLAT;
            return TENZZA_STRING_OK;
        }
        const int32_t mrc = tenzza_dict_materialize_flat(src, &view, device_id);
        if (mrc != TENZZA_EXPR_OK) {
            view = TenzzaColumnView{};
            return (mrc == TENZZA_EXPR_ERR_DEVICE_ALLOC) ? TENZZA_STRING_ERR_DEVICE_ALLOC
                                                         : TENZZA_STRING_ERR_INVALID_ARG;
        }
        b_data = ScopedDeviceBuf::Adopt(view.d_data, device_id);
        b_offs = ScopedDeviceBuf::Adopt(view.d_offs, device_id);
        b_lens = ScopedDeviceBuf::Adopt(view.d_lens, device_id);
        b_valid = ScopedDeviceBuf::Adopt(view.d_valid_bits, device_id);
        return TENZZA_STRING_OK;
    }
};
constexpr uint32_t kLocalDictRowTile = 16384u;
constexpr uint32_t kDictEntryTile = 256u;
constexpr uint32_t kSwarChunkBytes = 8192u;
constexpr uint32_t kSwarMaxNeedle = 64u;
constexpr uint32_t kSliceAggEntryTile = 1024u;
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
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    return TENZZA_STRING_OK;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need) {
    return (need > tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes) ? tenzza::runtime::arena_pool::ExecLane::HEAVY
                                                               : tenzza::runtime::arena_pool::ExecLane::FAST;
}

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

inline bool IsPredOp(int32_t op) { return op >= TENZZA_STR_OP_EQ && op <= TENZZA_STR_OP_LIKE_MULTI_PERCENT; }
inline bool IsOrderOp(int32_t op) { return op >= TENZZA_STR_OP_EQ && op <= TENZZA_STR_OP_GE; }
inline bool IsStrposOp(int32_t op) { return op == TENZZA_STR_OP_STRPOS; }
inline bool IsLenOp(int32_t op) {
    return op == TENZZA_STR_OP_STRLEN_BYTES || op == TENZZA_STR_OP_LENGTH_UTF8 || IsStrposOp(op);
}
inline bool IsTrimWsOp(int32_t op) {
    return op == TENZZA_STR_OP_TRIM_WS || op == TENZZA_STR_OP_LTRIM_WS || op == TENZZA_STR_OP_RTRIM_WS;
}
inline bool IsTrimCharsOp(int32_t op) {
    return op == TENZZA_STR_OP_TRIM_CHARS || op == TENZZA_STR_OP_LTRIM_CHARS ||
           op == TENZZA_STR_OP_RTRIM_CHARS;
}
inline bool IsTrimOp(int32_t op) { return IsTrimWsOp(op) || IsTrimCharsOp(op); }
inline bool IsLeftRightOp(int32_t op) {
    return op == TENZZA_STR_OP_LEFT_UTF8 || op == TENZZA_STR_OP_RIGHT_UTF8;
}
inline bool IsCaseFoldOp(int32_t op) {
    return op == TENZZA_STR_OP_LOWER_ASCII || op == TENZZA_STR_OP_UPPER_ASCII ||
           op == TENZZA_STR_OP_LOWER_UTF8_BMP || op == TENZZA_STR_OP_UPPER_UTF8_BMP;
}
inline bool IsSliceXformOp(int32_t op) {
    return op == TENZZA_STR_OP_HOST_EXTRACT || op == TENZZA_STR_OP_SUBSTRING_UTF8 || IsTrimOp(op) ||
           IsLeftRightOp(op);
}
inline bool IsXformOp(int32_t op) { return IsSliceXformOp(op) || IsCaseFoldOp(op); }
inline bool NeedsPatternOp(int32_t op) { return IsPredOp(op) || IsStrposOp(op); }
inline int CaseFoldModeForOp(int32_t op) {
    if (op == TENZZA_STR_OP_LOWER_ASCII) return 1;
    if (op == TENZZA_STR_OP_UPPER_ASCII) return 2;
    if (op == TENZZA_STR_OP_LOWER_UTF8_BMP) return 3;
    if (op == TENZZA_STR_OP_UPPER_UTF8_BMP) return 4;
    return 0;
}
inline bool IsLenDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32;
}

// ---------------------------------------------------------------------------
// Pattern, Slice, and Native Column Descriptors
// ---------------------------------------------------------------------------

struct CompiledPatternDev {
    const uint8_t *d_pat = nullptr, *d_wmask = nullptr;
    const uint32_t *d_kmp_pi = nullptr;
    const uint64_t *d_char_mask = nullptr;
    uint32_t total_len = 0u, num_segments = 0u;
    uint32_t seg_offsets[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint32_t seg_lengths[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint32_t seg_pi_base[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint8_t seg_bit_base[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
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
    TenzzaDelimitedCaptureSpec capture{};
    tenzza::string::utf8_case::TrimCharsSpec trim_chars{};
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

inline int32_t PreparePatternHost(int32_t op_kind, const TenzzaLikePatternDesc *pat,
                           HostPreparedPattern &out) {
    out = HostPreparedPattern{};
    if (!pat) return TENZZA_STRING_ERR_INVALID_ARG;
    if (pat->collation_is_non_binary != 0u) return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    if (pat->total_pattern_bytes > 0u && !pat->pattern_bytes) return TENZZA_STRING_ERR_INVALID_ARG;

    auto copy_wmask = [&](const uint8_t *src, uint32_t len) {
        if (!src || len == 0u) return;
        out.wmask_bytes.resize(len, 0u);
        for (uint32_t i = 0u; i < len; ++i) {
            out.wmask_bytes[i] = src[i] ? 1u : 0u;
            if (out.wmask_bytes[i]) out.dev.has_wildcard = 1u;
        }
    };

    if (op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT) {
        if (pat->num_segments > TENZZA_STRING_LIKE_MAX_SEGMENTS) return TENZZA_STRING_ERR_INVALID_ARG;
        out.dev.num_segments = pat->num_segments;
        out.dev.total_len = pat->total_pattern_bytes;
        out.dev.anchored_start = pat->anchored_start ? 1u : 0u;
        out.dev.anchored_end = pat->anchored_end ? 1u : 0u;
        out.dev.negated = pat->negated ? 1u : 0u;
        for (uint32_t s = 0u; s < pat->num_segments; ++s) {
            if (static_cast<uint64_t>(pat->seg_offsets[s]) + pat->seg_lengths[s] >
                pat->total_pattern_bytes) {
                return TENZZA_STRING_ERR_INVALID_ARG;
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
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            off = pat->seg_offsets[0];
            len = pat->seg_lengths[0];
        } else if (pat->num_segments > 1u) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (IsStrposOp(op_kind)) {
            if (pat->negated != 0u || pat->case_insensitive != 0u) {
                return TENZZA_STRING_ERR_UNSUPPORTED_OP;
            }
            if (len > 0u && pat->wildcard_mask) {
                for (uint32_t i = 0u; i < len; ++i) {
                    if (pat->wildcard_mask[off + i] != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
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

    if (op_kind == TENZZA_STR_OP_CONTAINS || op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT ||
        IsStrposOp(op_kind)) {
        uint64_t sum_seg = 0ULL;
        for (uint32_t s = 0u; s < out.dev.num_segments; ++s) sum_seg += out.dev.seg_lengths[s];
        // Patterns containing '_' wildcards require UTF-8 codepoint-aware matching
        // (1..4 bytes per '_'), so decline byte-only Shift-And and route through
        // the exact UTF-8 wildcard matcher.
        if (sum_seg > 0ULL && sum_seg <= 64ULL && out.dev.has_wildcard == 0u) {
            std::memset(out.char_mask, 0, sizeof(out.char_mask));
            uint32_t bit = 0u;
            for (uint32_t s = 0u; s < out.dev.num_segments; ++s) {
                out.dev.seg_bit_base[s] = static_cast<uint8_t>(bit);
                const uint32_t off = out.dev.seg_offsets[s], len = out.dev.seg_lengths[s];
                for (uint32_t j = 0u; j < len; ++j) {
                    const uint64_t m = 1ULL << (bit + j);
                    const uint8_t pb = out.pat_bytes[off + j];
                    out.char_mask[pb] |= m;
                    if (out.dev.case_insensitive != 0u &&
                        pb >= static_cast<uint8_t>('a') && pb <= static_cast<uint8_t>('z')) {
                        out.char_mask[pb ^ 0x20u] |= m;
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
    return TENZZA_STRING_OK;
}

inline bool AddPatternScratch(size_t &need, const HostPreparedPattern &hp) {
    return (hp.pat_bytes.empty() || AddAligned(need, hp.pat_bytes.size(), 1u)) &&
           (hp.wmask_bytes.empty() || AddAligned(need, hp.wmask_bytes.size(), 1u)) &&
           (hp.kmp_pi.empty() || AddAligned(need, hp.kmp_pi.size(), sizeof(uint32_t))) &&
           (!hp.need_char_mask || AddAligned(need, 256u, sizeof(uint64_t)));
}

inline int32_t UploadPattern(HostPreparedPattern &hp, BumpAlloc &ba, hipStream_t stream) {
    auto up = [&](const void *src, size_t bytes, const void *&dst) -> int32_t {
        if (bytes == 0u) return TENZZA_STRING_OK;
        void *p = ba.AllocBytes(bytes);
        if (!p) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpyAsync(p, src, bytes, hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        dst = p;
        return TENZZA_STRING_OK;
    };
    const void *dp = nullptr, *dw = nullptr, *dpi = nullptr, *dcm = nullptr;
    int32_t rc = up(hp.pat_bytes.data(), hp.pat_bytes.size(), dp);
    if (rc == TENZZA_STRING_OK) rc = up(hp.wmask_bytes.data(), hp.wmask_bytes.size(), dw);
    if (rc == TENZZA_STRING_OK) rc = up(hp.kmp_pi.data(), hp.kmp_pi.size() * sizeof(uint32_t), dpi);
    if (rc == TENZZA_STRING_OK && hp.need_char_mask) rc = up(hp.char_mask, sizeof(hp.char_mask), dcm);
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
    const int pred = ((br + static_cast<uint64_t>(tid)) < total_rows && vf != 0u) ? 1 : 0;
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (warpSize == 64) {
        const uint64_t word = static_cast<uint64_t>(__ballot(pred));
        if ((tid & 63u) == 0u) {
            const uint64_t wi = (br >> 6u) + static_cast<uint64_t>(tid >> 6u);
            if ((wi << 6u) < total_rows) {
                dst_valid[wi] = word;
            }
        }
        __syncthreads();
        return;
    }
    const uint32_t m = static_cast<uint32_t>(__ballot(pred));
#else
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, pred);
#endif
    const uint32_t lane = tid & 31u;
    if (lane < 4u) {
        s_valid[((tid >> 5u) << 2u) + lane] = static_cast<uint8_t>((m >> (lane << 3u)) & 0xFFu);
    }
    __syncthreads();
    if (tid < 4u) {
        const uint64_t wi = (br >> 6u) + static_cast<uint64_t>(tid);
        if ((wi << 6u) < total_rows) {
            uint64_t word = 0ULL;
            __builtin_memcpy(&word, s_valid + (tid << 3u), 8u);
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
    if (dt == TENZZA_DTYPE_I64) static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(v);
    else if (dt == TENZZA_DTYPE_U64) static_cast<uint64_t *>(dst)[row] = static_cast<uint64_t>(v);
    else if (dt == TENZZA_DTYPE_I32) static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(v);
    else if (dt == TENZZA_DTYPE_U32) static_cast<uint32_t *>(dst)[row] = v;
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
    return (seg.valid_kind == TENZZA_VALID_BITMASK && v.d_valid_bits)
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

__device__ __forceinline__ uint32_t StreamLoadU32(const uint32_t *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t StreamLoadU64(const uint64_t *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 StreamLoadU4(const uint4 *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void StreamStoreU32(uint32_t *ptr, uint32_t val) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    __stcs(ptr, val);
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ void StreamStoreU64(uint64_t *ptr, uint64_t val) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    __stcs(ptr, val);
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ uint32_t FunnelShiftR32(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 320
    return __funnelshift_r(lo, hi, sh);
#else
    return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
#endif
}

// Exact lane-independent SWAR zero-byte mask (bit 7 of byte lane i == 1 iff lane i == 0x00).
__device__ __forceinline__ uint64_t SwarEqZeroMask(uint64_t x) {
    return ~(((x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x | 0x7F7F7F7F7F7F7F7FULL);
}

__device__ __forceinline__ uint32_t ByteSwap32Dev(uint32_t v) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__)
    return __byte_perm(v, 0u, 0x0123u);
#else
    return __builtin_bswap32(v);
#endif
}

__device__ __forceinline__ uint64_t ByteSwap64Dev(uint64_t v) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__)
    const uint32_t lo = __byte_perm(static_cast<uint32_t>(v), 0u, 0x0123u);
    const uint32_t hi = __byte_perm(static_cast<uint32_t>(v >> 32u), 0u, 0x0123u);
    return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
#else
    return __builtin_bswap64(v);
#endif
}

// Carry-free 64-bit SWAR ASCII A-Z -> a-z lowercasing (preserves all non-ASCII >= 0x80 bytes).
__device__ __forceinline__ uint64_t SwarAsciiLowerU64Safe(uint64_t w) {
    const uint64_t lo7 = w & 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t ge_A = lo7 + 0x3F3F3F3F3F3F3F3FULL;
    const uint64_t gt_Z = lo7 + 0x2525252525252525ULL;
    const uint64_t is_upper = (~w) & ge_A & (~gt_Z) & 0x8080808080808080ULL;
    return w | (is_upper >> 2u);
}

// 64-bit SWAR UTF-8 forward codepoint skipper: advances `need` codepoints from `pos`.
__device__ __forceinline__ uint32_t AdvanceUtf8CpForwardSwar(const uint8_t *p, uint32_t len,
                                                             uint32_t pos, uint32_t need) {
    while (need > 0u && pos + 8u <= len) {
        const uint64_t w = LoadU64Unaligned(p + pos);
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            if (need >= 8u) {
                need -= 8u;
                pos += 8u;
            } else {
                pos += need;
                need = 0u;
                break;
            }
        } else {
            const uint64_t cont = ((~w) << 1u) & w & 0x8080808080808080ULL;
            const uint32_t cps =
                8u - static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(cont)));
            if (need >= cps) {
                need -= cps;
                pos += 8u;
            } else {
                break;
            }
        }
    }
    while (pos < len) {
        if ((p[pos] & 0xC0u) != 0x80u) {
            if (need == 0u) return pos;
            --need;
        }
        ++pos;
    }
    return len;
}

// 64-bit SWAR UTF-8 reverse codepoint skipper: moves `need` codepoints backward from `pos`.
__device__ __forceinline__ uint32_t AdvanceUtf8CpBackwardSwar(const uint8_t *p, uint32_t pos,
                                                              uint32_t need, uint32_t &rem_out) {
    while (need > 0u && pos >= 8u) {
        const uint64_t w = LoadU64Unaligned(p + (pos - 8u));
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            if (need >= 8u) {
                need -= 8u;
                pos -= 8u;
            } else {
                pos -= need;
                need = 0u;
                break;
            }
        } else {
            const uint64_t cont = ((~w) << 1u) & w & 0x8080808080808080ULL;
            const uint32_t cps =
                8u - static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(cont)));
            if (need > cps) {
                need -= cps;
                pos -= 8u;
            } else {
                break;
            }
        }
    }
    while (need > 0u && pos > 0u) {
        --pos;
        if ((p[pos] & 0xC0u) != 0x80u) {
            --need;
        }
    }
    rem_out = need;
    return pos;
}

__device__ __forceinline__ bool BytesEqFast(const uint8_t *a, const uint8_t *b, uint32_t len) {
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

        const bool delim_optional =
            (sp.capture.flags & TENZZA_CAPTURE_FLAG_DELIM_OPTIONAL) != 0u;
        if (delim > first && (delim < byte_len || delim_optional)) {
            bool has_nl = false;
            uint32_t path = (delim < byte_len) ? (delim + 1u) : byte_len;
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

__device__ __forceinline__ bool MeasureCaseFoldFlat(int32_t op_kind, const uint8_t *p,
                                                    uint32_t len, uint32_t &out_len) {
    if (len == 0u) {
        out_len = 0u;
        return false;
    }
    if (op_kind == TENZZA_STR_OP_LOWER_ASCII || op_kind == TENZZA_STR_OP_UPPER_ASCII) {
        out_len = len;
        return HasNonAsciiSwar(p, len);
    }
    if (op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP) {
        return !tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(p, len, out_len);
    }
    if (op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP) {
        return !tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(p, len, out_len);
    }
    out_len = len;
    return false;
}

__device__ __forceinline__ void FlatTransformSlice(int32_t op_kind, const uint8_t *bytes,
                                                   uint32_t byte_len, const SliceParamsDev &sp,
                                                   uint32_t &rel_off, uint32_t &out_len) {
    rel_off = out_len = 0u;
    if (byte_len == 0u) return;
    if (op_kind == TENZZA_STR_OP_HOST_EXTRACT) {
        FastExtractDelimitedCapture(bytes, byte_len, sp, rel_off, out_len);
        return;
    }
    if (op_kind == TENZZA_STR_OP_TRIM_WS || op_kind == TENZZA_STR_OP_LTRIM_WS ||
        op_kind == TENZZA_STR_OP_RTRIM_WS) {
        tenzza::string::utf8_case::ComputeTrimWsSpan(
            bytes, byte_len, op_kind != TENZZA_STR_OP_RTRIM_WS,
            op_kind != TENZZA_STR_OP_LTRIM_WS, rel_off, out_len);
        return;
    }
    if (op_kind == TENZZA_STR_OP_TRIM_CHARS || op_kind == TENZZA_STR_OP_LTRIM_CHARS ||
        op_kind == TENZZA_STR_OP_RTRIM_CHARS) {
        tenzza::string::utf8_case::ComputeTrimCharsSpan(
            bytes, byte_len, sp.trim_chars, op_kind != TENZZA_STR_OP_RTRIM_CHARS,
            op_kind != TENZZA_STR_OP_LTRIM_CHARS, rel_off, out_len);
        return;
    }
    if (op_kind == TENZZA_STR_OP_LEFT_UTF8 || op_kind == TENZZA_STR_OP_RIGHT_UTF8) {
        const int64_t cnt = sp.slice_len;
        if (cnt == 0) return;
        const bool is_right = (op_kind == TENZZA_STR_OP_RIGHT_UTF8);
        if (!is_right) {
            if (cnt > 0) {
                const uint64_t keep = static_cast<uint64_t>(cnt);
                if (keep >= static_cast<uint64_t>(byte_len)) {
                    rel_off = 0u;
                    out_len = byte_len;
                    return;
                }
                rel_off = 0u;
                out_len = AdvanceUtf8CpForwardSwar(bytes, byte_len, 0u, static_cast<uint32_t>(keep));
                return;
            }
            const uint64_t drop = static_cast<uint64_t>(-(cnt + 1)) + 1ULL;
            if (drop >= static_cast<uint64_t>(byte_len)) return;
            uint32_t rem = 0u;
            const uint32_t end_b =
                AdvanceUtf8CpBackwardSwar(bytes, byte_len, static_cast<uint32_t>(drop), rem);
            if (rem == 0u && end_b > 0u) {
                rel_off = 0u;
                out_len = end_b;
            }
            return;
        }
        if (cnt > 0) {
            const uint64_t keep = static_cast<uint64_t>(cnt);
            if (keep >= static_cast<uint64_t>(byte_len)) {
                rel_off = 0u;
                out_len = byte_len;
                return;
            }
            uint32_t rem = 0u;
            const uint32_t start_b =
                AdvanceUtf8CpBackwardSwar(bytes, byte_len, static_cast<uint32_t>(keep), rem);
            rel_off = start_b;
            out_len = byte_len - start_b;
            return;
        }
        const uint64_t drop = static_cast<uint64_t>(-(cnt + 1)) + 1ULL;
        if (drop >= static_cast<uint64_t>(byte_len)) return;
        const uint32_t start_b =
            AdvanceUtf8CpForwardSwar(bytes, byte_len, 0u, static_cast<uint32_t>(drop));
        if (start_b < byte_len) {
            rel_off = start_b;
            out_len = byte_len - start_b;
        }
        return;
    }
    if (op_kind == TENZZA_STR_OP_LOWER_ASCII || op_kind == TENZZA_STR_OP_UPPER_ASCII ||
        op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP || op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP) {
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
    // Single-pass 64-bit SWAR UTF-8 slice for non-negative start_pos (0 or > 0).
    if (sp.start_pos >= 0) {
        uint32_t cs = 0u;
        uint64_t take = 0ULL;
        bool to_end = (sp.slice_len < 0);
        if (sp.start_pos == 0) {
            if (!to_end) {
                if (sp.slice_len <= 1) return;
                take = static_cast<uint64_t>(sp.slice_len - 1);
            }
        } else {
            const uint64_t target_cs = static_cast<uint64_t>(sp.start_pos - 1);
            if (target_cs >= static_cast<uint64_t>(byte_len)) return;
            cs = static_cast<uint32_t>(target_cs);
            if (!to_end) take = static_cast<uint64_t>(sp.slice_len);
        }
        const uint32_t bstart = (cs == 0u) ? 0u : AdvanceUtf8CpForwardSwar(bytes, byte_len, 0u, cs);
        if (bstart >= byte_len) return;
        if (to_end || take >= static_cast<uint64_t>(byte_len - bstart)) {
            rel_off = bstart;
            out_len = byte_len - bstart;
            return;
        }
        const uint32_t bend =
            AdvanceUtf8CpForwardSwar(bytes, byte_len, bstart, static_cast<uint32_t>(take));
        if (bend > bstart) {
            rel_off = bstart;
            out_len = bend - bstart;
        }
        return;
    }
    // Single-pass 64-bit SWAR reverse scan for negative start_pos (avoids full CountUtf8Swar).
    const uint64_t neg_off = static_cast<uint64_t>(-(sp.start_pos + 1)) + 1ULL;
    if (sp.slice_len < 0 || static_cast<uint64_t>(sp.slice_len) >= neg_off) {
        if (neg_off >= static_cast<uint64_t>(byte_len)) {
            rel_off = 0u;
            out_len = byte_len;
            return;
        }
        uint32_t rem = 0u;
        const uint32_t bstart =
            AdvanceUtf8CpBackwardSwar(bytes, byte_len, static_cast<uint32_t>(neg_off), rem);
        rel_off = bstart;
        out_len = byte_len - bstart;
        return;
    }
    const uint64_t ulen = static_cast<uint64_t>(sp.slice_len);
    const uint64_t end_from_right = neg_off - ulen;
    if (end_from_right >= static_cast<uint64_t>(byte_len)) return;
    uint32_t rem_end = 0u;
    const uint32_t bend =
        AdvanceUtf8CpBackwardSwar(bytes, byte_len, static_cast<uint32_t>(end_from_right), rem_end);
    if (rem_end > 0u || bend == 0u) return;
    uint32_t bstart = 0u;
    if (ulen < static_cast<uint64_t>(bend)) {
        uint32_t rem_start = 0u;
        bstart = AdvanceUtf8CpBackwardSwar(bytes, bend, static_cast<uint32_t>(ulen), rem_start);
    }
    if (bend > bstart) {
        rel_off = bstart;
        out_len = bend - bstart;
    }
}

// ---------------------------------------------------------------------------
// Unified Predicate Evaluator (Flat & Register-Only Streaming FSST)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool EvalOrderCmp(int32_t op, int cmp) {
    return (op == TENZZA_STR_OP_EQ) ? (cmp == 0) : (op == TENZZA_STR_OP_NEQ) ? (cmp != 0)
         : (op == TENZZA_STR_OP_LT) ? (cmp < 0)  : (op == TENZZA_STR_OP_LE)  ? (cmp <= 0)
         : (op == TENZZA_STR_OP_GT) ? (cmp > 0)  : (cmp >= 0);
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
    if (wmask == nullptr) {
        if (ci == 0u) return BytesEqFast(str + pos, pat, len);
        uint32_t i = 0u;
        for (; i + 8u <= len; i += 8u) {
            if (SwarAsciiLowerU64Safe(LoadU64Unaligned(str + pos + i)) !=
                LoadU64Unaligned(pat + i)) {
                return false;
            }
        }
        for (; i < len; ++i) {
            if (AsciiToLower(str[pos + i]) != pat[i]) return false;
        }
        return true;
    }
    for (uint32_t i = 0u; i < len; ++i) {
        if (wmask[i] == 0u) {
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

__device__ __forceinline__ uint32_t AdvanceUtf8CpFlat(const uint8_t *str, uint32_t slen,
                                                      uint32_t pos) {
    ++pos;
    while (pos < slen && (str[pos] & 0xC0u) == 0x80u) ++pos;
    return pos;
}

__device__ __forceinline__ bool MatchFlatSegUtf8At(const uint8_t *str, uint32_t slen, uint32_t pos,
                                                   const uint8_t *pat, const uint8_t *wmask,
                                                   uint32_t len, uint8_t ci, uint32_t &end_out) {
    uint32_t cur = pos;
    for (uint32_t i = 0u; i < len; ++i) {
        if (cur >= slen) return false;
        if (wmask && wmask[i] != 0u) {
            cur = AdvanceUtf8CpFlat(str, slen, cur);
        } else {
            const uint8_t sb = ci ? AsciiToLower(str[cur]) : str[cur];
            if (sb != pat[i]) return false;
            ++cur;
        }
    }
    end_out = cur;
    return true;
}

__device__ __forceinline__ bool FindEarliestFlatSegUtf8(const uint8_t *str, uint32_t slen,
                                                        uint32_t &pos, const CompiledPatternDev &cp,
                                                        uint32_t s) {
    const uint32_t L = cp.seg_lengths[s];
    if (L == 0u) return true;
    if (pos > slen || slen - pos < L) return false;
    const uint32_t off = cp.seg_offsets[s];
    const uint8_t *seg_pat = cp.d_pat + off;
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    const bool lead_wc = (seg_wm != nullptr && seg_wm[0] != 0u);
    const uint8_t lead_lit = lead_wc ? 0u : seg_pat[0];
    for (uint32_t p = pos; p + L <= slen; ++p) {
        if (lead_wc) {
            if (p > 0u && (str[p] & 0xC0u) == 0x80u) continue;
        } else {
            const uint8_t sb = cp.case_insensitive ? AsciiToLower(str[p]) : str[p];
            if (sb != lead_lit) continue;
        }
        uint32_t end_pos = 0u;
        if (MatchFlatSegUtf8At(str, slen, p, seg_pat, seg_wm, L, cp.case_insensitive, end_pos)) {
            pos = end_pos;
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ bool MatchAnchoredEndFlatSegUtf8(const uint8_t *str, uint32_t slen,
                                                            uint32_t min_pos,
                                                            const CompiledPatternDev &cp,
                                                            uint32_t s) {
    const uint32_t L = cp.seg_lengths[s];
    if (L == 0u) return true;
    if (min_pos > slen || slen - min_pos < L) return false;
    const uint32_t off = cp.seg_offsets[s];
    const uint8_t *seg_pat = cp.d_pat + off;
    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    const bool lead_wc = (seg_wm != nullptr && seg_wm[0] != 0u);
    const uint8_t lead_lit = lead_wc ? 0u : seg_pat[0];
    for (uint32_t p = min_pos; p + L <= slen; ++p) {
        if (lead_wc) {
            if (p > 0u && (str[p] & 0xC0u) == 0x80u) continue;
        } else {
            const uint8_t sb = cp.case_insensitive ? AsciiToLower(str[p]) : str[p];
            if (sb != lead_lit) continue;
        }
        uint32_t end_pos = 0u;
        if (MatchFlatSegUtf8At(str, slen, p, seg_pat, seg_wm, L, cp.case_insensitive, end_pos) &&
            end_pos == slen) {
            return true;
        }
    }
    return false;
}

static __device__ __noinline__ bool FlatEvalLikeWildcardUtf8(int32_t op_kind, const uint8_t *str,
                                                      uint32_t slen,
                                                      const CompiledPatternDev &cp) {
    uint32_t pos = 0u;
    bool matched = false;
    if (op_kind == TENZZA_STR_OP_PREFIX) {
        const uint32_t L = cp.seg_lengths[0];
        uint32_t end_pos = 0u;
        matched = (L == 0u) ||
                  MatchFlatSegUtf8At(str, slen, 0u, cp.d_pat, cp.d_wmask, L, cp.case_insensitive,
                                     end_pos);
    } else if (op_kind == TENZZA_STR_OP_SUFFIX) {
        matched = MatchAnchoredEndFlatSegUtf8(str, slen, 0u, cp, 0u);
    } else if (op_kind == TENZZA_STR_OP_CONTAINS) {
        matched = FindEarliestFlatSegUtf8(str, slen, pos, cp, 0u);
    } else {
        matched = EvalMultiLikeGeneric(
            cp, slen == 0u,
            [&]() {
                const uint32_t off = cp.seg_offsets[0], L = cp.seg_lengths[0];
                uint32_t end_pos = 0u;
                return MatchFlatSegUtf8At(str, slen, 0u, cp.d_pat + off,
                                          cp.d_wmask ? (cp.d_wmask + off) : nullptr, L,
                                          cp.case_insensitive, end_pos) &&
                       end_pos == slen;
            },
            [&]() {
                const uint32_t off = cp.seg_offsets[0], L = cp.seg_lengths[0];
                uint32_t end_pos = 0u;
                if (L == 0u) return true;
                if (!MatchFlatSegUtf8At(str, slen, 0u, cp.d_pat + off,
                                        cp.d_wmask ? (cp.d_wmask + off) : nullptr, L,
                                        cp.case_insensitive, end_pos)) {
                    return false;
                }
                pos = end_pos;
                return true;
            },
            [&](uint32_t s) { return FindEarliestFlatSegUtf8(str, slen, pos, cp, s); },
            [&]() {
                return MatchAnchoredEndFlatSegUtf8(str, slen, pos, cp, cp.num_segments - 1u);
            });
    }
    return cp.negated ? !matched : matched;
}

__device__ __forceinline__ bool FlatEvalPredicate(int32_t op_kind, const uint8_t *str, uint32_t slen,
                                                  const CompiledPatternDev &cp,
                                                  const uint64_t *s_cm) {
    if (op_kind == TENZZA_STR_OP_EQ) {
        return (slen == cp.total_len) && (slen == 0u || BytesEqFast(str, cp.d_pat, slen));
    }
    if (op_kind == TENZZA_STR_OP_NEQ) {
        return (slen != cp.total_len) || (slen > 0u && !BytesEqFast(str, cp.d_pat, slen));
    }
    if (op_kind >= TENZZA_STR_OP_EQ && op_kind <= TENZZA_STR_OP_GE) {
        const uint32_t plen = cp.total_len, common = slen < plen ? slen : plen;
        int cmp = 0;
        uint32_t i = 0u;
        for (; i + 8u <= common; i += 8u) {
            const uint64_t wa = LoadU64Unaligned(str + i);
            const uint64_t wb = LoadU64Unaligned(cp.d_pat + i);
            if (wa != wb) {
                cmp = (ByteSwap64Dev(wa) < ByteSwap64Dev(wb)) ? -1 : 1;
                break;
            }
        }
        if (cmp == 0 && i + 4u <= common) {
            const uint32_t wa = LoadU32Unaligned(str + i);
            const uint32_t wb = LoadU32Unaligned(cp.d_pat + i);
            if (wa != wb) {
                cmp = (ByteSwap32Dev(wa) < ByteSwap32Dev(wb)) ? -1 : 1;
            } else {
                i += 4u;
            }
        }
        if (cmp == 0) {
            for (; i < common; ++i) {
                if (str[i] != cp.d_pat[i]) {
                    cmp = (str[i] < cp.d_pat[i]) ? -1 : 1;
                    break;
                }
            }
        }
        if (cmp == 0) cmp = (slen > plen) - (slen < plen);
        return EvalOrderCmp(op_kind, cmp);
    }
    if (cp.has_wildcard != 0u) {
        return FlatEvalLikeWildcardUtf8(op_kind, str, slen, cp);
    }
    uint32_t pos = 0u;
    bool matched = false;
    if (op_kind == TENZZA_STR_OP_PREFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (slen >= L) && (L == 0u || MatchFlatAt(str, 0u, cp.d_pat, cp.d_wmask, L, cp.case_insensitive));
    } else if (op_kind == TENZZA_STR_OP_SUFFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (slen >= L) && (L == 0u || MatchFlatAt(str, slen - L, cp.d_pat, cp.d_wmask, L, cp.case_insensitive));
    } else if (op_kind == TENZZA_STR_OP_CONTAINS) {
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

struct EmptySmem { uint32_t _unused; };
struct FlatSmemPred { uint64_t cm[256]; };
struct FlatSmemXform { uint64_t bytes[kBlockThreads]; };

// Aligned 8-byte / 4-byte bulk device byte copy with optional SWAR ASCII case-folding
// (coalesced STG.E.64 / STG.E.32 stores, zero out-of-bounds source reads, portable CUDA & ROCm HIP).
template <int CaseMode = 0>
__device__ __forceinline__ void CopyBytesBulk(uint8_t *__restrict__ dp,
                                              const uint8_t *__restrict__ sp,
                                              uint32_t len,
                                              const uint8_t *src_buf_base) {
    if constexpr (CaseMode == 3) {
        tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<false>(dp, sp, len);
    } else if constexpr (CaseMode == 4) {
        tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<true>(dp, sp, len);
    } else {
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
}

__device__ __forceinline__ uint32_t FindVNativeSegIdx(const NativeS1View &v, uint64_t abs_row) {
    uint32_t lo = 0u;
    uint32_t hi = v.num_segs;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint64_t rs = v.d_segs[mid].row_start;
        if (abs_row < rs) {
            hi = mid;
        } else if (abs_row >= rs + static_cast<uint64_t>(v.d_segs[mid].row_count)) {
            lo = mid + 1u;
        } else {
            return mid;
        }
    }
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ void UpdateCachedVNativeSeg(const NativeS1View &v, uint64_t base,
                                                       uint32_t &seg_idx,
                                                       VarcharNativeSegDesc &seg,
                                                       uint64_t &seg_end) {
    if (seg_idx < v.num_segs && base >= seg.row_start && base < seg_end) {
        return;
    }
    if (seg_idx < v.num_segs && seg_idx + 1u < v.num_segs) {
        const VarcharNativeSegDesc nxt = v.d_segs[seg_idx + 1u];
        const uint64_t nxt_end = nxt.row_start + static_cast<uint64_t>(nxt.row_count);
        if (base >= nxt.row_start && base < nxt_end) {
            ++seg_idx;
            seg = nxt;
            seg_end = nxt_end;
            return;
        }
    }
    seg_idx = FindVNativeSegIdx(v, base);
    if (seg_idx < v.num_segs) {
        seg = v.d_segs[seg_idx];
        seg_end = seg.row_start + static_cast<uint64_t>(seg.row_count);
    } else {
        seg_end = 0ULL;
    }
}

inline int32_t HandleEmptyOutput(int32_t op_kind, TenzzaColumnView *dst_out, int32_t device_id) {
    if (IsXformOp(op_kind) && dst_out->d_offs) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                       kScratchAlign, device_id);
        if (!sc) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        StreamSyncGuard guard(sc.stream());
        if (!fence.Wait(sc.stream())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.dirty = true;
        if (HipFail(hipMemsetAsync(dst_out->d_offs, 0, sizeof(uint32_t), sc.stream())) ||
            HipFail(hipStreamSynchronize(sc.stream()))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.dirty = false;
    }
    dst_out->row_count = dst_out->byte_count = 0u;
    dst_out->has_nulls = 0u;
    return TENZZA_STRING_OK;
}

inline int32_t CheckOutCap(uint64_t total_bytes, uint64_t n, TenzzaColumnView *dst_out) {
    if (total_bytes > kMaxU32 ||
        (total_bytes > 0u &&
         (!dst_out->d_data || (dst_out->byte_count != 0u && total_bytes > dst_out->byte_count)))) {
        dst_out->byte_count = total_bytes;
        dst_out->row_count = n;
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    return TENZZA_STRING_OK;
}

inline uint32_t NextPow2U32(uint64_t x) {
    uint64_t p = 1ULL;
    while (p < x && p < (1ULL << 31u)) p <<= 1u;
    return static_cast<uint32_t>(p);
}

inline int32_t BuildSliceParams(int32_t op_kind, const TenzzaLikePatternDesc *pattern_or_null,
                         const TenzzaStringSliceDesc *slice_or_null,
                         const TenzzaDelimitedCaptureSpec *capture_spec, SliceParamsDev &sp_desc) {
    sp_desc = SliceParamsDev{};
    if (op_kind == TENZZA_STR_OP_SUBSTRING_UTF8) {
        if (!slice_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
        if (slice_or_null->collation_is_non_binary != 0u) {
            return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
        }
        sp_desc.start_pos = slice_or_null->start_pos;
        sp_desc.slice_len = slice_or_null->slice_len;
        sp_desc.is_utf8 = slice_or_null->is_utf8 ? 1u : 0u;
    } else if (IsLeftRightOp(op_kind)) {
        if (!slice_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
        if (slice_or_null->collation_is_non_binary != 0u) {
            return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
        }
        sp_desc.slice_len = slice_or_null->slice_len;
        sp_desc.is_utf8 = 1u;
    } else if (IsTrimCharsOp(op_kind)) {
        if (!pattern_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
        if (pattern_or_null->collation_is_non_binary != 0u) {
            return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
        }
        if (pattern_or_null->total_pattern_bytes > 0u && !pattern_or_null->pattern_bytes) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        uint32_t off = 0u, len = pattern_or_null->total_pattern_bytes;
        if (pattern_or_null->num_segments == 1u) {
            if (static_cast<uint64_t>(pattern_or_null->seg_offsets[0]) +
                    pattern_or_null->seg_lengths[0] >
                pattern_or_null->total_pattern_bytes) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            off = pattern_or_null->seg_offsets[0];
            len = pattern_or_null->seg_lengths[0];
        } else if (pattern_or_null->num_segments > 1u) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (!tenzza::string::utf8_case::PrepareTrimCharsHost(
                (len > 0u) ? (pattern_or_null->pattern_bytes + off) : nullptr, len,
                sp_desc.trim_chars)) {
            return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        }
    } else if (op_kind == TENZZA_STR_OP_HOST_EXTRACT) {
        if (capture_spec == nullptr || !tenzza::tl::IsValidDelimitedCaptureSpec(*capture_spec)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        sp_desc.capture = *capture_spec;
        bool use_stop_set = false;
        uint8_t single_stop = 0u;
        uint64_t stop_lo = 0ULL, stop_hi = 0ULL;
        tenzza::tl::BuildStopCharMask128(sp_desc.capture, use_stop_set, single_stop, stop_lo, stop_hi);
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
    return TENZZA_STRING_OK;
}

struct LocalDictEligibility {
    bool eligible = false;
    bool has_any_local_dict = false;
    bool has_any_dict_fsst = false;
    bool weights_dense = true;
    bool has_all_null_local_dict = false;
    uint64_t extra_all_null_rows = 0ULL;
};

inline LocalDictEligibility CheckAllLocalDictEligibility(const GpuVarcharNativeCompCol &col) {
    const auto e = tenzza::storage::CheckVNativeDictEligibility(col, true);
    LocalDictEligibility out{};
    out.eligible = e.eligible;
    out.has_any_local_dict = e.has_any_local_dict;
    out.has_any_dict_fsst = e.has_any_dict_fsst;
    out.weights_dense = e.weights_dense;
    out.has_all_null_local_dict = e.has_all_null_local_dict;
    out.extra_all_null_rows = e.extra_all_null_rows;
    return out;
}

struct LocalDictPredPlan {
    bool use_swar = false;
    uint32_t swar_needle_len = 0u;
    std::vector<SegTile> dict_swar_t;
    std::vector<SegTile> dict_et;
    std::vector<SegTile> dict_fsst_et;
};

// ---------------------------------------------------------------------------
// Cross-TU Dispatch Contracts (implemented across string_compressed_pred_*.hip)
// ---------------------------------------------------------------------------

int32_t EvalNativeCompEmptyPred(const GpuVarcharNativeCompCol &col, bool want_non_empty,
                                bool direct_bitmask_mode, TenzzaColumnView *dst_out,
                                int32_t device_id);

int32_t EvalNativeCompCol(const GpuVarcharNativeCompCol &col, int32_t op_kind,
                          HostPreparedPattern &hp, const SliceParamsDev &sp_desc,
                          TenzzaColumnView *dst_out, int32_t device_id);

void BuildLocalDictPredPlan(const GpuVarcharNativeCompCol &col, int32_t op_kind,
                            const HostPreparedPattern &hp, LocalDictPredPlan &plan);

int32_t LaunchLocalDictPredEval(const GpuVarcharNativeCompCol &col, const NativeS1View &nv,
                                int32_t op_kind, HostPreparedPattern &hp,
                                const LocalDictPredPlan &plan, bool has_all_null_local_dict,
                                BumpAlloc &ba, hipStream_t stream, uint8_t *d_epred);

} // namespace tenzza::string::s1
