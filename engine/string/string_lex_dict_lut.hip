// SPDX-License-Identifier: Apache-2.0
// Pure native GPU GPU String Engine Layer S4:
// Exact-lexicographical order-preserving dictionary codes (0 = NULL, 1 = "", 2..U-1 = sorted
// distinct strings) with O(log U) binary-search code comparisons and bounded O(U) Predicate &
// Transform LUTs gathered in O(1) per row.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "tenzza_string_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "tilelang/tl_runtime.hpp"
#include "string/string_unicode_case_lut.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace tenzza::string::s4 {
namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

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

inline bool AddAligned(size_t &total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    const size_t min_raw = (raw == 0u) ? kScratchAlign : raw;
    if (min_raw > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
    return !AddOverflow(total, AlignUp(min_raw), &total);
}

inline bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

inline uint32_t GridBlocksFor(uint64_t items, uint32_t threads = kBlockThreads) {
    if (items == 0u) return 0u;
    const uint64_t blocks = (items + static_cast<uint64_t>(threads) - 1u) / threads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

inline int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_STRING_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_STRING_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_STRING_ERR_INVALID_ARG;
    return TENZZA_STRING_OK;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes > tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::HEAVY
               : tenzza::runtime::arena_pool::ExecLane::FAST;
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

struct StreamSyncGuard {
    hipStream_t stream = nullptr;
    bool synced = true;
    explicit StreamSyncGuard(hipStream_t s) : stream(s), synced(true) {}
    void MarkDirty() { synced = false; }
    void MarkSynced() { synced = true; }
    ~StreamSyncGuard() {
        if (!synced && stream != nullptr) {
            (void)hipStreamSynchronize(stream);
        }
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

inline bool IsOrderCompareOp(int32_t op) {
    return op >= TENZZA_STR_OP_EQ && op <= TENZZA_STR_OP_GE;
}

inline bool IsPatternPredOp(int32_t op) {
    return op >= TENZZA_STR_OP_CONTAINS && op <= TENZZA_STR_OP_LIKE_MULTI_PERCENT;
}

inline bool IsLengthOp(int32_t op) {
    return op == TENZZA_STR_OP_STRLEN_BYTES || op == TENZZA_STR_OP_LENGTH_UTF8;
}

inline bool IsTrimCharsOp(int32_t op) {
    return op == TENZZA_STR_OP_TRIM_CHARS || op == TENZZA_STR_OP_LTRIM_CHARS ||
           op == TENZZA_STR_OP_RTRIM_CHARS;
}

inline bool IsLeftRightOp(int32_t op) {
    return op == TENZZA_STR_OP_LEFT_UTF8 || op == TENZZA_STR_OP_RIGHT_UTF8;
}

inline bool IsUtf8BmpCaseOp(int32_t op) {
    return op == TENZZA_STR_OP_LOWER_UTF8_BMP || op == TENZZA_STR_OP_UPPER_UTF8_BMP;
}

inline bool IsStringTransformOp(int32_t op) {
    return op == TENZZA_STR_OP_HOST_EXTRACT || op == TENZZA_STR_OP_SUBSTRING_UTF8 ||
           IsTrimCharsOp(op) || IsLeftRightOp(op) || IsUtf8BmpCaseOp(op);
}

inline bool IsValidPredOutDType(int32_t dt) {
    return dt == TENZZA_DTYPE_BOOL || dt == TENZZA_DTYPE_U8;
}

inline bool IsValidLengthOutDType(int32_t dt) {
    return dt == TENZZA_DTYPE_I64 || dt == TENZZA_DTYPE_U64 || dt == TENZZA_DTYPE_I32 || dt == TENZZA_DTYPE_U32;
}

// ---------------------------------------------------------------------------
// Host Pattern & Slice Normalization
// ---------------------------------------------------------------------------

struct CompiledPatternDev {
    const uint8_t *d_pat = nullptr;
    const uint8_t *d_wmask = nullptr;
    const uint32_t *d_kmp_pi = nullptr;
    const uint64_t *d_char_mask = nullptr;
    uint32_t total_len = 0u;
    uint32_t num_segments = 0u;
    uint32_t seg_offsets[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint32_t seg_lengths[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint32_t seg_pi_base[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint8_t seg_bit_base[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint8_t anchored_start = 0u;
    uint8_t anchored_end = 0u;
    uint8_t negated = 0u;
    uint8_t has_wildcard = 0u;
    uint8_t use_shift_and = 0u;
    uint8_t case_insensitive = 0u;
    uint8_t _pad[2]{};
};

__host__ __device__ __forceinline__ uint8_t AsciiToLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

struct HostPreparedPattern {
    CompiledPatternDev dev{};
    std::vector<uint8_t> pat_bytes;
    std::vector<uint8_t> wmask_bytes;
    std::vector<uint32_t> kmp_pi;
    uint64_t char_mask[256]{};
    bool need_char_mask = false;
};

struct SliceParamsDev {
    int64_t start_pos = 1;
    int64_t slice_len = -1;
    uint8_t is_utf8 = 1u;
    uint8_t _pad[7]{};
    TenzzaDelimitedCaptureSpec capture{};
    tenzza::string::utf8_case::TrimCharsSpec trim_chars{};
};

int32_t PreparePatternHost(int32_t op_kind, const TenzzaLikePatternDesc *pat,
                           HostPreparedPattern &out) {
    out = HostPreparedPattern{};
    if (!pat) return TENZZA_STRING_ERR_INVALID_ARG;
    if (pat->collation_is_non_binary != 0u) return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    if (pat->total_pattern_bytes > 0u && !pat->pattern_bytes) return TENZZA_STRING_ERR_INVALID_ARG;

    if (op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT) {
        if (pat->num_segments > TENZZA_STRING_LIKE_MAX_SEGMENTS) return TENZZA_STRING_ERR_INVALID_ARG;
        out.dev.num_segments = pat->num_segments;
        out.dev.total_len = pat->total_pattern_bytes;
        out.dev.anchored_start = pat->anchored_start ? 1u : 0u;
        out.dev.anchored_end = pat->anchored_end ? 1u : 0u;
        out.dev.negated = pat->negated ? 1u : 0u;
        for (uint32_t s = 0u; s < pat->num_segments; ++s) {
            const uint64_t end =
                static_cast<uint64_t>(pat->seg_offsets[s]) + static_cast<uint64_t>(pat->seg_lengths[s]);
            if (end > static_cast<uint64_t>(pat->total_pattern_bytes)) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            out.dev.seg_offsets[s] = pat->seg_offsets[s];
            out.dev.seg_lengths[s] = pat->seg_lengths[s];
        }
        if (pat->total_pattern_bytes > 0u) {
            out.pat_bytes.assign(pat->pattern_bytes, pat->pattern_bytes + pat->total_pattern_bytes);
            if (pat->wildcard_mask) {
                out.wmask_bytes.resize(pat->total_pattern_bytes, 0u);
                for (uint32_t i = 0u; i < pat->total_pattern_bytes; ++i) {
                    const uint8_t w = pat->wildcard_mask[i] ? 1u : 0u;
                    out.wmask_bytes[i] = w;
                    if (w) out.dev.has_wildcard = 1u;
                }
            }
        }
    } else {
        uint32_t slice_off = 0u;
        uint32_t slice_len = pat->total_pattern_bytes;
        if (pat->num_segments == 1u) {
            const uint64_t end =
                static_cast<uint64_t>(pat->seg_offsets[0]) + static_cast<uint64_t>(pat->seg_lengths[0]);
            if (end > static_cast<uint64_t>(pat->total_pattern_bytes)) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
            slice_off = pat->seg_offsets[0];
            slice_len = pat->seg_lengths[0];
        } else if (pat->num_segments > 1u) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        out.dev.total_len = slice_len;
        out.dev.num_segments = 1u;
        out.dev.seg_offsets[0] = 0u;
        out.dev.seg_lengths[0] = slice_len;
        out.dev.negated = IsOrderCompareOp(op_kind) ? 0u : (pat->negated ? 1u : 0u);
        if (slice_len > 0u) {
            out.pat_bytes.assign(pat->pattern_bytes + slice_off,
                                 pat->pattern_bytes + slice_off + slice_len);
            if (!IsOrderCompareOp(op_kind) && pat->wildcard_mask) {
                out.wmask_bytes.resize(slice_len, 0u);
                for (uint32_t i = 0u; i < slice_len; ++i) {
                    const uint8_t w = pat->wildcard_mask[slice_off + i] ? 1u : 0u;
                    out.wmask_bytes[i] = w;
                    if (w) out.dev.has_wildcard = 1u;
                }
            }
        }
    }

    out.dev.case_insensitive = (!IsOrderCompareOp(op_kind) && pat->case_insensitive != 0u) ? 1u : 0u;
    if (out.dev.case_insensitive != 0u) {
        for (size_t i = 0u; i < out.pat_bytes.size(); ++i) {
            out.pat_bytes[i] = AsciiToLower(out.pat_bytes[i]);
        }
    }

    if (op_kind == TENZZA_STR_OP_CONTAINS || op_kind == TENZZA_STR_OP_LIKE_MULTI_PERCENT) {
        uint64_t sum_seg_len = 0ULL;
        for (uint32_t s = 0u; s < out.dev.num_segments; ++s) {
            sum_seg_len += static_cast<uint64_t>(out.dev.seg_lengths[s]);
        }
        if (sum_seg_len > 0ULL && sum_seg_len <= 64ULL) {
            std::memset(out.char_mask, 0, sizeof(out.char_mask));
            uint32_t bit = 0u;
            for (uint32_t s = 0u; s < out.dev.num_segments; ++s) {
                out.dev.seg_bit_base[s] = static_cast<uint8_t>(bit);
                const uint32_t off = out.dev.seg_offsets[s];
                const uint32_t len = out.dev.seg_lengths[s];
                for (uint32_t j = 0u; j < len; ++j) {
                    const uint64_t m = 1ULL << (bit + j);
                    const bool is_wc = (!out.wmask_bytes.empty() && out.wmask_bytes[off + j] != 0u);
                    if (is_wc) {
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
        } else if (sum_seg_len > 64ULL && out.dev.has_wildcard == 0u) {
            out.kmp_pi.resize(static_cast<size_t>(sum_seg_len), 0u);
            uint32_t base = 0u;
            for (uint32_t s = 0u; s < out.dev.num_segments; ++s) {
                out.dev.seg_pi_base[s] = base;
                const uint32_t off = out.dev.seg_offsets[s];
                const uint32_t len = out.dev.seg_lengths[s];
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

inline bool AddPatternScratchBytes(size_t &need, const HostPreparedPattern &hp) {
    if (!hp.pat_bytes.empty() && !AddAligned(need, hp.pat_bytes.size(), sizeof(uint8_t))) {
        return false;
    }
    if (!hp.wmask_bytes.empty() && !AddAligned(need, hp.wmask_bytes.size(), sizeof(uint8_t))) {
        return false;
    }
    if (!hp.kmp_pi.empty() && !AddAligned(need, hp.kmp_pi.size(), sizeof(uint32_t))) {
        return false;
    }
    if (hp.need_char_mask && !AddAligned(need, 256u, sizeof(uint64_t))) return false;
    return true;
}

inline int32_t UploadPatternToScratch(HostPreparedPattern &hp, BumpAlloc &ba, hipStream_t stream) {
    if (!hp.pat_bytes.empty()) {
        uint8_t *d_p = ba.Alloc<uint8_t>(hp.pat_bytes.size());
        if (!d_p) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpyAsync(d_p, hp.pat_bytes.data(), hp.pat_bytes.size(),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        hp.dev.d_pat = d_p;
    }
    if (!hp.wmask_bytes.empty()) {
        uint8_t *d_w = ba.Alloc<uint8_t>(hp.wmask_bytes.size());
        if (!d_w) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpyAsync(d_w, hp.wmask_bytes.data(), hp.wmask_bytes.size(),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        hp.dev.d_wmask = d_w;
    }
    if (!hp.kmp_pi.empty()) {
        uint32_t *d_pi = ba.Alloc<uint32_t>(hp.kmp_pi.size());
        if (!d_pi) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpyAsync(d_pi, hp.kmp_pi.data(), hp.kmp_pi.size() * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        hp.dev.d_kmp_pi = d_pi;
    }
    if (hp.need_char_mask) {
        uint64_t *d_cm = ba.Alloc<uint64_t>(256u);
        if (!d_cm) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpyAsync(d_cm, hp.char_mask, 256u * sizeof(uint64_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        hp.dev.d_char_mask = d_cm;
    }
    return TENZZA_STRING_OK;
}

// ---------------------------------------------------------------------------
// Portable Device Helpers (wave32/wave64 safe)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void PackBlockValidBits(uint8_t *s_valid, uint8_t valid_flag,
                                                   uint64_t block_row, uint64_t total_rows,
                                                   uint64_t *dst_valid) {
    if (!dst_valid) return;
    const uint32_t tid = threadIdx.x;
    s_valid[tid] = valid_flag;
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

__device__ __forceinline__ void WriteLenTyped(void *dst, int32_t dtype, uint64_t row, uint32_t v) {
    switch (dtype) {
    case TENZZA_DTYPE_I64: static_cast<int64_t *>(dst)[row] = static_cast<int64_t>(v); break;
    case TENZZA_DTYPE_U64: static_cast<uint64_t *>(dst)[row] = static_cast<uint64_t>(v); break;
    case TENZZA_DTYPE_I32: static_cast<int32_t *>(dst)[row] = static_cast<int32_t>(v); break;
    case TENZZA_DTYPE_U32: static_cast<uint32_t *>(dst)[row] = v; break;
    default: break;
    }
}

__device__ __forceinline__ bool ReadDictSpan(const uint32_t *offsets, const uint32_t *lengths,
                                             uint64_t byte_count, uint64_t code, uint32_t &out_off,
                                             uint32_t &out_len) {
    const uint32_t off = offsets[code];
    uint32_t len = 0u;
    if (lengths) {
        len = lengths[code];
    } else {
        const uint32_t end_off = offsets[code + 1u];
        if (end_off < off) return false;
        len = end_off - off;
    }
    if (byte_count > 0u && static_cast<uint64_t>(off) + static_cast<uint64_t>(len) > byte_count) {
        return false;
    }
    out_off = off;
    out_len = len;
    return true;
}

__device__ __forceinline__ int CompareBytesUnsigned(const uint8_t *a, uint32_t la, const uint8_t *b,
                                                    uint32_t lb) {
    const uint32_t common = la < lb ? la : lb;
    for (uint32_t i = 0u; i < common; ++i) {
        if (a[i] != b[i]) return static_cast<int>(a[i]) - static_cast<int>(b[i]);
    }
    return (la > lb) - (la < lb);
}

__device__ __forceinline__ uint32_t CountUtf8Swar(const uint8_t *bytes, uint32_t len) {
    uint32_t cont = 0u;
    uint32_t pos = 0u;
    while (pos < len && (reinterpret_cast<uintptr_t>(bytes + pos) & 7u) != 0u) {
        cont += ((bytes[pos] & 0xC0u) == 0x80u) ? 1u : 0u;
        ++pos;
    }
    while (pos + 8u <= len) {
        const uint64_t w = *reinterpret_cast<const uint64_t *>(bytes + pos);
        const uint64_t m = w & ~(w << 1u) & 0x8080808080808080ULL;
        cont += static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(m)));
        pos += 8u;
    }
    while (pos < len) {
        cont += ((bytes[pos] & 0xC0u) == 0x80u) ? 1u : 0u;
        ++pos;
    }
    return len - cont;
}

// Parameterized anchored delimited capture span extractor (exact RE2 semantics).
__device__ __forceinline__ void ExtractDelimitedCaptureSlice(
    const uint8_t *bytes, uint32_t byte_len, const TenzzaDelimitedCaptureSpec &spec,
    uint32_t &rel_off, uint32_t &out_len) {
    const uint64_t span = tenzza::tl::ExtractDelimitedCaptureSpan(bytes, 0u, byte_len, spec);
    const uint32_t b = static_cast<uint32_t>(span >> 32u);
    const uint32_t e = static_cast<uint32_t>(span & 0xFFFFFFFFULL);
    rel_off = b;
    out_len = (e >= b) ? (e - b) : 0u;
}

__device__ __forceinline__ void ComputeDuckDbSliceRange(uint32_t unit_count, int64_t start_pos,
                                                        int64_t slice_len, uint32_t &out_start,
                                                        uint32_t &out_end) {
    out_start = 0u;
    out_end = 0u;
    if (unit_count == 0u || slice_len == 0) return;

    const int64_t n = static_cast<int64_t>(unit_count);
    int64_t pos0 = 0;
    if (start_pos > 0) {
        pos0 = start_pos - 1;
    } else if (start_pos == 0) {
        pos0 = -1;
    } else {
        pos0 = n + start_pos;
    }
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
        out_start = 0u;
        out_end = (rem >= static_cast<uint64_t>(unit_count)) ? unit_count
                                                             : static_cast<uint32_t>(rem);
        return;
    }

    const uint32_t s = static_cast<uint32_t>(pos0);
    const uint64_t avail = static_cast<uint64_t>(unit_count - s);
    const uint64_t ulen = static_cast<uint64_t>(slice_len);
    out_start = s;
    out_end = (ulen >= avail) ? unit_count : static_cast<uint32_t>(s + static_cast<uint32_t>(ulen));
}

__device__ __forceinline__ void ExtractSubstrSlice(const uint8_t *bytes, uint32_t byte_len,
                                                   const SliceParamsDev &sp, uint32_t &rel_off,
                                                   uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    if (byte_len == 0u || sp.slice_len == 0) return;
    if (sp.is_utf8 == 0u) {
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

    uint32_t cp = 0u;
    uint32_t byte_start = 0u;
    uint32_t byte_end = byte_len;
    bool found_start = false;
    for (uint32_t i = 0u; i < byte_len; ++i) {
        if ((bytes[i] & 0xC0u) != 0x80u) {
            if (!found_start && cp == cs) {
                byte_start = i;
                found_start = true;
            }
            if (cp == ce) {
                byte_end = i;
                break;
            }
            ++cp;
        }
    }
    if (!found_start) return;
    rel_off = byte_start;
    out_len = (byte_end >= byte_start) ? (byte_end - byte_start) : 0u;
}

__device__ __forceinline__ bool MatchFlatAt(const uint8_t *str, uint32_t pos, const uint8_t *pat,
                                            const uint8_t *wmask, uint32_t len, uint8_t ci) {
    if (!wmask) {
        for (uint32_t i = 0u; i < len; ++i) {
            const uint8_t sb = ci ? AsciiToLower(str[pos + i]) : str[pos + i];
            if (sb != pat[i]) return false;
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

__device__ __forceinline__ bool FindEarliestFlat(const uint8_t *str, uint32_t start_pos,
                                                 uint32_t str_len, const CompiledPatternDev &cp,
                                                 uint32_t seg_idx, const uint64_t *s_cm,
                                                 uint32_t &out_end_pos) {
    const uint32_t L = cp.seg_lengths[seg_idx];
    if (L == 0u) {
        out_end_pos = start_pos;
        return true;
    }
    if (start_pos > str_len || str_len - start_pos < L) return false;

    if (cp.use_shift_and && s_cm != nullptr) {
        const uint32_t bbase = static_cast<uint32_t>(cp.seg_bit_base[seg_idx]);
        const uint64_t accept = 1ULL << (L - 1u);
        uint64_t state = 0ULL;
        for (uint32_t i = start_pos; i < str_len; ++i) {
            state = ((state << 1u) | 1ULL) & (s_cm[str[i]] >> bbase);
            if (state & accept) {
                out_end_pos = i + 1u;
                return true;
            }
        }
        return false;
    }

    const uint32_t off = cp.seg_offsets[seg_idx];
    const uint8_t *seg_pat = cp.d_pat + off;
    if (cp.has_wildcard == 0u && cp.d_kmp_pi != nullptr) {
        const uint32_t *pi = cp.d_kmp_pi + cp.seg_pi_base[seg_idx];
        uint32_t q = 0u;
        for (uint32_t i = start_pos; i < str_len; ++i) {
            const uint8_t b = cp.case_insensitive ? AsciiToLower(str[i]) : str[i];
            while (q > 0u && seg_pat[q] != b) q = pi[q - 1u];
            if (seg_pat[q] == b) ++q;
            if (q == L) {
                out_end_pos = i + 1u;
                return true;
            }
        }
        return false;
    }

    const uint8_t *seg_wm = cp.d_wmask ? (cp.d_wmask + off) : nullptr;
    const uint32_t limit = str_len - L;
    for (uint32_t i = start_pos; i <= limit; ++i) {
        if (MatchFlatAt(str, i, seg_pat, seg_wm, L, cp.case_insensitive)) {
            out_end_pos = i + L;
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ bool EvalPatternOnEntry(int32_t op_kind, const uint8_t *str,
                                                   uint32_t str_len, const CompiledPatternDev &cp,
                                                   const uint64_t *s_cm) {
    bool matched = false;
    if (op_kind == TENZZA_STR_OP_PREFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (str_len >= L) &&
                  (L == 0u || MatchFlatAt(str, 0u, cp.d_pat, cp.d_wmask, L, cp.case_insensitive));
    } else if (op_kind == TENZZA_STR_OP_SUFFIX) {
        const uint32_t L = cp.seg_lengths[0];
        matched = (str_len >= L) &&
                  (L == 0u ||
                   MatchFlatAt(str, str_len - L, cp.d_pat, cp.d_wmask, L, cp.case_insensitive));
    } else if (op_kind == TENZZA_STR_OP_CONTAINS) {
        uint32_t end_pos = 0u;
        matched = FindEarliestFlat(str, 0u, str_len, cp, 0u, s_cm, end_pos);
    } else {
        const uint32_t K = cp.num_segments;
        if (K == 0u) {
            matched = (cp.anchored_start && cp.anchored_end) ? (str_len == 0u) : true;
        } else if (K == 1u && cp.anchored_start && cp.anchored_end) {
            const uint32_t off = cp.seg_offsets[0];
            const uint32_t L = cp.seg_lengths[0];
            matched = (str_len == L) &&
                      (L == 0u || MatchFlatAt(str, 0u, cp.d_pat + off,
                                              cp.d_wmask ? (cp.d_wmask + off) : nullptr, L,
                                              cp.case_insensitive));
        } else {
            matched = true;
            uint32_t pos = 0u;
            uint32_t first_mid = 0u;
            if (cp.anchored_start) {
                const uint32_t off = cp.seg_offsets[0];
                const uint32_t L = cp.seg_lengths[0];
                if (str_len < L ||
                    (L > 0u && !MatchFlatAt(str, 0u, cp.d_pat + off,
                                            cp.d_wmask ? (cp.d_wmask + off) : nullptr, L,
                                            cp.case_insensitive))) {
                    matched = false;
                } else {
                    pos = L;
                    first_mid = 1u;
                }
            }
            const uint32_t last_mid = cp.anchored_end ? (K - 1u) : K;
            for (uint32_t s = first_mid; matched && s < last_mid; ++s) {
                uint32_t end_pos = pos;
                if (!FindEarliestFlat(str, pos, str_len, cp, s, s_cm, end_pos)) {
                    matched = false;
                } else {
                    pos = end_pos;
                }
            }
            if (matched && cp.anchored_end) {
                const uint32_t off = cp.seg_offsets[K - 1u];
                const uint32_t L = cp.seg_lengths[K - 1u];
                if (str_len < L || str_len - L < pos ||
                    (L > 0u && !MatchFlatAt(str, str_len - L, cp.d_pat + off,
                                            cp.d_wmask ? (cp.d_wmask + off) : nullptr, L,
                                            cp.case_insensitive))) {
                    matched = false;
                }
            }
        }
    }
    return cp.negated ? !matched : matched;
}

// ---------------------------------------------------------------------------
// Path A: Exact-Lex O(log U) Binary Search + O(1)/row Code Comparison
// ---------------------------------------------------------------------------

// Single-thread GPU binary search over sorted dictionary entries [1, dict_size).
// Writes d_bounds[0] = lower_bound(pat), d_bounds[1] = upper_bound(pat).
__global__ void LexDictBinarySearchKernel(const uint8_t *__restrict__ dict_chars,
                                          const uint32_t *__restrict__ dict_offsets,
                                          const uint32_t *__restrict__ dict_lengths,
                                          uint64_t dict_size, uint64_t dict_bytes,
                                          const uint8_t *__restrict__ pat_bytes, uint32_t pat_len,
                                          uint32_t *__restrict__ d_bounds,
                                          uint32_t *__restrict__ d_flags) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    if (dict_size <= 1u) {
        d_bounds[0] = static_cast<uint32_t>(dict_size);
        d_bounds[1] = static_cast<uint32_t>(dict_size);
        return;
    }

    // lower_bound: first code in [1, dict_size) with dict[code] >= pat
    uint64_t lo = 1u;
    uint64_t hi = dict_size;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        uint32_t off = 0u, len = 0u;
        if (!ReadDictSpan(dict_offsets, dict_lengths, dict_bytes, mid, off, len)) {
            atomicOr(&d_flags[0], 1u);
            d_bounds[0] = static_cast<uint32_t>(dict_size);
            d_bounds[1] = static_cast<uint32_t>(dict_size);
            return;
        }
        const uint8_t *sp = (len > 0u) ? (dict_chars + off) : nullptr;
        if (CompareBytesUnsigned(sp, len, pat_bytes, pat_len) < 0) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    const uint64_t lb = lo;

    // upper_bound: first code in [lb, dict_size) with dict[code] > pat
    lo = lb;
    hi = dict_size;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        uint32_t off = 0u, len = 0u;
        if (!ReadDictSpan(dict_offsets, dict_lengths, dict_bytes, mid, off, len)) {
            atomicOr(&d_flags[0], 1u);
            d_bounds[0] = static_cast<uint32_t>(dict_size);
            d_bounds[1] = static_cast<uint32_t>(dict_size);
            return;
        }
        const uint8_t *sp = (len > 0u) ? (dict_chars + off) : nullptr;
        if (CompareBytesUnsigned(sp, len, pat_bytes, pat_len) <= 0) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    d_bounds[0] = static_cast<uint32_t>(lb);
    d_bounds[1] = static_cast<uint32_t>(lo);
}

__global__ void LexDictOrderCompareKernel(const uint32_t *__restrict__ d_row_codes,
                                          uint64_t row_count, uint64_t dict_size,
                                          const uint64_t *__restrict__ dict_valid, int32_t op_kind,
                                          const uint32_t *__restrict__ d_bounds,
                                          uint8_t *__restrict__ dst_bool,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint32_t lb = d_bounds[0];
    const uint32_t ub = d_bounds[1];
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint32_t code = d_row_codes[row];
            if (static_cast<uint64_t>(code) >= dict_size) {
                dst_bool[row] = 0u;
                local_oob = 1u;
            } else if (code == 0u ||
                       (dict_valid && !tenzza::runtime::prim::BitmaskRowValid(dict_valid, code))) {
                dst_bool[row] = 0u;
                local_null = 1u;
            } else {
                bool res = false;
                switch (op_kind) {
                case TENZZA_STR_OP_EQ: res = (code >= lb && code < ub); break;
                case TENZZA_STR_OP_NEQ: res = (code < lb || code >= ub); break;
                case TENZZA_STR_OP_LT: res = (code < lb); break;
                case TENZZA_STR_OP_LE: res = (code < ub); break;
                case TENZZA_STR_OP_GT: res = (code >= ub); break;
                case TENZZA_STR_OP_GE: res = (code >= lb); break;
                default: break;
                }
                dst_bool[row] = res ? 1u : 0u;
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_oob) atomicOr(&d_flags[0], 1u);
    if (local_null) atomicOr(&d_flags[1], 1u);
}

// ---------------------------------------------------------------------------
// Path B: Bounded Predicate Bitset LUT (O(U) Eval + 1 L1/L2 Gather/Row)
// ---------------------------------------------------------------------------

__global__ void LexDictBuildPredLutKernel(const uint8_t *__restrict__ dict_chars,
                                          const uint32_t *__restrict__ dict_offsets,
                                          const uint32_t *__restrict__ dict_lengths,
                                          const uint64_t *__restrict__ dict_valid,
                                          uint64_t dict_size, uint64_t dict_bytes, int32_t op_kind,
                                          CompiledPatternDev cp, uint32_t *__restrict__ d_lut_bits,
                                          uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_res[kBlockThreads];
    __shared__ uint64_t s_cm[256];
    const uint32_t tid = threadIdx.x;
    if (cp.use_shift_and && cp.d_char_mask) s_cm[tid] = cp.d_char_mask[tid];
    __syncthreads();
    const uint64_t *cm_ptr = (cp.use_shift_and && cp.d_char_mask) ? s_cm : nullptr;

    uint32_t local_err = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_c = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; block_c < dict_size;
         block_c += block_stride) {
        const uint64_t c = block_c + tid;
        uint8_t match_bit = 0u;
        if (c > 0u && c < dict_size &&
            (!dict_valid || tenzza::runtime::prim::BitmaskRowValid(dict_valid, c))) {
            uint32_t off = 0u, len = 0u;
            if (!ReadDictSpan(dict_offsets, dict_lengths, dict_bytes, c, off, len)) {
                local_err = 1u;
            } else {
                const uint8_t *sp = (len > 0u) ? (dict_chars + off) : nullptr;
                match_bit = EvalPatternOnEntry(op_kind, sp, len, cp, cm_ptr) ? 1u : 0u;
            }
        }
        s_res[tid] = match_bit;
        __syncthreads();
        if (tid < 8u) {
            const uint64_t word_idx = (block_c >> 5u) + static_cast<uint64_t>(tid);
            if ((word_idx << 5u) < dict_size) {
                uint32_t word = 0u;
                const uint32_t base = tid * 32u;
                for (uint32_t b = 0u; b < 32u; ++b) {
                    if (s_res[base + b] != 0u) word |= (1u << b);
                }
                d_lut_bits[word_idx] = word;
            }
        }
        __syncthreads();
    }
    if (local_err) atomicOr(&d_flags[0], 1u);
}

__global__ void LexDictGatherPredLutKernel(const uint32_t *__restrict__ d_row_codes,
                                           uint64_t row_count, uint64_t dict_size,
                                           const uint64_t *__restrict__ dict_valid,
                                           const uint32_t *__restrict__ d_lut_bits,
                                           uint8_t *__restrict__ dst_bool,
                                           uint64_t *__restrict__ dst_valid,
                                           uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint32_t code = d_row_codes[row];
            if (static_cast<uint64_t>(code) >= dict_size) {
                dst_bool[row] = 0u;
                local_oob = 1u;
            } else if (code == 0u ||
                       (dict_valid && !tenzza::runtime::prim::BitmaskRowValid(dict_valid, code))) {
                dst_bool[row] = 0u;
                local_null = 1u;
            } else {
                dst_bool[row] = static_cast<uint8_t>((d_lut_bits[code >> 5u] >> (code & 31u)) & 1u);
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_oob) atomicOr(&d_flags[0], 1u);
    if (local_null) atomicOr(&d_flags[1], 1u);
}

// ---------------------------------------------------------------------------
// Path C: Bounded Transform LUTs (STRLEN / LENGTH_UTF8 / HOST / SUBSTRING_UTF8)
// ---------------------------------------------------------------------------

__global__ void LexDictBuildLenLutKernel(const uint8_t *__restrict__ dict_chars,
                                         const uint32_t *__restrict__ dict_offsets,
                                         const uint32_t *__restrict__ dict_lengths,
                                         const uint64_t *__restrict__ dict_valid,
                                         uint64_t dict_size, uint64_t dict_bytes, int32_t op_kind,
                                         uint32_t *__restrict__ d_len_lut,
                                         uint32_t *__restrict__ d_flags) {
    uint32_t local_err = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t c = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; c < dict_size;
         c += stride) {
        if (c == 0u || (dict_valid && !tenzza::runtime::prim::BitmaskRowValid(dict_valid, c))) {
            d_len_lut[c] = 0u;
            continue;
        }
        uint32_t off = 0u, len = 0u;
        if (!ReadDictSpan(dict_offsets, dict_lengths, dict_bytes, c, off, len)) {
            d_len_lut[c] = 0u;
            local_err = 1u;
        } else {
            d_len_lut[c] = (op_kind == TENZZA_STR_OP_LENGTH_UTF8 && len > 0u)
                               ? CountUtf8Swar(dict_chars + off, len)
                               : len;
        }
    }
    if (local_err) atomicOr(&d_flags[0], 1u);
}

__global__ void LexDictGatherLenLutKernel(const uint32_t *__restrict__ d_row_codes,
                                          uint64_t row_count, uint64_t dict_size,
                                          const uint64_t *__restrict__ dict_valid,
                                          const uint32_t *__restrict__ d_len_lut, int32_t out_dtype,
                                          void *__restrict__ dst_data,
                                          uint64_t *__restrict__ dst_valid,
                                          uint32_t *__restrict__ d_flags) {
    __shared__ uint8_t s_valid[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        if (row < row_count) {
            const uint32_t code = d_row_codes[row];
            if (static_cast<uint64_t>(code) >= dict_size) {
                WriteLenTyped(dst_data, out_dtype, row, 0u);
                local_oob = 1u;
            } else if (code == 0u ||
                       (dict_valid && !tenzza::runtime::prim::BitmaskRowValid(dict_valid, code))) {
                WriteLenTyped(dst_data, out_dtype, row, 0u);
                local_null = 1u;
            } else {
                WriteLenTyped(dst_data, out_dtype, row, d_len_lut[code]);
                vf = 1u;
            }
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }
    if (local_oob) atomicOr(&d_flags[0], 1u);
    if (local_null) atomicOr(&d_flags[1], 1u);
}

constexpr uint32_t kDictEntryUnsupportedSentinel = 0xFFFFFFFFu;

__global__ void LexDictBuildSliceLutKernel(const uint8_t *__restrict__ dict_chars,
                                           const uint32_t *__restrict__ dict_offsets,
                                           const uint32_t *__restrict__ dict_lengths,
                                           const uint64_t *__restrict__ dict_valid,
                                           uint64_t dict_size, uint64_t dict_bytes, int32_t op_kind,
                                           SliceParamsDev sp, uint32_t *__restrict__ d_dict_off,
                                           uint32_t *__restrict__ d_dict_len,
                                           uint32_t *__restrict__ d_flags) {
    uint32_t local_err = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t c = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; c < dict_size;
         c += stride) {
        if (c == 0u || (dict_valid && !tenzza::runtime::prim::BitmaskRowValid(dict_valid, c))) {
            d_dict_off[c] = 0u;
            d_dict_len[c] = 0u;
            continue;
        }
        uint32_t off = 0u, len = 0u;
        if (!ReadDictSpan(dict_offsets, dict_lengths, dict_bytes, c, off, len)) {
            d_dict_off[c] = 0u;
            d_dict_len[c] = 0u;
            local_err = 1u;
        } else {
            uint32_t rel = 0u, out_l = 0u;
            bool unsup = false;
            if (len > 0u) {
                if (op_kind == TENZZA_STR_OP_HOST_EXTRACT) {
                    ExtractDelimitedCaptureSlice(dict_chars + off, len, sp.capture, rel, out_l);
                } else if (op_kind == TENZZA_STR_OP_TRIM_CHARS ||
                           op_kind == TENZZA_STR_OP_LTRIM_CHARS ||
                           op_kind == TENZZA_STR_OP_RTRIM_CHARS) {
                    tenzza::string::utf8_case::ComputeTrimCharsSpan(
                        dict_chars + off, len, sp.trim_chars,
                        op_kind != TENZZA_STR_OP_RTRIM_CHARS,
                        op_kind != TENZZA_STR_OP_LTRIM_CHARS, rel, out_l);
                } else if (op_kind == TENZZA_STR_OP_LEFT_UTF8 ||
                           op_kind == TENZZA_STR_OP_RIGHT_UTF8) {
                    tenzza::string::utf8_case::ComputeLeftRightSpanUtf8(
                        dict_chars + off, len, sp.slice_len,
                        op_kind == TENZZA_STR_OP_RIGHT_UTF8, rel, out_l);
                } else if (op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP) {
                    unsup = !tenzza::string::utf8_case::MeasureUtf8CaseSpan<false>(dict_chars + off, len, out_l);
                    rel = 0u;
                } else if (op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP) {
                    unsup = !tenzza::string::utf8_case::MeasureUtf8CaseSpan<true>(dict_chars + off, len, out_l);
                    rel = 0u;
                } else {
                    ExtractSubstrSlice(dict_chars + off, len, sp, rel, out_l);
                }
            }
            if (unsup) {
                d_dict_off[c] = 0u;
                d_dict_len[c] = kDictEntryUnsupportedSentinel;
            } else {
                d_dict_off[c] = (out_l > 0u) ? (off + rel) : 0u;
                d_dict_len[c] = out_l;
            }
        }
    }
    if (local_err) atomicOr(&d_flags[0], 1u);
}

__global__ void LexDictGatherSliceMetaKernel(const uint32_t *__restrict__ d_row_codes,
                                             uint64_t row_count, uint64_t dict_size,
                                             const uint64_t *__restrict__ dict_valid,
                                             const uint32_t *__restrict__ d_dict_len,
                                             uint32_t *__restrict__ d_row_len,
                                             uint32_t *__restrict__ dst_lengths,
                                             uint64_t *__restrict__ dst_valid,
                                             uint32_t *__restrict__ d_flags,
                                             unsigned long long *__restrict__ d_total_bytes) {
    __shared__ uint8_t s_valid[kBlockThreads];
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_row_len[row_count] = 0u;

    uint32_t local_oob = 0u;
    uint32_t local_null = 0u;
    uint32_t local_unsup = 0u;
    uint64_t thread_bytes = 0ULL;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t block_row = static_cast<uint64_t>(blockIdx.x) * kBlockThreads;
         block_row < row_count; block_row += block_stride) {
        const uint64_t row = block_row + tid;
        uint8_t vf = 0u;
        uint32_t len = 0u;
        if (row < row_count) {
            const uint32_t code = d_row_codes[row];
            if (static_cast<uint64_t>(code) >= dict_size) {
                local_oob = 1u;
            } else if (code == 0u ||
                       (dict_valid && !tenzza::runtime::prim::BitmaskRowValid(dict_valid, code))) {
                local_null = 1u;
            } else {
                const uint32_t dl = d_dict_len[code];
                if (dl == kDictEntryUnsupportedSentinel) {
                    local_unsup = 1u;
                    len = 0u;
                } else {
                    len = dl;
                    vf = 1u;
                    thread_bytes += static_cast<uint64_t>(len);
                }
            }
            d_row_len[row] = len;
            if (dst_lengths) dst_lengths[row] = len;
        }
        PackBlockValidBits(s_valid, vf, block_row, row_count, dst_valid);
    }

    s_bytes[tid] = thread_bytes;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
    if (local_oob) atomicOr(&d_flags[0], 1u);
    if (local_null) atomicOr(&d_flags[1], 1u);
    if (local_unsup) atomicOr(&d_flags[2], 1u);
}

template <int CaseMode = 0>
__global__ void LexDictGatherSliceCopyKernel(const uint32_t *__restrict__ d_row_codes,
                                             const uint8_t *__restrict__ dict_chars,
                                             const uint32_t *__restrict__ d_dict_off,
                                             const uint32_t *__restrict__ dst_offsets,
                                             const uint32_t *__restrict__ d_row_len,
                                             uint64_t row_count, uint8_t *__restrict__ dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         row < row_count; row += stride) {
        const uint32_t len = d_row_len[row];
        if (len == 0u) continue;
        const uint8_t *sp = dict_chars + d_dict_off[d_row_codes[row]];
        uint8_t *dp = dst_chars + dst_offsets[row];
        if constexpr (CaseMode == 1) {
            tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<false>(dp, sp, len);
        } else if constexpr (CaseMode == 2) {
            tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<true>(dp, sp, len);
        } else {
            for (uint32_t k = 0u; k < len; ++k) dp[k] = sp[k];
        }
    }
}

int32_t HandleEmptyLexOutput(int32_t op_kind, TenzzaColumnView *dst_out, int32_t device_id) {
    if (IsStringTransformOp(op_kind) && dst_out->d_offs != nullptr) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                       kScratchAlign, device_id);
        if (!sc) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        guard.MarkDirty();
        if (HipFail(hipMemsetAsync(dst_out->d_offs, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.MarkSynced();
    }
    dst_out->row_count = 0u;
    dst_out->byte_count = 0u;
    dst_out->has_nulls = 0u;
    return TENZZA_STRING_OK;
}

} // namespace
} // namespace tenzza::string::s4

extern "C" int32_t tenzza_string_lex_dict_eval_capture(const uint32_t *d_row_codes, uint64_t row_count,
                                                const TenzzaColumnView *dict_strings,
                                                int32_t op_kind,
                                                const TenzzaLikePatternDesc *pattern_or_null,
                                                const TenzzaStringSliceDesc *slice_or_null,
                                                const TenzzaDelimitedCaptureSpec *capture_spec,
                                                TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::string::s4;

    // Mandatory collation guard: fail closed before any device or memory work.
    if ((pattern_or_null && pattern_or_null->collation_is_non_binary != 0u) ||
        (slice_or_null && slice_or_null->collation_is_non_binary != 0u)) {
        return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    }

    if (!dict_strings || !dst_out) return TENZZA_STRING_ERR_INVALID_ARG;
    if (dict_strings->storage_kind != TENZZA_STORAGE_FLAT ||
        dict_strings->dtype != TENZZA_DTYPE_VARCHAR || dst_out->storage_kind != TENZZA_STORAGE_FLAT) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    const bool is_order = IsOrderCompareOp(op_kind);
    const bool is_pat = IsPatternPredOp(op_kind);
    const bool is_len = IsLengthOp(op_kind);
    const bool is_xform = IsStringTransformOp(op_kind);
    if (!is_order && !is_pat && !is_len && !is_xform) return TENZZA_STRING_ERR_UNSUPPORTED_OP;

    if ((is_order || is_pat) && !IsValidPredOutDType(dst_out->dtype)) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (is_len && !IsValidLengthOutDType(dst_out->dtype)) return TENZZA_STRING_ERR_INVALID_ARG;
    if (is_xform && dst_out->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;

    HostPreparedPattern hp;
    if (is_order || is_pat) {
        const int32_t prc = PreparePatternHost(op_kind, pattern_or_null, hp);
        if (prc != TENZZA_STRING_OK) return prc;
    }

    SliceParamsDev sp_desc{};
    if (op_kind == TENZZA_STR_OP_SUBSTRING_UTF8) {
        if (!slice_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
        sp_desc.start_pos = slice_or_null->start_pos;
        sp_desc.slice_len = slice_or_null->slice_len;
        sp_desc.is_utf8 = slice_or_null->is_utf8 ? 1u : 0u;
    } else if (IsLeftRightOp(op_kind)) {
        if (!slice_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
        sp_desc.slice_len = slice_or_null->slice_len;
        sp_desc.is_utf8 = 1u;
    } else if (IsTrimCharsOp(op_kind)) {
        if (!pattern_or_null) return TENZZA_STRING_ERR_INVALID_ARG;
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
    }

    const int32_t drc = ValidateDevice(device_id);
    if (drc != TENZZA_STRING_OK) return drc;

    if (row_count == 0u) return HandleEmptyLexOutput(op_kind, dst_out, device_id);

    const uint64_t dict_size = dict_strings->row_count;
    if (!d_row_codes || dict_size == 0u || !dict_strings->d_offs) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (dict_strings->byte_count > 0u && !dict_strings->d_data) return TENZZA_STRING_ERR_INVALID_ARG;
    if ((is_order || is_pat || is_len) && !dst_out->d_data) return TENZZA_STRING_ERR_INVALID_ARG;
    if (is_xform && !dst_out->d_offs) return TENZZA_STRING_ERR_INVALID_ARG;
    if (dict_size > kMaxU32) return TENZZA_STRING_ERR_INVALID_ARG;

    const auto *dict_chars = static_cast<const uint8_t *>(dict_strings->d_data);
    const uint32_t row_grid = GridBlocksFor(row_count);
    const uint32_t dict_grid = GridBlocksFor(dict_size);

    // Path A: Exact-Lex Order Comparison via O(log U) binary search + O(1)/row integer compare.
    if (is_order) {
        size_t need = kScratchAlign * 2u;
        if (!AddPatternScratchBytes(need, hp)) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
        uint32_t *d_bounds = ba.Alloc<uint32_t>(2u);
        if (!d_flags || !d_bounds) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        guard.MarkDirty();
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const int32_t prc = UploadPatternToScratch(hp, ba, stream);
        if (prc != TENZZA_STRING_OK) return prc;

        LexDictBinarySearchKernel<<<1, 1, 0, stream>>>(
            dict_chars, dict_strings->d_offs, dict_strings->d_lens, dict_size,
            dict_strings->byte_count, hp.dev.d_pat, hp.dev.total_len, d_bounds, d_flags);
        LexDictOrderCompareKernel<<<row_grid, kBlockThreads, 0, stream>>>(
            d_row_codes, row_count, dict_size, dict_strings->d_valid_bits, op_kind, d_bounds,
            static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, d_flags);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.MarkSynced();
        if (h_flags[0] != 0u) return TENZZA_STRING_ERR_INVALID_ARG;
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
        return TENZZA_STRING_OK;
    }

    // Path B: Bounded Predicate Bitset LUT (O(U) eval + O(1)/row L1/L2 bit gather).
    if (is_pat) {
        const size_t lut_words = static_cast<size_t>((dict_size + 31ULL) >> 5u);
        size_t need = kScratchAlign * 2u;
        if (!AddAligned(need, lut_words, sizeof(uint32_t)) || !AddPatternScratchBytes(need, hp)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
        uint32_t *d_lut_bits = ba.Alloc<uint32_t>(lut_words);
        if (!d_flags || !d_lut_bits) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        guard.MarkDirty();
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        const int32_t prc = UploadPatternToScratch(hp, ba, stream);
        if (prc != TENZZA_STRING_OK) return prc;

        LexDictBuildPredLutKernel<<<dict_grid, kBlockThreads, 0, stream>>>(
            dict_chars, dict_strings->d_offs, dict_strings->d_lens, dict_strings->d_valid_bits,
            dict_size, dict_strings->byte_count, op_kind, hp.dev, d_lut_bits, d_flags);
        LexDictGatherPredLutKernel<<<row_grid, kBlockThreads, 0, stream>>>(
            d_row_codes, row_count, dict_size, dict_strings->d_valid_bits, d_lut_bits,
            static_cast<uint8_t *>(dst_out->d_data), dst_out->d_valid_bits, d_flags);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.MarkSynced();
        if (h_flags[0] != 0u) return TENZZA_STRING_ERR_INVALID_ARG;
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
        return TENZZA_STRING_OK;
    }

    // Path C1: Bounded Length LUT (STRLEN_BYTES / LENGTH_UTF8).
    if (is_len) {
        size_t need = kScratchAlign * 2u;
        if (!AddAligned(need, static_cast<size_t>(dict_size), sizeof(uint32_t))) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }

        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
        if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        hipStream_t stream = sc.stream();
        StreamSyncGuard guard(stream);
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
        uint32_t *d_len_lut = ba.Alloc<uint32_t>(static_cast<size_t>(dict_size));
        if (!d_flags || !d_len_lut) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        guard.MarkDirty();
        if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        LexDictBuildLenLutKernel<<<dict_grid, kBlockThreads, 0, stream>>>(
            dict_chars, dict_strings->d_offs, dict_strings->d_lens, dict_strings->d_valid_bits,
            dict_size, dict_strings->byte_count, op_kind, d_len_lut, d_flags);
        LexDictGatherLenLutKernel<<<row_grid, kBlockThreads, 0, stream>>>(
            d_row_codes, row_count, dict_size, dict_strings->d_valid_bits, d_len_lut, dst_out->dtype,
            dst_out->d_data, dst_out->d_valid_bits, d_flags);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        auto *h_flags = reinterpret_cast<uint32_t *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_flags, d_flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        guard.MarkSynced();
        if (h_flags[0] != 0u) return TENZZA_STRING_ERR_INVALID_ARG;
        dst_out->row_count = row_count;
        dst_out->has_nulls = (h_flags[1] != 0u) ? 1u : 0u;
        return TENZZA_STRING_OK;
    }

    // Path C2: Bounded String Transform LUT (HOST_EXTRACT / SUBSTRING_UTF8).
    if (row_count >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    const size_t scan_count = static_cast<size_t>(row_count) + 1u;
    size_t temp_bytes = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_bytes,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count, nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = kScratchAlign * 2u;
    if (!AddAligned(need, static_cast<size_t>(dict_size), sizeof(uint32_t)) ||
        !AddAligned(need, static_cast<size_t>(dict_size), sizeof(uint32_t)) ||
        !AddAligned(need, scan_count, sizeof(uint32_t)) ||
        !AddAligned(need, temp_bytes, sizeof(uint8_t))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    StreamSyncGuard guard(stream);
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(3u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    uint32_t *d_dict_off = ba.Alloc<uint32_t>(static_cast<size_t>(dict_size));
    uint32_t *d_dict_len = ba.Alloc<uint32_t>(static_cast<size_t>(dict_size));
    uint32_t *d_row_len = ba.Alloc<uint32_t>(scan_count);
    const size_t temp_alloc = AlignUp(temp_bytes == 0u ? kScratchAlign : temp_bytes);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_flags || !d_total_bytes || !d_dict_off || !d_dict_len || !d_row_len || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.MarkDirty();
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 3u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    LexDictBuildSliceLutKernel<<<dict_grid, kBlockThreads, 0, stream>>>(
        dict_chars, dict_strings->d_offs, dict_strings->d_lens, dict_strings->d_valid_bits,
        dict_size, dict_strings->byte_count, op_kind, sp_desc, d_dict_off, d_dict_len, d_flags);
    LexDictGatherSliceMetaKernel<<<row_grid, kBlockThreads, 0, stream>>>(
        d_row_codes, row_count, dict_size, dict_strings->d_valid_bits, d_dict_len, d_row_len,
        dst_out->d_lens, dst_out->d_valid_bits, d_flags, d_total_bytes);
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    struct HostMeta {
        uint32_t err;
        uint32_t any_null;
        uint32_t unsup;
        uint32_t _pad;
        unsigned long long total_bytes;
    };
    auto *h_meta = reinterpret_cast<HostMeta *>(sc.h_meta());
    if (HipFail(hipMemcpyAsync(&h_meta->err, d_flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipMemcpyAsync(&h_meta->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.MarkSynced();

    if (h_meta->err != 0u) return TENZZA_STRING_ERR_INVALID_ARG;
    if (h_meta->unsup != 0u) return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    const uint64_t total_bytes = static_cast<uint64_t>(h_meta->total_bytes);
    if (total_bytes > kMaxU32 ||
        (total_bytes > 0u &&
         (!dst_out->d_data || (dst_out->byte_count != 0u && total_bytes > dst_out->byte_count)))) {
        dst_out->byte_count = total_bytes;
        dst_out->row_count = row_count;
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    guard.MarkDirty();
    size_t exec_temp = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_row_len, dst_out->d_offs,
                                            scan_count, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (total_bytes > 0u) {
        if (op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP) {
            LexDictGatherSliceCopyKernel<1><<<row_grid, kBlockThreads, 0, stream>>>(
                d_row_codes, dict_chars, d_dict_off, dst_out->d_offs, d_row_len, row_count,
                static_cast<uint8_t *>(dst_out->d_data));
        } else if (op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP) {
            LexDictGatherSliceCopyKernel<2><<<row_grid, kBlockThreads, 0, stream>>>(
                d_row_codes, dict_chars, d_dict_off, dst_out->d_offs, d_row_len, row_count,
                static_cast<uint8_t *>(dst_out->d_data));
        } else {
            LexDictGatherSliceCopyKernel<0><<<row_grid, kBlockThreads, 0, stream>>>(
                d_row_codes, dict_chars, d_dict_off, dst_out->d_offs, d_row_len, row_count,
                static_cast<uint8_t *>(dst_out->d_data));
        }
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    guard.MarkSynced();

    dst_out->row_count = row_count;
    dst_out->byte_count = total_bytes;
    dst_out->has_nulls = (h_meta->any_null != 0u) ? 1u : 0u;
    return TENZZA_STRING_OK;
}

extern "C" int32_t tenzza_string_lex_dict_eval(const uint32_t *d_row_codes, uint64_t row_count,
                                                const TenzzaColumnView *dict_strings,
                                                int32_t op_kind,
                                                const TenzzaLikePatternDesc *pattern_or_null,
                                                const TenzzaStringSliceDesc *slice_or_null,
                                                TenzzaColumnView *dst_out, int32_t device_id) {
    return tenzza_string_lex_dict_eval_capture(d_row_codes, row_count, dict_strings, op_kind,
                                        pattern_or_null, slice_or_null, nullptr, dst_out,
                                        device_id);
}
