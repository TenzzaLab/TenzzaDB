// SPDX-License-Identifier: Apache-2.0
// String Engine S2: Tenzza Contiguous Flat Byte-Stream GPU Operators.
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe), zero external framework.
// Implements Head+Tail byte-parallel prefilter + bucketize cross-row boundary
// filter, multi-% ordered Step-Like, binary lex comparisons, STRLEN/LENGTH,
// DuckDB 1.3.0 UTF-8/byte SUBSTRING, host span extraction, and 64-bit hashing.

#include "tenzza_string_api.h"
#include "string_flat_like_utf8.hpp"
#include "tenzza_expr_api.h"
#include "runtime/duckdb_semantics.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "tilelang/tl_runtime.hpp"
#include "string/string_unicode_case_lut.hpp"
#include "string/string_typed_format.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <type_traits>

#define TENZZA_S2_GRID_STRIDE(idx, limit)                                                            \
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;              \
         idx < (limit); idx += static_cast<uint64_t>(gridDim.x) * blockDim.x)

namespace tenzza::string::s2 {

// Portable counting iterator placed outside anonymous namespace for rocPRIM / collective templates.
struct CountingU32Iter {
    using iterator_category = std::random_access_iterator_tag;
    using value_type = uint32_t;
    using difference_type = std::ptrdiff_t;
    using pointer = const uint32_t *;
    using reference = uint32_t;

    uint32_t idx = 0u;
    __host__ __device__ CountingU32Iter() {}
    __host__ __device__ explicit CountingU32Iter(uint32_t start) : idx(start) {}

    __host__ __device__ uint32_t operator*() const { return idx; }
    __host__ __device__ uint32_t operator[](difference_type n) const {
        return static_cast<uint32_t>(static_cast<difference_type>(idx) + n);
    }
    __host__ __device__ CountingU32Iter &operator++() { ++idx; return *this; }
    __host__ __device__ CountingU32Iter operator++(int) { auto t = *this; ++idx; return t; }
    __host__ __device__ CountingU32Iter &operator--() { --idx; return *this; }
    __host__ __device__ CountingU32Iter operator--(int) { auto t = *this; --idx; return t; }
    __host__ __device__ CountingU32Iter &operator+=(difference_type n) {
        idx = static_cast<uint32_t>(static_cast<difference_type>(idx) + n);
        return *this;
    }
    __host__ __device__ CountingU32Iter &operator-=(difference_type n) {
        idx = static_cast<uint32_t>(static_cast<difference_type>(idx) - n);
        return *this;
    }
    __host__ __device__ CountingU32Iter operator+(difference_type n) const {
        return CountingU32Iter(static_cast<uint32_t>(static_cast<difference_type>(idx) + n));
    }
    __host__ __device__ CountingU32Iter operator-(difference_type n) const {
        return CountingU32Iter(static_cast<uint32_t>(static_cast<difference_type>(idx) - n));
    }
    __host__ __device__ difference_type operator-(const CountingU32Iter &o) const {
        return static_cast<difference_type>(idx) - static_cast<difference_type>(o.idx);
    }
    __host__ __device__ bool operator==(const CountingU32Iter &o) const { return idx == o.idx; }
    __host__ __device__ bool operator!=(const CountingU32Iter &o) const { return idx != o.idx; }
    __host__ __device__ bool operator<(const CountingU32Iter &o) const { return idx < o.idx; }
    __host__ __device__ bool operator<=(const CountingU32Iter &o) const { return idx <= o.idx; }
    __host__ __device__ bool operator>(const CountingU32Iter &o) const { return idx > o.idx; }
    __host__ __device__ bool operator>=(const CountingU32Iter &o) const { return idx >= o.idx; }
    __host__ __device__ friend CountingU32Iter operator+(difference_type n,
                                                         const CountingU32Iter &it) {
        return it + n;
    }
};

namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr uint32_t kMaxGridBlocks = 65535u;
constexpr size_t kScratchAlign = 256u;
constexpr uint32_t kSharedPatMaxBytes = 256u;
constexpr uint32_t kNoLiteralSentinel = std::numeric_limits<uint32_t>::max();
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

inline bool AddAlignedBytes(size_t *total, size_t raw_bytes) {
    const size_t min_bytes = (raw_bytes == 0u) ? kScratchAlign : raw_bytes;
    if (min_bytes > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
    const size_t aligned = AlignUp(min_bytes);
    return !AddOverflow(*total, aligned, total);
}

inline bool AddAlignedCount(size_t *total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    return AddAlignedBytes(total, raw);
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
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_STRING_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_STRING_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_STRING_ERR_INVALID_ARG;
    return TENZZA_STRING_OK;
}

inline tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

// Orders an ArenaPool non-blocking stream after any pending default-stream work.
// Always declare before ExecSlotLease so slot teardown completes before event destroy.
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
    bool dirty = false;
    explicit StreamSyncGuard(hipStream_t s) : stream(s) {}
    ~StreamSyncGuard() {
        if (dirty) (void)hipStreamSynchronize(stream);
    }
};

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

__host__ __device__ __forceinline__ uint64_t NumBitmaskWords(uint64_t rows) {
    return (rows + 63ULL) >> 6u;
}

__host__ __device__ __forceinline__ uint64_t WordTailMask(uint64_t w, uint64_t nw, uint64_t n) {
    if (w + 1ULL < nw) return ~0ULL;
    const uint64_t rem = n & 63ULL;
    return (rem == 0ULL) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

// Compact host-prepared descriptor passed by value into multi-segment LIKE kernels.
struct DeviceLikeMeta {
    uint32_t num_segments = 0u;
    uint32_t min_total_len = 0u;
    uint32_t seg_offsets[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint32_t seg_lengths[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint32_t seg_head_idx[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint32_t seg_tail_idx[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint8_t seg_head_byte[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint8_t seg_tail_byte[TENZZA_STRING_LIKE_MAX_SEGMENTS]{};
    uint8_t anchored_start = 0u;
    uint8_t anchored_end = 0u;
    uint8_t negated = 0u;
    uint8_t has_wildcard = 0u;
    uint8_t case_insensitive = 0u;
    uint8_t _pad[3]{};
};

__host__ __device__ __forceinline__ uint8_t AsciiToLower(uint8_t c) {
    return (c >= static_cast<uint8_t>('A') && c <= static_cast<uint8_t>('Z'))
               ? static_cast<uint8_t>(c | 0x20u)
               : c;
}

// ---------------------------------------------------------------------------
// Portable Device Inline Primitives (wave32/wave64 safe)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void LoadRowSpan(const uint32_t *offsets, const uint32_t *lengths,
                                            uint64_t row, uint32_t &begin_out, uint32_t &len_out) {
    const uint32_t b = offsets[row];
    begin_out = b;
    len_out = (lengths != nullptr) ? lengths[row] : (offsets[row + 1ULL] - b);
}

// Parallel upper_bound (bucketize) on offsets[0..row_count] returning owning row_id.
// Finds smallest row_id in [0, row_count) such that offsets[row_id + 1] > byte_pos.
__device__ __forceinline__ uint64_t BucketizeRowByBytePos(const uint32_t *offsets,
                                                          uint64_t row_count, uint32_t byte_pos) {
    uint64_t lo = 0ULL;
    uint64_t hi = row_count;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (offsets[mid + 1ULL] <= byte_pos) {
            lo = mid + 1ULL;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ bool MatchAtDev(const uint8_t *str, uint32_t pos, const uint8_t *pat,
                                           const uint8_t *wc, uint32_t seg_off, uint32_t seg_len,
                                           uint8_t ci = 0u) {
    if (ci == 0u) {
        if (wc == nullptr) {
            for (uint32_t j = 0u; j < seg_len; ++j) {
                if (str[pos + j] != pat[seg_off + j]) return false;
            }
            return true;
        }
        for (uint32_t j = 0u; j < seg_len; ++j) {
            if (wc[seg_off + j] == 0u && str[pos + j] != pat[seg_off + j]) return false;
        }
        return true;
    }
    if (wc == nullptr) {
        for (uint32_t j = 0u; j < seg_len; ++j) {
            if (AsciiToLower(str[pos + j]) != AsciiToLower(pat[seg_off + j])) return false;
        }
        return true;
    }
    for (uint32_t j = 0u; j < seg_len; ++j) {
        if (wc[seg_off + j] == 0u &&
            AsciiToLower(str[pos + j]) != AsciiToLower(pat[seg_off + j])) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ int CompareBytesLexDev(const uint8_t *a, uint32_t la, const uint8_t *b,
                                                  uint32_t lb) {
    const uint32_t common = (la < lb) ? la : lb;
    for (uint32_t i = 0u; i < common; ++i) {
        const uint8_t ca = a[i];
        const uint8_t cb = b[i];
        if (ca != cb) return (ca < cb) ? -1 : 1;
    }
    if (la < lb) return -1;
    if (la > lb) return 1;
    return 0;
}

// Exact UTF-8 codepoint counter: counts bytes satisfying (byte & 0xC0) != 0x80.
// Uses aligned 64-bit SWAR fast path with __popcll for long strings.
__device__ __forceinline__ uint32_t CountUtf8CodepointsDev(const uint8_t *p, uint32_t len) {
    uint32_t cnt = 0u;
    uint32_t i = 0u;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t misalign = static_cast<uint32_t>(addr & 7u);
    if (misalign != 0u) {
        const uint32_t pre = (8u - misalign < len) ? (8u - misalign) : len;
        for (; i < pre; ++i) {
            cnt += ((p[i] & 0xC0u) != 0x80u) ? 1u : 0u;
        }
    }
    while (i + 8u <= len) {
        uint64_t w = 0ULL;
        __builtin_memcpy(&w, p + i, sizeof(uint64_t));
        if ((w & 0x8080808080808080ULL) == 0ULL) {
            cnt += 8u;
        } else {
            const uint64_t cont = ((~w) << 1u) & w & 0x8080808080808080ULL;
            cnt += 8u - static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(cont)));
        }
        i += 8u;
    }
    for (; i < len; ++i) {
        cnt += ((p[i] & 0xC0u) != 0x80u) ? 1u : 0u;
    }
    return cnt;
}

// Overflow-safe DuckDB 1.3.0 1-indexed SUBSTRING range clamp for logical length N:
//   start_pos >= 0 -> start0 = start_pos - 1  (note: start_pos == 0 -> start0 = -1)
//   start_pos <  0 -> start0 = N + start_pos
//   slice_len <  0 -> to end of string (end0 = N)
//   slice_len == 0 -> empty
//   slice_len >  0 -> end0 = start0 + slice_len
// Clamps [start0, end0) to [0, N].
__device__ __forceinline__ void ComputeDuckDbSliceBounds(uint32_t n, int64_t start_pos,
                                                         int64_t slice_len, uint32_t &s0_out,
                                                         uint32_t &e0_out) {
    if (n == 0u || slice_len == 0) {
        s0_out = 0u;
        e0_out = 0u;
        return;
    }
    int64_t start0 = 0;
    if (start_pos >= 0) {
        start0 = start_pos - 1;
        if (start0 >= static_cast<int64_t>(n)) {
            s0_out = 0u;
            e0_out = 0u;
            return;
        }
    } else {
        // n >= 0 and start_pos < 0 cannot overflow int64_t.
        start0 = static_cast<int64_t>(n) + start_pos;
    }

    if (slice_len < 0) {
        s0_out = (start0 < 0) ? 0u : static_cast<uint32_t>(start0);
        e0_out = n;
        return;
    }

    const uint64_t ulen = static_cast<uint64_t>(slice_len);
    if (start0 >= 0) {
        const uint32_t s = static_cast<uint32_t>(start0);
        const uint64_t rem = static_cast<uint64_t>(n - s);
        s0_out = s;
        e0_out = (ulen >= rem) ? n : static_cast<uint32_t>(static_cast<uint64_t>(s) + ulen);
    } else {
        // Overflow-safe |-start0| even if start0 == INT64_MIN.
        const uint64_t neg_dist = static_cast<uint64_t>(-(start0 + 1)) + 1ULL;
        if (ulen <= neg_dist) {
            s0_out = 0u;
            e0_out = 0u;
            return;
        }
        const uint64_t pos_end = ulen - neg_dist;
        s0_out = 0u;
        e0_out = (pos_end >= static_cast<uint64_t>(n)) ? n : static_cast<uint32_t>(pos_end);
    }
}

__device__ __forceinline__ void ComputeSubstringSpanDev(const uint8_t *chars, uint32_t row_beg,
                                                        uint32_t row_len, int64_t start_pos,
                                                        int64_t slice_len, uint8_t is_utf8,
                                                        uint32_t &out_beg, uint32_t &out_len) {
    if (row_len == 0u || slice_len == 0) {
        out_beg = row_beg;
        out_len = 0u;
        return;
    }
    if (is_utf8 == 0u) {
        uint32_t s0 = 0u;
        uint32_t e0 = 0u;
        ComputeDuckDbSliceBounds(row_len, start_pos, slice_len, s0, e0);
        out_beg = row_beg + s0;
        out_len = (e0 > s0) ? (e0 - s0) : 0u;
        return;
    }

    const uint8_t *p = chars + row_beg;
    uint32_t cp_start = 0u;
    uint32_t cp_end = 0u;
    bool to_end = false;

    if (start_pos >= 0) {
        const int64_t start0 = start_pos - 1;
        if (start0 >= static_cast<int64_t>(row_len)) {
            out_beg = row_beg;
            out_len = 0u;
            return;
        }
        if (start0 < 0) {
            // start_pos == 0 -> start0 == -1
            cp_start = 0u;
            if (slice_len < 0) {
                to_end = true;
            } else if (slice_len <= 1) {
                out_beg = row_beg;
                out_len = 0u;
                return;
            } else {
                const uint64_t e64 = static_cast<uint64_t>(slice_len) - 1ULL;
                if (e64 >= static_cast<uint64_t>(row_len)) {
                    to_end = true;
                } else {
                    cp_end = static_cast<uint32_t>(e64);
                }
            }
        } else {
            cp_start = static_cast<uint32_t>(start0);
            if (slice_len < 0) {
                to_end = true;
            } else {
                const uint64_t e64 =
                    static_cast<uint64_t>(cp_start) + static_cast<uint64_t>(slice_len);
                if (e64 >= static_cast<uint64_t>(row_len)) {
                    to_end = true;
                } else {
                    cp_end = static_cast<uint32_t>(e64);
                }
            }
        }
    } else {
        const uint32_t total_cp = CountUtf8CodepointsDev(p, row_len);
        ComputeDuckDbSliceBounds(total_cp, start_pos, slice_len, cp_start, cp_end);
        if (cp_end <= cp_start) {
            out_beg = row_beg;
            out_len = 0u;
            return;
        }
        if (cp_end >= total_cp) {
            to_end = true;
        }
    }

    if (cp_start == 0u && to_end) {
        out_beg = row_beg;
        out_len = row_len;
        return;
    }

    uint32_t cp_idx = 0u;
    uint32_t byte_start = row_len;
    uint32_t byte_end = row_len;
    for (uint32_t k = 0u; k < row_len; ++k) {
        if ((p[k] & 0xC0u) != 0x80u) {
            if (cp_idx == cp_start) {
                byte_start = k;
                if (to_end) break;
            }
            if (!to_end && cp_idx == cp_end) {
                byte_end = k;
                break;
            }
            ++cp_idx;
        }
    }
    if (byte_start >= byte_end) {
        out_beg = row_beg;
        out_len = 0u;
    } else {
        out_beg = row_beg + byte_start;
        out_len = byte_end - byte_start;
    }
}

// Parameterized anchored delimited capture span extractor (exact RE2 semantics).
__device__ __forceinline__ void ExtractDelimitedCaptureSpanDev(
    const uint8_t *bytes, uint32_t begin, uint32_t end,
    const TenzzaDelimitedCaptureSpec &spec,
    uint32_t &out_beg, uint32_t &out_len) {
    const uint64_t span = tenzza::tl::ExtractDelimitedCaptureSpan(bytes, begin, end, spec);
    const uint32_t b = static_cast<uint32_t>(span >> 32u);
    const uint32_t e = static_cast<uint32_t>(span & 0xFFFFFFFFULL);
    out_beg = b;
    out_len = (e >= b) ? (e - b) : 0u;
}

// Exact deterministic 64-bit byte-stream string hash (avalanche mixed, non-zero output).
__device__ __forceinline__ uint64_t HashBytes64Dev(const uint8_t *bytes, uint32_t begin,
                                                   uint32_t end) {
    const uint32_t len = end - begin;
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    uint32_t pos = begin;
    while (pos + 8u <= end) {
        const uint64_t w =
            static_cast<uint64_t>(bytes[pos]) |
            (static_cast<uint64_t>(bytes[pos + 1u]) << 8u) |
            (static_cast<uint64_t>(bytes[pos + 2u]) << 16u) |
            (static_cast<uint64_t>(bytes[pos + 3u]) << 24u) |
            (static_cast<uint64_t>(bytes[pos + 4u]) << 32u) |
            (static_cast<uint64_t>(bytes[pos + 5u]) << 40u) |
            (static_cast<uint64_t>(bytes[pos + 6u]) << 48u) |
            (static_cast<uint64_t>(bytes[pos + 7u]) << 56u);
        h ^= w;
        h *= 0x9E3779B185EBCA87ULL;
        h ^= h >> 31u;
        pos += 8u;
    }
    uint64_t tail = 0ULL;
    for (uint32_t shift = 0u; pos < end; ++pos, shift += 8u) {
        tail |= static_cast<uint64_t>(bytes[pos]) << shift;
    }
    h ^= tail;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33u;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33u;
    return h ? h : 1ULL;
}

// Exact greedy earliest-end ordered multi-% Step-Like matcher with optional '_' wildcards.
__device__ __forceinline__ bool MatchMultiSegmentLikeDev(const uint8_t *str, uint32_t str_len,
                                                         const uint8_t *pat, const uint8_t *wc,
                                                         const DeviceLikeMeta &meta) {
    if (str_len < meta.min_total_len) return false;
    const uint32_t k = meta.num_segments;
    if (k == 0u) {
        return (meta.anchored_start != 0u && meta.anchored_end != 0u) ? (str_len == 0u) : true;
    }
    const uint8_t ci = meta.case_insensitive;
    if (meta.has_wildcard != 0u && wc != nullptr) {
        using namespace tenzza::string_ops::flat_utf8_like;
        if (k == 1u && meta.anchored_start != 0u && meta.anchored_end != 0u) {
            uint32_t ep = 0u;
            return MatchSegUtf8AtDev(str, str_len, 0u, pat, wc, meta.seg_offsets[0],
                                     meta.seg_lengths[0], ci, ep) && ep == str_len;
        }
        uint32_t pos = 0u, first_mid = 0u;
        if (meta.anchored_start != 0u) {
            if (!MatchSegUtf8AtDev(str, str_len, 0u, pat, wc, meta.seg_offsets[0],
                                   meta.seg_lengths[0], ci, pos)) return false;
            first_mid = 1u;
        }
        const uint32_t last_mid = (meta.anchored_end != 0u) ? (k - 1u) : k;
        for (uint32_t s = first_mid; s < last_mid; ++s) {
            if (!FindEarliestSegUtf8Dev(str, str_len, pos, pat, wc, meta.seg_offsets[s],
                                        meta.seg_lengths[s], ci)) return false;
        }
        return meta.anchored_end == 0u ||
               MatchAnchoredEndSegUtf8Dev(str, str_len, pos, pat, wc,
                                          meta.seg_offsets[k - 1u], meta.seg_lengths[k - 1u], ci);
    }
    if (k == 1u && meta.anchored_start != 0u && meta.anchored_end != 0u) {
        if (str_len != meta.seg_lengths[0]) return false;
        return MatchAtDev(str, 0u, pat, wc, meta.seg_offsets[0], meta.seg_lengths[0], ci);
    }

    uint32_t cursor = 0u;
    uint32_t limit = str_len;
    uint32_t seg_lo = 0u;
    uint32_t seg_hi = k;
    uint32_t rem_len = meta.min_total_len;

    if (meta.anchored_start != 0u) {
        const uint32_t slen = meta.seg_lengths[0];
        if (!MatchAtDev(str, 0u, pat, wc, meta.seg_offsets[0], slen, ci)) return false;
        cursor = slen;
        seg_lo = 1u;
        rem_len -= slen;
    }
    if (meta.anchored_end != 0u && seg_lo < seg_hi) {
        const uint32_t last = seg_hi - 1u;
        const uint32_t slen = meta.seg_lengths[last];
        if (limit < cursor + slen) return false;
        const uint32_t suffix_pos = limit - slen;
        if (!MatchAtDev(str, suffix_pos, pat, wc, meta.seg_offsets[last], slen, ci)) return false;
        limit = suffix_pos;
        seg_hi = last;
        rem_len -= slen;
    }

    for (uint32_t s = seg_lo; s < seg_hi; ++s) {
        const uint32_t slen = meta.seg_lengths[s];
        const uint32_t soff = meta.seg_offsets[s];
        if (cursor + rem_len > limit) return false;
        const uint32_t max_pos = limit - rem_len;
        const uint32_t h_idx = meta.seg_head_idx[s];
        if (h_idx == kNoLiteralSentinel) {
            cursor += slen;
            rem_len -= slen;
            continue;
        }
        const uint32_t t_idx = meta.seg_tail_idx[s];
        const uint8_t h_byte = meta.seg_head_byte[s];
        const uint8_t t_byte = meta.seg_tail_byte[s];
        bool matched = false;
        for (uint32_t p = cursor; p <= max_pos; ++p) {
            const uint8_t hb = ci ? AsciiToLower(str[p + h_idx]) : str[p + h_idx];
            if (hb != h_byte) continue;
            if (h_idx != t_idx) {
                const uint8_t tb = ci ? AsciiToLower(str[p + t_idx]) : str[p + t_idx];
                if (tb != t_byte) continue;
            }
            if (MatchAtDev(str, p, pat, wc, soff, slen, ci)) {
                cursor = p + slen;
                rem_len -= slen;
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Device Kernels (zero warp-size assumptions, wave32/wave64 safe)
// ---------------------------------------------------------------------------

__global__ void PropagateValidBitsKernel(const uint64_t *src_valid, uint64_t *dst_valid,
                                         uint64_t row_count, uint32_t *d_any_null) {
    const uint64_t nw = NumBitmaskWords(row_count);
    uint32_t local_null = 0u;
    TENZZA_S2_GRID_STRIDE(w, nw) {
        const uint64_t mask = WordTailMask(w, nw, row_count);
        const uint64_t word = (src_valid != nullptr) ? (src_valid[w] & mask) : mask;
        if (dst_valid != nullptr) dst_valid[w] = word;
        if (word != mask) local_null = 1u;
    }
    if (local_null != 0u && d_any_null != nullptr) atomicOr(d_any_null, 1u);
}

__global__ void NegateBoolValidKernel(const uint64_t *src_valid, uint64_t row_count,
                                      uint8_t *dst_bool) {
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        if (tenzza::runtime::prim::BitmaskRowValid(src_valid, r)) {
            dst_bool[r] = (dst_bool[r] == 0u) ? 1u : 0u;
        } else {
            dst_bool[r] = 0u;
        }
    }
}

__global__ void EvalLengthBoundBoolKernel(const uint32_t *offsets, const uint32_t *lengths,
                                          const uint64_t *valid_bits, uint64_t row_count,
                                          uint32_t target_len, uint8_t exact_mode, uint8_t negated,
                                          uint8_t *dst_bool) {
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            dst_bool[r] = 0u;
            continue;
        }
        uint32_t beg = 0u;
        uint32_t len = 0u;
        LoadRowSpan(offsets, lengths, r, beg, len);
        bool ok = (exact_mode != 0u) ? (len == target_len) : (len >= target_len);
        if (negated != 0u) ok = !ok;
        dst_bool[r] = ok ? 1u : 0u;
    }
}

__global__ void CompareScalarOpKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                      const uint32_t *lengths, const uint64_t *valid_bits,
                                      uint64_t row_count, int32_t op_kind, const uint8_t *pat,
                                      const uint8_t *wc, uint32_t pat_off, uint32_t pat_len,
                                      uint8_t negated, uint8_t case_insensitive,
                                      uint8_t *dst_bool) {
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            dst_bool[r] = 0u;
            continue;
        }
        uint32_t beg = 0u;
        uint32_t len = 0u;
        LoadRowSpan(offsets, lengths, r, beg, len);
        const uint8_t *row_ptr = (len > 0u) ? (char_arr + beg) : nullptr;
        const uint8_t *lit_ptr = (pat_len > 0u) ? (pat + pat_off) : nullptr;
        bool res = false;
        switch (op_kind) {
        case TENZZA_STR_OP_EQ:
            res = (len == pat_len) && (pat_len == 0u || MatchAtDev(row_ptr, 0u, pat, nullptr, pat_off, pat_len));
            break;
        case TENZZA_STR_OP_NEQ:
            res = (len != pat_len) || (pat_len > 0u && !MatchAtDev(row_ptr, 0u, pat, nullptr, pat_off, pat_len));
            break;
        case TENZZA_STR_OP_LT:
            res = CompareBytesLexDev(row_ptr, len, lit_ptr, pat_len) < 0;
            break;
        case TENZZA_STR_OP_LE:
            res = CompareBytesLexDev(row_ptr, len, lit_ptr, pat_len) <= 0;
            break;
        case TENZZA_STR_OP_GT:
            res = CompareBytesLexDev(row_ptr, len, lit_ptr, pat_len) > 0;
            break;
        case TENZZA_STR_OP_GE:
            res = CompareBytesLexDev(row_ptr, len, lit_ptr, pat_len) >= 0;
            break;
        case TENZZA_STR_OP_PREFIX: {
            uint32_t ep = 0u;
            res = (len >= pat_len) && (pat_len == 0u ||
                  (wc ? tenzza::string_ops::flat_utf8_like::MatchSegUtf8AtDev(
                            row_ptr, len, 0u, pat, wc, pat_off, pat_len, case_insensitive, ep)
                      : MatchAtDev(row_ptr, 0u, pat, nullptr, pat_off, pat_len, case_insensitive)));
            break;
        }
        case TENZZA_STR_OP_SUFFIX:
            res = (len >= pat_len) && (pat_len == 0u ||
                  (wc ? tenzza::string_ops::flat_utf8_like::MatchAnchoredEndSegUtf8Dev(
                            row_ptr, len, 0u, pat, wc, pat_off, pat_len, case_insensitive)
                      : MatchAtDev(row_ptr, len - pat_len, pat, nullptr, pat_off, pat_len, case_insensitive)));
            break;
        default:
            res = false;
            break;
        }
        if (negated != 0u) res = !res;
        dst_bool[r] = res ? 1u : 0u;
    }
}

// Coalesced byte-parallel Head+Tail prefilter + bucketize cross-row boundary rejection.
// Scans contiguous char_arr (1 byte/thread) checking head/tail bytes, verifies interior bytes,
// identifies owning row_id via upper_bound on offsets[0..row_count], and strictly rejects any
// candidate with pos + seg_len > row_end so adjacent strings can never create false matches.
__global__ void ByteParallelHeadTailBucketizeKernel(
    const uint8_t *__restrict__ char_arr, const uint32_t *__restrict__ offsets,
    const uint32_t *__restrict__ lengths, const uint64_t *__restrict__ valid_bits,
    uint64_t row_count, uint64_t byte_cap, const uint8_t *__restrict__ pat,
    const uint8_t *__restrict__ wc, uint32_t seg_off, uint32_t seg_len, uint32_t head_idx,
    uint32_t tail_idx, uint8_t head_byte, uint8_t tail_byte, uint32_t min_row_len,
    uint8_t case_insensitive, uint8_t *__restrict__ dst_match) {
    __shared__ uint8_t s_pat[kSharedPatMaxBytes];
    __shared__ uint8_t s_wc[kSharedPatMaxBytes];

    const bool use_smem = (seg_len <= kSharedPatMaxBytes);
    if (use_smem) {
        if (threadIdx.x < seg_len) {
            const uint8_t pb = pat[seg_off + threadIdx.x];
            s_pat[threadIdx.x] = case_insensitive ? AsciiToLower(pb) : pb;
            s_wc[threadIdx.x] = (wc != nullptr) ? wc[seg_off + threadIdx.x] : 0u;
        }
        __syncthreads();
    }

    const uint64_t logical_bytes = static_cast<uint64_t>(offsets[row_count]);
    const uint64_t total_bytes = (byte_cap > 0ULL && byte_cap < logical_bytes) ? byte_cap : logical_bytes;
    if (total_bytes < static_cast<uint64_t>(seg_len)) return;

    const uint64_t scan_limit = total_bytes - static_cast<uint64_t>(seg_len) + 1ULL;
    const bool has_wc = (wc != nullptr);

    TENZZA_S2_GRID_STRIDE(pos, scan_limit) {
        // Stage 1: Coalesced Head+Tail prefilter (zero warp divergence on misses).
        const uint8_t hb = case_insensitive ? AsciiToLower(char_arr[pos + head_idx])
                                            : char_arr[pos + head_idx];
        if (hb != head_byte) continue;
        if (head_idx != tail_idx) {
            const uint8_t tb = case_insensitive ? AsciiToLower(char_arr[pos + tail_idx])
                                                : char_arr[pos + tail_idx];
            if (tb != tail_byte) continue;
        }

        // Stage 2: Verify interior bytes (skipping already-verified head/tail positions).
        bool ok = true;
        if (use_smem) {
            for (uint32_t j = 0u; j < seg_len; ++j) {
                if (j == head_idx || j == tail_idx) continue;
                if (!has_wc || s_wc[j] == 0u) {
                    const uint8_t cb = case_insensitive ? AsciiToLower(char_arr[pos + j])
                                                        : char_arr[pos + j];
                    if (cb != s_pat[j]) {
                        ok = false;
                        break;
                    }
                }
            }
        } else {
            for (uint32_t j = 0u; j < seg_len; ++j) {
                if (j == head_idx || j == tail_idx) continue;
                if (!has_wc || wc[seg_off + j] == 0u) {
                    const uint8_t cb = case_insensitive ? AsciiToLower(char_arr[pos + j])
                                                        : char_arr[pos + j];
                    const uint8_t pb = case_insensitive ? AsciiToLower(pat[seg_off + j])
                                                        : pat[seg_off + j];
                    if (cb != pb) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if (!ok) continue;

        // Stage 3: Parallel upper_bound (bucketize) + cross-row boundary rejection.
        const uint64_t row_id =
            BucketizeRowByBytePos(offsets, row_count, static_cast<uint32_t>(pos));
        if (row_id >= row_count) continue;

        uint32_t row_beg = 0u;
        uint32_t row_len = 0u;
        LoadRowSpan(offsets, lengths, row_id, row_beg, row_len);
        const uint64_t row_end = static_cast<uint64_t>(row_beg) + static_cast<uint64_t>(row_len);
        if (pos < static_cast<uint64_t>(row_beg) ||
            pos + static_cast<uint64_t>(seg_len) > row_end) {
            continue;
        }
        if (row_len < min_row_len) continue;
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, row_id)) continue;

        dst_match[row_id] = 1u;
    }
}

__global__ void StepLikeAllRowsKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                      const uint32_t *lengths, const uint64_t *valid_bits,
                                      uint64_t row_count, const uint8_t *pat, const uint8_t *wc,
                                      DeviceLikeMeta meta, uint8_t *dst_bool) {
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            dst_bool[r] = 0u;
            continue;
        }
        uint32_t beg = 0u;
        uint32_t len = 0u;
        LoadRowSpan(offsets, lengths, r, beg, len);
        const uint8_t *row_ptr = (len > 0u) ? (char_arr + beg) : nullptr;
        bool ok = MatchMultiSegmentLikeDev(row_ptr, len, pat, wc, meta);
        if (meta.negated != 0u) ok = !ok;
        dst_bool[r] = ok ? 1u : 0u;
    }
}

__global__ void StepLikeCandidateRowsKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                            const uint32_t *lengths, const uint32_t *cand_rows,
                                            uint64_t num_cands, const uint8_t *pat,
                                            const uint8_t *wc, DeviceLikeMeta meta,
                                            uint8_t *dst_bool) {
    TENZZA_S2_GRID_STRIDE(i, num_cands) {
        const uint64_t r = static_cast<uint64_t>(cand_rows[i]);
        uint32_t beg = 0u;
        uint32_t len = 0u;
        LoadRowSpan(offsets, lengths, r, beg, len);
        const uint8_t *row_ptr = (len > 0u) ? (char_arr + beg) : nullptr;
        if (MatchMultiSegmentLikeDev(row_ptr, len, pat, wc, meta)) {
            dst_bool[r] = 1u;
        }
    }
}

template <typename OutT>
__global__ void StrLenBytesKernel(const uint32_t *offsets, const uint32_t *lengths,
                                  const uint64_t *valid_bits, uint64_t row_count, OutT *dst_out) {
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            dst_out[r] = OutT{0};
            continue;
        }
        uint32_t beg = 0u;
        uint32_t len = 0u;
        LoadRowSpan(offsets, lengths, r, beg, len);
        dst_out[r] = static_cast<OutT>(len);
    }
}

template <typename OutT>
__global__ void LengthUtf8Kernel(const uint8_t *char_arr, const uint32_t *offsets,
                                 const uint32_t *lengths, const uint64_t *valid_bits,
                                 uint64_t row_count, OutT *dst_out) {
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            dst_out[r] = OutT{0};
            continue;
        }
        uint32_t beg = 0u;
        uint32_t len = 0u;
        LoadRowSpan(offsets, lengths, r, beg, len);
        const uint32_t cp = (len > 0u) ? CountUtf8CodepointsDev(char_arr + beg, len) : 0u;
        dst_out[r] = static_cast<OutT>(cp);
    }
}

__global__ void SubstringSpanPassKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                        const uint32_t *lengths, const uint64_t *valid_bits,
                                        uint64_t row_count, int64_t start_pos, int64_t slice_len,
                                        uint8_t is_utf8, uint32_t *d_span_beg, uint32_t *d_span_len,
                                        uint32_t *dst_lengths, unsigned long long *d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_span_len[row_count] = 0u;

    uint64_t local_bytes = 0ULL;
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        uint32_t out_beg = 0u;
        uint32_t out_len = 0u;
        if (tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            uint32_t beg = 0u;
            uint32_t len = 0u;
            LoadRowSpan(offsets, lengths, r, beg, len);
            ComputeSubstringSpanDev(char_arr, beg, len, start_pos, slice_len, is_utf8, out_beg,
                                    out_len);
            local_bytes += static_cast<uint64_t>(out_len);
        }
        d_span_beg[r] = out_beg;
        d_span_len[r] = out_len;
        if (dst_lengths != nullptr) dst_lengths[r] = out_len;
    }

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

__global__ void HostExtractSpanPassKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                          const uint32_t *lengths, const uint64_t *valid_bits,
                                          uint64_t row_count, TenzzaDelimitedCaptureSpec cap_spec,
                                          uint32_t *d_span_beg,
                                          uint32_t *d_span_len, uint32_t *dst_lengths,
                                          unsigned long long *d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_span_len[row_count] = 0u;

    uint64_t local_bytes = 0ULL;
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        uint32_t out_beg = 0u;
        uint32_t out_len = 0u;
        if (tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            uint32_t beg = 0u;
            uint32_t len = 0u;
            LoadRowSpan(offsets, lengths, r, beg, len);
            if (len > 0u) {
                ExtractDelimitedCaptureSpanDev(char_arr, beg, beg + len, cap_spec,
                                               out_beg, out_len);
                local_bytes += static_cast<uint64_t>(out_len);
            } else {
                out_beg = beg;
                out_len = 0u;
            }
        }
        d_span_beg[r] = out_beg;
        d_span_len[r] = out_len;
        if (dst_lengths != nullptr) dst_lengths[r] = out_len;
    }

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

// Coalesced byte-parallel copy kernel: 1 thread per output byte, mapped via bucketize.
__global__ void CopySpansByteCoalescedKernel(const uint8_t *__restrict__ src_chars,
                                             const uint32_t *__restrict__ src_span_beg,
                                             const uint32_t *__restrict__ dst_offsets,
                                             uint64_t row_count, uint64_t total_out_bytes,
                                             uint8_t *__restrict__ dst_chars) {
    TENZZA_S2_GRID_STRIDE(out_pos, total_out_bytes) {
        const uint64_t row_id =
            BucketizeRowByBytePos(dst_offsets, row_count, static_cast<uint32_t>(out_pos));
        if (row_id < row_count) {
            const uint32_t rel = static_cast<uint32_t>(out_pos) - dst_offsets[row_id];
            dst_chars[out_pos] = src_chars[src_span_beg[row_id] + rel];
        }
    }
}

__global__ void TrimCharsSpanPassKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                        const uint32_t *lengths, const uint64_t *valid_bits,
                                        uint64_t row_count, tenzza::string::utf8_case::TrimCharsSpec spec,
                                        uint8_t trim_left, uint8_t trim_right,
                                        uint32_t *d_span_beg, uint32_t *d_span_len,
                                        uint32_t *dst_lengths, unsigned long long *d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_span_len[row_count] = 0u;

    uint64_t local_bytes = 0ULL;
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        uint32_t out_beg = 0u;
        uint32_t out_len = 0u;
        if (tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            uint32_t beg = 0u;
            uint32_t len = 0u;
            LoadRowSpan(offsets, lengths, r, beg, len);
            uint32_t rel = 0u;
            tenzza::string::utf8_case::ComputeTrimCharsSpan(
                (len > 0u) ? (char_arr + beg) : nullptr, len, spec, trim_left != 0u,
                trim_right != 0u, rel, out_len);
            out_beg = beg + rel;
            local_bytes += static_cast<uint64_t>(out_len);
        }
        d_span_beg[r] = out_beg;
        d_span_len[r] = out_len;
        if (dst_lengths != nullptr) dst_lengths[r] = out_len;
    }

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

__global__ void TrimWsSpanPassKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                     const uint32_t *lengths, const uint64_t *valid_bits,
                                     uint64_t row_count, uint8_t trim_left, uint8_t trim_right,
                                     uint32_t *d_span_beg, uint32_t *d_span_len,
                                     uint32_t *dst_lengths, unsigned long long *d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_span_len[row_count] = 0u;

    uint64_t local_bytes = 0ULL;
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        uint32_t out_beg = 0u;
        uint32_t out_len = 0u;
        if (tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            uint32_t beg = 0u;
            uint32_t len = 0u;
            LoadRowSpan(offsets, lengths, r, beg, len);
            uint32_t rel = 0u;
            tenzza::string::utf8_case::ComputeTrimWsSpan(
                (len > 0u) ? (char_arr + beg) : nullptr, len, trim_left != 0u,
                trim_right != 0u, rel, out_len);
            out_beg = beg + rel;
            local_bytes += static_cast<uint64_t>(out_len);
        }
        d_span_beg[r] = out_beg;
        d_span_len[r] = out_len;
        if (dst_lengths != nullptr) dst_lengths[r] = out_len;
    }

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

__global__ void LeftRightSpanPassKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                        const uint32_t *lengths, const uint64_t *valid_bits,
                                        uint64_t row_count, int64_t count_n, uint8_t is_right,
                                        uint32_t *d_span_beg, uint32_t *d_span_len,
                                        uint32_t *dst_lengths, unsigned long long *d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_span_len[row_count] = 0u;

    uint64_t local_bytes = 0ULL;
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        uint32_t out_beg = 0u;
        uint32_t out_len = 0u;
        if (tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            uint32_t beg = 0u;
            uint32_t len = 0u;
            LoadRowSpan(offsets, lengths, r, beg, len);
            uint32_t rel = 0u;
            tenzza::string::utf8_case::ComputeLeftRightSpanUtf8(
                (len > 0u) ? (char_arr + beg) : nullptr, len, count_n, is_right != 0u, rel,
                out_len);
            out_beg = beg + rel;
            local_bytes += static_cast<uint64_t>(out_len);
        }
        d_span_beg[r] = out_beg;
        d_span_len[r] = out_len;
        if (dst_lengths != nullptr) dst_lengths[r] = out_len;
    }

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

template <bool ToUpper>
__global__ void Utf8BmpCasePassKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                      const uint32_t *lengths, const uint64_t *valid_bits,
                                      uint64_t row_count, uint32_t *d_span_beg,
                                      uint32_t *d_span_len, uint32_t *dst_lengths,
                                      uint32_t *d_unsupported, unsigned long long *d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_span_len[row_count] = 0u;

    uint64_t local_bytes = 0ULL;
    uint32_t local_unsup = 0u;
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        uint32_t out_beg = 0u;
        uint32_t out_len = 0u;
        if (tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            uint32_t beg = 0u;
            uint32_t len = 0u;
            LoadRowSpan(offsets, lengths, r, beg, len);
            out_beg = beg;
            if (len > 0u) {
                if (!tenzza::string::utf8_case::MeasureUtf8CaseSpan<ToUpper>(char_arr + beg, len, out_len)) {
                    local_unsup = 1u;
                    out_len = 0u;
                }
            }
            local_bytes += static_cast<uint64_t>(out_len);
        }
        d_span_beg[r] = out_beg;
        d_span_len[r] = out_len;
        if (dst_lengths != nullptr) dst_lengths[r] = out_len;
    }

    s_bytes[tid] = local_bytes;
    __syncthreads();
    for (uint32_t stride = kBlockThreads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_bytes[tid] += s_bytes[tid + stride];
        __syncthreads();
    }
    if (tid == 0u && s_bytes[0] > 0ULL) {
        atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_bytes[0]));
    }
    if (local_unsup != 0u) atomicOr(d_unsupported, 1u);
}

template <bool ToUpper>
__global__ void CopyUtf8BmpCaseRowsKernel(const uint8_t *__restrict__ src_chars,
                                          const uint32_t *__restrict__ src_span_beg,
                                          const uint32_t *__restrict__ dst_offsets,
                                          const uint32_t *__restrict__ d_span_len,
                                          uint64_t row_count, uint8_t *__restrict__ dst_chars) {
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        const uint32_t len = d_span_len[r];
        if (len == 0u) continue;
        tenzza::string::utf8_case::CopyUtf8CaseSpanByOutLen<ToUpper>(
            dst_chars + dst_offsets[r], src_chars + src_span_beg[r], len);
    }
}

template <typename OutT>
__global__ void Hash64Kernel(const uint8_t *char_arr, const uint32_t *offsets,
                             const uint32_t *lengths, const uint64_t *valid_bits,
                             uint64_t row_count, OutT *dst_out) {
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            dst_out[r] = OutT{0};
            continue;
        }
        uint32_t beg = 0u;
        uint32_t len = 0u;
        LoadRowSpan(offsets, lengths, r, beg, len);
        const uint64_t h = HashBytes64Dev(char_arr, beg, beg + len);
        dst_out[r] = static_cast<OutT>(h);
    }
}

// ---------------------------------------------------------------------------
// Host Validation, Pattern Compilation & Operator Dispatchers
// ---------------------------------------------------------------------------

inline int32_t ResolveSingleLiteralSpan(const TenzzaLikePatternDesc *pat, uint32_t &off_out,
                                        uint32_t &len_out) {
    if (pat == nullptr) return TENZZA_STRING_ERR_INVALID_ARG;
    if (pat->total_pattern_bytes > 0u && pat->pattern_bytes == nullptr) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (pat->num_segments == 0u) {
        off_out = 0u;
        len_out = pat->total_pattern_bytes;
        return TENZZA_STRING_OK;
    }
    if (pat->num_segments == 1u) {
        const uint32_t off = pat->seg_offsets[0];
        const uint32_t len = pat->seg_lengths[0];
        if (off > pat->total_pattern_bytes || len > pat->total_pattern_bytes - off) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        off_out = off;
        len_out = len;
        return TENZZA_STRING_OK;
    }
    return TENZZA_STRING_ERR_INVALID_ARG;
}

inline void ComputeSegmentHeadTail(const uint8_t *pat_bytes, const uint8_t *wc, uint32_t seg_off,
                                   uint32_t seg_len, uint32_t &head_idx, uint32_t &tail_idx,
                                   uint8_t &head_byte, uint8_t &tail_byte,
                                   uint32_t &lit_count_out) {
    head_idx = kNoLiteralSentinel;
    tail_idx = kNoLiteralSentinel;
    head_byte = 0u;
    tail_byte = 0u;
    lit_count_out = 0u;
    if (seg_len == 0u) return;
    if (wc == nullptr) {
        head_idx = 0u;
        tail_idx = seg_len - 1u;
        head_byte = pat_bytes[seg_off];
        tail_byte = pat_bytes[seg_off + tail_idx];
        lit_count_out = seg_len;
        return;
    }
    for (uint32_t j = 0u; j < seg_len; ++j) {
        if (wc[seg_off + j] == 0u) {
            if (head_idx == kNoLiteralSentinel) {
                head_idx = j;
                head_byte = pat_bytes[seg_off + j];
            }
            tail_idx = j;
            tail_byte = pat_bytes[seg_off + j];
            ++lit_count_out;
        }
    }
}

inline int32_t BuildDeviceLikeMeta(const TenzzaLikePatternDesc *pat, DeviceLikeMeta &meta,
                                   uint32_t &best_seg_out, uint32_t &best_seg_lit_out) {
    if (pat == nullptr) return TENZZA_STRING_ERR_INVALID_ARG;
    if (pat->num_segments > TENZZA_STRING_LIKE_MAX_SEGMENTS) return TENZZA_STRING_ERR_INVALID_ARG;
    if (pat->total_pattern_bytes > 0u && pat->pattern_bytes == nullptr) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    meta = DeviceLikeMeta{};
    meta.anchored_start = (pat->anchored_start != 0u) ? 1u : 0u;
    meta.anchored_end = (pat->anchored_end != 0u) ? 1u : 0u;
    meta.negated = (pat->negated != 0u) ? 1u : 0u;
    meta.has_wildcard = 0u;
    meta.case_insensitive = (pat->case_insensitive != 0u) ? 1u : 0u;

    // Normalize boundary empty segments if caller passed split-on-'%' segments verbatim.
    if (pat->num_segments > 1u) {
        if (pat->seg_lengths[0] == 0u) meta.anchored_start = 0u;
        if (pat->seg_lengths[pat->num_segments - 1u] == 0u) meta.anchored_end = 0u;
    }

    uint64_t total_min = 0ULL;
    best_seg_out = kNoLiteralSentinel;
    best_seg_lit_out = 0u;
    uint32_t best_seg_len = 0u;

    for (uint32_t s = 0u; s < pat->num_segments; ++s) {
        const uint32_t off = pat->seg_offsets[s];
        const uint32_t len = pat->seg_lengths[s];
        if (off > pat->total_pattern_bytes || len > pat->total_pattern_bytes - off) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (len == 0u) continue;
        const uint32_t dst_idx = meta.num_segments++;
        meta.seg_offsets[dst_idx] = off;
        meta.seg_lengths[dst_idx] = len;
        total_min += static_cast<uint64_t>(len);
        if (total_min > kMaxU32) return TENZZA_STRING_ERR_INVALID_ARG;

        uint32_t lit_cnt = 0u;
        ComputeSegmentHeadTail(pat->pattern_bytes, pat->wildcard_mask, off, len,
                               meta.seg_head_idx[dst_idx], meta.seg_tail_idx[dst_idx],
                               meta.seg_head_byte[dst_idx], meta.seg_tail_byte[dst_idx], lit_cnt);
        if (lit_cnt < len) meta.has_wildcard = 1u;
        if (meta.case_insensitive != 0u) {
            meta.seg_head_byte[dst_idx] = AsciiToLower(meta.seg_head_byte[dst_idx]);
            meta.seg_tail_byte[dst_idx] = AsciiToLower(meta.seg_tail_byte[dst_idx]);
        }
        if (lit_cnt > best_seg_lit_out ||
            (lit_cnt == best_seg_lit_out && lit_cnt > 0u && len > best_seg_len)) {
            best_seg_lit_out = lit_cnt;
            best_seg_len = len;
            best_seg_out = dst_idx;
        }
    }
    meta.min_total_len = static_cast<uint32_t>(total_min);
    return TENZZA_STRING_OK;
}

inline int32_t ResolveScanBytes(const TenzzaColumnView *str_col, hipStream_t stream,
                                uint8_t *h_meta, uint64_t &bytes_out) {
    if (str_col->row_count == 0u) {
        bytes_out = 0ULL;
        return TENZZA_STRING_OK;
    }
    if (str_col->byte_count > 0u) {
        if (str_col->d_data == nullptr) return TENZZA_STRING_ERR_INVALID_ARG;
        bytes_out = str_col->byte_count;
        return TENZZA_STRING_OK;
    }
    auto *h_last = reinterpret_cast<uint32_t *>(h_meta);
    if (HipFail(hipMemcpyAsync(h_last, str_col->d_offs + str_col->row_count, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    bytes_out = static_cast<uint64_t>(*h_last);
    if (bytes_out > 0u && str_col->d_data == nullptr) return TENZZA_STRING_ERR_INVALID_ARG;
    return TENZZA_STRING_OK;
}

inline int32_t UploadPatternAndWildcard(const TenzzaLikePatternDesc *pat, BumpAlloc &ba,
                                        hipStream_t stream, uint8_t **d_pat_out,
                                        uint8_t **d_wc_out) {
    *d_pat_out = nullptr;
    *d_wc_out = nullptr;
    const size_t n = static_cast<size_t>(pat->total_pattern_bytes);
    if (n == 0u) return TENZZA_STRING_OK;
    uint8_t *d_pat = ba.Alloc<uint8_t>(n);
    if (!d_pat) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    if (HipFail(hipMemcpyAsync(d_pat, pat->pattern_bytes, n, hipMemcpyHostToDevice, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    *d_pat_out = d_pat;
    if (pat->wildcard_mask != nullptr) {
        uint8_t *d_wc = ba.Alloc<uint8_t>(n);
        if (!d_wc) return TENZZA_STRING_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemcpyAsync(d_wc, pat->wildcard_mask, n, hipMemcpyHostToDevice, stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        *d_wc_out = d_wc;
    }
    return TENZZA_STRING_OK;
}

inline int32_t FinalizeValidBitsAndSync(const TenzzaColumnView *str_col,
                                        TenzzaColumnView *dst_out, uint32_t *d_any_null,
                                        uint8_t *h_meta, hipStream_t stream) {
    const uint64_t rows = str_col->row_count;
    if (str_col->d_valid_bits == nullptr && dst_out->d_valid_bits == nullptr) {
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        dst_out->has_nulls = 0u;
        return TENZZA_STRING_OK;
    }
    if (HipFail(hipMemsetAsync(d_any_null, 0, sizeof(uint32_t), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint64_t nw = NumBitmaskWords(rows);
    PropagateValidBitsKernel<<<GridBlocksFor(nw), kBlockThreads, 0, stream>>>(
        str_col->d_valid_bits, dst_out->d_valid_bits, rows, d_any_null);
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    auto *h_null = reinterpret_cast<uint32_t *>(h_meta);
    if (HipFail(hipMemcpyAsync(h_null, d_any_null, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    dst_out->has_nulls = (*h_null != 0u) ? 1u : 0u;
    return TENZZA_STRING_OK;
}

int32_t DispatchCompareScalar(const TenzzaColumnView *str_col, int32_t op_kind,
                              const TenzzaLikePatternDesc *pat, TenzzaColumnView *dst_out,
                              int32_t device_id) {
    if (dst_out->dtype != TENZZA_DTYPE_BOOL) return TENZZA_STRING_ERR_INVALID_ARG;
    uint32_t pat_off = 0u;
    uint32_t pat_len = 0u;
    const int32_t lit_rc = ResolveSingleLiteralSpan(pat, pat_off, pat_len);
    if (lit_rc != TENZZA_STRING_OK) return lit_rc;

    const uint64_t rows = str_col->row_count;
    if (rows == 0u) {
        dst_out->row_count = 0u;
        dst_out->byte_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_STRING_OK;
    }
    if (!dst_out->d_data) return TENZZA_STRING_ERR_INVALID_ARG;

    bool use_wc = false;
    if ((op_kind == TENZZA_STR_OP_PREFIX || op_kind == TENZZA_STR_OP_SUFFIX) && pat->wildcard_mask != nullptr) {
        for (uint32_t j = 0u; j < pat_len; ++j) if (pat->wildcard_mask[pat_off + j] != 0u) { use_wc = true; break; }
    }
    size_t need = 0u;
    if (!AddAlignedBytes(&need, sizeof(uint32_t)) ||
        !AddAlignedBytes(&need, static_cast<size_t>(pat->total_pattern_bytes)) ||
        (use_wc && !AddAlignedBytes(&need, static_cast<size_t>(pat->total_pattern_bytes)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    uint64_t scan_bytes = 0ULL;
    const int32_t brc = ResolveScanBytes(str_col, stream, sc.h_meta(), scan_bytes);
    if (brc != TENZZA_STRING_OK) return brc;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
    if (!d_any_null) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    uint8_t *d_pat = nullptr;
    uint8_t *d_wc = nullptr;
    if (pat->total_pattern_bytes > 0u) {
        TenzzaLikePatternDesc tmp = *pat;
        if (!use_wc) tmp.wildcard_mask = nullptr;
        const int32_t urc = UploadPatternAndWildcard(&tmp, ba, stream, &d_pat, &d_wc);
        if (urc != TENZZA_STRING_OK) return urc;
    }

    const uint8_t ci = ((op_kind == TENZZA_STR_OP_PREFIX || op_kind == TENZZA_STR_OP_SUFFIX) &&
                        pat->case_insensitive != 0u)
                           ? 1u
                           : 0u;
    CompareScalarOpKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
        static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
        str_col->d_valid_bits, rows, op_kind, d_pat, d_wc, pat_off, pat_len, pat->negated, ci,
        static_cast<uint8_t *>(dst_out->d_data));
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    const int32_t vrc = FinalizeValidBitsAndSync(str_col, dst_out, d_any_null, sc.h_meta(), stream);
    if (vrc != TENZZA_STRING_OK) return vrc;
    dst_out->row_count = rows;
    dst_out->byte_count = rows;
    return TENZZA_STRING_OK;
}

int32_t DispatchContainsSegment(const TenzzaColumnView *str_col, const TenzzaLikePatternDesc *pat,
                                uint32_t seg_off, uint32_t seg_len, uint8_t negated,
                                TenzzaColumnView *dst_out, int32_t device_id) {
    const uint64_t rows = str_col->row_count;
    if (rows == 0u) {
        dst_out->row_count = 0u;
        dst_out->byte_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_STRING_OK;
    }
    if (!dst_out->d_data) return TENZZA_STRING_ERR_INVALID_ARG;

    uint32_t head_idx = kNoLiteralSentinel;
    uint32_t tail_idx = kNoLiteralSentinel;
    uint8_t head_byte = 0u;
    uint8_t tail_byte = 0u;
    uint32_t lit_cnt = 0u;
    const uint8_t ci = (pat->case_insensitive != 0u) ? 1u : 0u;
    if (seg_len > 0u) {
        ComputeSegmentHeadTail(pat->pattern_bytes, pat->wildcard_mask, seg_off, seg_len, head_idx,
                               tail_idx, head_byte, tail_byte, lit_cnt);
        if (ci != 0u) {
            head_byte = AsciiToLower(head_byte);
            tail_byte = AsciiToLower(tail_byte);
        }
    }

    const bool seg_has_wc = (seg_len > 0u && lit_cnt < seg_len && pat->wildcard_mask != nullptr);
    size_t need = 0u;
    if (!AddAlignedBytes(&need, sizeof(uint32_t)) ||
        ((lit_cnt > 0u || seg_has_wc) && !AddAlignedBytes(&need, static_cast<size_t>(pat->total_pattern_bytes))) ||
        (seg_has_wc && !AddAlignedBytes(&need, static_cast<size_t>(pat->total_pattern_bytes)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
    if (!d_any_null) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    auto *dst_bool = static_cast<uint8_t *>(dst_out->d_data);

    if (seg_has_wc) {
        uint8_t *d_pat = nullptr, *d_wc = nullptr;
        const int32_t urc = UploadPatternAndWildcard(pat, ba, stream, &d_pat, &d_wc);
        if (urc != TENZZA_STRING_OK) return urc;
        DeviceLikeMeta wmeta{};
        wmeta.negated = negated; wmeta.has_wildcard = 1u; wmeta.case_insensitive = ci;
        wmeta.num_segments = 1u; wmeta.seg_offsets[0] = seg_off;
        wmeta.seg_lengths[0] = seg_len; wmeta.min_total_len = seg_len;
        StepLikeAllRowsKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, d_pat, d_wc, wmeta, dst_bool);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    } else if (seg_len == 0u || lit_cnt == 0u) {
        EvalLengthBoundBoolKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            str_col->d_offs, str_col->d_lens, str_col->d_valid_bits, rows, seg_len, 0u, negated,
            dst_bool);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    } else {
        uint64_t scan_bytes = 0ULL;
        const int32_t brc = ResolveScanBytes(str_col, stream, sc.h_meta(), scan_bytes);
        if (brc != TENZZA_STRING_OK) return brc;

        if (HipFail(hipMemsetAsync(dst_bool, 0, static_cast<size_t>(rows), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (scan_bytes >= static_cast<uint64_t>(seg_len)) {
            uint8_t *d_pat = nullptr;
            uint8_t *d_wc = nullptr;
            const int32_t urc = UploadPatternAndWildcard(pat, ba, stream, &d_pat, &d_wc);
            if (urc != TENZZA_STRING_OK) return urc;

            const uint64_t scan_positions = scan_bytes - static_cast<uint64_t>(seg_len) + 1ULL;
            ByteParallelHeadTailBucketizeKernel<<<GridBlocksFor(scan_positions), kBlockThreads, 0,
                                                  stream>>>(
                static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
                str_col->d_valid_bits, rows, scan_bytes, d_pat, d_wc, seg_off, seg_len, head_idx,
                tail_idx, head_byte, tail_byte, seg_len, ci, dst_bool);
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        if (negated != 0u) {
            NegateBoolValidKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
                str_col->d_valid_bits, rows, dst_bool);
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    const int32_t vrc = FinalizeValidBitsAndSync(str_col, dst_out, d_any_null, sc.h_meta(), stream);
    if (vrc != TENZZA_STRING_OK) return vrc;
    dst_out->row_count = rows;
    dst_out->byte_count = rows;
    return TENZZA_STRING_OK;
}

int32_t DispatchLikeMultiPercent(const TenzzaColumnView *str_col, const TenzzaLikePatternDesc *pat,
                                 TenzzaColumnView *dst_out, int32_t device_id) {
    if (dst_out->dtype != TENZZA_DTYPE_BOOL) return TENZZA_STRING_ERR_INVALID_ARG;

    DeviceLikeMeta meta{};
    uint32_t best_seg = kNoLiteralSentinel;
    uint32_t best_lit = 0u;
    const int32_t mrc = BuildDeviceLikeMeta(pat, meta, best_seg, best_lit);
    if (mrc != TENZZA_STRING_OK) return mrc;

    const uint64_t rows = str_col->row_count;
    if (rows == 0u) {
        dst_out->row_count = 0u;
        dst_out->byte_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_STRING_OK;
    }
    if (!dst_out->d_data) return TENZZA_STRING_ERR_INVALID_ARG;

    // Single-segment unanchored LIKE '%seg%' -> direct byte-parallel Head+Tail + bucketize!
    if (meta.num_segments == 1u && meta.anchored_start == 0u && meta.anchored_end == 0u) {
        return DispatchContainsSegment(str_col, pat, meta.seg_offsets[0], meta.seg_lengths[0],
                                       meta.negated, dst_out, device_id);
    }

    // 0-segment LIKE ('' or '%' / '%%') -> O(1) length check per row.
    if (meta.num_segments == 0u) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                       kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
        if (!d_any_null) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        const uint8_t exact_empty =
            (meta.anchored_start != 0u && meta.anchored_end != 0u) ? 1u : 0u;
        EvalLengthBoundBoolKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            str_col->d_offs, str_col->d_lens, str_col->d_valid_bits, rows, 0u, exact_empty,
            meta.negated, static_cast<uint8_t *>(dst_out->d_data));
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        const int32_t vrc =
            FinalizeValidBitsAndSync(str_col, dst_out, d_any_null, sc.h_meta(), stream);
        if (vrc != TENZZA_STRING_OK) return vrc;
        dst_out->row_count = rows;
        dst_out->byte_count = rows;
        return TENZZA_STRING_OK;
    }

    // Decide whether to run Stage-1 byte-parallel Head+Tail + bucketize prefilter + SelectFlagged
    // before Stage-2 Step-Like scan (huge speedup for unanchored multi-% like '%a%b%c%').
    const bool has_o1_prefix =
        (meta.anchored_start != 0u && meta.seg_head_idx[0] != kNoLiteralSentinel);
    const bool has_o1_suffix =
        (meta.anchored_end != 0u && meta.seg_head_idx[meta.num_segments - 1u] != kNoLiteralSentinel);
    const bool use_byte_prefilter =
        (meta.has_wildcard == 0u) && (meta.num_segments >= 2u) && (best_seg != kNoLiteralSentinel) &&
        (best_lit > 0u) && (rows <= kMaxU32) && (!has_o1_prefix && !has_o1_suffix);

    size_t temp_select = 0u;
    if (use_byte_prefilter) {
        if (HipFail(tenzza::runtime::prim::SelectFlagged(
                nullptr, temp_select, CountingU32Iter(0u), static_cast<const uint8_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), static_cast<uint64_t *>(nullptr),
                static_cast<size_t>(rows), nullptr))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    }

    size_t need = 0u;
    if (!AddAlignedBytes(&need, sizeof(uint32_t)) ||
        !AddAlignedBytes(&need, static_cast<size_t>(pat->total_pattern_bytes)) ||
        (pat->wildcard_mask != nullptr &&
         !AddAlignedBytes(&need, static_cast<size_t>(pat->total_pattern_bytes)))) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    if (use_byte_prefilter) {
        if (!AddAlignedCount(&need, static_cast<size_t>(rows), sizeof(uint8_t)) ||
            !AddAlignedCount(&need, static_cast<size_t>(rows), sizeof(uint32_t)) ||
            !AddAlignedBytes(&need, sizeof(uint64_t)) || !AddAlignedBytes(&need, temp_select)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    uint64_t scan_bytes = 0ULL;
    const int32_t brc = ResolveScanBytes(str_col, stream, sc.h_meta(), scan_bytes);
    if (brc != TENZZA_STRING_OK) return brc;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
    if (!d_any_null) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    uint8_t *d_pat = nullptr;
    uint8_t *d_wc = nullptr;
    const int32_t urc = UploadPatternAndWildcard(pat, ba, stream, &d_pat, &d_wc);
    if (urc != TENZZA_STRING_OK) return urc;

    auto *dst_bool = static_cast<uint8_t *>(dst_out->d_data);

    if (use_byte_prefilter) {
        uint8_t *d_cand_flags = ba.Alloc<uint8_t>(static_cast<size_t>(rows));
        uint32_t *d_cand_rows = ba.Alloc<uint32_t>(static_cast<size_t>(rows));
        uint64_t *d_num_cands = ba.Alloc<uint64_t>(1u);
        const size_t temp_alloc = AlignUp(temp_select == 0u ? kScratchAlign : temp_select);
        void *d_temp = ba.AllocBytes(temp_alloc);
        if (!d_cand_flags || !d_cand_rows || !d_num_cands || !d_temp) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }

        if (HipFail(hipMemsetAsync(dst_bool, 0, static_cast<size_t>(rows), stream)) ||
            HipFail(hipMemsetAsync(d_cand_flags, 0, static_cast<size_t>(rows), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }

        const uint32_t seg_len = meta.seg_lengths[best_seg];
        if (scan_bytes >= static_cast<uint64_t>(meta.min_total_len) &&
            scan_bytes >= static_cast<uint64_t>(seg_len)) {
            const uint64_t scan_positions = scan_bytes - static_cast<uint64_t>(seg_len) + 1ULL;
            ByteParallelHeadTailBucketizeKernel<<<GridBlocksFor(scan_positions), kBlockThreads, 0,
                                                  stream>>>(
                static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
                str_col->d_valid_bits, rows, scan_bytes, d_pat, d_wc, meta.seg_offsets[best_seg],
                seg_len, meta.seg_head_idx[best_seg], meta.seg_tail_idx[best_seg],
                meta.seg_head_byte[best_seg], meta.seg_tail_byte[best_seg], meta.min_total_len,
                meta.case_insensitive, d_cand_flags);
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

            size_t exec_temp = temp_alloc;
            if (HipFail(tenzza::runtime::prim::SelectFlagged(d_temp, exec_temp, CountingU32Iter(0u),
                                                     d_cand_flags, d_cand_rows, d_num_cands,
                                                     static_cast<size_t>(rows), stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            auto *h_cands = reinterpret_cast<uint64_t *>(sc.h_meta());
            if (HipFail(hipMemcpyAsync(h_cands, d_num_cands, sizeof(uint64_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
            const uint64_t num_cands = *h_cands;
            if (num_cands > 0ULL) {
                StepLikeCandidateRowsKernel<<<GridBlocksFor(num_cands), kBlockThreads, 0, stream>>>(
                    static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
                    d_cand_rows, num_cands, d_pat, d_wc, meta, dst_bool);
                if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
            }
        }
        if (meta.negated != 0u) {
            NegateBoolValidKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
                str_col->d_valid_bits, rows, dst_bool);
            if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
    } else {
        StepLikeAllRowsKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, d_pat, d_wc, meta, dst_bool);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const int32_t vrc = FinalizeValidBitsAndSync(str_col, dst_out, d_any_null, sc.h_meta(), stream);
    if (vrc != TENZZA_STRING_OK) return vrc;
    dst_out->row_count = rows;
    dst_out->byte_count = rows;
    return TENZZA_STRING_OK;
}

template <typename OutT>
int32_t DispatchLengthTyped(const TenzzaColumnView *str_col, bool is_utf8,
                            TenzzaColumnView *dst_out, int32_t device_id) {
    const uint64_t rows = str_col->row_count;
    if (rows == 0u) {
        dst_out->row_count = 0u;
        dst_out->byte_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_STRING_OK;
    }
    if (!dst_out->d_data) return TENZZA_STRING_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    if (is_utf8) {
        uint64_t scan_bytes = 0ULL;
        const int32_t brc = ResolveScanBytes(str_col, stream, sc.h_meta(), scan_bytes);
        if (brc != TENZZA_STRING_OK) return brc;
    }

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
    if (!d_any_null) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    if (is_utf8) {
        LengthUtf8Kernel<OutT><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, static_cast<OutT *>(dst_out->d_data));
    } else {
        StrLenBytesKernel<OutT><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            str_col->d_offs, str_col->d_lens, str_col->d_valid_bits, rows,
            static_cast<OutT *>(dst_out->d_data));
    }
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    const int32_t vrc = FinalizeValidBitsAndSync(str_col, dst_out, d_any_null, sc.h_meta(), stream);
    if (vrc != TENZZA_STRING_OK) return vrc;
    dst_out->row_count = rows;
    dst_out->byte_count = rows * sizeof(OutT);
    return TENZZA_STRING_OK;
}

int32_t DispatchLengthOp(const TenzzaColumnView *str_col, bool is_utf8, TenzzaColumnView *dst_out,
                         int32_t device_id) {
    switch (dst_out->dtype) {
    case TENZZA_DTYPE_I64:
        return DispatchLengthTyped<int64_t>(str_col, is_utf8, dst_out, device_id);
    case TENZZA_DTYPE_U64:
        return DispatchLengthTyped<uint64_t>(str_col, is_utf8, dst_out, device_id);
    case TENZZA_DTYPE_I32:
        return DispatchLengthTyped<int32_t>(str_col, is_utf8, dst_out, device_id);
    case TENZZA_DTYPE_U32:
        return DispatchLengthTyped<uint32_t>(str_col, is_utf8, dst_out, device_id);
    default:
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
}

int32_t DispatchVarcharTransform(const TenzzaColumnView *str_col, int32_t op_kind,
                                 const TenzzaLikePatternDesc *pattern_or_null,
                                 const TenzzaStringSliceDesc *slice_or_null,
                                 const TenzzaDelimitedCaptureSpec *capture_spec,
                                 TenzzaColumnView *dst_out, int32_t device_id) {
    if (dst_out->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;
    const bool is_trim_ws =
        (op_kind == TENZZA_STR_OP_TRIM_WS || op_kind == TENZZA_STR_OP_LTRIM_WS ||
         op_kind == TENZZA_STR_OP_RTRIM_WS);
    const bool is_trim_chars =
        (op_kind == TENZZA_STR_OP_TRIM_CHARS || op_kind == TENZZA_STR_OP_LTRIM_CHARS ||
         op_kind == TENZZA_STR_OP_RTRIM_CHARS);
    const bool is_left_right =
        (op_kind == TENZZA_STR_OP_LEFT_UTF8 || op_kind == TENZZA_STR_OP_RIGHT_UTF8);
    const bool is_utf8_bmp_case =
        (op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP || op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP);

    if ((op_kind == TENZZA_STR_OP_SUBSTRING_UTF8 || is_left_right) && slice_or_null == nullptr) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    tenzza::string::utf8_case::TrimCharsSpec trim_spec{};
    if (is_trim_chars) {
        uint32_t off = 0u, len = 0u;
        const int32_t lrc = ResolveSingleLiteralSpan(pattern_or_null, off, len);
        if (lrc != TENZZA_STRING_OK) return lrc;
        if (!tenzza::string::utf8_case::PrepareTrimCharsHost(
                (len > 0u) ? (pattern_or_null->pattern_bytes + off) : nullptr, len, trim_spec)) {
            return TENZZA_STRING_ERR_UNSUPPORTED_OP;
        }
    }
    TenzzaDelimitedCaptureSpec eff_spec{};
    if (op_kind == TENZZA_STR_OP_HOST_EXTRACT) {
        if (capture_spec == nullptr || !tenzza::tl::IsValidDelimitedCaptureSpec(*capture_spec)) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        eff_spec = *capture_spec;
    }
    if (!dst_out->d_offs) return TENZZA_STRING_ERR_INVALID_ARG;

    const uint64_t rows = str_col->row_count;
    if (rows == 0u) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                       kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (HipFail(hipMemsetAsync(dst_out->d_offs, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = 0u;
        dst_out->byte_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_STRING_OK;
    }
    if (rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    const size_t scan_count = static_cast<size_t>(rows) + 1u;
    size_t temp_scan = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_scan,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = 0u;
    if (!AddAlignedBytes(&need, sizeof(uint32_t) * 2u) ||
        !AddAlignedBytes(&need, sizeof(unsigned long long)) ||
        !AddAlignedCount(&need, static_cast<size_t>(rows), sizeof(uint32_t)) ||
        !AddAlignedCount(&need, scan_count, sizeof(uint32_t)) ||
        !AddAlignedBytes(&need, temp_scan)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    StreamSyncGuard guard(stream);

    uint64_t src_bytes = 0ULL;
    const int32_t brc = ResolveScanBytes(str_col, stream, sc.h_meta(), src_bytes);
    if (brc != TENZZA_STRING_OK) return brc;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    uint32_t *d_any_null = d_flags;
    uint32_t *d_unsupported = d_flags ? (d_flags + 1u) : nullptr;
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    uint32_t *d_span_beg = ba.Alloc<uint32_t>(static_cast<size_t>(rows));
    uint32_t *d_span_len = ba.Alloc<uint32_t>(scan_count);
    const size_t temp_alloc = AlignUp(temp_scan == 0u ? kScratchAlign : temp_scan);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_flags || !d_total_bytes || !d_span_beg || !d_span_len || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 2u, stream)) ||
        HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    // Pass 1: Compute exact per-row output byte spans and total byte count.
    if (op_kind == TENZZA_STR_OP_SUBSTRING_UTF8) {
        SubstringSpanPassKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, slice_or_null->start_pos, slice_or_null->slice_len,
            slice_or_null->is_utf8, d_span_beg, d_span_len, dst_out->d_lens, d_total_bytes);
    } else if (is_trim_ws) {
        TrimWsSpanPassKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows,
            (op_kind != TENZZA_STR_OP_RTRIM_WS) ? 1u : 0u,
            (op_kind != TENZZA_STR_OP_LTRIM_WS) ? 1u : 0u, d_span_beg, d_span_len,
            dst_out->d_lens, d_total_bytes);
    } else if (is_trim_chars) {
        TrimCharsSpanPassKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, trim_spec,
            (op_kind != TENZZA_STR_OP_RTRIM_CHARS) ? 1u : 0u,
            (op_kind != TENZZA_STR_OP_LTRIM_CHARS) ? 1u : 0u, d_span_beg, d_span_len,
            dst_out->d_lens, d_total_bytes);
    } else if (is_left_right) {
        LeftRightSpanPassKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, slice_or_null->slice_len,
            (op_kind == TENZZA_STR_OP_RIGHT_UTF8) ? 1u : 0u, d_span_beg, d_span_len,
            dst_out->d_lens, d_total_bytes);
    } else if (op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP) {
        Utf8BmpCasePassKernel<false><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, d_span_beg, d_span_len, dst_out->d_lens, d_unsupported,
            d_total_bytes);
    } else if (op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP) {
        Utf8BmpCasePassKernel<true><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, d_span_beg, d_span_len, dst_out->d_lens, d_unsupported,
            d_total_bytes);
    } else {
        HostExtractSpanPassKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, eff_spec, d_span_beg, d_span_len,
            dst_out->d_lens, d_total_bytes);
    }
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    struct Pass1Meta {
        unsigned long long total_bytes;
        uint32_t unsupported;
        uint32_t _pad;
    };
    auto *h_p1 = reinterpret_cast<Pass1Meta *>(sc.h_meta());
    h_p1->total_bytes = 0ULL;
    h_p1->unsupported = 0u;
    if (HipFail(hipMemcpyAsync(&h_p1->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        (is_utf8_bmp_case &&
         HipFail(hipMemcpyAsync(&h_p1->unsupported, d_unsupported, sizeof(uint32_t),
                                hipMemcpyDeviceToHost, stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (is_utf8_bmp_case && h_p1->unsupported != 0u) {
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }

    const uint64_t total_out_bytes = static_cast<uint64_t>(h_p1->total_bytes);
    if (total_out_bytes > kMaxU32) {
        dst_out->byte_count = total_out_bytes;
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    if (dst_out->byte_count > 0u && total_out_bytes > dst_out->byte_count) {
        dst_out->byte_count = total_out_bytes;
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }
    if (total_out_bytes > 0u && dst_out->d_data == nullptr) {
        dst_out->byte_count = total_out_bytes;
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    // Pass 1.5: ExclusiveSum to build exact dst_out->offsets[0..row_count].
    size_t exec_temp = temp_alloc;
    guard.dirty = true;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_span_len, dst_out->d_offs,
                                            scan_count, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    // Pass 2: Coalesced copy (or 1:1 BMP UTF-8 case-folding copy) into contiguous dst_out->data.
    if (total_out_bytes > 0u) {
        if (op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP) {
            CopyUtf8BmpCaseRowsKernel<false><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(str_col->d_data), d_span_beg, dst_out->d_offs,
                d_span_len, rows, static_cast<uint8_t *>(dst_out->d_data));
        } else if (op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP) {
            CopyUtf8BmpCaseRowsKernel<true><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(str_col->d_data), d_span_beg, dst_out->d_offs,
                d_span_len, rows, static_cast<uint8_t *>(dst_out->d_data));
        } else {
            CopySpansByteCoalescedKernel<<<GridBlocksFor(total_out_bytes), kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(str_col->d_data), d_span_beg, dst_out->d_offs, rows,
                total_out_bytes, static_cast<uint8_t *>(dst_out->d_data));
        }
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    const int32_t vrc = FinalizeValidBitsAndSync(str_col, dst_out, d_any_null, sc.h_meta(), stream);
    if (vrc != TENZZA_STRING_OK) return vrc;
    guard.dirty = false;
    dst_out->row_count = rows;
    dst_out->byte_count = total_out_bytes;
    return TENZZA_STRING_OK;
}

template <typename OutT>
int32_t DispatchHash64Typed(const TenzzaColumnView *str_col, TenzzaColumnView *dst_out,
                            int32_t device_id) {
    const uint64_t rows = str_col->row_count;
    if (rows == 0u) {
        dst_out->row_count = 0u;
        dst_out->byte_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_STRING_OK;
    }
    if (!dst_out->d_data) return TENZZA_STRING_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign,
                                                   device_id);
    if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    uint64_t src_bytes = 0ULL;
    const int32_t brc = ResolveScanBytes(str_col, stream, sc.h_meta(), src_bytes);
    if (brc != TENZZA_STRING_OK) return brc;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
    if (!d_any_null) return TENZZA_STRING_ERR_DEVICE_ALLOC;

    Hash64Kernel<OutT><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
        static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
        str_col->d_valid_bits, rows, static_cast<OutT *>(dst_out->d_data));
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    const int32_t vrc = FinalizeValidBitsAndSync(str_col, dst_out, d_any_null, sc.h_meta(), stream);
    if (vrc != TENZZA_STRING_OK) return vrc;
    dst_out->row_count = rows;
    dst_out->byte_count = rows * sizeof(OutT);
    return TENZZA_STRING_OK;
}

int32_t DispatchHash64(const TenzzaColumnView *str_col, TenzzaColumnView *dst_out,
                       int32_t device_id) {
    if (dst_out->dtype == TENZZA_DTYPE_U64) {
        return DispatchHash64Typed<uint64_t>(str_col, dst_out, device_id);
    }
    if (dst_out->dtype == TENZZA_DTYPE_I64) {
        return DispatchHash64Typed<int64_t>(str_col, dst_out, device_id);
    }
    return TENZZA_STRING_ERR_INVALID_ARG;
}

__device__ __forceinline__ uint32_t FormatIntOrBoolRow(const void *data, int32_t dtype,
                                                       uint64_t row, uint8_t *out_or_null) {
    if (dtype == TENZZA_DTYPE_BOOL) {
        const bool v = (static_cast<const uint8_t *>(data)[row] != 0u);
        if (out_or_null != nullptr) {
            if (v) {
                out_or_null[0] = 't';
                out_or_null[1] = 'r';
                out_or_null[2] = 'u';
                out_or_null[3] = 'e';
            } else {
                out_or_null[0] = 'f';
                out_or_null[1] = 'a';
                out_or_null[2] = 'l';
                out_or_null[3] = 's';
                out_or_null[4] = 'e';
            }
        }
        return v ? 4u : 5u;
    }
    bool neg = false;
    uint64_t u = 0ULL;
    switch (dtype) {
    case TENZZA_DTYPE_I8: {
        const int64_t sv = static_cast<int64_t>(static_cast<const int8_t *>(data)[row]);
        neg = (sv < 0);
        u = neg ? (0ULL - static_cast<uint64_t>(sv)) : static_cast<uint64_t>(sv);
        break;
    }
    case TENZZA_DTYPE_I16: {
        const int64_t sv = static_cast<int64_t>(static_cast<const int16_t *>(data)[row]);
        neg = (sv < 0);
        u = neg ? (0ULL - static_cast<uint64_t>(sv)) : static_cast<uint64_t>(sv);
        break;
    }
    case TENZZA_DTYPE_I32: {
        const int64_t sv = static_cast<int64_t>(static_cast<const int32_t *>(data)[row]);
        neg = (sv < 0);
        u = neg ? (0ULL - static_cast<uint64_t>(sv)) : static_cast<uint64_t>(sv);
        break;
    }
    case TENZZA_DTYPE_I64: {
        const int64_t sv = static_cast<const int64_t *>(data)[row];
        neg = (sv < 0);
        u = neg ? (0ULL - static_cast<uint64_t>(sv)) : static_cast<uint64_t>(sv);
        break;
    }
    case TENZZA_DTYPE_U8:
        u = static_cast<uint64_t>(static_cast<const uint8_t *>(data)[row]);
        break;
    case TENZZA_DTYPE_U16:
        u = static_cast<uint64_t>(static_cast<const uint16_t *>(data)[row]);
        break;
    case TENZZA_DTYPE_U32:
        u = static_cast<uint64_t>(static_cast<const uint32_t *>(data)[row]);
        break;
    case TENZZA_DTYPE_U64:
        u = static_cast<const uint64_t *>(data)[row];
        break;
    default:
        return 0u;
    }
    const uint32_t total = tenzza::string::text::Digits(u) + (neg ? 1u : 0u);
    if (out_or_null != nullptr) {
        uint32_t pos = total;
        do {
            out_or_null[--pos] = static_cast<uint8_t>('0' + (u % 10ULL));
            u /= 10ULL;
        } while (u);
        if (neg) out_or_null[0] = '-';
    }
    return total;
}

template <bool Integer>
__global__ void FormatLengthKernel(TenzzaColumnView src, TenzzaTextFormat fmt,
                                   uint32_t *d_row_len, uint32_t *dst_lengths,
                                   unsigned long long *d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    const uint64_t row_count = src.row_count;
    if (blockIdx.x == 0u && tid == 0u) d_row_len[row_count] = 0u;

    uint64_t local_bytes = 0ULL;
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        uint32_t out_len = 0u;
        if (tenzza::runtime::prim::BitmaskRowValid(src.d_valid_bits, r)) {
            uint64_t n;
            if constexpr (Integer) n = FormatIntOrBoolRow(src.d_data, src.dtype, r, nullptr);
            else n = tenzza::string::text::FormatRow(src, fmt, r, nullptr);
            out_len = static_cast<uint32_t>(n);
            local_bytes += n;
        }
        d_row_len[r] = out_len;
        if (dst_lengths != nullptr) dst_lengths[r] = out_len;
    }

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

template <bool Integer>
__global__ void FormatWriteKernel(TenzzaColumnView src, TenzzaTextFormat fmt,
                                  const uint32_t *dst_offsets, uint8_t *dst_bytes) {
    TENZZA_S2_GRID_STRIDE(r, src.row_count) {
        if (tenzza::runtime::prim::BitmaskRowValid(src.d_valid_bits, r)) {
            uint8_t *out = dst_bytes + dst_offsets[r];
            if constexpr (Integer) (void)FormatIntOrBoolRow(src.d_data, src.dtype, r, out);
            else (void)tenzza::string::text::FormatRow(src, fmt, r, out);
        }
    }
}

struct FormatBuffer {
    void *data = nullptr;
    int32_t device;
    explicit FormatBuffer(int32_t id) : device(id) {}
    ~FormatBuffer() {
        if (data) tenzza_device_free(data, device);
    }
};

template <bool Integer>
int32_t DispatchCastToVarchar(const TenzzaColumnView *src_col, TenzzaTextFormat fmt,
                              TenzzaColumnView *dst_out, int32_t device_id, bool allocate) {
    if (src_col == nullptr || dst_out == nullptr) return TENZZA_STRING_ERR_INVALID_ARG;
    if (src_col->storage_kind != TENZZA_STORAGE_FLAT ||
        dst_out->storage_kind != TENZZA_STORAGE_FLAT || dst_out->dtype != TENZZA_DTYPE_VARCHAR ||
        !tenzza::string::text::ValidFormat(fmt, src_col->dtype) || dst_out->d_offs == nullptr) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (allocate && (dst_out->d_data || dst_out->byte_count ||
                     (dst_out->d_valid_bits && dst_out->d_valid_bits != src_col->d_valid_bits))) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (src_col->row_count) {
        if (fmt.domain == TENZZA_TEXT_BLOB) {
            if (!src_col->d_offs || (src_col->byte_count && !src_col->d_data)) {
                return TENZZA_STRING_ERR_INVALID_ARG;
            }
        } else if (!src_col->d_data) {
            return TENZZA_STRING_ERR_INVALID_ARG;
        }
        if (allocate && src_col->has_nulls && !src_col->d_valid_bits) return TENZZA_STRING_ERR_INVALID_ARG;
    }
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_STRING_OK) return dev_rc;

    const uint64_t rows = src_col->row_count;
    if (rows == 0u) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST,
                                                       kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (HipFail(hipMemsetAsync(dst_out->d_offs, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        dst_out->row_count = 0u;
        dst_out->byte_count = 0u;
        dst_out->has_nulls = 0u;
        return TENZZA_STRING_OK;
    }
    if (rows >= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    const size_t scan_count = static_cast<size_t>(rows) + 1u;
    size_t temp_scan = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, temp_scan,
                                            static_cast<const uint32_t *>(nullptr),
                                            static_cast<uint32_t *>(nullptr), scan_count,
                                            nullptr))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    size_t need = 0u;
    if (!AddAlignedBytes(&need, sizeof(uint32_t)) ||
        !AddAlignedBytes(&need, sizeof(unsigned long long)) ||
        !AddAlignedCount(&need, scan_count, sizeof(uint32_t)) ||
        !AddAlignedBytes(&need, temp_scan)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(LaneForBytes(need), need, device_id);
    if (!sc || !sc.Ensure(need, kScratchAlign, device_id)) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    uint32_t *d_row_len = ba.Alloc<uint32_t>(scan_count);
    const size_t temp_alloc = AlignUp(temp_scan == 0u ? kScratchAlign : temp_scan);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_any_null || !d_total_bytes || !d_row_len || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    if (HipFail(hipMemsetAsync(d_total_bytes, 0, sizeof(unsigned long long), stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    TenzzaColumnView source = *src_col;
    if (!source.has_nulls) source.d_valid_bits = nullptr;
    FormatLengthKernel<Integer><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
        source, fmt, d_row_len, dst_out->d_lens, d_total_bytes);
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    auto *h_total = reinterpret_cast<unsigned long long *>(sc.h_meta());
    *h_total = 0ULL;
    if (HipFail(hipMemcpyAsync(h_total, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    const uint64_t total_out_bytes = static_cast<uint64_t>(*h_total);
    if (total_out_bytes > (allocate ? 0xF0000000ULL : kMaxU32) ||
        (!allocate && total_out_bytes && (!dst_out->d_data || total_out_bytes > dst_out->byte_count))) {
        dst_out->byte_count = total_out_bytes;
        return TENZZA_STRING_ERR_BUFFER_TOO_SMALL;
    }

    // The typed entry owns its output chars until the operations below complete.
    // This retains the measured offsets input and avoids a probe / relaunch cycle.
    FormatBuffer owned(device_id);
    if (allocate && total_out_bytes &&
        tenzza_device_alloc(total_out_bytes, &owned.data, device_id) != TENZZA_PRIM_OK) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    size_t exec_temp = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_row_len, dst_out->d_offs,
                                            scan_count, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (total_out_bytes > 0u) {
        FormatWriteKernel<Integer><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            source, fmt, dst_out->d_offs, static_cast<uint8_t *>(allocate ? owned.data : dst_out->d_data));
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    if (allocate) {
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        dst_out->has_nulls = source.has_nulls;
        dst_out->d_valid_bits = source.d_valid_bits;
        dst_out->d_data = owned.data;
        owned.data = nullptr;
    } else {
        const int32_t vrc = FinalizeValidBitsAndSync(&source, dst_out, d_any_null, sc.h_meta(), stream);
        if (vrc != TENZZA_STRING_OK) return vrc;
    }
    dst_out->row_count = rows;
    dst_out->byte_count = total_out_bytes;
    return TENZZA_STRING_OK;
}

} // namespace
} // namespace tenzza::string::s2

extern "C" int32_t tenzza_string_eval_flat_capture(const TenzzaColumnView *str_col, int32_t op_kind,
                                                const TenzzaLikePatternDesc *pattern_or_null,
                                                const TenzzaStringSliceDesc *slice_or_null,
                                                const TenzzaDelimitedCaptureSpec *capture_spec,
                                                TenzzaColumnView *dst_out, int32_t device_id) {
    using namespace tenzza::string::s2;

    // MANDATORY COLLATION GUARD: fail closed immediately on any non-binary collation.
    if ((pattern_or_null != nullptr && pattern_or_null->collation_is_non_binary != 0u) ||
        (slice_or_null != nullptr && slice_or_null->collation_is_non_binary != 0u)) {
        return TENZZA_STRING_ERR_NON_BINARY_COLLATION;
    }

    if (str_col == nullptr || dst_out == nullptr) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_STRING_ERR_INVALID_ARG;
    if (str_col->storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        const int32_t dev_rc_td = ValidateDevice(device_id);
        if (dev_rc_td != TENZZA_STRING_OK) return dev_rc_td;
        TenzzaColumnView flat_v{};
        flat_v.dtype = TENZZA_DTYPE_VARCHAR;
        flat_v.storage_kind = TENZZA_STORAGE_FLAT;
        bool owned = false;
        if (str_col->row_count > 0ULL) {
            const int32_t mrc = tenzza_dict_materialize_flat(str_col, &flat_v, device_id);
            if (mrc != TENZZA_EXPR_OK) {
                return (mrc == TENZZA_EXPR_ERR_DEVICE_ALLOC) ? TENZZA_STRING_ERR_DEVICE_ALLOC
                                                             : TENZZA_STRING_ERR_INVALID_ARG;
            }
            owned = true;
        }
        const int32_t rc = tenzza_string_eval_flat_capture(
            &flat_v, op_kind, pattern_or_null, slice_or_null, capture_spec, dst_out, device_id);
        if (owned) {
            if (flat_v.d_data) (void)tenzza_device_free(flat_v.d_data, device_id);
            if (flat_v.d_offs) (void)tenzza_device_free(flat_v.d_offs, device_id);
            if (flat_v.d_lens) (void)tenzza_device_free(flat_v.d_lens, device_id);
            if (flat_v.d_valid_bits) (void)tenzza_device_free(flat_v.d_valid_bits, device_id);
        }
        return rc;
    }
    if (str_col->storage_kind != TENZZA_STORAGE_FLAT ||
        dst_out->storage_kind != TENZZA_STORAGE_FLAT) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (str_col->row_count > 0u && str_col->d_offs == nullptr) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }
    if (str_col->row_count > 0u && str_col->byte_count > 0u && str_col->d_data == nullptr) {
        return TENZZA_STRING_ERR_INVALID_ARG;
    }

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_STRING_OK) return dev_rc;

    switch (op_kind) {
    case TENZZA_STR_OP_EQ:
    case TENZZA_STR_OP_NEQ:
    case TENZZA_STR_OP_LT:
    case TENZZA_STR_OP_LE:
    case TENZZA_STR_OP_GT:
    case TENZZA_STR_OP_GE:
    case TENZZA_STR_OP_PREFIX:
    case TENZZA_STR_OP_SUFFIX:
        return DispatchCompareScalar(str_col, op_kind, pattern_or_null, dst_out, device_id);

    case TENZZA_STR_OP_CONTAINS: {
        if (dst_out->dtype != TENZZA_DTYPE_BOOL) return TENZZA_STRING_ERR_INVALID_ARG;
        uint32_t seg_off = 0u;
        uint32_t seg_len = 0u;
        const int32_t lrc = ResolveSingleLiteralSpan(pattern_or_null, seg_off, seg_len);
        if (lrc != TENZZA_STRING_OK) return lrc;
        return DispatchContainsSegment(str_col, pattern_or_null, seg_off, seg_len,
                                       pattern_or_null->negated, dst_out, device_id);
    }

    case TENZZA_STR_OP_LIKE_MULTI_PERCENT:
        return DispatchLikeMultiPercent(str_col, pattern_or_null, dst_out, device_id);

    case TENZZA_STR_OP_STRLEN_BYTES:
        return DispatchLengthOp(str_col, false, dst_out, device_id);

    case TENZZA_STR_OP_LENGTH_UTF8:
        return DispatchLengthOp(str_col, true, dst_out, device_id);

    case TENZZA_STR_OP_SUBSTRING_UTF8:
    case TENZZA_STR_OP_HOST_EXTRACT:
    case TENZZA_STR_OP_LOWER_UTF8_BMP:
    case TENZZA_STR_OP_UPPER_UTF8_BMP:
    case TENZZA_STR_OP_TRIM_WS:
    case TENZZA_STR_OP_LTRIM_WS:
    case TENZZA_STR_OP_RTRIM_WS:
    case TENZZA_STR_OP_TRIM_CHARS:
    case TENZZA_STR_OP_LTRIM_CHARS:
    case TENZZA_STR_OP_RTRIM_CHARS:
    case TENZZA_STR_OP_LEFT_UTF8:
    case TENZZA_STR_OP_RIGHT_UTF8:
        return DispatchVarcharTransform(str_col, op_kind, pattern_or_null, slice_or_null,
                                        capture_spec, dst_out, device_id);

    case TENZZA_STR_OP_HASH64:
        return DispatchHash64(str_col, dst_out, device_id);

    case TENZZA_STR_OP_RADIX257_KEY:
    case TENZZA_STR_OP_PREFIX64_KEY:
    case TENZZA_STR_OP_BLOOM_TOPK_GROUP:
    default:
        return TENZZA_STRING_ERR_UNSUPPORTED_OP;
    }
}

extern "C" int32_t tenzza_string_eval_flat(const TenzzaColumnView *str_col, int32_t op_kind,
                                                const TenzzaLikePatternDesc *pattern_or_null,
                                                const TenzzaStringSliceDesc *slice_or_null,
                                                TenzzaColumnView *dst_out, int32_t device_id) {
    return tenzza_string_eval_flat_capture(str_col, op_kind, pattern_or_null, slice_or_null, nullptr,
                                        dst_out, device_id);
}

extern "C" int32_t tenzza_string_cast_int_to_varchar(const TenzzaColumnView *src_col,
                                                      TenzzaColumnView *dst_out,
                                                      int32_t device_id) {
    return tenzza::string::s2::DispatchCastToVarchar<true>(src_col, TenzzaTextFormat{}, dst_out,
                                                       device_id, false);
}

extern "C" int32_t tenzza_string_cast_typed_to_varchar(const TenzzaColumnView *src_col,
                                                        const TenzzaTextFormat *format,
                                                        TenzzaColumnView *dst_out,
                                                        int32_t device_id) {
    if (!format) return TENZZA_STRING_ERR_INVALID_ARG;
    if (format->domain == TENZZA_TEXT_INT_OR_BOOL) {
        return tenzza::string::s2::DispatchCastToVarchar<true>(src_col, *format, dst_out, device_id, true);
    }
    return tenzza::string::s2::DispatchCastToVarchar<false>(src_col, *format, dst_out, device_id, true);
}
