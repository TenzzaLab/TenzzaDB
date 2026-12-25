// SPDX-License-Identifier: Apache-2.0
// String Engine S2: Tenzza Contiguous Flat Byte-Stream GPU Predicate Operators.
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe), zero external framework.
// Implements Head+Tail byte-parallel prefilter + bucketize cross-row boundary
// filter, multi-% ordered Step-Like, binary lex comparisons, and shared S2 host helpers.

#include "tenzza_string_api.h"
#include "string_flat_like_utf8.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>

#define TENZZA_S2_GRID_STRIDE(idx, limit)                                                            \
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;              \
         idx < (limit); idx += static_cast<uint64_t>(gridDim.x) * blockDim.x)

namespace tenzza::string::s2 {

size_t AlignUp(size_t n);
bool HipFail(hipError_t err);
void *BumpAllocRaw(uint8_t *base, size_t cap, size_t &off, size_t count, size_t elem_size);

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

using tenzza::runtime::DefaultStreamFence;

struct BumpAlloc {
    uint8_t *base = nullptr;
    size_t cap = 0u;
    size_t off = 0u;
    BumpAlloc(uint8_t *ptr, size_t capacity) : base(ptr), cap(capacity) {}
    void *AllocBytes(size_t bytes) { return BumpAllocRaw(base, cap, off, bytes, 1u); }
    template <typename T>
    T *Alloc(size_t count) {
        return static_cast<T *>(BumpAllocRaw(base, cap, off, count, sizeof(T)));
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

} // namespace

// ---------------------------------------------------------------------------
// Shared S2 Host Helpers & Predicate Dispatchers (linked by string_flat_transforms.hip)
// ---------------------------------------------------------------------------

size_t AlignUp(size_t n) {
    return (n + kScratchAlign - 1u) & ~(kScratchAlign - 1u);
}

void *BumpAllocRaw(uint8_t *base, size_t cap, size_t &off, size_t count, size_t elem_size) {
    size_t bytes = 0u;
    if (MulOverflow(count, elem_size, &bytes)) return nullptr;
    const size_t min_bytes = (bytes == 0u) ? kScratchAlign : bytes;
    if (min_bytes > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return nullptr;
    const size_t aligned = AlignUp(min_bytes);
    if (off > cap || aligned > cap - off) return nullptr;
    void *out = base + off;
    off += aligned;
    return out;
}

int32_t ValidateDevice(int32_t device_id) {
    int count = 0;
    if (HipFail(hipGetDeviceCount(&count)) || count <= 0) return TENZZA_STRING_ERR_INVALID_ARG;
    if (device_id < 0 || device_id >= count) return TENZZA_STRING_ERR_INVALID_ARG;
    if (HipFail(hipSetDevice(device_id))) return TENZZA_STRING_ERR_INVALID_ARG;
    return TENZZA_STRING_OK;
}

bool AddAlignedBytes(size_t *total, size_t raw_bytes) {
    const size_t min_bytes = (raw_bytes == 0u) ? kScratchAlign : raw_bytes;
    if (min_bytes > std::numeric_limits<size_t>::max() - (kScratchAlign - 1u)) return false;
    const size_t aligned = AlignUp(min_bytes);
    return !AddOverflow(*total, aligned, total);
}

bool AddAlignedCount(size_t *total, size_t count, size_t elem_size) {
    size_t raw = 0u;
    if (MulOverflow(count, elem_size, &raw)) return false;
    return AddAlignedBytes(total, raw);
}

bool HipFail(hipError_t err) {
    if (err == hipSuccess) return false;
    (void)hipGetLastError();
    return true;
}

uint32_t GridBlocksFor(uint64_t items) {
    if (items == 0u) return 0u;
    const uint64_t blocks = (items + kBlockThreads - 1u) / kBlockThreads;
    return static_cast<uint32_t>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes) {
    return (need_bytes <= tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
               ? tenzza::runtime::arena_pool::ExecLane::FAST
               : tenzza::runtime::arena_pool::ExecLane::HEAVY;
}

int32_t ResolveSingleLiteralSpan(const TenzzaLikePatternDesc *pat, uint32_t &off_out,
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

int32_t ResolveScanBytes(const TenzzaColumnView *str_col, hipStream_t stream,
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

int32_t FinalizeValidBitsAndSync(const TenzzaColumnView *str_col,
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

} // namespace tenzza::string::s2
