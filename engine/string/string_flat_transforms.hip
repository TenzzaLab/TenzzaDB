// SPDX-License-Identifier: Apache-2.0
// String Engine S2: Tenzza Contiguous Flat Byte-Stream GPU Transform & Cast Operators.
// Portable across NVIDIA and AMD ROCm HIP (wave32/wave64 safe), zero external framework.
// Implements STRLEN/LENGTH, DuckDB 1.3.0 UTF-8/byte SUBSTRING, TRIM/LEFT/RIGHT/CASE,
// host span extraction, 64-bit hashing, scalar-to-VARCHAR casts, and S2 C ABI exports.

#include "tenzza_string_api.h"
#include "tenzza_expr_api.h"
#include "runtime/scratch_arena_pool.hpp"
#include "runtime/prim_compat.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "tilelang/tl_runtime.hpp"
#include "string/string_unicode_case_lut.hpp"
#include "string/string_typed_format.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

#define TENZZA_S2_GRID_STRIDE(idx, limit)                                                            \
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;              \
         idx < (limit); idx += static_cast<uint64_t>(gridDim.x) * blockDim.x)

namespace tenzza::string::s2 {

size_t AlignUp(size_t n);
void *BumpAllocRaw(uint8_t *base, size_t cap, size_t &off, size_t count, size_t elem_size);
int32_t ValidateDevice(int32_t device_id);
bool AddAlignedBytes(size_t *total, size_t raw_bytes);
bool AddAlignedCount(size_t *total, size_t count, size_t elem_size);
bool HipFail(hipError_t err);
uint32_t GridBlocksFor(uint64_t items);
tenzza::runtime::arena_pool::ExecLane LaneForBytes(size_t need_bytes);
int32_t ResolveSingleLiteralSpan(const TenzzaLikePatternDesc *pat, uint32_t &off_out,
                                 uint32_t &len_out);
int32_t ResolveScanBytes(const TenzzaColumnView *str_col, hipStream_t stream, uint8_t *h_meta,
                         uint64_t &bytes_out);
int32_t FinalizeValidBitsAndSync(const TenzzaColumnView *str_col, TenzzaColumnView *dst_out,
                                 uint32_t *d_any_null, uint8_t *h_meta, hipStream_t stream);
int32_t DispatchCompareScalar(const TenzzaColumnView *str_col, int32_t op_kind,
                              const TenzzaLikePatternDesc *pat, TenzzaColumnView *dst_out,
                              int32_t device_id);
int32_t DispatchContainsSegment(const TenzzaColumnView *str_col, const TenzzaLikePatternDesc *pat,
                                uint32_t seg_off, uint32_t seg_len, uint8_t negated,
                                TenzzaColumnView *dst_out, int32_t device_id);
int32_t DispatchLikeMultiPercent(const TenzzaColumnView *str_col, const TenzzaLikePatternDesc *pat,
                                 TenzzaColumnView *dst_out, int32_t device_id);

namespace {

constexpr uint32_t kBlockThreads = 256u;
constexpr size_t kScratchAlign = 256u;
constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

using tenzza::runtime::DefaultStreamFence;
using tenzza::runtime::StreamScopedDeviceBuf;
using tenzza::runtime::StreamSyncGuard;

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

__device__ __forceinline__ uint64_t ReadU64Le(const uint8_t *p) {
    uint64_t w = 0ULL;
    __builtin_memcpy(&w, p, sizeof(uint64_t));
    return w;
}

// 64-bit SWAR UTF-8 forward codepoint skipper: advances `need` codepoints from `pos`.
__device__ __forceinline__ uint32_t AdvanceUtf8CpForwardSwar(const uint8_t *p, uint32_t len,
                                                             uint32_t pos, uint32_t need) {
    while (need > 0u && pos + 8u <= len) {
        const uint64_t w = ReadU64Le(p + pos);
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
        const uint64_t w = ReadU64Le(p + (pos - 8u));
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
    if (start_pos >= 0) {
        uint32_t cp_start = 0u;
        uint64_t take = 0ULL;
        const bool to_end = (slice_len < 0);
        if (start_pos == 0) {
            if (!to_end) {
                if (slice_len <= 1) {
                    out_beg = row_beg;
                    out_len = 0u;
                    return;
                }
                take = static_cast<uint64_t>(slice_len - 1);
            }
        } else {
            const uint64_t target_cs = static_cast<uint64_t>(start_pos - 1);
            if (target_cs >= static_cast<uint64_t>(row_len)) {
                out_beg = row_beg;
                out_len = 0u;
                return;
            }
            cp_start = static_cast<uint32_t>(target_cs);
            if (!to_end) take = static_cast<uint64_t>(slice_len);
        }
        const uint32_t byte_start =
            (cp_start == 0u) ? 0u : AdvanceUtf8CpForwardSwar(p, row_len, 0u, cp_start);
        if (byte_start >= row_len) {
            out_beg = row_beg;
            out_len = 0u;
            return;
        }
        if (to_end || take >= static_cast<uint64_t>(row_len - byte_start)) {
            out_beg = row_beg + byte_start;
            out_len = row_len - byte_start;
            return;
        }
        const uint32_t byte_end =
            AdvanceUtf8CpForwardSwar(p, row_len, byte_start, static_cast<uint32_t>(take));
        if (byte_end <= byte_start) {
            out_beg = row_beg;
            out_len = 0u;
        } else {
            out_beg = row_beg + byte_start;
            out_len = byte_end - byte_start;
        }
        return;
    }

    // Single-pass 64-bit SWAR reverse scan for negative start_pos (avoids full CountUtf8).
    const uint64_t neg_off = static_cast<uint64_t>(-(start_pos + 1)) + 1ULL;
    if (slice_len < 0 || static_cast<uint64_t>(slice_len) >= neg_off) {
        if (neg_off >= static_cast<uint64_t>(row_len)) {
            out_beg = row_beg;
            out_len = row_len;
            return;
        }
        uint32_t rem = 0u;
        const uint32_t byte_start =
            AdvanceUtf8CpBackwardSwar(p, row_len, static_cast<uint32_t>(neg_off), rem);
        out_beg = row_beg + byte_start;
        out_len = row_len - byte_start;
        return;
    }
    const uint64_t ulen = static_cast<uint64_t>(slice_len);
    const uint64_t end_from_right = neg_off - ulen;
    if (end_from_right >= static_cast<uint64_t>(row_len)) {
        out_beg = row_beg;
        out_len = 0u;
        return;
    }
    uint32_t rem_end = 0u;
    const uint32_t byte_end =
        AdvanceUtf8CpBackwardSwar(p, row_len, static_cast<uint32_t>(end_from_right), rem_end);
    if (rem_end > 0u || byte_end == 0u) {
        out_beg = row_beg;
        out_len = 0u;
        return;
    }
    uint32_t byte_start = 0u;
    if (ulen < static_cast<uint64_t>(byte_end)) {
        uint32_t rem_start = 0u;
        byte_start = AdvanceUtf8CpBackwardSwar(p, byte_end, static_cast<uint32_t>(ulen), rem_start);
    }
    if (byte_end <= byte_start) {
        out_beg = row_beg;
        out_len = 0u;
    } else {
        out_beg = row_beg + byte_start;
        out_len = byte_end - byte_start;
    }
}

__device__ __forceinline__ void ComputeLeftRightSpanSwarDev(const uint8_t *p, uint32_t len,
                                                            int64_t n, bool is_right,
                                                            uint32_t &rel_off, uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    if (len == 0u || n == 0) return;
    if (!is_right) {
        if (n > 0) {
            const uint64_t keep = static_cast<uint64_t>(n);
            if (keep >= static_cast<uint64_t>(len)) {
                out_len = len;
                return;
            }
            out_len = AdvanceUtf8CpForwardSwar(p, len, 0u, static_cast<uint32_t>(keep));
            return;
        }
        const uint64_t drop = static_cast<uint64_t>(-(n + 1)) + 1ULL;
        if (drop >= static_cast<uint64_t>(len)) return;
        uint32_t rem = 0u;
        const uint32_t end_b =
            AdvanceUtf8CpBackwardSwar(p, len, static_cast<uint32_t>(drop), rem);
        if (rem == 0u && end_b > 0u) out_len = end_b;
        return;
    }
    if (n > 0) {
        const uint64_t keep = static_cast<uint64_t>(n);
        if (keep >= static_cast<uint64_t>(len)) {
            out_len = len;
            return;
        }
        uint32_t rem = 0u;
        const uint32_t beg = AdvanceUtf8CpBackwardSwar(p, len, static_cast<uint32_t>(keep), rem);
        rel_off = beg;
        out_len = len - beg;
        return;
    }
    const uint64_t drop = static_cast<uint64_t>(-(n + 1)) + 1ULL;
    if (drop >= static_cast<uint64_t>(len)) return;
    const uint32_t beg = AdvanceUtf8CpForwardSwar(p, len, 0u, static_cast<uint32_t>(drop));
    if (beg < len) {
        rel_off = beg;
        out_len = len - beg;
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
        const uint64_t w = ReadU64Le(bytes + pos);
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

constexpr uint32_t kLongStrTileBytes = 4096u;
constexpr uint32_t kLongStrRowThresh = 256u;

template <typename OutT>
__device__ __forceinline__ void AtomicAddOutLenDev(OutT *addr, uint32_t delta) {
    if constexpr (sizeof(OutT) == 4u) {
        atomicAdd(reinterpret_cast<unsigned int *>(addr), static_cast<unsigned int>(delta));
    } else {
        atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                  static_cast<unsigned long long>(delta));
    }
}

template <typename OutT>
__global__ void LengthUtf8Kernel(const uint8_t *char_arr, const uint32_t *offsets,
                                 const uint32_t *lengths, const uint64_t *valid_bits,
                                 uint64_t row_count, OutT *dst_out, uint32_t *d_has_long) {
    uint32_t local_long = 0u;
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            dst_out[r] = OutT{0};
            continue;
        }
        uint32_t beg = 0u;
        uint32_t len = 0u;
        LoadRowSpan(offsets, lengths, r, beg, len);
        if (len >= kLongStrRowThresh) {
            dst_out[r] = OutT{0};
            local_long = 1u;
            continue;
        }
        const uint32_t cp = (len > 0u) ? CountUtf8CodepointsDev(char_arr + beg, len) : 0u;
        dst_out[r] = static_cast<OutT>(cp);
    }
    if (local_long != 0u) atomicOr(d_has_long, 1u);
}

// 17-probe Byte-Tiled CTA Merge-Path UTF-8 codepoint counter for long outlier rows (>= 256B).
// Any row >= 256B intersecting a 4 KB tile MUST cover at least one of the 17 probe positions
// (tile_b0 + k*256 for k=0..15, or tile_b1-1), making discovery O(1) even with 10M NULL rows.
template <typename OutT>
__global__ void LengthUtf8LongByteTiledKernel(
    const uint8_t *__restrict__ char_arr, const uint32_t *__restrict__ offsets,
    const uint32_t *__restrict__ lengths, const uint64_t *__restrict__ valid_bits,
    uint64_t row_count, uint64_t total_src_bytes, const uint32_t *__restrict__ d_has_long,
    OutT *__restrict__ dst_out) {
    if (*d_has_long == 0u || row_count == 0ULL || total_src_bytes == 0ULL) return;
    __shared__ uint64_t s_cands[17];
    __shared__ uint32_t s_ncands;
    __shared__ uint32_t s_red[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles =
        (total_src_bytes + static_cast<uint64_t>(kLongStrTileBytes) - 1ULL) / kLongStrTileBytes;

    for (uint64_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const uint64_t tile_b0 = t * static_cast<uint64_t>(kLongStrTileBytes);
        const uint64_t tile_b1 =
            (static_cast<uint64_t>(kLongStrTileBytes) < total_src_bytes - tile_b0)
                ? (tile_b0 + static_cast<uint64_t>(kLongStrTileBytes))
                : total_src_bytes;

        if (tid < 17u) {
            uint64_t probe = (tid < 16u) ? (tile_b0 + static_cast<uint64_t>(tid) * 256ULL)
                                         : (tile_b1 - 1ULL);
            if (probe >= tile_b1) probe = tile_b1 - 1ULL;
            s_cands[tid] = BucketizeRowByBytePos(offsets, row_count, static_cast<uint32_t>(probe));
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t n_u = 0u;
            for (uint32_t k = 0u; k < 17u; ++k) {
                const uint64_t r = s_cands[k];
                if (r >= row_count) continue;
                if (n_u > 0u && s_cands[n_u - 1u] == r) continue;
                if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) continue;
                uint32_t beg = 0u, len = 0u;
                LoadRowSpan(offsets, lengths, r, beg, len);
                if (len < kLongStrRowThresh) continue;
                if (static_cast<uint64_t>(beg) + static_cast<uint64_t>(len) <= tile_b0 ||
                    static_cast<uint64_t>(beg) >= tile_b1) {
                    continue;
                }
                s_cands[n_u++] = r;
            }
            s_ncands = n_u;
        }
        __syncthreads();

        const uint32_t n_u = s_ncands;
        for (uint32_t c = 0u; c < n_u; ++c) {
            const uint64_t r = s_cands[c];
            uint32_t beg = 0u, len = 0u;
            LoadRowSpan(offsets, lengths, r, beg, len);
            const uint64_t row_end = static_cast<uint64_t>(beg) + static_cast<uint64_t>(len);
            const uint64_t slo = (static_cast<uint64_t>(beg) > tile_b0) ? static_cast<uint64_t>(beg) : tile_b0;
            const uint64_t shi = (row_end < tile_b1) ? row_end : tile_b1;
            const uint32_t slen = static_cast<uint32_t>(shi - slo);

            uint32_t local_cp = 0u;
            const uint32_t body8 = slen & ~7u;
            for (uint32_t off = tid * 8u; off < body8; off += kBlockThreads * 8u) {
                uint64_t w = 0ULL;
                __builtin_memcpy(&w, char_arr + slo + off, 8u);
                if ((w & 0x8080808080808080ULL) == 0ULL) {
                    local_cp += 8u;
                } else {
                    const uint64_t cont = ((~w) << 1u) & w & 0x8080808080808080ULL;
                    local_cp += 8u - static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(cont)));
                }
            }
            for (uint32_t off = body8 + tid; off < slen; off += kBlockThreads) {
                if ((char_arr[slo + off] & 0xC0u) != 0x80u) ++local_cp;
            }
            s_red[tid] = local_cp;
            __syncthreads();
            for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) s_red[tid] += s_red[tid + s];
                __syncthreads();
            }
            if (tid == 0u && s_red[0] > 0u) {
                AtomicAddOutLenDev<OutT>(&dst_out[r], s_red[0]);
            }
            __syncthreads();
        }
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

constexpr uint32_t kCopyTileBytes = 8192u;
constexpr uint32_t kCopySmemRows = 512u;

__device__ __forceinline__ void CopyBytesBulkAligned(uint8_t *__restrict__ dp,
                                                     const uint8_t *__restrict__ sp,
                                                     uint32_t len) {
    uint32_t j = 0u;
    if (len >= 16u) {
        const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dp) & 7u);
        if (mis != 0u) {
            const uint32_t head = 8u - mis;
            for (; j < head; ++j) dp[j] = sp[j];
        }
        for (; j + 8u <= len; j += 8u) {
            uint64_t w8 = 0ULL;
            __builtin_memcpy(&w8, sp + j, 8u);
            *reinterpret_cast<uint64_t *>(dp + j) = w8;
        }
    }
    if (j + 4u <= len && (reinterpret_cast<uintptr_t>(dp + j) & 3u) == 0u) {
        for (; j + 4u <= len; j += 4u) {
            uint32_t w4 = 0u;
            __builtin_memcpy(&w4, sp + j, 4u);
            *reinterpret_cast<uint32_t *>(dp + j) = w4;
        }
    }
    for (; j < len; ++j) dp[j] = sp[j];
}

__device__ __forceinline__ void CoopCopySpanBulk(uint8_t *__restrict__ dst,
                                                 const uint8_t *__restrict__ src, uint32_t len,
                                                 uint32_t tid) {
    if (len < 32u) {
        for (uint32_t i = tid; i < len; i += kBlockThreads) dst[i] = src[i];
        return;
    }
    const uint32_t head =
        static_cast<uint32_t>((8u - (reinterpret_cast<uintptr_t>(dst) & 7u)) & 7u);
    if (tid < head) dst[tid] = src[tid];
    const uint32_t rem = len - head;
    const uint32_t body_bytes = rem & ~7u;
    for (uint32_t off = tid * 8u; off < body_bytes; off += kBlockThreads * 8u) {
        uint64_t w8 = 0ULL;
        __builtin_memcpy(&w8, src + head + off, 8u);
        *reinterpret_cast<uint64_t *>(dst + head + off) = w8;
    }
    const uint32_t tail_off = head + body_bytes;
    const uint32_t tail_len = len - tail_off;
    if (tid < tail_len) dst[tail_off + tid] = src[tail_off + tid];
}

// CTA-tiled merge-path bulk copy kernel: binary-searches dst_offsets twice per 8 KB output tile,
// caches tile row offsets & source spans in SMEM, and copies via aligned 64-bit/32-bit bulk stores.
__global__ void CopySpansByteCoalescedKernel(const uint8_t *__restrict__ src_chars,
                                             const uint32_t *__restrict__ src_span_beg,
                                             const uint32_t *__restrict__ dst_offsets,
                                             uint64_t row_count, uint64_t total_out_bytes,
                                             uint8_t *__restrict__ dst_chars) {
    __shared__ uint64_t s_row_lo;
    __shared__ uint64_t s_row_hi;
    __shared__ uint32_t s_dst_off[kCopySmemRows + 1u];
    __shared__ uint32_t s_src_beg[kCopySmemRows];
    __shared__ uint32_t s_has_long;

    if (row_count == 0ULL || total_out_bytes == 0ULL) return;
    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles =
        (total_out_bytes + static_cast<uint64_t>(kCopyTileBytes) - 1ULL) / kCopyTileBytes;

    for (uint64_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const uint64_t tile_b0 = t * static_cast<uint64_t>(kCopyTileBytes);
        const uint64_t tile_b1 =
            (static_cast<uint64_t>(kCopyTileBytes) < total_out_bytes - tile_b0)
                ? (tile_b0 + static_cast<uint64_t>(kCopyTileBytes))
                : total_out_bytes;

        __syncthreads();
        if (tid == 0u) {
            s_row_lo =
                BucketizeRowByBytePos(dst_offsets, row_count, static_cast<uint32_t>(tile_b0));
        } else if (tid == 1u) {
            s_row_hi =
                BucketizeRowByBytePos(dst_offsets, row_count, static_cast<uint32_t>(tile_b1 - 1ULL));
        }
        __syncthreads();

        const uint64_t r_lo = s_row_lo;
        const uint64_t r_hi = s_row_hi;
        if (r_lo >= row_count || r_hi >= row_count || r_lo > r_hi) continue;

        const uint64_t tile_rows = r_hi - r_lo + 1ULL;
        if (tile_rows == 1ULL) {
            const uint32_t d0 = dst_offsets[r_lo];
            const uint32_t sb = src_span_beg[r_lo];
            const uint32_t copy_len = static_cast<uint32_t>(tile_b1 - tile_b0);
            const uint32_t src_off = sb + static_cast<uint32_t>(tile_b0 - static_cast<uint64_t>(d0));
            CoopCopySpanBulk(dst_chars + tile_b0, src_chars + src_off, copy_len, tid);
            continue;
        }

        const uint32_t tb0_u32 = static_cast<uint32_t>(tile_b0);
        const uint32_t tb1_u32 = static_cast<uint32_t>(tile_b1);
        if (tile_rows > 2048ULL) {
            for (uint64_t pos = tile_b0 + static_cast<uint64_t>(tid) * 16ULL; pos < tile_b1;
                 pos += static_cast<uint64_t>(kBlockThreads) * 16ULL) {
                const uint64_t chunk_end = (pos + 16ULL < tile_b1) ? (pos + 16ULL) : tile_b1;
                uint64_t cur_p = pos;
                while (cur_p < chunk_end) {
                    const uint64_t r = BucketizeRowByBytePos(
                        dst_offsets, row_count, static_cast<uint32_t>(cur_p));
                    if (r >= row_count) break;
                    const uint32_t d0 = dst_offsets[r];
                    const uint32_t d1 = dst_offsets[r + 1ULL];
                    const uint32_t seg_end =
                        (static_cast<uint64_t>(d1) < chunk_end) ? d1 : static_cast<uint32_t>(chunk_end);
                    if (seg_end <= static_cast<uint32_t>(cur_p)) break;
                    const uint32_t clen = seg_end - static_cast<uint32_t>(cur_p);
                    CopyBytesBulkAligned(dst_chars + cur_p,
                                         src_chars + src_span_beg[r] + (static_cast<uint32_t>(cur_p) - d0),
                                         clen);
                    cur_p = static_cast<uint64_t>(seg_end);
                }
            }
            continue;
        }
        for (uint64_t rb = r_lo; rb <= r_hi; rb += kCopySmemRows) {
            const uint32_t batch_rows = static_cast<uint32_t>(
                (static_cast<uint64_t>(kCopySmemRows) < (r_hi - rb + 1ULL))
                    ? static_cast<uint64_t>(kCopySmemRows)
                    : (r_hi - rb + 1ULL));
            for (uint32_t i = tid; i <= batch_rows; i += kBlockThreads) {
                s_dst_off[i] = dst_offsets[rb + static_cast<uint64_t>(i)];
            }
            for (uint32_t i = tid; i < batch_rows; i += kBlockThreads) {
                s_src_beg[i] = src_span_beg[rb + static_cast<uint64_t>(i)];
            }
            if (tid == 0u) s_has_long = 0u;
            __syncthreads();

            if (batch_rows < 64u) {
                for (uint32_t i = 0u; i < batch_rows; ++i) {
                    const uint32_t d0 = s_dst_off[i];
                    const uint32_t d1 = s_dst_off[i + 1u];
                    const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                    const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                    if (out_lo >= out_hi) continue;
                    const uint32_t len = out_hi - out_lo;
                    const uint32_t src_lo = s_src_beg[i] + (out_lo - d0);
                    CoopCopySpanBulk(dst_chars + out_lo, src_chars + src_lo, len, tid);
                }
            } else {
                for (uint32_t i = tid; i < batch_rows; i += kBlockThreads) {
                    const uint32_t d0 = s_dst_off[i];
                    const uint32_t d1 = s_dst_off[i + 1u];
                    const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                    const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                    if (out_lo >= out_hi) continue;
                    const uint32_t len = out_hi - out_lo;
                    if (len >= 256u) {
                        atomicOr(&s_has_long, 1u);
                    } else {
                        const uint32_t src_lo = s_src_beg[i] + (out_lo - d0);
                        CopyBytesBulkAligned(dst_chars + out_lo, src_chars + src_lo, len);
                    }
                }
                __syncthreads();
                if (s_has_long != 0u) {
                    for (uint32_t i = 0u; i < batch_rows; ++i) {
                        const uint32_t d0 = s_dst_off[i];
                        const uint32_t d1 = s_dst_off[i + 1u];
                        const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                        const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                        if (out_lo >= out_hi) continue;
                        const uint32_t len = out_hi - out_lo;
                        if (len >= 256u) {
                            const uint32_t src_lo = s_src_beg[i] + (out_lo - d0);
                            CoopCopySpanBulk(dst_chars + out_lo, src_chars + src_lo, len, tid);
                        }
                    }
                }
            }
            __syncthreads();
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
            ComputeLeftRightSpanSwarDev(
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

// Pure-ASCII 8-byte SWAR case fold (precondition: (w & 0x8080808080808080ULL) == 0ULL).
template <bool ToUpper>
__device__ __forceinline__ uint64_t SwarAsciiCaseFold64(uint64_t w) {
    if constexpr (ToUpper) {
        const uint64_t a = w + 0x1F1F1F1F1F1F1F1FULL; // bit7 set iff b >= 'a' (0x61)
        const uint64_t b = w + 0x0505050505050505ULL; // bit7 set iff b >  'z' (0x7A)
        const uint64_t mask = (a & ~b) & 0x8080808080808080ULL;
        return w ^ (mask >> 2u);
    } else {
        const uint64_t a = w + 0x3F3F3F3F3F3F3F3FULL; // bit7 set iff b >= 'A' (0x41)
        const uint64_t b = w + 0x2525252525252525ULL; // bit7 set iff b >  'Z' (0x5A)
        const uint64_t mask = (a & ~b) & 0x8080808080808080ULL;
        return w | (mask >> 2u);
    }
}

template <bool ToUpper>
__device__ __forceinline__ bool MeasureUtf8LeadCodepointDev(
    const uint8_t *row_ptr, uint32_t row_len, uint32_t pos, uint32_t &in_len_out,
    uint32_t &out_len_out) {
    const uint8_t b0 = row_ptr[pos];
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (pos + 1u >= row_len) return false;
        const uint8_t b1 = row_ptr[pos + 1u];
        if ((b1 & 0xC0u) != 0x80u) return false;
        in_len_out = 2u;
        if constexpr (!ToUpper) {
            if (b0 == 0xC4u && b1 == 0xB0u) out_len_out = 1u;
            else if (b0 == 0xC8u && (b1 == 0xBAu || b1 == 0xBEu)) out_len_out = 3u;
            else out_len_out = 2u;
        } else {
            if (b0 > 0xCAu) {
                out_len_out = 2u;
            } else {
                const uint32_t cp =
                    (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<uint32_t>(b1 & 0x3Fu);
                if (cp == 0x00DFu || cp == 0x0131u || cp == 0x017Fu ||
                    (cp >= 0x023Fu && cp <= 0x029Eu)) {
                    out_len_out = tenzza::string::utf8_case::Utf8CodepointBytes(
                        tenzza::string::utf8_case::LookupUnicodeCase<true>(cp));
                } else {
                    out_len_out = 2u;
                }
            }
        }
        return true;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (pos + 2u >= row_len) return false;
        const uint8_t b1 = row_ptr[pos + 1u];
        const uint8_t b2 = row_ptr[pos + 2u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
        if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) return false;
        in_len_out = 3u;
        if constexpr (!ToUpper) {
            if (b0 != 0xE1u && b0 != 0xE2u && b0 != 0xEAu) {
                out_len_out = 3u;
            } else {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                    (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                                    static_cast<uint32_t>(b2 & 0x3Fu);
                if (cp == 0x1E9Eu || (cp >= 0x2126u && cp <= 0x212Bu) ||
                    (cp >= 0x2C62u && cp <= 0x2C7Fu) || (cp >= 0xA78Du && cp <= 0xA7C5u)) {
                    out_len_out = tenzza::string::utf8_case::Utf8CodepointBytes(
                        tenzza::string::utf8_case::LookupUnicodeCase<false>(cp));
                } else {
                    out_len_out = 3u;
                }
            }
        } else {
            if (b0 != 0xE1u && b0 != 0xE2u) {
                out_len_out = 3u;
            } else {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                    (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                                    static_cast<uint32_t>(b2 & 0x3Fu);
                out_len_out = ((cp >= 0x1C80u && cp <= 0x1C87u) || cp == 0x1FBEu || cp == 0x2C65u ||
                               cp == 0x2C66u)
                                  ? 2u
                                  : 3u;
            }
        }
        return true;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (pos + 3u >= row_len) return false;
        const uint8_t b1 = row_ptr[pos + 1u];
        const uint8_t b2 = row_ptr[pos + 2u];
        const uint8_t b3 = row_ptr[pos + 3u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
        if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) return false;
        in_len_out = 4u;
        out_len_out = 4u;
        return true;
    }
    return false;
}

__device__ __forceinline__ bool IsValidUtf8ContByteDev(const uint8_t *row_ptr, uint32_t pos) {
    if (pos == 0u) return false;
    uint32_t k = 1u;
    while (k <= 3u && k <= pos && (row_ptr[pos - k] & 0xC0u) == 0x80u) ++k;
    if (k > 3u || k > pos) return false;
    const uint8_t lb = row_ptr[pos - k];
    if (lb >= 0xC2u && lb <= 0xDFu) return k == 1u;
    if (lb >= 0xE0u && lb <= 0xEFu) return k <= 2u;
    if (lb >= 0xF0u && lb <= 0xF4u) return k <= 3u;
    return false;
}

template <bool ToUpper>
__global__ void Utf8BmpCasePassKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                      const uint32_t *lengths, const uint64_t *valid_bits,
                                      uint64_t row_count, uint32_t *d_span_beg,
                                      uint32_t *d_span_len, uint32_t *dst_lengths,
                                      uint32_t *d_unsupported, uint32_t *d_has_long,
                                      uint32_t *d_has_len_chg,
                                      unsigned long long *d_total_bytes) {
    __shared__ uint64_t s_bytes[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u && tid == 0u) d_span_len[row_count] = 0u;

    uint64_t local_bytes = 0ULL;
    uint32_t local_unsup = 0u;
    uint32_t local_long = 0u;
    uint32_t local_lchg = 0u;
    TENZZA_S2_GRID_STRIDE(r, row_count) {
        uint32_t out_beg = 0u;
        uint32_t out_len = 0u;
        if (tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
            uint32_t beg = 0u;
            uint32_t len = 0u;
            LoadRowSpan(offsets, lengths, r, beg, len);
            out_beg = beg;
            if (len >= kLongStrRowThresh) {
                local_long = 1u;
                out_len = 0u;
            } else if (len > 0u) {
                if (!tenzza::string::utf8_case::MeasureUtf8CaseSpan<ToUpper>(char_arr + beg, len,
                                                                             out_len)) {
                    local_unsup = 1u;
                    out_len = 0u;
                } else if (out_len != len) {
                    local_lchg = 1u;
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
    if (local_long != 0u) atomicOr(d_has_long, 1u);
    if (local_lchg != 0u) atomicOr(d_has_len_chg, 1u);
}

// Byte-Tiled CTA Merge-Path UTF-8 validation & output-length measurement for rows >= 256B.
template <bool ToUpper>
__global__ void Utf8BmpCaseMeasureLongByteTiledKernel(
    const uint8_t *__restrict__ char_arr, const uint32_t *__restrict__ offsets,
    const uint32_t *__restrict__ lengths, const uint64_t *__restrict__ valid_bits,
    uint64_t row_count, uint64_t total_src_bytes, const uint32_t *__restrict__ d_has_long,
    uint32_t *__restrict__ d_span_len, uint32_t *__restrict__ dst_lengths,
    uint32_t *__restrict__ d_unsupported, uint32_t *__restrict__ d_has_len_chg,
    unsigned long long *__restrict__ d_total_bytes) {
    if (*d_has_long == 0u || row_count == 0ULL || total_src_bytes == 0ULL) return;
    __shared__ uint64_t s_cands[17];
    __shared__ uint32_t s_ncands;
    __shared__ uint32_t s_red[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles =
        (total_src_bytes + static_cast<uint64_t>(kLongStrTileBytes) - 1ULL) / kLongStrTileBytes;
    uint32_t local_unsup = 0u;
    uint32_t local_lchg = 0u;

    for (uint64_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const uint64_t tile_b0 = t * static_cast<uint64_t>(kLongStrTileBytes);
        const uint64_t tile_b1 =
            (static_cast<uint64_t>(kLongStrTileBytes) < total_src_bytes - tile_b0)
                ? (tile_b0 + static_cast<uint64_t>(kLongStrTileBytes))
                : total_src_bytes;

        if (tid < 17u) {
            uint64_t probe = (tid < 16u) ? (tile_b0 + static_cast<uint64_t>(tid) * 256ULL)
                                         : (tile_b1 - 1ULL);
            if (probe >= tile_b1) probe = tile_b1 - 1ULL;
            s_cands[tid] = BucketizeRowByBytePos(offsets, row_count, static_cast<uint32_t>(probe));
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t n_u = 0u;
            for (uint32_t k = 0u; k < 17u; ++k) {
                const uint64_t r = s_cands[k];
                if (r >= row_count) continue;
                if (n_u > 0u && s_cands[n_u - 1u] == r) continue;
                if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) continue;
                uint32_t beg = 0u, len = 0u;
                LoadRowSpan(offsets, lengths, r, beg, len);
                if (len < kLongStrRowThresh) continue;
                if (static_cast<uint64_t>(beg) + static_cast<uint64_t>(len) <= tile_b0 ||
                    static_cast<uint64_t>(beg) >= tile_b1) {
                    continue;
                }
                s_cands[n_u++] = r;
            }
            s_ncands = n_u;
        }
        __syncthreads();

        const uint32_t n_u = s_ncands;
        for (uint32_t c = 0u; c < n_u; ++c) {
            const uint64_t r = s_cands[c];
            uint32_t beg = 0u, len = 0u;
            LoadRowSpan(offsets, lengths, r, beg, len);
            const uint64_t row_end = static_cast<uint64_t>(beg) + static_cast<uint64_t>(len);
            const uint64_t slo = (static_cast<uint64_t>(beg) > tile_b0) ? static_cast<uint64_t>(beg) : tile_b0;
            const uint64_t shi = (row_end < tile_b1) ? row_end : tile_b1;
            const uint32_t rel_lo = static_cast<uint32_t>(slo - static_cast<uint64_t>(beg));
            const uint32_t rel_hi = static_cast<uint32_t>(shi - static_cast<uint64_t>(beg));
            const uint32_t slen = rel_hi - rel_lo;
            const uint32_t per_t = (slen + kBlockThreads - 1u) / kBlockThreads;
            const uint32_t sub_lo = rel_lo + tid * per_t;
            const uint32_t sub_hi = (sub_lo + per_t < rel_hi) ? (sub_lo + per_t) : rel_hi;
            const uint8_t *rptr = char_arr + beg;

            uint32_t acc = 0u;
            uint32_t p = sub_lo;
            while (p < sub_hi) {
                if (p + 8u <= sub_hi) {
                    uint64_t w = 0ULL;
                    __builtin_memcpy(&w, rptr + p, 8u);
                    if ((w & 0x8080808080808080ULL) == 0ULL) {
                        acc += 8u;
                        p += 8u;
                        continue;
                    }
                }
                const uint8_t b0 = rptr[p];
                if (b0 < 0x80u) {
                    ++acc;
                    ++p;
                } else if ((b0 & 0xC0u) == 0x80u) {
                    if (!IsValidUtf8ContByteDev(rptr, p)) local_unsup = 1u;
                    ++p;
                } else {
                    uint32_t in_b = 1u, out_b = 1u;
                    if (!MeasureUtf8LeadCodepointDev<ToUpper>(rptr, len, p, in_b, out_b)) {
                        local_unsup = 1u;
                        ++p;
                    } else {
                        if (out_b != in_b) local_lchg = 1u;
                        acc += out_b;
                        p += in_b;
                    }
                }
            }

            s_red[tid] = acc;
            __syncthreads();
            for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
                if (tid < s) s_red[tid] += s_red[tid + s];
                __syncthreads();
            }
            if (tid == 0u && s_red[0] > 0u) {
                atomicAdd(&d_span_len[r], s_red[0]);
                if (dst_lengths != nullptr) atomicAdd(&dst_lengths[r], s_red[0]);
                atomicAdd(d_total_bytes, static_cast<unsigned long long>(s_red[0]));
            }
            __syncthreads();
        }
    }
    if (local_unsup != 0u) atomicOr(d_unsupported, 1u);
    if (local_lchg != 0u) atomicOr(d_has_len_chg, 1u);
}

// In-place 1:1 byte-length-preserving UTF-8 case fold on sub-range [sub_lo, sub_hi) of a row.
template <bool ToUpper>
__device__ __forceinline__ void FoldUtf8SameLenSubrangeDev(
    const uint8_t *__restrict__ rsrc, uint8_t *__restrict__ rdst, uint32_t sub_lo,
    uint32_t sub_hi) {
    uint32_t p = sub_lo;
    while (p < sub_hi) {
        if (p + 8u <= sub_hi) {
            uint64_t w = 0ULL;
            __builtin_memcpy(&w, rsrc + p, 8u);
            if ((w & 0x8080808080808080ULL) == 0ULL) {
                const uint64_t f = SwarAsciiCaseFold64<ToUpper>(w);
                __builtin_memcpy(rdst + p, &f, 8u);
                p += 8u;
                continue;
            }
        }
        const uint8_t b0 = rsrc[p];
        if (b0 < 0x80u) {
            if constexpr (ToUpper) {
                rdst[p] = (b0 >= static_cast<uint8_t>('a') && b0 <= static_cast<uint8_t>('z'))
                              ? static_cast<uint8_t>(b0 ^ 0x20u)
                              : b0;
            } else {
                rdst[p] = (b0 >= static_cast<uint8_t>('A') && b0 <= static_cast<uint8_t>('Z'))
                              ? static_cast<uint8_t>(b0 | 0x20u)
                              : b0;
            }
            ++p;
        } else if ((b0 & 0xC0u) == 0x80u) {
            ++p; // Owned and written by the thread covering the lead byte.
        } else {
            uint32_t cp = 0u, seq = 1u;
            if (b0 >= 0xC2u && b0 <= 0xDFu) {
                cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                     static_cast<uint32_t>(rsrc[p + 1u] & 0x3Fu);
                seq = 2u;
            } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
                cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                     (static_cast<uint32_t>(rsrc[p + 1u] & 0x3Fu) << 6u) |
                     static_cast<uint32_t>(rsrc[p + 2u] & 0x3Fu);
                seq = 3u;
            } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
                cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                     (static_cast<uint32_t>(rsrc[p + 1u] & 0x3Fu) << 12u) |
                     (static_cast<uint32_t>(rsrc[p + 2u] & 0x3Fu) << 6u) |
                     static_cast<uint32_t>(rsrc[p + 3u] & 0x3Fu);
                seq = 4u;
            } else {
                rdst[p++] = b0;
                continue;
            }
            (void)tenzza::string::utf8_case::WriteUtf8Codepoint(
                rdst + p, tenzza::string::utf8_case::LookupUnicodeCase<ToUpper>(cp));
            p += seq;
        }
    }
}

template <bool ToUpper>
__device__ __forceinline__ void CoopFoldUtf8SameLenSliceDev(
    const uint8_t *__restrict__ rsrc, uint8_t *__restrict__ rdst, uint32_t rel_lo, uint32_t rel_hi,
    uint32_t tid) {
    const uint32_t slen = rel_hi - rel_lo;
    const uint32_t per_t = (slen + kBlockThreads - 1u) / kBlockThreads;
    const uint32_t sub_lo = rel_lo + tid * per_t;
    if (sub_lo >= rel_hi) return;
    const uint32_t sub_hi = (sub_lo + per_t < rel_hi) ? (sub_lo + per_t) : rel_hi;
    FoldUtf8SameLenSubrangeDev<ToUpper>(rsrc, rdst, sub_lo, sub_hi);
}

// Byte-Tiled CTA Merge-Path UTF-8 UPPER/LOWER (for 1:1 byte-length-preserving inputs).
template <bool ToUpper>
__global__ void CopyUtf8BmpCaseByteTiledKernel(
    const uint8_t *__restrict__ src_chars, const uint32_t *__restrict__ src_span_beg,
    const uint32_t *__restrict__ dst_offsets, uint64_t row_count, uint64_t total_out_bytes,
    uint8_t *__restrict__ dst_chars) {
    __shared__ uint64_t s_row_lo;
    __shared__ uint64_t s_row_hi;
    __shared__ uint32_t s_dst_off[kCopySmemRows + 1u];
    __shared__ uint32_t s_src_beg[kCopySmemRows];
    __shared__ uint32_t s_long_idx[32];
    __shared__ uint32_t s_long_cnt;
    __shared__ uint32_t s_long_ovf;

    if (row_count == 0ULL || total_out_bytes == 0ULL) return;
    const uint32_t tid = threadIdx.x;
    const uint64_t num_tiles =
        (total_out_bytes + static_cast<uint64_t>(kLongStrTileBytes) - 1ULL) / kLongStrTileBytes;

    for (uint64_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const uint64_t tile_b0 = t * static_cast<uint64_t>(kLongStrTileBytes);
        const uint64_t tile_b1 =
            (static_cast<uint64_t>(kLongStrTileBytes) < total_out_bytes - tile_b0)
                ? (tile_b0 + static_cast<uint64_t>(kLongStrTileBytes))
                : total_out_bytes;

        __syncthreads();
        if (tid == 0u) {
            s_row_lo = BucketizeRowByBytePos(dst_offsets, row_count, static_cast<uint32_t>(tile_b0));
        } else if (tid == 1u) {
            s_row_hi =
                BucketizeRowByBytePos(dst_offsets, row_count, static_cast<uint32_t>(tile_b1 - 1ULL));
        }
        __syncthreads();

        const uint64_t r_lo = s_row_lo;
        const uint64_t r_hi = s_row_hi;
        if (r_lo >= row_count || r_hi >= row_count || r_lo > r_hi) continue;

        const uint64_t tile_rows = r_hi - r_lo + 1ULL;
        const uint32_t tb0_u32 = static_cast<uint32_t>(tile_b0);
        const uint32_t tb1_u32 = static_cast<uint32_t>(tile_b1);
        if (tile_rows == 1ULL) {
            const uint32_t d0 = dst_offsets[r_lo];
            const uint32_t sb = src_span_beg[r_lo];
            CoopFoldUtf8SameLenSliceDev<ToUpper>(src_chars + sb, dst_chars + d0, tb0_u32 - d0,
                                                 tb1_u32 - d0, tid);
            continue;
        }

        if (tile_rows > 2048ULL) {
            for (uint64_t pos = tile_b0 + static_cast<uint64_t>(tid) * 16ULL; pos < tile_b1;
                 pos += static_cast<uint64_t>(kBlockThreads) * 16ULL) {
                const uint64_t chunk_end = (pos + 16ULL < tile_b1) ? (pos + 16ULL) : tile_b1;
                uint64_t cur_p = pos;
                while (cur_p < chunk_end) {
                    const uint64_t r = BucketizeRowByBytePos(
                        dst_offsets, row_count, static_cast<uint32_t>(cur_p));
                    if (r >= row_count) break;
                    const uint32_t d0 = dst_offsets[r];
                    const uint32_t d1 = dst_offsets[r + 1ULL];
                    const uint32_t seg_end =
                        (static_cast<uint64_t>(d1) < chunk_end) ? d1 : static_cast<uint32_t>(chunk_end);
                    if (seg_end <= static_cast<uint32_t>(cur_p)) break;
                    FoldUtf8SameLenSubrangeDev<ToUpper>(
                        src_chars + src_span_beg[r], dst_chars + d0,
                        static_cast<uint32_t>(cur_p) - d0, seg_end - d0);
                    cur_p = static_cast<uint64_t>(seg_end);
                }
            }
            continue;
        }

        for (uint64_t rb = r_lo; rb <= r_hi; rb += kCopySmemRows) {
            const uint32_t batch_rows = static_cast<uint32_t>(
                (static_cast<uint64_t>(kCopySmemRows) < (r_hi - rb + 1ULL))
                    ? static_cast<uint64_t>(kCopySmemRows)
                    : (r_hi - rb + 1ULL));
            for (uint32_t i = tid; i <= batch_rows; i += kBlockThreads) {
                s_dst_off[i] = dst_offsets[rb + static_cast<uint64_t>(i)];
            }
            for (uint32_t i = tid; i < batch_rows; i += kBlockThreads) {
                s_src_beg[i] = src_span_beg[rb + static_cast<uint64_t>(i)];
            }
            if (tid == 0u) {
                s_long_cnt = 0u;
                s_long_ovf = 0u;
            }
            __syncthreads();

            for (uint32_t i = tid; i < batch_rows; i += kBlockThreads) {
                const uint32_t d0 = s_dst_off[i];
                const uint32_t d1 = s_dst_off[i + 1u];
                const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                if (out_lo >= out_hi) continue;
                const uint32_t len = out_hi - out_lo;
                if (len >= kLongStrRowThresh) {
                    const uint32_t lpos = atomicAdd(&s_long_cnt, 1u);
                    if (lpos < 32u) s_long_idx[lpos] = i;
                    else atomicOr(&s_long_ovf, 1u);
                } else {
                    FoldUtf8SameLenSubrangeDev<ToUpper>(src_chars + s_src_beg[i], dst_chars + d0,
                                                        out_lo - d0, out_hi - d0);
                }
            }
            __syncthreads();

            const uint32_t n_long = s_long_cnt;
            if (n_long > 0u) {
                if (s_long_ovf == 0u) {
                    for (uint32_t k = 0u; k < n_long; ++k) {
                        const uint32_t i = s_long_idx[k];
                        const uint32_t d0 = s_dst_off[i];
                        const uint32_t d1 = s_dst_off[i + 1u];
                        const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                        const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                        CoopFoldUtf8SameLenSliceDev<ToUpper>(src_chars + s_src_beg[i],
                                                             dst_chars + d0, out_lo - d0,
                                                             out_hi - d0, tid);
                    }
                } else {
                    for (uint32_t i = 0u; i < batch_rows; ++i) {
                        const uint32_t d0 = s_dst_off[i];
                        const uint32_t d1 = s_dst_off[i + 1u];
                        const uint32_t out_lo = (d0 > tb0_u32) ? d0 : tb0_u32;
                        const uint32_t out_hi = (d1 < tb1_u32) ? d1 : tb1_u32;
                        if (out_lo < out_hi && (out_hi - out_lo) >= kLongStrRowThresh) {
                            CoopFoldUtf8SameLenSliceDev<ToUpper>(src_chars + s_src_beg[i],
                                                                 dst_chars + d0, out_lo - d0,
                                                                 out_hi - d0, tid);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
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

    uint64_t scan_bytes = 0ULL;
    if (is_utf8) {
        const int32_t brc = ResolveScanBytes(str_col, stream, sc.h_meta(), scan_bytes);
        if (brc != TENZZA_STRING_OK) return brc;
    }

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    uint32_t *d_flags = ba.Alloc<uint32_t>(2u);
    if (!d_flags) return TENZZA_STRING_ERR_DEVICE_ALLOC;
    uint32_t *d_any_null = d_flags;
    uint32_t *d_has_long = d_flags + 1u;

    if (is_utf8) {
        if (HipFail(hipMemsetAsync(d_has_long, 0, sizeof(uint32_t), stream))) {
            return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        }
        LengthUtf8Kernel<OutT><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, static_cast<OutT *>(dst_out->d_data), d_has_long);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (scan_bytes >= static_cast<uint64_t>(kLongStrRowThresh)) {
            const uint64_t n_tiles =
                (scan_bytes + static_cast<uint64_t>(kLongStrTileBytes) - 1ULL) / kLongStrTileBytes;
            const uint32_t tgrid = static_cast<uint32_t>(
                n_tiles > 4096ULL ? 4096ULL : (n_tiles == 0ULL ? 1ULL : n_tiles));
            LengthUtf8LongByteTiledKernel<OutT><<<tgrid, kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
                str_col->d_valid_bits, rows, scan_bytes, d_has_long,
                static_cast<OutT *>(dst_out->d_data));
        }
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
    if (!AddAlignedBytes(&need, sizeof(uint32_t) * 4u) ||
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
    uint32_t *d_flags = ba.Alloc<uint32_t>(4u);
    uint32_t *d_any_null = d_flags;
    uint32_t *d_unsupported = d_flags ? (d_flags + 1u) : nullptr;
    uint32_t *d_has_long = d_flags ? (d_flags + 2u) : nullptr;
    uint32_t *d_has_len_chg = d_flags ? (d_flags + 3u) : nullptr;
    auto *d_total_bytes = ba.Alloc<unsigned long long>(1u);
    uint32_t *d_span_beg = ba.Alloc<uint32_t>(static_cast<size_t>(rows));
    uint32_t *d_span_len = ba.Alloc<uint32_t>(scan_count);
    const size_t temp_alloc = AlignUp(temp_scan == 0u ? kScratchAlign : temp_scan);
    void *d_temp = ba.AllocBytes(temp_alloc);
    if (!d_flags || !d_total_bytes || !d_span_beg || !d_span_len || !d_temp) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }

    guard.dirty = true;
    if (HipFail(hipMemsetAsync(d_flags, 0, sizeof(uint32_t) * 4u, stream)) ||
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
            d_has_long, d_has_len_chg, d_total_bytes);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (src_bytes >= static_cast<uint64_t>(kLongStrRowThresh)) {
            const uint64_t n_tiles =
                (src_bytes + static_cast<uint64_t>(kLongStrTileBytes) - 1ULL) / kLongStrTileBytes;
            const uint32_t tgrid = static_cast<uint32_t>(
                n_tiles > 4096ULL ? 4096ULL : (n_tiles == 0ULL ? 1ULL : n_tiles));
            Utf8BmpCaseMeasureLongByteTiledKernel<false><<<tgrid, kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
                str_col->d_valid_bits, rows, src_bytes, d_has_long, d_span_len, dst_out->d_lens,
                d_unsupported, d_has_len_chg, d_total_bytes);
        }
    } else if (op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP) {
        Utf8BmpCasePassKernel<true><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, d_span_beg, d_span_len, dst_out->d_lens, d_unsupported,
            d_has_long, d_has_len_chg, d_total_bytes);
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        if (src_bytes >= static_cast<uint64_t>(kLongStrRowThresh)) {
            const uint64_t n_tiles =
                (src_bytes + static_cast<uint64_t>(kLongStrTileBytes) - 1ULL) / kLongStrTileBytes;
            const uint32_t tgrid = static_cast<uint32_t>(
                n_tiles > 4096ULL ? 4096ULL : (n_tiles == 0ULL ? 1ULL : n_tiles));
            Utf8BmpCaseMeasureLongByteTiledKernel<true><<<tgrid, kBlockThreads, 0, stream>>>(
                static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
                str_col->d_valid_bits, rows, src_bytes, d_has_long, d_span_len, dst_out->d_lens,
                d_unsupported, d_has_len_chg, d_total_bytes);
        }
    } else {
        HostExtractSpanPassKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
            str_col->d_valid_bits, rows, eff_spec, d_span_beg, d_span_len,
            dst_out->d_lens, d_total_bytes);
    }
    if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

    struct Pass1Meta {
        unsigned long long total_bytes;
        uint32_t flags[4];
    };
    auto *h_p1 = reinterpret_cast<Pass1Meta *>(sc.h_meta());
    h_p1->total_bytes = 0ULL;
    h_p1->flags[0] = 0u;
    h_p1->flags[1] = 0u;
    h_p1->flags[2] = 0u;
    h_p1->flags[3] = 0u;
    if (HipFail(hipMemcpyAsync(&h_p1->total_bytes, d_total_bytes, sizeof(unsigned long long),
                               hipMemcpyDeviceToHost, stream)) ||
        (is_utf8_bmp_case &&
         HipFail(hipMemcpyAsync(h_p1->flags, d_flags, sizeof(uint32_t) * 4u,
                                hipMemcpyDeviceToHost, stream))) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    guard.dirty = false;
    if (is_utf8_bmp_case && h_p1->flags[1] != 0u) {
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
        if (op_kind == TENZZA_STR_OP_LOWER_UTF8_BMP || op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP) {
            const bool to_upper = (op_kind == TENZZA_STR_OP_UPPER_UTF8_BMP);
            if (h_p1->flags[3] == 0u) {
                const uint64_t ctiles =
                    (total_out_bytes + static_cast<uint64_t>(kLongStrTileBytes) - 1ULL) /
                    kLongStrTileBytes;
                const uint32_t cgrid = static_cast<uint32_t>(
                    ctiles > 4096ULL ? 4096ULL : (ctiles == 0ULL ? 1ULL : ctiles));
                if (to_upper) {
                    CopyUtf8BmpCaseByteTiledKernel<true><<<cgrid, kBlockThreads, 0, stream>>>(
                        static_cast<const uint8_t *>(str_col->d_data), d_span_beg, dst_out->d_offs,
                        rows, total_out_bytes, static_cast<uint8_t *>(dst_out->d_data));
                } else {
                    CopyUtf8BmpCaseByteTiledKernel<false><<<cgrid, kBlockThreads, 0, stream>>>(
                        static_cast<const uint8_t *>(str_col->d_data), d_span_beg, dst_out->d_offs,
                        rows, total_out_bytes, static_cast<uint8_t *>(dst_out->d_data));
                }
            } else if (to_upper) {
                CopyUtf8BmpCaseRowsKernel<true><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
                    static_cast<const uint8_t *>(str_col->d_data), d_span_beg, dst_out->d_offs,
                    d_span_len, rows, static_cast<uint8_t *>(dst_out->d_data));
            } else {
                CopyUtf8BmpCaseRowsKernel<false><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
                    static_cast<const uint8_t *>(str_col->d_data), d_span_beg, dst_out->d_offs,
                    d_span_len, rows, static_cast<uint8_t *>(dst_out->d_data));
            }
        } else {
            const uint64_t copy_tiles =
                (total_out_bytes + static_cast<uint64_t>(kCopyTileBytes) - 1ULL) / kCopyTileBytes;
            const uint32_t copy_grid = static_cast<uint32_t>(
                copy_tiles > 4096ULL ? 4096ULL : (copy_tiles == 0ULL ? 1ULL : copy_tiles));
            CopySpansByteCoalescedKernel<<<copy_grid, kBlockThreads, 0, stream>>>(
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
    StreamScopedDeviceBuf owned(device_id, stream);
    if (allocate && total_out_bytes && !owned.Alloc(total_out_bytes, device_id, stream)) {
        return TENZZA_STRING_ERR_DEVICE_ALLOC;
    }
    size_t exec_temp = temp_alloc;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(d_temp, exec_temp, d_row_len, dst_out->d_offs,
                                            scan_count, stream))) {
        return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }
    if (total_out_bytes > 0u) {
        FormatWriteKernel<Integer><<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            source, fmt, dst_out->d_offs, static_cast<uint8_t *>(allocate ? owned.ptr : dst_out->d_data));
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
    }

    if (allocate) {
        if (HipFail(hipStreamSynchronize(stream))) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        owned.MarkSynced();
        dst_out->has_nulls = source.has_nulls;
        dst_out->d_valid_bits = source.d_valid_bits;
        dst_out->d_data = owned.Release();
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
