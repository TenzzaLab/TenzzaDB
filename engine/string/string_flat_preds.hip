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

__device__ __forceinline__ uint32_t LoadU32Unaligned(const uint8_t *p) {
    uint32_t w = 0u;
    __builtin_memcpy(&w, p, 4u);
    return w;
}

__device__ __forceinline__ uint64_t LoadU64Unaligned(const uint8_t *p) {
    uint64_t w = 0ULL;
    __builtin_memcpy(&w, p, 8u);
    return w;
}

__device__ __forceinline__ uint4 StreamLoadU4(const uint4 *ptr) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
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

__device__ __forceinline__ uint64_t SwarEqZeroMask(uint64_t x) {
    return ~(((x & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x | 0x7F7F7F7F7F7F7F7FULL);
}

__device__ __forceinline__ uint64_t SwarAsciiLowerU64Safe(uint64_t w) {
    const uint64_t lo7 = w & 0x7F7F7F7F7F7F7F7FULL;
    const uint64_t ge_A = lo7 + 0x3F3F3F3F3F3F3F3FULL;
    const uint64_t gt_Z = lo7 + 0x2525252525252525ULL;
    const uint64_t is_upper = (~w) & ge_A & (~gt_Z) & 0x8080808080808080ULL;
    return w | (is_upper >> 2u);
}

__device__ __forceinline__ uint32_t WaveSizeDev() {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint32_t>(warpSize);
#else
    return 32u;
#endif
}

__device__ __forceinline__ uint64_t WaveBallot64(int pred) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return static_cast<uint64_t>(__ballot(pred));
#else
    return static_cast<uint64_t>(__ballot_sync(0xFFFFFFFFu, pred));
#endif
}

__device__ __forceinline__ uint32_t WaveShflU32(uint32_t v, int src_lane) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return __shfl(v, src_lane);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}

__device__ __forceinline__ uint32_t WaveShflDownU32(uint32_t v, int delta) {
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return __shfl_down(v, delta);
#else
    return __shfl_down_sync(0xFFFFFFFFu, v, delta);
#endif
}

__device__ __forceinline__ uint64_t WaveShflU64(uint64_t v, int src_lane) {
    const uint32_t lo = WaveShflU32(static_cast<uint32_t>(v), src_lane);
    const uint32_t hi = WaveShflU32(static_cast<uint32_t>(v >> 32u), src_lane);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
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

// Parallel upper_bound (bucketize) on offsets[lo_row..hi_row] (never reads offsets[row_count]).
// Returns largest row_id in [lo_row, hi_row] with offsets[row_id] <= byte_pos, or ~0ULL if none.
__device__ __forceinline__ uint64_t BucketizeRowInRange(const uint32_t *offsets,
                                                        uint64_t lo_row, uint64_t hi_row,
                                                        uint32_t byte_pos) {
    if (offsets[lo_row] > byte_pos) return ~0ULL;
    if (lo_row == hi_row) return lo_row;
    uint64_t lo = lo_row;
    uint64_t hi = hi_row + 1ULL;
    while (lo < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1u);
        if (offsets[mid] <= byte_pos) {
            lo = mid + 1ULL;
        } else {
            hi = mid;
        }
    }
    return lo - 1ULL;
}

__device__ __forceinline__ bool MatchAtDev(const uint8_t *str, uint32_t pos, const uint8_t *pat,
                                           const uint8_t *wc, uint32_t seg_off, uint32_t seg_len,
                                           uint8_t ci = 0u) {
    const uint8_t *sp = str + pos;
    const uint8_t *pp = pat + seg_off;
    if (wc == nullptr) {
        uint32_t j = 0u;
        if (ci == 0u) {
            for (; j + 8u <= seg_len; j += 8u) {
                if (LoadU64Unaligned(sp + j) != LoadU64Unaligned(pp + j)) return false;
            }
            if (j + 4u <= seg_len) {
                if (LoadU32Unaligned(sp + j) != LoadU32Unaligned(pp + j)) return false;
                j += 4u;
            }
            for (; j < seg_len; ++j) {
                if (sp[j] != pp[j]) return false;
            }
            return true;
        }
        for (; j + 8u <= seg_len; j += 8u) {
            if (SwarAsciiLowerU64Safe(LoadU64Unaligned(sp + j)) !=
                SwarAsciiLowerU64Safe(LoadU64Unaligned(pp + j))) {
                return false;
            }
        }
        for (; j < seg_len; ++j) {
            if (AsciiToLower(sp[j]) != AsciiToLower(pp[j])) return false;
        }
        return true;
    }
    if (ci == 0u) {
        for (uint32_t j = 0u; j < seg_len; ++j) {
            if (wc[seg_off + j] == 0u && sp[j] != pp[j]) return false;
        }
        return true;
    }
    for (uint32_t j = 0u; j < seg_len; ++j) {
        if (wc[seg_off + j] == 0u && AsciiToLower(sp[j]) != AsciiToLower(pp[j])) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ int CompareBytesLexDev(const uint8_t *a, uint32_t la, const uint8_t *b,
                                                  uint32_t lb) {
    const uint32_t common = (la < lb) ? la : lb;
    uint32_t i = 0u;
    for (; i + 8u <= common; i += 8u) {
        const uint64_t wa = LoadU64Unaligned(a + i);
        const uint64_t wb = LoadU64Unaligned(b + i);
        if (wa != wb) {
            return (ByteSwap64Dev(wa) < ByteSwap64Dev(wb)) ? -1 : 1;
        }
    }
    if (i + 4u <= common) {
        const uint32_t wa4 = LoadU32Unaligned(a + i);
        const uint32_t wb4 = LoadU32Unaligned(b + i);
        if (wa4 != wb4) {
            return (ByteSwap32Dev(wa4) < ByteSwap32Dev(wb4)) ? -1 : 1;
        }
        i += 4u;
    }
    for (; i < common; ++i) {
        const uint8_t ca = a[i];
        const uint8_t cb = b[i];
        if (ca != cb) return (ca < cb) ? -1 : 1;
    }
    if (la < lb) return -1;
    if (la > lb) return 1;
    return 0;
}

// Warp-cooperative multi-segment LIKE matcher (wildcard-free) for long strings (>= 256 bytes).
// All lanes in the wave participate uniformly in lockstep to eliminate warp divergence.
__device__ __forceinline__ bool WarpCoopMatchMultiSegLikeDev(const uint8_t *str, uint32_t str_len,
                                                             const uint8_t *pat, const uint8_t *wc,
                                                             const DeviceLikeMeta &meta,
                                                             uint32_t lane, uint32_t wave_size) {
    if (str_len < meta.min_total_len) return false;
    const uint32_t k = meta.num_segments;
    if (k == 0u) {
        return (meta.anchored_start != 0u && meta.anchored_end != 0u) ? (str_len == 0u) : true;
    }
    const uint8_t ci = meta.case_insensitive;
    if (meta.has_wildcard != 0u && wc != nullptr) {
        using namespace tenzza::string_ops::flat_utf8_like;
        if (k == 1u && meta.anchored_start != 0u && meta.anchored_end != 0u) {
            uint32_t ok_u = 0u;
            if (lane == 0u) {
                uint32_t ep = 0u;
                ok_u = (MatchSegUtf8AtDev(str, str_len, 0u, pat, wc, meta.seg_offsets[0],
                                          meta.seg_lengths[0], ci, ep) &&
                        ep == str_len)
                           ? 1u
                           : 0u;
            }
            return WaveShflU32(ok_u, 0) != 0u;
        }
        uint32_t pos = 0u;
        uint32_t first_mid = 0u;
        if (meta.anchored_start != 0u) {
            uint32_t ok_u = 0u;
            if (lane == 0u) {
                ok_u = MatchSegUtf8AtDev(str, str_len, 0u, pat, wc, meta.seg_offsets[0],
                                         meta.seg_lengths[0], ci, pos)
                           ? 1u
                           : 0u;
            }
            if (WaveShflU32(ok_u, 0) == 0u) return false;
            pos = WaveShflU32(pos, 0);
            first_mid = 1u;
        }
        const uint32_t last_mid = (meta.anchored_end != 0u) ? (k - 1u) : k;
        for (uint32_t s = first_mid; s < last_mid; ++s) {
            const uint32_t soff = meta.seg_offsets[s];
            const uint32_t slen = meta.seg_lengths[s];
            if (slen == 0u) continue;
            if (pos > str_len || str_len - pos < slen) return false;
            const uint32_t scan_end = str_len - slen + 1u;
            const bool lead_wc = (wc[soff] != 0u);
            bool matched = false;
            if (!lead_wc) {
                const uint8_t lead_lit = ci ? AsciiToLower(pat[soff]) : pat[soff];
                const uint64_t splat_l = static_cast<uint64_t>(lead_lit) * 0x0101010101010101ULL;
                const bool l_alpha =
                    (ci != 0u) &&
                    (lead_lit >= static_cast<uint8_t>('a') && lead_lit <= static_cast<uint8_t>('z'));
                const uint32_t swar_stride = wave_size * 8u;
                for (uint32_t base = pos; base < scan_end; base += swar_stride) {
                    const uint32_t p0 = base + lane * 8u;
                    uint32_t my_end = 0xFFFFFFFFu;
                    if (p0 < scan_end) {
                        if (p0 + 8u <= scan_end) {
                            uint64_t w = LoadU64Unaligned(str + p0);
                            if (l_alpha) w |= 0x2020202020202020ULL;
                            uint64_t hm = SwarEqZeroMask(w ^ splat_l);
                            while (hm != 0ULL) {
                                const uint32_t bit = static_cast<uint32_t>(
                                    __ffsll(static_cast<long long>(hm)) - 1);
                                hm &= (hm - 1ULL);
                                const uint32_t p = p0 + (bit >> 3u);
                                uint32_t ep = 0u;
                                if (MatchSegUtf8AtDev(str, str_len, p, pat, wc, soff, slen, ci,
                                                      ep)) {
                                    my_end = ep;
                                    break;
                                }
                            }
                        } else {
                            for (uint32_t p = p0; p < scan_end; ++p) {
                                const uint8_t sb = ci ? AsciiToLower(str[p]) : str[p];
                                uint32_t ep = 0u;
                                if (sb == lead_lit &&
                                    MatchSegUtf8AtDev(str, str_len, p, pat, wc, soff, slen, ci,
                                                      ep)) {
                                    my_end = ep;
                                    break;
                                }
                            }
                        }
                    }
                    const uint64_t hit_mask = WaveBallot64(my_end != 0xFFFFFFFFu ? 1 : 0);
                    if (hit_mask != 0ULL) {
                        const int first_lane = __ffsll(static_cast<long long>(hit_mask)) - 1;
                        pos = WaveShflU32(my_end, first_lane);
                        matched = true;
                        break;
                    }
                }
            } else {
                for (uint32_t base = pos; base < scan_end; base += wave_size) {
                    const uint32_t p = base + lane;
                    uint32_t my_end = 0xFFFFFFFFu;
                    if (p < scan_end && !(p > 0u && (str[p] & 0xC0u) == 0x80u)) {
                        uint32_t ep = 0u;
                        if (MatchSegUtf8AtDev(str, str_len, p, pat, wc, soff, slen, ci, ep)) {
                            my_end = ep;
                        }
                    }
                    const uint64_t hit_mask = WaveBallot64(my_end != 0xFFFFFFFFu ? 1 : 0);
                    if (hit_mask != 0ULL) {
                        const int first_lane = __ffsll(static_cast<long long>(hit_mask)) - 1;
                        pos = WaveShflU32(my_end, first_lane);
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) return false;
        }
        if (meta.anchored_end == 0u) return true;
        const uint32_t soff = meta.seg_offsets[k - 1u];
        const uint32_t slen = meta.seg_lengths[k - 1u];
        if (slen == 0u) return true;
        if (pos > str_len || str_len - pos < slen) return false;
        const uint32_t scan_end = str_len - slen + 1u;
        const bool lead_wc = (wc[soff] != 0u);
        const uint8_t lead_lit = lead_wc ? 0u : (ci ? AsciiToLower(pat[soff]) : pat[soff]);
        const uint64_t splat_l = static_cast<uint64_t>(lead_lit) * 0x0101010101010101ULL;
        const bool l_alpha =
            !lead_wc && (ci != 0u) &&
            (lead_lit >= static_cast<uint8_t>('a') && lead_lit <= static_cast<uint8_t>('z'));
        const uint32_t stride = lead_wc ? wave_size : (wave_size * 8u);
        for (uint32_t base = pos; base < scan_end; base += stride) {
            bool hit = false;
            if (!lead_wc) {
                const uint32_t p0 = base + lane * 8u;
                if (p0 < scan_end) {
                    if (p0 + 8u <= scan_end) {
                        uint64_t w = LoadU64Unaligned(str + p0);
                        if (l_alpha) w |= 0x2020202020202020ULL;
                        uint64_t hm = SwarEqZeroMask(w ^ splat_l);
                        while (hm != 0ULL) {
                            const uint32_t bit = static_cast<uint32_t>(
                                __ffsll(static_cast<long long>(hm)) - 1);
                            hm &= (hm - 1ULL);
                            const uint32_t p = p0 + (bit >> 3u);
                            uint32_t ep = 0u;
                            if (MatchSegUtf8AtDev(str, str_len, p, pat, wc, soff, slen, ci, ep) &&
                                ep == str_len) {
                                hit = true;
                                break;
                            }
                        }
                    } else {
                        for (uint32_t p = p0; p < scan_end; ++p) {
                            const uint8_t sb = ci ? AsciiToLower(str[p]) : str[p];
                            uint32_t ep = 0u;
                            if (sb == lead_lit &&
                                MatchSegUtf8AtDev(str, str_len, p, pat, wc, soff, slen, ci, ep) &&
                                ep == str_len) {
                                hit = true;
                                break;
                            }
                        }
                    }
                }
            } else {
                const uint32_t p = base + lane;
                if (p < scan_end && !(p > 0u && (str[p] & 0xC0u) == 0x80u)) {
                    uint32_t ep = 0u;
                    if (MatchSegUtf8AtDev(str, str_len, p, pat, wc, soff, slen, ci, ep) &&
                        ep == str_len) {
                        hit = true;
                    }
                }
            }
            if (WaveBallot64(hit ? 1 : 0) != 0ULL) return true;
        }
        return false;
    }
    auto coop_match_at = [&](uint32_t pos, uint32_t soff, uint32_t slen) -> bool {
        bool lane_ok = true;
        for (uint32_t j = lane; j < slen; j += wave_size) {
            const uint8_t sb = ci ? AsciiToLower(str[pos + j]) : str[pos + j];
            const uint8_t pb = ci ? AsciiToLower(pat[soff + j]) : pat[soff + j];
            if (sb != pb) {
                lane_ok = false;
                break;
            }
        }
        return WaveBallot64(!lane_ok) == 0ULL;
    };

    if (k == 1u && meta.anchored_start != 0u && meta.anchored_end != 0u) {
        if (str_len != meta.seg_lengths[0]) return false;
        return coop_match_at(0u, meta.seg_offsets[0], meta.seg_lengths[0]);
    }

    uint32_t cursor = 0u;
    uint32_t limit = str_len;
    uint32_t seg_lo = 0u;
    uint32_t seg_hi = k;
    uint32_t rem_len = meta.min_total_len;

    if (meta.anchored_start != 0u) {
        const uint32_t slen = meta.seg_lengths[0];
        if (!coop_match_at(0u, meta.seg_offsets[0], slen)) return false;
        cursor = slen;
        seg_lo = 1u;
        rem_len -= slen;
    }
    if (meta.anchored_end != 0u && seg_lo < seg_hi) {
        const uint32_t last = seg_hi - 1u;
        const uint32_t slen = meta.seg_lengths[last];
        if (limit < cursor + slen) return false;
        const uint32_t suffix_pos = limit - slen;
        if (!coop_match_at(suffix_pos, meta.seg_offsets[last], slen)) return false;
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
        const uint64_t splat_h = static_cast<uint64_t>(h_byte) * 0x0101010101010101ULL;
        const bool h_is_alpha =
            (ci != 0u) && (h_byte >= static_cast<uint8_t>('a') && h_byte <= static_cast<uint8_t>('z'));
        const uint32_t swar_stride = wave_size * 8u;
        const uint32_t scan_end = max_pos + 1u;
        for (uint32_t base = cursor; base < scan_end; base += swar_stride) {
            const uint32_t p0 = base + lane * 8u;
            uint32_t my_hit = 0xFFFFFFFFu;
            if (p0 < scan_end) {
                if (p0 + 8u <= scan_end) {
                    uint64_t w = LoadU64Unaligned(str + p0 + h_idx);
                    if (h_is_alpha) w |= 0x2020202020202020ULL;
                    uint64_t hm = SwarEqZeroMask(w ^ splat_h);
                    while (hm != 0ULL) {
                        const uint32_t bit =
                            static_cast<uint32_t>(__ffsll(static_cast<long long>(hm)) - 1);
                        hm &= (hm - 1ULL);
                        const uint32_t p = p0 + (bit >> 3u);
                        const bool tail_ok =
                            (h_idx == t_idx) ||
                            ((ci ? AsciiToLower(str[p + t_idx]) : str[p + t_idx]) == t_byte);
                        if (tail_ok && MatchAtDev(str, p, pat, nullptr, soff, slen, ci)) {
                            my_hit = p;
                            break;
                        }
                    }
                } else {
                    for (uint32_t p = p0; p < scan_end; ++p) {
                        const uint8_t hb = ci ? AsciiToLower(str[p + h_idx]) : str[p + h_idx];
                        if (hb == h_byte) {
                            const bool tail_ok =
                                (h_idx == t_idx) ||
                                ((ci ? AsciiToLower(str[p + t_idx]) : str[p + t_idx]) == t_byte);
                            if (tail_ok && MatchAtDev(str, p, pat, nullptr, soff, slen, ci)) {
                                my_hit = p;
                                break;
                            }
                        }
                    }
                }
            }
            const uint64_t hit_mask = WaveBallot64(my_hit != 0xFFFFFFFFu ? 1 : 0);
            if (hit_mask != 0ULL) {
                const int first_lane = __ffsll(static_cast<long long>(hit_mask)) - 1;
                const uint32_t best_p = WaveShflU32(my_hit, first_lane);
                cursor = best_p + slen;
                rem_len -= slen;
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    return true;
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

__device__ __forceinline__ bool CoopCompareEqualBytesDev(
    const uint8_t *a, const uint8_t *b, uint32_t len, uint8_t ci, uint32_t tid,
    uint32_t *s_flag) {
    if (tid == 0u) *s_flag = 0u;
    __syncthreads();
    uint32_t local_diff = 0u;
    const uint32_t body8 = len & ~7u;
    if (ci == 0u) {
        for (uint32_t j = tid * 8u; j < body8; j += kBlockThreads * 8u) {
            if (LoadU64Unaligned(a + j) != LoadU64Unaligned(b + j)) {
                local_diff = 1u;
                break;
            }
        }
        if (local_diff == 0u) {
            for (uint32_t j = body8 + tid; j < len; j += kBlockThreads) {
                if (a[j] != b[j]) {
                    local_diff = 1u;
                    break;
                }
            }
        }
    } else {
        for (uint32_t j = tid * 8u; j < body8; j += kBlockThreads * 8u) {
            if (SwarAsciiLowerU64Safe(LoadU64Unaligned(a + j)) !=
                SwarAsciiLowerU64Safe(LoadU64Unaligned(b + j))) {
                local_diff = 1u;
                break;
            }
        }
        if (local_diff == 0u) {
            for (uint32_t j = body8 + tid; j < len; j += kBlockThreads) {
                if (AsciiToLower(a[j]) != AsciiToLower(b[j])) {
                    local_diff = 1u;
                    break;
                }
            }
        }
    }
    if (local_diff != 0u) atomicOr(s_flag, 1u);
    __syncthreads();
    return (*s_flag == 0u);
}

__device__ __forceinline__ int CoopCompareLexBytesDev(
    const uint8_t *a, uint32_t la, const uint8_t *b, uint32_t lb, uint32_t tid,
    uint32_t *s_min_diff) {
    const uint32_t common = (la < lb) ? la : lb;
    if (tid == 0u) *s_min_diff = 0xFFFFFFFFu;
    __syncthreads();
    uint32_t my_diff = 0xFFFFFFFFu;
    const uint32_t body8 = common & ~7u;
    for (uint32_t j = tid * 8u; j < body8; j += kBlockThreads * 8u) {
        const uint64_t d = LoadU64Unaligned(a + j) ^ LoadU64Unaligned(b + j);
        if (d != 0ULL) {
            my_diff = j + (static_cast<uint32_t>(__ffsll(static_cast<long long>(d)) - 1) >> 3u);
            break;
        }
    }
    if (my_diff == 0xFFFFFFFFu) {
        for (uint32_t j = body8 + tid; j < common; j += kBlockThreads) {
            if (a[j] != b[j]) {
                my_diff = j;
                break;
            }
        }
    }
    if (my_diff != 0xFFFFFFFFu) atomicMin(s_min_diff, my_diff);
    __syncthreads();
    const uint32_t first = *s_min_diff;
    if (first < common) {
        return (a[first] < b[first]) ? -1 : 1;
    }
    return (la < lb) ? -1 : ((la > lb) ? 1 : 0);
}

__global__ void CompareScalarOpKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                      const uint32_t *lengths, const uint64_t *valid_bits,
                                      uint64_t row_count, int32_t op_kind, const uint8_t *pat,
                                      const uint8_t *wc, uint32_t pat_off, uint32_t pat_len,
                                      uint8_t negated, uint8_t case_insensitive,
                                      uint8_t *dst_bool) {
    __shared__ uint64_t s_long_r[32];
    __shared__ uint32_t s_long_beg[32];
    __shared__ uint32_t s_long_len[32];
    __shared__ uint32_t s_long_cnt;
    __shared__ uint32_t s_coop_tmp;

    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool allow_coop = (wc == nullptr && pat_len >= 128u);
    const uint8_t *lit_ptr = (pat_len > 0u) ? (pat + pat_off) : nullptr;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        if (allow_coop) {
            if (tid == 0u) s_long_cnt = 0u;
            __syncthreads();
        }
        const uint64_t r = br + tid;
        if (r < row_count) {
            if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
                dst_bool[r] = 0u;
            } else {
                uint32_t beg = 0u;
                uint32_t len = 0u;
                LoadRowSpan(offsets, lengths, r, beg, len);
                const bool defer_long =
                    allow_coop && (len >= 128u) &&
                    ((op_kind == TENZZA_STR_OP_EQ || op_kind == TENZZA_STR_OP_NEQ)
                         ? (len == pat_len)
                         : ((op_kind == TENZZA_STR_OP_PREFIX || op_kind == TENZZA_STR_OP_SUFFIX)
                                ? (len >= pat_len)
                                : true));
                bool deferred = false;
                if (defer_long) {
                    const uint32_t q = atomicAdd(&s_long_cnt, 1u);
                    if (q < 32u) {
                        s_long_r[q] = r;
                        s_long_beg[q] = beg;
                        s_long_len[q] = len;
                        deferred = true;
                    }
                }
                if (!deferred) {
                    const uint8_t *row_ptr = (len > 0u) ? (char_arr + beg) : nullptr;
                    bool res = false;
                    switch (op_kind) {
                    case TENZZA_STR_OP_EQ:
                        res = (len == pat_len) &&
                              (pat_len == 0u || MatchAtDev(row_ptr, 0u, pat, nullptr, pat_off, pat_len));
                        break;
                    case TENZZA_STR_OP_NEQ:
                        res = (len != pat_len) ||
                              (pat_len > 0u && !MatchAtDev(row_ptr, 0u, pat, nullptr, pat_off, pat_len));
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
                        res = (len >= pat_len) &&
                              (pat_len == 0u ||
                               (wc ? tenzza::string_ops::flat_utf8_like::MatchSegUtf8AtDev(
                                         row_ptr, len, 0u, pat, wc, pat_off, pat_len,
                                         case_insensitive, ep)
                                   : MatchAtDev(row_ptr, 0u, pat, nullptr, pat_off, pat_len,
                                                case_insensitive)));
                        break;
                    }
                    case TENZZA_STR_OP_SUFFIX:
                        res = (len >= pat_len) &&
                              (pat_len == 0u ||
                               (wc ? tenzza::string_ops::flat_utf8_like::MatchAnchoredEndSegUtf8Dev(
                                         row_ptr, len, 0u, pat, wc, pat_off, pat_len,
                                         case_insensitive)
                                   : MatchAtDev(row_ptr, len - pat_len, pat, nullptr, pat_off,
                                                pat_len, case_insensitive)));
                        break;
                    default:
                        res = false;
                        break;
                    }
                    if (negated != 0u) res = !res;
                    dst_bool[r] = res ? 1u : 0u;
                }
            }
        }
        if (allow_coop) {
            __syncthreads();
            const uint32_t n_long = (s_long_cnt < 32u) ? s_long_cnt : 32u;
            for (uint32_t k = 0u; k < n_long; ++k) {
                const uint64_t lr = s_long_r[k];
                const uint8_t *rp = char_arr + s_long_beg[k];
                const uint32_t rlen = s_long_len[k];
                bool res = false;
                if (op_kind == TENZZA_STR_OP_EQ) {
                    res = CoopCompareEqualBytesDev(rp, lit_ptr, pat_len, 0u, tid, &s_coop_tmp);
                } else if (op_kind == TENZZA_STR_OP_NEQ) {
                    res = !CoopCompareEqualBytesDev(rp, lit_ptr, pat_len, 0u, tid, &s_coop_tmp);
                } else if (op_kind == TENZZA_STR_OP_PREFIX) {
                    res = CoopCompareEqualBytesDev(rp, lit_ptr, pat_len, case_insensitive, tid,
                                                   &s_coop_tmp);
                } else if (op_kind == TENZZA_STR_OP_SUFFIX) {
                    res = CoopCompareEqualBytesDev(rp + (rlen - pat_len), lit_ptr, pat_len,
                                                   case_insensitive, tid, &s_coop_tmp);
                } else {
                    const int c = CoopCompareLexBytesDev(rp, rlen, lit_ptr, pat_len, tid, &s_coop_tmp);
                    if (op_kind == TENZZA_STR_OP_LT) res = (c < 0);
                    else if (op_kind == TENZZA_STR_OP_LE) res = (c <= 0);
                    else if (op_kind == TENZZA_STR_OP_GT) res = (c > 0);
                    else res = (c >= 0);
                }
                if (tid == 0u) {
                    if (negated != 0u) res = !res;
                    dst_bool[lr] = res ? 1u : 0u;
                }
                __syncthreads();
            }
            __syncthreads();
        }
    }
}

constexpr uint32_t kFlatSwarMaxNeedle = 64u;
constexpr uint32_t kFlatSwarLongRowThresh = 256u;

struct FlatSwarTileCtx {
    const uint8_t *char_arr;
    const uint32_t *offsets;
    const uint32_t *lengths;
    const uint64_t *valid_bits;
    uint8_t *dst_match;
    uint64_t row_count;
    uint64_t row_lo;
    uint64_t row_hi;
    uint32_t min_row_len;
    uint32_t _pad;
};

template <bool CaseInsensitive>
__device__ __forceinline__ uint64_t FlatSwarByteEqMask64(uint64_t w, uint64_t splat,
                                                         uint32_t alpha_mask, uint32_t bit_idx) {
    if constexpr (CaseInsensitive) {
        const uint64_t folded =
            ((alpha_mask & (1u << bit_idx)) != 0u) ? (w | 0x2020202020202020ULL) : w;
        return SwarEqZeroMask(folded ^ splat);
    } else {
        (void)alpha_mask;
        (void)bit_idx;
        return SwarEqZeroMask(w ^ splat);
    }
}

template <bool CaseInsensitive>
static __device__ __noinline__ void FlatSwarVerifyAndMarkHit(
    const FlatSwarTileCtx *s_ctx, const uint8_t *s_pat, uint64_t pos, uint32_t m, uint8_t bL,
    uint64_t &cached_row, uint32_t &cached_beg, uint32_t &cached_len) {
    const uint8_t *char_arr = s_ctx->char_arr;
    if (m > 1u) {
        const uint8_t last_ch =
            CaseInsensitive ? AsciiToLower(char_arr[pos + m - 1u]) : char_arr[pos + m - 1u];
        if (last_ch != bL) return;
        for (uint32_t j = 1u; j + 1u < m; ++j) {
            const uint8_t ch =
                CaseInsensitive ? AsciiToLower(char_arr[pos + j]) : char_arr[pos + j];
            if (ch != s_pat[j]) return;
        }
    }
    uint64_t row_id = cached_row;
    uint32_t row_beg = cached_beg;
    uint32_t row_len = cached_len;
    if (row_id == ~0ULL || pos < static_cast<uint64_t>(row_beg) ||
        pos >= static_cast<uint64_t>(row_beg) + static_cast<uint64_t>(row_len)) {
        row_id = BucketizeRowInRange(s_ctx->offsets, s_ctx->row_lo, s_ctx->row_hi,
                                     static_cast<uint32_t>(pos));
        if (row_id >= s_ctx->row_count) return;
        LoadRowSpan(s_ctx->offsets, s_ctx->lengths, row_id, row_beg, row_len);
        cached_row = row_id;
        cached_beg = row_beg;
        cached_len = row_len;
    }
    const uint64_t row_end = static_cast<uint64_t>(row_beg) + static_cast<uint64_t>(row_len);
    if (pos < static_cast<uint64_t>(row_beg) || pos + static_cast<uint64_t>(m) > row_end) return;
    if (row_len < s_ctx->min_row_len) return;
    if (!tenzza::runtime::prim::BitmaskRowValid(s_ctx->valid_bits, row_id)) return;
    if (s_ctx->dst_match[row_id] == 0u) s_ctx->dst_match[row_id] = 1u;
}

template <bool CaseInsensitive>
__device__ __forceinline__ void FlatSwarScanVec16(
    uint4 vec, uint32_t next_x, bool has_next, uint64_t vec_byte, uint64_t tile_b0,
    uint64_t tile_b1, const FlatSwarTileCtx *s_ctx, const uint8_t *s_pat, uint32_t m, uint8_t bL,
    uint64_t splat0, uint64_t splat1, uint64_t splat2, uint64_t splat3, uint32_t alpha_mask,
    uint64_t &cached_row, uint32_t &cached_beg, uint32_t &cached_len) {
    const uint64_t wa = (static_cast<uint64_t>(vec.y) << 32u) | static_cast<uint64_t>(vec.x);
    const uint64_t wb = (static_cast<uint64_t>(vec.w) << 32u) | static_cast<uint64_t>(vec.z);

    uint64_t ha = FlatSwarByteEqMask64<CaseInsensitive>(wa, splat0, alpha_mask, 0u);
    uint64_t hb = FlatSwarByteEqMask64<CaseInsensitive>(wb, splat0, alpha_mask, 0u);

    if (m >= 2u) {
        const uint64_t wa1 = (wa >> 8u) | (wb << 56u);
        ha &= FlatSwarByteEqMask64<CaseInsensitive>(wa1, splat1, alpha_mask, 1u);

        const uint64_t wb1 =
            has_next ? ((wb >> 8u) | (static_cast<uint64_t>(next_x) << 56u)) : (wb >> 8u);
        uint64_t mb1 = FlatSwarByteEqMask64<CaseInsensitive>(wb1, splat1, alpha_mask, 1u);
        if (!has_next) mb1 |= 0x8000000000000000ULL;
        hb &= mb1;
    }

    if (ha != 0ULL) {
        if (m >= 3u) {
            const uint64_t wa2 = (wa >> 16u) | (wb << 48u);
            ha &= FlatSwarByteEqMask64<CaseInsensitive>(wa2, splat2, alpha_mask, 2u);
        }
        if (ha != 0ULL && m >= 4u) {
            const uint64_t wa3 = (wa >> 24u) | (wb << 40u);
            ha &= FlatSwarByteEqMask64<CaseInsensitive>(wa3, splat3, alpha_mask, 3u);
        }
        while (ha != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(ha)) - 1);
            ha &= (ha - 1ULL);
            const uint64_t pos = vec_byte + static_cast<uint64_t>(bit >> 3u);
            if (pos < tile_b0 || pos >= tile_b1) continue;
            FlatSwarVerifyAndMarkHit<CaseInsensitive>(s_ctx, s_pat, pos, m, bL, cached_row,
                                                      cached_beg, cached_len);
        }
    }

    if (hb != 0ULL) {
        if (m >= 3u) {
            const uint64_t wb2 =
                has_next ? ((wb >> 16u) | (static_cast<uint64_t>(next_x) << 48u)) : (wb >> 16u);
            uint64_t mb2 = FlatSwarByteEqMask64<CaseInsensitive>(wb2, splat2, alpha_mask, 2u);
            if (!has_next) mb2 |= 0x8080000000000000ULL;
            hb &= mb2;
        }
        if (hb != 0ULL && m >= 4u) {
            const uint64_t wb3 =
                has_next ? ((wb >> 24u) | (static_cast<uint64_t>(next_x) << 40u)) : (wb >> 24u);
            uint64_t mb3 = FlatSwarByteEqMask64<CaseInsensitive>(wb3, splat3, alpha_mask, 3u);
            if (!has_next) mb3 |= 0x8080800000000000ULL;
            hb &= mb3;
        }
        while (hb != 0ULL) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(hb)) - 1);
            hb &= (hb - 1ULL);
            const uint64_t pos = vec_byte + 8ULL + static_cast<uint64_t>(bit >> 3u);
            if (pos < tile_b0 || pos >= tile_b1) continue;
            FlatSwarVerifyAndMarkHit<CaseInsensitive>(s_ctx, s_pat, pos, m, bL, cached_row,
                                                      cached_beg, cached_len);
        }
    }
}

// High-bandwidth streaming uint4 (__ldcs) + 4-byte 64-bit SWAR flat byte-stream scanner with
// CTA-tiled row offset window [row_lo, row_hi] (2 binary searches per 32-64 KB CTA tile instead
// of a 27-step global binary search per hit). Strictly guards unaligned bases & tails for memcheck.
template <bool CaseInsensitive>
__launch_bounds__(256, 6)
__global__ void FlatSwarContainsKernel(
    const uint8_t *__restrict__ char_arr, const uint32_t *__restrict__ offsets,
    const uint32_t *__restrict__ lengths, const uint64_t *__restrict__ valid_bits,
    uint64_t row_count, uint64_t byte_cap, const uint8_t *__restrict__ pat, uint32_t seg_off,
    uint32_t seg_len, uint32_t min_row_len, uint8_t *__restrict__ dst_match) {
    __shared__ uint8_t s_pat[kFlatSwarMaxNeedle];
    __shared__ FlatSwarTileCtx s_ctx;

    const uint32_t tid = threadIdx.x;
    const uint32_t m = seg_len;
    if (m == 0u || m > kFlatSwarMaxNeedle || row_count == 0ULL) return;

    if (tid < m) {
        const uint8_t pb = pat[seg_off + tid];
        s_pat[tid] = CaseInsensitive ? AsciiToLower(pb) : pb;
    }
    if (tid == 0u) {
        s_ctx.char_arr = char_arr;
        s_ctx.offsets = offsets;
        s_ctx.lengths = lengths;
        s_ctx.valid_bits = valid_bits;
        s_ctx.dst_match = dst_match;
        s_ctx.row_count = row_count;
        s_ctx.min_row_len = min_row_len;
    }
    __syncthreads();

    const uint64_t logical_bytes = (lengths == nullptr) ? static_cast<uint64_t>(offsets[row_count])
                                                        : byte_cap;
    const uint64_t total_bytes =
        (byte_cap > 0ULL && (lengths != nullptr || byte_cap < logical_bytes)) ? byte_cap
                                                                              : logical_bytes;
    if (total_bytes < static_cast<uint64_t>(m)) return;

    const uint64_t scan_limit = total_bytes - static_cast<uint64_t>(m) + 1ULL;
    const uint8_t b0 = s_pat[0];
    const uint8_t b1 = (m >= 2u) ? s_pat[1] : 0u;
    const uint8_t b2 = (m >= 3u) ? s_pat[2] : 0u;
    const uint8_t b3 = (m >= 4u) ? s_pat[3] : 0u;
    const uint8_t bL = s_pat[m - 1u];
    const uint64_t splat0 = static_cast<uint64_t>(b0) * 0x0101010101010101ULL;
    const uint64_t splat1 = static_cast<uint64_t>(b1) * 0x0101010101010101ULL;
    const uint64_t splat2 = static_cast<uint64_t>(b2) * 0x0101010101010101ULL;
    const uint64_t splat3 = static_cast<uint64_t>(b3) * 0x0101010101010101ULL;
    uint32_t alpha_mask = 0u;
    if constexpr (CaseInsensitive) {
        if (b0 >= static_cast<uint8_t>('a') && b0 <= static_cast<uint8_t>('z')) alpha_mask |= 1u;
        if (m >= 2u && b1 >= static_cast<uint8_t>('a') && b1 <= static_cast<uint8_t>('z')) {
            alpha_mask |= 2u;
        }
        if (m >= 3u && b2 >= static_cast<uint8_t>('a') && b2 <= static_cast<uint8_t>('z')) {
            alpha_mask |= 4u;
        }
        if (m >= 4u && b3 >= static_cast<uint8_t>('a') && b3 <= static_cast<uint8_t>('z')) {
            alpha_mask |= 8u;
        }
    }

    const uint64_t tile_bytes = (total_bytes > (64ULL << 20u)) ? 65536ULL : 32768ULL;
    const uint64_t num_tiles = (scan_limit + tile_bytes - 1ULL) / tile_bytes;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(char_arr);
    const uint64_t align_off = static_cast<uint64_t>((16u - (base_addr & 15u)) & 15u);
    const uint64_t vec_safe_end =
        (total_bytes >= align_off + 16ULL)
            ? (align_off + ((total_bytes - align_off) & ~15ULL))
            : align_off;
    const uint32_t wave_size = WaveSizeDev();
    const uint32_t lane_id = tid & (wave_size - 1u);

    uint64_t cached_row = ~0ULL;
    uint32_t cached_beg = 0u;
    uint32_t cached_len = 0u;

    for (uint64_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const uint64_t tile_b0 = t * tile_bytes;
        const uint64_t tile_b1 =
            (tile_bytes < scan_limit - tile_b0) ? (tile_b0 + tile_bytes) : scan_limit;

        __syncthreads();
        if (tid == 0u) {
            const uint64_t lo =
                BucketizeRowInRange(offsets, 0ULL, row_count - 1ULL, static_cast<uint32_t>(tile_b0));
            s_ctx.row_lo = (lo == ~0ULL) ? 0ULL : lo;
        } else if (tid == 1u) {
            s_ctx.row_hi = BucketizeRowInRange(offsets, 0ULL, row_count - 1ULL,
                                               static_cast<uint32_t>(tile_b1 - 1ULL));
        }
        __syncthreads();
        if (s_ctx.row_hi == ~0ULL || s_ctx.row_lo > s_ctx.row_hi) continue;

        const uint64_t vec_start = tile_b0 + align_off;
        const uint64_t head_end = (tile_b1 < vec_start) ? tile_b1 : vec_start;
        for (uint64_t pos = tile_b0 + tid; pos < head_end; pos += kBlockThreads) {
            const uint8_t ch0 = CaseInsensitive ? AsciiToLower(char_arr[pos]) : char_arr[pos];
            if (ch0 == b0) {
                FlatSwarVerifyAndMarkHit<CaseInsensitive>(&s_ctx, s_pat, pos, m, bL, cached_row,
                                                          cached_beg, cached_len);
            }
        }

        const uint64_t vec_need_end =
            (tile_b1 > align_off)
                ? (align_off + (((tile_b1 - align_off) + 15ULL) & ~15ULL))
                : align_off;
        const uint64_t vec_stop = (vec_need_end < vec_safe_end) ? vec_need_end : vec_safe_end;
        uint64_t tail_start = head_end;

        if (vec_stop > vec_start) {
            const uint32_t n_vecs = static_cast<uint32_t>((vec_stop - vec_start) >> 4u);
            const uint4 *__restrict__ src_v =
                reinterpret_cast<const uint4 *>(char_arr + vec_start);
            const uint32_t n_iters = (n_vecs + kBlockThreads - 1u) / kBlockThreads;
            uint32_t it = 0u;
#pragma unroll 1
            for (; it + 1u < n_iters; it += 2u) {
                const uint32_t vi0 = it * kBlockThreads + tid;
                const uint32_t vi1 = vi0 + kBlockThreads;
                const bool in0 = (vi0 < n_vecs);
                const bool in1 = (vi1 < n_vecs);
                const uint4 v0 = in0 ? StreamLoadU4(&src_v[vi0]) : uint4{0u, 0u, 0u, 0u};
                const uint4 v1 = in1 ? StreamLoadU4(&src_v[vi1]) : uint4{0u, 0u, 0u, 0u};
                const uint32_t next_x0 = WaveShflDownU32(v0.x, 1);
                const uint32_t next_x1 = WaveShflDownU32(v1.x, 1);
                const bool has_next0 = (lane_id + 1u < wave_size) && (vi0 + 1u < n_vecs);
                const bool has_next1 = (lane_id + 1u < wave_size) && (vi1 + 1u < n_vecs);
                if (in0) {
                    FlatSwarScanVec16<CaseInsensitive>(
                        v0, next_x0, has_next0, vec_start + (static_cast<uint64_t>(vi0) << 4u),
                        tile_b0, tile_b1, &s_ctx, s_pat, m, bL, splat0, splat1, splat2, splat3,
                        alpha_mask, cached_row, cached_beg, cached_len);
                }
                if (in1) {
                    FlatSwarScanVec16<CaseInsensitive>(
                        v1, next_x1, has_next1, vec_start + (static_cast<uint64_t>(vi1) << 4u),
                        tile_b0, tile_b1, &s_ctx, s_pat, m, bL, splat0, splat1, splat2, splat3,
                        alpha_mask, cached_row, cached_beg, cached_len);
                }
            }
            if (it < n_iters) {
                const uint32_t vi0 = it * kBlockThreads + tid;
                const bool in0 = (vi0 < n_vecs);
                const uint4 v0 = in0 ? StreamLoadU4(&src_v[vi0]) : uint4{0u, 0u, 0u, 0u};
                const uint32_t next_x0 = WaveShflDownU32(v0.x, 1);
                const bool has_next0 = (lane_id + 1u < wave_size) && (vi0 + 1u < n_vecs);
                if (in0) {
                    FlatSwarScanVec16<CaseInsensitive>(
                        v0, next_x0, has_next0, vec_start + (static_cast<uint64_t>(vi0) << 4u),
                        tile_b0, tile_b1, &s_ctx, s_pat, m, bL, splat0, splat1, splat2, splat3,
                        alpha_mask, cached_row, cached_beg, cached_len);
                }
            }
            tail_start = (vec_stop > head_end) ? vec_stop : head_end;
        }

        for (uint64_t pos = tail_start + tid; pos < tile_b1; pos += kBlockThreads) {
            const uint8_t ch0 = CaseInsensitive ? AsciiToLower(char_arr[pos]) : char_arr[pos];
            if (ch0 == b0) {
                FlatSwarVerifyAndMarkHit<CaseInsensitive>(&s_ctx, s_pat, pos, m, bL, cached_row,
                                                          cached_beg, cached_len);
            }
        }
    }
}

// Coalesced byte-parallel Head+Tail prefilter + CTA-tiled row offset window fallback
// (used when seg_len > 64 bytes or when wildcard mask is present).
__global__ void ByteParallelHeadTailBucketizeKernel(
    const uint8_t *__restrict__ char_arr, const uint32_t *__restrict__ offsets,
    const uint32_t *__restrict__ lengths, const uint64_t *__restrict__ valid_bits,
    uint64_t row_count, uint64_t byte_cap, const uint8_t *__restrict__ pat,
    const uint8_t *__restrict__ wc, uint32_t seg_off, uint32_t seg_len, uint32_t head_idx,
    uint32_t tail_idx, uint8_t head_byte, uint8_t tail_byte, uint32_t min_row_len,
    uint8_t case_insensitive, uint8_t *__restrict__ dst_match) {
    __shared__ uint8_t s_pat[kSharedPatMaxBytes];
    __shared__ uint8_t s_wc[kSharedPatMaxBytes];
    __shared__ uint64_t s_row_lo;
    __shared__ uint64_t s_row_hi;

    const uint32_t tid = threadIdx.x;
    const bool use_smem = (seg_len <= kSharedPatMaxBytes);
    if (use_smem) {
        if (tid < seg_len) {
            const uint8_t pb = pat[seg_off + tid];
            s_pat[tid] = case_insensitive ? AsciiToLower(pb) : pb;
            s_wc[tid] = (wc != nullptr) ? wc[seg_off + tid] : 0u;
        }
        __syncthreads();
    }

    if (row_count == 0ULL) return;
    const uint64_t logical_bytes = (lengths == nullptr) ? static_cast<uint64_t>(offsets[row_count])
                                                        : byte_cap;
    const uint64_t total_bytes =
        (byte_cap > 0ULL && (lengths != nullptr || byte_cap < logical_bytes)) ? byte_cap
                                                                              : logical_bytes;
    if (total_bytes < static_cast<uint64_t>(seg_len)) return;

    const uint64_t scan_limit = total_bytes - static_cast<uint64_t>(seg_len) + 1ULL;
    const bool has_wc = (wc != nullptr);
    const uint64_t tile_bytes = 32768ULL;
    const uint64_t num_tiles = (scan_limit + tile_bytes - 1ULL) / tile_bytes;

    for (uint64_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const uint64_t tile_b0 = t * tile_bytes;
        const uint64_t tile_b1 =
            (tile_bytes < scan_limit - tile_b0) ? (tile_b0 + tile_bytes) : scan_limit;

        __syncthreads();
        if (tid == 0u) {
            const uint64_t lo =
                BucketizeRowInRange(offsets, 0ULL, row_count - 1ULL, static_cast<uint32_t>(tile_b0));
            s_row_lo = (lo == ~0ULL) ? 0ULL : lo;
        } else if (tid == 1u) {
            s_row_hi = BucketizeRowInRange(offsets, 0ULL, row_count - 1ULL,
                                           static_cast<uint32_t>(tile_b1 - 1ULL));
        }
        __syncthreads();
        if (s_row_hi == ~0ULL || s_row_lo > s_row_hi) continue;

        for (uint64_t pos = tile_b0 + tid; pos < tile_b1; pos += kBlockThreads) {
            const uint8_t hb = case_insensitive ? AsciiToLower(char_arr[pos + head_idx])
                                                : char_arr[pos + head_idx];
            if (hb != head_byte) continue;
            if (head_idx != tail_idx) {
                const uint8_t tb = case_insensitive ? AsciiToLower(char_arr[pos + tail_idx])
                                                    : char_arr[pos + tail_idx];
                if (tb != tail_byte) continue;
            }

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

            const uint64_t row_id =
                BucketizeRowInRange(offsets, s_row_lo, s_row_hi, static_cast<uint32_t>(pos));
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
}

__global__ void StepLikeAllRowsKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                      const uint32_t *lengths, const uint64_t *valid_bits,
                                      uint64_t row_count, const uint8_t *pat, const uint8_t *wc,
                                      DeviceLikeMeta meta, uint8_t *dst_bool) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_size = WaveSizeDev();
    const uint32_t lane = tid & (wave_size - 1u);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool allow_coop = true;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < row_count;
         br += block_stride) {
        const uint64_t r = br + tid;
        uint32_t beg = 0u;
        uint32_t len = 0u;
        bool is_long = false;
        if (r < row_count) {
            if (!tenzza::runtime::prim::BitmaskRowValid(valid_bits, r)) {
                dst_bool[r] = 0u;
            } else {
                LoadRowSpan(offsets, lengths, r, beg, len);
                if (allow_coop && len >= kFlatSwarLongRowThresh) {
                    is_long = true;
                } else {
                    const uint8_t *row_ptr = (len > 0u) ? (char_arr + beg) : nullptr;
                    bool ok = MatchMultiSegmentLikeDev(row_ptr, len, pat, wc, meta);
                    if (meta.negated != 0u) ok = !ok;
                    dst_bool[r] = ok ? 1u : 0u;
                }
            }
        }
        uint64_t long_mask = WaveBallot64(is_long ? 1 : 0);
        while (long_mask != 0ULL) {
            const int owner = __ffsll(static_cast<long long>(long_mask)) - 1;
            long_mask &= (long_mask - 1ULL);
            const uint32_t o_beg = WaveShflU32(beg, owner);
            const uint32_t o_len = WaveShflU32(len, owner);
            const uint64_t o_row = WaveShflU64(r, owner);
            bool ok = WarpCoopMatchMultiSegLikeDev(char_arr + o_beg, o_len, pat, wc, meta, lane,
                                                   wave_size);
            if (static_cast<int>(lane) == owner) {
                if (meta.negated != 0u) ok = !ok;
                dst_bool[o_row] = ok ? 1u : 0u;
            }
        }
    }
}

__global__ void StepLikeCandidateRowsKernel(const uint8_t *char_arr, const uint32_t *offsets,
                                            const uint32_t *lengths, const uint32_t *cand_rows,
                                            uint64_t num_cands, const uint8_t *pat,
                                            const uint8_t *wc, DeviceLikeMeta meta,
                                            uint8_t *dst_bool) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_size = WaveSizeDev();
    const uint32_t lane = tid & (wave_size - 1u);
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    const bool allow_coop = true;

    for (uint64_t br = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; br < num_cands;
         br += block_stride) {
        const uint64_t i = br + tid;
        uint64_t r = 0ULL;
        uint32_t beg = 0u;
        uint32_t len = 0u;
        bool is_long = false;
        if (i < num_cands) {
            r = static_cast<uint64_t>(cand_rows[i]);
            LoadRowSpan(offsets, lengths, r, beg, len);
            if (allow_coop && len >= kFlatSwarLongRowThresh) {
                is_long = true;
            } else {
                const uint8_t *row_ptr = (len > 0u) ? (char_arr + beg) : nullptr;
                if (MatchMultiSegmentLikeDev(row_ptr, len, pat, wc, meta)) {
                    dst_bool[r] = 1u;
                }
            }
        }
        uint64_t long_mask = WaveBallot64(is_long ? 1 : 0);
        while (long_mask != 0ULL) {
            const int owner = __ffsll(static_cast<long long>(long_mask)) - 1;
            long_mask &= (long_mask - 1ULL);
            const uint32_t o_beg = WaveShflU32(beg, owner);
            const uint32_t o_len = WaveShflU32(len, owner);
            const uint64_t o_row = WaveShflU64(r, owner);
            const bool ok = WarpCoopMatchMultiSegLikeDev(char_arr + o_beg, o_len, pat, wc, meta, lane,
                                                         wave_size);
            if (static_cast<int>(lane) == owner && ok) {
                dst_bool[o_row] = 1u;
            }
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

    // O(1) length-only fast path for empty-string predicates (never touches char_arr).
    if (pat_len == 0u) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
            tenzza::runtime::arena_pool::ExecLane::FAST, kScratchAlign, device_id);
        if (!sc || !sc.Ensure(kScratchAlign, kScratchAlign, device_id)) {
            return TENZZA_STRING_ERR_DEVICE_ALLOC;
        }
        hipStream_t stream = sc.stream();
        if (!fence.Wait(stream)) return TENZZA_STRING_ERR_KERNEL_LAUNCH;
        BumpAlloc ba(sc.d_base(), sc.d_cap());
        uint32_t *d_any_null = ba.Alloc<uint32_t>(1u);
        if (!d_any_null) return TENZZA_STRING_ERR_DEVICE_ALLOC;

        const uint8_t neg_flag = (pat->negated != 0u) ? 1u : 0u;
        uint8_t exact_mode = 0u;
        uint8_t eff_neg = neg_flag;
        if (op_kind == TENZZA_STR_OP_EQ || op_kind == TENZZA_STR_OP_LE) {
            exact_mode = 1u;
        } else if (op_kind == TENZZA_STR_OP_NEQ || op_kind == TENZZA_STR_OP_GT) {
            exact_mode = 1u;
            eff_neg = neg_flag ^ 1u;
        } else if (op_kind == TENZZA_STR_OP_LT) {
            exact_mode = 0u;
            eff_neg = neg_flag ^ 1u;
        } else {
            exact_mode = 0u;
        }
        EvalLengthBoundBoolKernel<<<GridBlocksFor(rows), kBlockThreads, 0, stream>>>(
            str_col->d_offs, str_col->d_lens, str_col->d_valid_bits, rows, 0u, exact_mode, eff_neg,
            static_cast<uint8_t *>(dst_out->d_data));
        if (HipFail(hipGetLastError())) return TENZZA_STRING_ERR_KERNEL_LAUNCH;

        const int32_t vrc =
            FinalizeValidBitsAndSync(str_col, dst_out, d_any_null, sc.h_meta(), stream);
        if (vrc != TENZZA_STRING_OK) return vrc;
        dst_out->row_count = rows;
        dst_out->byte_count = rows;
        return TENZZA_STRING_OK;
    }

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
            if (seg_len <= kFlatSwarMaxNeedle && d_wc == nullptr) {
                const uint64_t tile_b = (scan_bytes > (64ULL << 20u)) ? 65536ULL : 32768ULL;
                const uint64_t num_tiles = (scan_positions + tile_b - 1ULL) / tile_b;
                const uint32_t swar_grid = static_cast<uint32_t>(
                    num_tiles > 2048ULL ? 2048ULL : (num_tiles == 0ULL ? 1ULL : num_tiles));
                if (ci != 0u) {
                    FlatSwarContainsKernel<true><<<swar_grid, kBlockThreads, 0, stream>>>(
                        static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs,
                        str_col->d_lens, str_col->d_valid_bits, rows, scan_bytes, d_pat, seg_off,
                        seg_len, seg_len, dst_bool);
                } else {
                    FlatSwarContainsKernel<false><<<swar_grid, kBlockThreads, 0, stream>>>(
                        static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs,
                        str_col->d_lens, str_col->d_valid_bits, rows, scan_bytes, d_pat, seg_off,
                        seg_len, seg_len, dst_bool);
                }
            } else {
                const uint64_t num_tiles = (scan_positions + 32767ULL) / 32768ULL;
                const uint32_t ht_grid = static_cast<uint32_t>(
                    num_tiles > 2048ULL ? 2048ULL : (num_tiles == 0ULL ? 1ULL : num_tiles));
                ByteParallelHeadTailBucketizeKernel<<<ht_grid, kBlockThreads, 0, stream>>>(
                    static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
                    str_col->d_valid_bits, rows, scan_bytes, d_pat, d_wc, seg_off, seg_len,
                    head_idx, tail_idx, head_byte, tail_byte, seg_len, ci, dst_bool);
            }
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
            if (seg_len <= kFlatSwarMaxNeedle && d_wc == nullptr) {
                const uint64_t tile_b = (scan_bytes > (64ULL << 20u)) ? 65536ULL : 32768ULL;
                const uint64_t num_tiles = (scan_positions + tile_b - 1ULL) / tile_b;
                const uint32_t swar_grid = static_cast<uint32_t>(
                    num_tiles > 2048ULL ? 2048ULL : (num_tiles == 0ULL ? 1ULL : num_tiles));
                if (meta.case_insensitive != 0u) {
                    FlatSwarContainsKernel<true><<<swar_grid, kBlockThreads, 0, stream>>>(
                        static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs,
                        str_col->d_lens, str_col->d_valid_bits, rows, scan_bytes, d_pat,
                        meta.seg_offsets[best_seg], seg_len, meta.min_total_len, d_cand_flags);
                } else {
                    FlatSwarContainsKernel<false><<<swar_grid, kBlockThreads, 0, stream>>>(
                        static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs,
                        str_col->d_lens, str_col->d_valid_bits, rows, scan_bytes, d_pat,
                        meta.seg_offsets[best_seg], seg_len, meta.min_total_len, d_cand_flags);
                }
            } else {
                const uint64_t num_tiles = (scan_positions + 32767ULL) / 32768ULL;
                const uint32_t ht_grid = static_cast<uint32_t>(
                    num_tiles > 2048ULL ? 2048ULL : (num_tiles == 0ULL ? 1ULL : num_tiles));
                ByteParallelHeadTailBucketizeKernel<<<ht_grid, kBlockThreads, 0, stream>>>(
                    static_cast<const uint8_t *>(str_col->d_data), str_col->d_offs, str_col->d_lens,
                    str_col->d_valid_bits, rows, scan_bytes, d_pat, d_wc,
                    meta.seg_offsets[best_seg], seg_len, meta.seg_head_idx[best_seg],
                    meta.seg_tail_idx[best_seg], meta.seg_head_byte[best_seg],
                    meta.seg_tail_byte[best_seg], meta.min_total_len, meta.case_insensitive,
                    d_cand_flags);
            }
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
