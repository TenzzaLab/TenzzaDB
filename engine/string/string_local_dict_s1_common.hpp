// SPDX-License-Identifier: Apache-2.0
// Shared constants, SMEM structures, and portable hashing/atomic/min-max device
// helpers for S1 LocalDict zero-copy slice grouped aggregation.
#pragma once

#include "string/string_compressed_common.hpp"

namespace tenzza::string::s1 {

constexpr uint64_t kEmptySliceDesc = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kEmptyStringDesc = 0ULL;
constexpr uint64_t kSliceOffMask = (1ULL << 40u) - 1ULL;
constexpr uint32_t kMaxSliceLen = 0xFFFFFEu;

__device__ __forceinline__ uint32_t ReadOnlyLoadU32(const uint32_t *ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t VolatileLoadU32(const uint32_t *ptr) {
    return *reinterpret_cast<const volatile uint32_t *>(ptr);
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

// Branchless 32-bit funnel-shift SMEM slice hash, 100% bit-exact with HashBytes64
// (requires s_bytes alignas(16) with >= 16 B padding past off + len).
__device__ __forceinline__ uint64_t HashSmemBytes64Exact(const uint8_t *s_bytes, uint32_t off,
                                                         uint32_t len) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ULL);
    if (len == 0u) return Mix64Dev(h);
    const uint32_t *s32 = reinterpret_cast<const uint32_t *>(s_bytes);
    uint32_t widx = off >> 2u;
    const uint32_t sh = (off & 3u) << 3u;
    uint32_t n64 = len >> 3u;
    if (n64 > 0u) {
        uint32_t cur = s32[widx];
#pragma unroll 1
        while (n64-- > 0u) {
            const uint32_t mid = s32[widx + 1u];
            const uint32_t nxt = s32[widx + 2u];
            widx += 2u;
            const uint32_t lo32 = FunnelShiftR32(cur, mid, sh);
            const uint32_t hi32 = FunnelShiftR32(mid, nxt, sh);
            cur = nxt;
            const uint64_t w = static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(hi32) << 32u);
            h ^= w * 0x9E3779B97F4A7C15ULL;
            h = (h << 31u) | (h >> 33u);
            h *= 0x94D049BB133111EBULL;
        }
    }
    const uint32_t rem = len & 7u;
    if (rem > 0u) {
        uint64_t tail = 0ULL;
        uint32_t pos = len & ~7u;
        uint32_t tsh = 0u;
        if (rem >= 4u) {
            tail = static_cast<uint64_t>(FunnelShiftR32(s32[widx], s32[widx + 1u], sh));
            pos += 4u;
            tsh = 32u;
        }
#pragma unroll 1
        while (pos < len) {
            tail |= static_cast<uint64_t>(s_bytes[off + pos]) << tsh;
            ++pos;
            tsh += 8u;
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

constexpr uint64_t kCmsMinGroupCount = 4ULL;
constexpr uint64_t kCmsMinActiveEntries = 262144ULL;
constexpr uint64_t kCmsCacheMaxEntries = 67108864ULL;
constexpr uint32_t kCmsMaxThresh = 4096u;
constexpr uint32_t kCmsCompactHtCap = 262144u;
constexpr uint32_t kCmsSmemTileBytes = 22528u;
constexpr uint32_t kCmsSmemSlots = 128u;
constexpr uint32_t kCmsSmemMask = kCmsSmemSlots - 1u;
constexpr uint32_t kCmsEmpty32 = 0xFFFFFFFFu;
constexpr uint32_t kCmsSpanMaxRelOff = 0xFFFEu;
constexpr uint32_t kCmsSpanMaxLen = 0xFFFFu;
constexpr uint32_t kCmsSpanUnsupported = 0xFFFFFFFCu;
constexpr uint32_t kCmsSpanNull = 0xFFFFFFFDu;
constexpr uint32_t kCmsSpanSkip = 0xFFFFFFFEu;
constexpr uint32_t kCmsSpanRecompute = 0xFFFFFFFFu;

struct AggSmemEmpty { uint32_t _unused; };
template <uint32_t Slots>
struct AggSmemSumT { uint64_t sum[Slots]; };
using AggSmemSum = AggSmemSumT<kAggSmemCombSlots>;
struct AggSmemMinMax {
    uint64_t src[kAggSmemCombSlots];
    uint64_t pref0[kAggSmemCombSlots];
    uint64_t pref1[kAggSmemCombSlots];
    uint8_t dirty[kAggSmemCombSlots];
};

// ---------------------------------------------------------------------------
// Cross-TU CMS Pass-1 & Cached Pass-2 Launchers (string_local_dict_s1_cms.hip)
// ---------------------------------------------------------------------------

int32_t LaunchLocalDictSliceCmsPass1Async(
    bool use_cms_cache, uint32_t cms_grid, const NativeS1View &nv, const SegTile *d_agg_tiles,
    uint32_t num_tiles, int32_t xform_op_kind, const SliceParamsDev &sp_desc,
    uint8_t filter_neq_empty, const uint8_t *d_epred, uint32_t cms_buckets, uint32_t cms_mask,
    uint32_t cms_thresh, uint32_t *d_cms, uint64_t *d_entry_h64, uint32_t *d_entry_span,
    hipStream_t stream);

void LaunchLocalDictSliceAggFromCmsCacheAsync(
    int sum_len_mode, bool want_min, bool want_max, uint32_t cms_grid, const NativeS1View &nv,
    const SegTile *d_agg_tiles, uint32_t num_tiles, int32_t xform_op_kind,
    const SliceParamsDev &sp_desc, uint8_t filter_neq_empty, const uint8_t *d_epred,
    uint64_t extra_all_null_rows, uint32_t ht_cap, uint64_t *d_ht_slice, uint64_t *d_ht_counts,
    uint64_t *d_ht_sum_len, uint64_t *d_ht_min_src, uint64_t *d_ht_min_pref,
    uint64_t *d_ht_max_src, uint64_t *d_ht_max_pref, uint32_t *d_overflow,
    const uint32_t *d_cms, uint32_t cms_mask, uint32_t cms_thresh, const uint64_t *d_entry_h64,
    const uint32_t *d_entry_span, hipStream_t stream);

} // namespace tenzza::string::s1
