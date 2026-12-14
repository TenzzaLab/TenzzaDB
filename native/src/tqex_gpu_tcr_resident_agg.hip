// SPDX-License-Identifier: Apache-2.0
// Zero-Materialization Fused Resident LOCAL_DICT GPU Grouped Aggregations.
//   - Fused in-register LOCAL_DICT filter evaluation (zero per-row mask materialization)
//   - Low-card LOCAL_DICT GROUP BY key, COUNT(*) [, COUNT(DISTINCT dict_val)] using single-word
//     deadlock-free atomicCAS over precomputed d_dict_full_hash + exact resident dict byte equality
//   - Low-card LOCAL_DICT GROUP BY key, hour(to_timestamp(i64 / div_scale)), COUNT(*) in smem
//   - High-card LOCAL_DICT GROUP BY key, MIN/MAX/COUNT(i64) with zero input string materialization
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe, zero LibTorch).
#include "tqex_gpu_column_store_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" int32_t tqex_tcr_device_alloc_v1(uint64_t bytes, void **d_ptr_out, int32_t device_id);
extern "C" int32_t tqex_tcr_device_free_v1(void *d_ptr, int32_t device_id);

namespace tqex_gpu_store_internal {

namespace {

constexpr int32_t kResFiltEq = 0;
constexpr int32_t kResFiltNe = 1;
constexpr int32_t kResFiltLt = 2;
constexpr int32_t kResFiltLe = 3;
constexpr int32_t kResFiltGt = 4;
constexpr int32_t kResFiltGe = 5;
constexpr int32_t kResFiltIn = 6;
constexpr int32_t kResFiltIsNull = 7;
constexpr int32_t kResFiltIsNotNull = 8;

constexpr uint32_t kMaxFusedDictFilters = 6u;
constexpr uint32_t kResAggTileRows = 4096u;
constexpr uint64_t kEmptyDistinctHash64 = 0x517CC1B727220A95ULL;
constexpr uint32_t kAggBitMin = 1u;
constexpr uint32_t kAggBitMax = 2u;
constexpr uint32_t kAggBitCountStar = 4u;
constexpr uint32_t kAggBitCountVal = 8u;

struct PooledGpuBuf {
    void *ptr = nullptr;
    int32_t dev_id = 0;
    bool from_tcr_pool = false;
    PooledGpuBuf() = default;
    PooledGpuBuf(const PooledGpuBuf &) = delete;
    PooledGpuBuf &operator=(const PooledGpuBuf &) = delete;
    PooledGpuBuf(PooledGpuBuf &&o) noexcept
        : ptr(o.ptr), dev_id(o.dev_id), from_tcr_pool(o.from_tcr_pool) {
        o.ptr = nullptr;
        o.from_tcr_pool = false;
    }
    PooledGpuBuf &operator=(PooledGpuBuf &&o) noexcept {
        if (this != &o) {
            Reset();
            ptr = o.ptr;
            dev_id = o.dev_id;
            from_tcr_pool = o.from_tcr_pool;
            o.ptr = nullptr;
            o.from_tcr_pool = false;
        }
        return *this;
    }
    ~PooledGpuBuf() { Reset(); }
    void Reset() {
        if (!ptr) return;
        if (from_tcr_pool) {
            (void)tqex_tcr_device_free_v1(ptr, dev_id);
        } else {
            (void)hipFree(ptr);
        }
        ptr = nullptr;
        from_tcr_pool = false;
    }
    bool Alloc(size_t bytes, int32_t device_id = 0) {
        Reset();
        dev_id = (device_id >= 0) ? device_id : 0;
        const size_t req = std::max<size_t>(bytes, 16u);
        if (tqex_tcr_device_alloc_v1(static_cast<uint64_t>(req), &ptr, dev_id) == 0 &&
            ptr != nullptr) {
            from_tcr_pool = true;
            return true;
        }
        ptr = nullptr;
        from_tcr_pool = false;
        return StoreAllocWithEvict(&ptr, req);
    }
    void *ReleaseOwnership() {
        void *p = ptr;
        ptr = nullptr;
        from_tcr_pool = false;
        return p;
    }
    template <class T>
    T *As() const {
        return reinterpret_cast<T *>(ptr);
    }
};

struct RgRowTile {
    uint32_t seg_idx;
    uint32_t row_off;
    uint32_t row_cnt;
    uint32_t _pad;
};

struct FusedDictFilterDev {
    uint32_t num_filters;
    const VarcharNativeSegDesc *segs[kMaxFusedDictFilters];
    const uint8_t *packed[kMaxFusedDictFilters];
    const uint64_t *valid_bits[kMaxFusedDictFilters];
    const uint8_t *match[kMaxFusedDictFilters];
};

__device__ __forceinline__ uint64_t MixHash64Dev(uint64_t x) {
    x ^= x >> 33u;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33u;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33u;
    return x;
}

__device__ __forceinline__ int CompareBytesDev(const uint8_t *a, uint32_t alen, const uint8_t *b,
                                               uint32_t blen) {
    const uint32_t m = (alen < blen) ? alen : blen;
    for (uint32_t i = 0u; i < m; ++i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    if (alen != blen) return (alen < blen) ? -1 : 1;
    return 0;
}

__device__ __forceinline__ void ReadLocalDictEntrySpanDev(
    const VarcharNativeSegDesc &seg, const uint32_t *d_idx, const uint8_t *d_bytes, uint32_t code,
    const uint8_t *&out_ptr, uint32_t &out_len) {
    if (code == 0u || code >= seg.num_entries || code == seg.empty_code) {
        out_ptr = nullptr;
        out_len = 0u;
        return;
    }
    const uint32_t end_off = d_idx[seg.idx_off + code];
    const uint32_t prev_off = d_idx[seg.idx_off + code - 1u];
    const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
    if (len == 0u || end_off > seg.bytes_len) {
        out_ptr = nullptr;
        out_len = 0u;
        return;
    }
    out_ptr = d_bytes + seg.bytes_off + (seg.bytes_len - end_off);
    out_len = len;
}

__device__ __forceinline__ uint64_t ReadOrComputeDictHash64Dev(
    const VarcharNativeSegDesc &seg, const uint32_t *d_idx, const uint8_t *d_bytes,
    const uint64_t *d_dict_hash, uint32_t code) {
    if (code == seg.empty_code) return kEmptyDistinctHash64;
    if (d_dict_hash) {
        const uint64_t h = d_dict_hash[seg.weights_off + code];
        return (h != 0ULL) ? h : kEmptyDistinctHash64;
    }
    const uint8_t *p = nullptr;
    uint32_t len = 0u;
    ReadLocalDictEntrySpanDev(seg, d_idx, d_bytes, code, p, len);
    if (!p || len == 0u) return kEmptyDistinctHash64;
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    h = MixHash64Dev(h ^ static_cast<uint64_t>(len));
    return (h != 0ULL) ? h : kEmptyDistinctHash64;
}

__device__ __forceinline__ bool VNativeDictEntryEqualsDev(
    const VarcharNativeSegDesc *segs, const uint32_t *d_idx, const uint8_t *d_bytes,
    uint32_t seg_a, uint32_t code_a, uint32_t seg_b, uint32_t code_b) {
    if (seg_a == seg_b && code_a == code_b) return true;
    const uint8_t *pa = nullptr;
    const uint8_t *pb = nullptr;
    uint32_t la = 0u, lb = 0u;
    ReadLocalDictEntrySpanDev(segs[seg_a], d_idx, d_bytes, code_a, pa, la);
    ReadLocalDictEntrySpanDev(segs[seg_b], d_idx, d_bytes, code_b, pb, lb);
    if (la != lb) return false;
    if (la == 0u) return true;
    // Fast 4-byte comparison when aligned, byte fallback otherwise.
    uint32_t i = 0u;
    while (i + 4u <= la) {
        uint32_t wa = static_cast<uint32_t>(pa[i]) | (static_cast<uint32_t>(pa[i + 1u]) << 8u) |
                      (static_cast<uint32_t>(pa[i + 2u]) << 16u) |
                      (static_cast<uint32_t>(pa[i + 3u]) << 24u);
        uint32_t wb = static_cast<uint32_t>(pb[i]) | (static_cast<uint32_t>(pb[i + 1u]) << 8u) |
                      (static_cast<uint32_t>(pb[i + 2u]) << 16u) |
                      (static_cast<uint32_t>(pb[i + 3u]) << 24u);
        if (wa != wb) return false;
        i += 4u;
    }
    while (i < la) {
        if (pa[i] != pb[i]) return false;
        ++i;
    }
    return true;
}

__device__ __forceinline__ uint32_t ReadLocalCodeDev(const VarcharNativeSegDesc &sg,
                                                     const uint8_t *d_packed,
                                                     const uint64_t *d_valid_bits,
                                                     uint32_t local_row) {
    if (sg.valid_kind == TQEX_VALID_ALL_NULL) return 0u;
    if (sg.valid_kind == TQEX_VALID_BITMASK && d_valid_bits) {
        const uint64_t *vwords = d_valid_bits + (sg.valid_off >> 3u);
        if (((vwords[local_row >> 6u] >> (local_row & 63u)) & 1ULL) == 0ULL) return 0u;
    }
    if (sg.bit_width == 0u) return 0u;
    if (sg.bit_width == 32u) {
        return reinterpret_cast<const uint32_t *>(d_packed + sg.packed_off)[local_row];
    }
    return UnpackBitpackedU32(d_packed + sg.packed_off, local_row, sg.bit_width);
}

__device__ __forceinline__ bool RowPassesFusedFiltersDev(const FusedDictFilterDev &flt,
                                                         uint32_t seg_idx, uint32_t local_row) {
#pragma unroll
    for (uint32_t f = 0u; f < kMaxFusedDictFilters; ++f) {
        if (f >= flt.num_filters) break;
        const VarcharNativeSegDesc &sg = flt.segs[f][seg_idx];
        const uint32_t code =
            ReadLocalCodeDev(sg, flt.packed[f], flt.valid_bits[f], local_row);
        if (code >= sg.num_entries || flt.match[f][sg.weights_off + code] == 0u) return false;
    }
    return true;
}

__device__ __forceinline__ void AtomicMinI64Dev(int64_t *addr, int64_t val) {
    unsigned long long *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_u = *uaddr;
    for (;;) {
        const int64_t old_i = static_cast<int64_t>(old_u);
        if (old_i <= val) return;
        const unsigned long long prev =
            atomicCAS(uaddr, old_u, static_cast<unsigned long long>(val));
        if (prev == old_u) return;
        old_u = prev;
    }
}

__device__ __forceinline__ void AtomicMaxI64Dev(int64_t *addr, int64_t val) {
    unsigned long long *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old_u = *uaddr;
    for (;;) {
        const int64_t old_i = static_cast<int64_t>(old_u);
        if (old_i >= val) return;
        const unsigned long long prev =
            atomicCAS(uaddr, old_u, static_cast<unsigned long long>(val));
        if (prev == old_u) return;
        old_u = prev;
    }
}

__device__ __forceinline__ void CopyBytesFastDev(uint8_t *dst, const uint8_t *src, uint32_t len) {
    uint32_t i = 0u;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u) {
        const uint32_t words = len >> 2u;
        const uint32_t *s32 = reinterpret_cast<const uint32_t *>(src);
        uint32_t *d32 = reinterpret_cast<uint32_t *>(dst);
        for (uint32_t w = 0u; w < words; ++w) d32[w] = s32[w];
        i = words << 2u;
    }
    for (; i < len; ++i) dst[i] = src[i];
}

__global__ void EvalDictFilterEntriesKernel(const VarcharNativeSegDesc *__restrict__ segs,
                                            const uint32_t *__restrict__ d_idx,
                                            const uint8_t *__restrict__ d_bytes, uint32_t num_segs,
                                            int32_t op, const uint8_t *__restrict__ lit_bytes,
                                            const uint32_t *__restrict__ lit_offs,
                                            uint32_t num_lits, uint8_t *__restrict__ d_match) {
    const uint32_t s = blockIdx.x;
    if (s >= num_segs) return;
    const VarcharNativeSegDesc seg = segs[s];
    for (uint32_t c = threadIdx.x; c < seg.num_entries; c += blockDim.x) {
        uint8_t ok = 0u;
        if (c == 0u) {
            ok = (op == kResFiltIsNull) ? 1u : 0u;
        } else if (op == kResFiltIsNull) {
            ok = 0u;
        } else if (op == kResFiltIsNotNull) {
            ok = 1u;
        } else {
            const uint8_t *p = nullptr;
            uint32_t len = 0u;
            ReadLocalDictEntrySpanDev(seg, d_idx, d_bytes, c, p, len);
            if (op == kResFiltIn) {
                for (uint32_t k = 0u; k < num_lits; ++k) {
                    const uint32_t lo = lit_offs[k];
                    const uint32_t ll = lit_offs[k + 1u] - lo;
                    if (len == ll && (len == 0u || CompareBytesDev(p, len, lit_bytes + lo, ll) == 0)) {
                        ok = 1u;
                        break;
                    }
                }
            } else if (num_lits > 0u) {
                const uint32_t lo = lit_offs[0];
                const uint32_t ll = lit_offs[1] - lo;
                const int cmp = CompareBytesDev(p, len, lit_bytes + lo, ll);
                if (op == kResFiltEq) ok = (cmp == 0) ? 1u : 0u;
                else if (op == kResFiltNe) ok = (cmp != 0) ? 1u : 0u;
                else if (op == kResFiltLt) ok = (cmp < 0) ? 1u : 0u;
                else if (op == kResFiltLe) ok = (cmp <= 0) ? 1u : 0u;
                else if (op == kResFiltGt) ok = (cmp > 0) ? 1u : 0u;
                else if (op == kResFiltGe) ok = (cmp >= 0) ? 1u : 0u;
            }
        }
        d_match[seg.weights_off + c] = ok;
    }
}

// ============================================================================
// Kernel 1: Fused Filter + Low-Card Dict GROUP BY + COUNT(*) + Exact COUNT(DISTINCT)
// ============================================================================

__global__ void FusedFilterDictCountDistinctKernel(
    FusedDictFilterDev flt, const VarcharNativeSegDesc *__restrict__ key_segs,
    const uint8_t *__restrict__ key_packed, const uint64_t *__restrict__ key_valid_bits,
    const uint16_t *__restrict__ d_key_gid, uint32_t num_groups, int32_t has_distinct,
    const VarcharNativeSegDesc *__restrict__ val_segs, const uint8_t *__restrict__ val_packed,
    const uint64_t *__restrict__ val_valid_bits, const uint32_t *__restrict__ val_idx,
    const uint8_t *__restrict__ val_bytes, const uint64_t *__restrict__ val_dict_hash,
    const RgRowTile *__restrict__ tiles, uint32_t num_tiles,
    unsigned long long *__restrict__ d_ht_ref, uint64_t ht_mask,
    unsigned long long *__restrict__ d_group_cnt, unsigned long long *__restrict__ d_group_dist,
    uint32_t *__restrict__ d_overflow) {
    extern __shared__ unsigned long long s_mem[];
    const bool use_smem = (num_groups <= 256u);
    unsigned long long *s_cnt = s_mem;
    unsigned long long *s_dist = s_mem + num_groups;
    if (use_smem) {
        for (uint32_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
            s_cnt[g] = 0ULL;
            if (has_distinct) s_dist[g] = 0ULL;
        }
        __syncthreads();
    }

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const RgRowTile tile = tiles[t];
        const uint32_t seg_idx = tile.seg_idx;
        const VarcharNativeSegDesc kseg = key_segs[seg_idx];
        const VarcharNativeSegDesc vseg = has_distinct ? val_segs[seg_idx] : kseg;
        const uint32_t r_end = tile.row_off + tile.row_cnt;

        for (uint32_t r = tile.row_off + threadIdx.x; r < r_end; r += blockDim.x) {
            if (!RowPassesFusedFiltersDev(flt, seg_idx, r)) continue;
            const uint32_t kcode = ReadLocalCodeDev(kseg, key_packed, key_valid_bits, r);
            if (kcode >= kseg.num_entries) continue;
            const uint16_t gid = d_key_gid[kseg.weights_off + kcode];
            if (gid == 0xFFFFu) continue;

            if (use_smem) {
                atomicAdd(&s_cnt[gid], 1ULL);
            } else {
                atomicAdd(&d_group_cnt[gid], 1ULL);
            }

            if (has_distinct) {
                const uint32_t vcode = ReadLocalCodeDev(vseg, val_packed, val_valid_bits, r);
                if (vcode == 0u || vcode >= vseg.num_entries) continue; // SQL NULL ignored
                const uint64_t h64 =
                    ReadOrComputeDictHash64Dev(vseg, val_idx, val_bytes, val_dict_hash, vcode);

                const unsigned long long my_ref =
                    (static_cast<unsigned long long>(gid) << 44u) |
                    (static_cast<unsigned long long>(seg_idx) << 24u) |
                    static_cast<unsigned long long>(vcode);
                uint64_t slot =
                    MixHash64Dev(h64 ^ (static_cast<uint64_t>(gid + 1u) * 0x9E3779B97F4A7C15ULL)) &
                    ht_mask;

                bool inserted = false;
                bool matched = false;
                for (uint32_t probe = 0u; probe < 1024u; ++probe) {
                    // Read-first fast check avoids unnecessary atomic write contention on repeats.
                    unsigned long long cur = d_ht_ref[slot];
                    if (cur == 0ULL) {
                        cur = atomicCAS(&d_ht_ref[slot], 0ULL, my_ref);
                        if (cur == 0ULL) {
                            inserted = true;
                            matched = true;
                            break;
                        }
                    }
                    if (cur == my_ref) {
                        matched = true;
                        break;
                    }
                    if (static_cast<uint32_t>(cur >> 44u) == static_cast<uint32_t>(gid)) {
                        const uint32_t p_seg = static_cast<uint32_t>((cur >> 24u) & 0xFFFFFu);
                        const uint32_t p_code = static_cast<uint32_t>(cur & 0xFFFFFFu);
                        const VarcharNativeSegDesc &pseg = val_segs[p_seg];
                        const uint64_t p_h64 = ReadOrComputeDictHash64Dev(
                            pseg, val_idx, val_bytes, val_dict_hash, p_code);
                        if (p_h64 == h64 &&
                            VNativeDictEntryEqualsDev(val_segs, val_idx, val_bytes, p_seg, p_code,
                                                      seg_idx, vcode)) {
                            matched = true;
                            break;
                        }
                    }
                    slot = (slot + 1ULL) & ht_mask;
                }
                if (!matched) {
                    atomicExch(d_overflow, 1u);
                } else if (inserted) {
                    if (use_smem) {
                        atomicAdd(&s_dist[gid], 1ULL);
                    } else {
                        atomicAdd(&d_group_dist[gid], 1ULL);
                    }
                }
            }
        }
    }

    if (use_smem) {
        __syncthreads();
        for (uint32_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
            if (s_cnt[g] != 0ULL) atomicAdd(&d_group_cnt[g], s_cnt[g]);
            if (has_distinct && s_dist[g] != 0ULL) atomicAdd(&d_group_dist[g], s_dist[g]);
        }
    }
}

// Two-stage local-dictionary deduplication for low-card GROUP BY (<= 32 groups) + COUNT(DISTINCT):
// Stage 1: L2-resident bitmask marking per local dict entry (zero random hash probes or string
//          comparisons during the full-row scan; also computes exact per-group COUNT(*)).
__global__ void MarkDistinctLocalEntriesKernel(
    FusedDictFilterDev flt, const VarcharNativeSegDesc *__restrict__ key_segs,
    const uint8_t *__restrict__ key_packed, const uint64_t *__restrict__ key_valid_bits,
    const uint16_t *__restrict__ d_key_gid, uint32_t num_groups,
    const VarcharNativeSegDesc *__restrict__ val_segs, const uint8_t *__restrict__ val_packed,
    const uint64_t *__restrict__ val_valid_bits, const RgRowTile *__restrict__ tiles,
    uint32_t num_tiles, uint32_t *__restrict__ d_entry_gmask,
    unsigned long long *__restrict__ d_group_cnt) {
    extern __shared__ unsigned long long s_cnt[];
    for (uint32_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
        s_cnt[g] = 0ULL;
    }
    __syncthreads();

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const RgRowTile tile = tiles[t];
        const uint32_t seg_idx = tile.seg_idx;
        const VarcharNativeSegDesc kseg = key_segs[seg_idx];
        const VarcharNativeSegDesc vseg = val_segs[seg_idx];
        const uint32_t r_end = tile.row_off + tile.row_cnt;
        const uint64_t vbase = vseg.weights_off;

        for (uint32_t r = tile.row_off + threadIdx.x; r < r_end; r += blockDim.x) {
            if (!RowPassesFusedFiltersDev(flt, seg_idx, r)) continue;
            const uint32_t kcode = ReadLocalCodeDev(kseg, key_packed, key_valid_bits, r);
            if (kcode >= kseg.num_entries) continue;
            const uint16_t gid = d_key_gid[kseg.weights_off + kcode];
            if (gid == 0xFFFFu) continue;
            atomicAdd(&s_cnt[gid], 1ULL);

            const uint32_t vcode = ReadLocalCodeDev(vseg, val_packed, val_valid_bits, r);
            if (vcode == 0u || vcode >= vseg.num_entries) continue;
            const uint32_t bit = 1u << static_cast<uint32_t>(gid);
            uint32_t *addr = d_entry_gmask + (vbase + vcode);
            if ((*addr & bit) == 0u) {
                atomicOr(addr, bit);
            }
        }
    }

    __syncthreads();
    for (uint32_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
        if (s_cnt[g] != 0ULL) atomicAdd(&d_group_cnt[g], s_cnt[g]);
    }
}

// Stage 2: Insert only marked unique (gid, seg_idx, vcode) local dict entries into the global
//          deadlock-free single-word atomicCAS hash table (cuts random DRAM probes by 2x-5x).
__global__ void InsertMarkedLocalEntriesDistinctKernel(
    const VarcharNativeSegDesc *__restrict__ val_segs, uint32_t num_segs,
    const uint32_t *__restrict__ val_idx, const uint8_t *__restrict__ val_bytes,
    const uint64_t *__restrict__ val_dict_hash, const uint32_t *__restrict__ d_entry_gmask,
    uint32_t num_groups, unsigned long long *__restrict__ d_ht_ref, uint64_t ht_mask,
    unsigned long long *__restrict__ d_group_dist, uint32_t *__restrict__ d_overflow) {
    extern __shared__ unsigned long long s_dist[];
    for (uint32_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
        s_dist[g] = 0ULL;
    }
    __syncthreads();

    for (uint32_t seg_idx = blockIdx.x; seg_idx < num_segs; seg_idx += gridDim.x) {
        const VarcharNativeSegDesc vseg = val_segs[seg_idx];
        const uint64_t vbase = vseg.weights_off;
        for (uint32_t vcode = 1u + threadIdx.x; vcode < vseg.num_entries; vcode += blockDim.x) {
            uint32_t mask = d_entry_gmask[vbase + vcode];
            if (mask == 0u) continue;
            const uint64_t h64 =
                ReadOrComputeDictHash64Dev(vseg, val_idx, val_bytes, val_dict_hash, vcode);

            while (mask != 0u) {
                const uint32_t gid = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                mask &= (mask - 1u);

                const unsigned long long my_ref =
                    (static_cast<unsigned long long>(gid) << 44u) |
                    (static_cast<unsigned long long>(seg_idx) << 24u) |
                    static_cast<unsigned long long>(vcode);
                uint64_t slot =
                    MixHash64Dev(h64 ^ (static_cast<uint64_t>(gid + 1u) * 0x9E3779B97F4A7C15ULL)) &
                    ht_mask;

                bool inserted = false;
                bool matched = false;
                for (uint32_t probe = 0u; probe < 1024u; ++probe) {
                    unsigned long long cur = d_ht_ref[slot];
                    if (cur == 0ULL) {
                        cur = atomicCAS(&d_ht_ref[slot], 0ULL, my_ref);
                        if (cur == 0ULL) {
                            inserted = true;
                            matched = true;
                            break;
                        }
                    }
                    if (cur == my_ref) {
                        matched = true;
                        break;
                    }
                    if (static_cast<uint32_t>(cur >> 44u) == gid) {
                        const uint32_t p_seg = static_cast<uint32_t>((cur >> 24u) & 0xFFFFFu);
                        const uint32_t p_code = static_cast<uint32_t>(cur & 0xFFFFFFu);
                        const VarcharNativeSegDesc &pseg = val_segs[p_seg];
                        const uint64_t p_h64 = ReadOrComputeDictHash64Dev(
                            pseg, val_idx, val_bytes, val_dict_hash, p_code);
                        if (p_h64 == h64 &&
                            VNativeDictEntryEqualsDev(val_segs, val_idx, val_bytes, p_seg, p_code,
                                                      seg_idx, vcode)) {
                            matched = true;
                            break;
                        }
                    }
                    slot = (slot + 1ULL) & ht_mask;
                }
                if (!matched) {
                    atomicExch(d_overflow, 1u);
                } else if (inserted) {
                    atomicAdd(&s_dist[gid], 1ULL);
                }
            }
        }
    }

    __syncthreads();
    for (uint32_t g = threadIdx.x; g < num_groups; g += blockDim.x) {
        if (s_dist[g] != 0ULL) atomicAdd(&d_group_dist[g], s_dist[g]);
    }
}

// ============================================================================
// Kernel 2: Fused Filter + Low-Card Dict + Derived Hour Histogram COUNT(*)
// ============================================================================

__global__ void FusedFilterDictHourCountKernel(
    FusedDictFilterDev flt, const VarcharNativeSegDesc *__restrict__ key_segs,
    const uint8_t *__restrict__ key_packed, const uint64_t *__restrict__ key_valid_bits,
    const uint16_t *__restrict__ d_key_gid, uint32_t num_groups,
    const int64_t *__restrict__ d_ts_vals, const uint8_t *__restrict__ d_ts_valid,
    double div_scale, int64_t offset_us, const RgRowTile *__restrict__ tiles, uint32_t num_tiles,
    unsigned long long *__restrict__ d_global_hist, uint32_t *__restrict__ d_fail_closed) {
    extern __shared__ unsigned long long s_hist[];
    const uint32_t total_bins = num_groups * 25u;
    for (uint32_t b = threadIdx.x; b < total_bins; b += blockDim.x) {
        s_hist[b] = 0ULL;
    }
    __syncthreads();

    constexpr int64_t kMicrosPerHour = 3600000000LL;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const RgRowTile tile = tiles[t];
        const uint32_t seg_idx = tile.seg_idx;
        const VarcharNativeSegDesc kseg = key_segs[seg_idx];
        const uint64_t base_row = kseg.row_start;
        const uint32_t r_end = tile.row_off + tile.row_cnt;

        for (uint32_t r = tile.row_off + threadIdx.x; r < r_end; r += blockDim.x) {
            if (!RowPassesFusedFiltersDev(flt, seg_idx, r)) continue;
            const uint32_t kcode = ReadLocalCodeDev(kseg, key_packed, key_valid_bits, r);
            if (kcode >= kseg.num_entries) continue;
            const uint16_t gid = d_key_gid[kseg.weights_off + kcode];
            if (gid == 0xFFFFu) continue;

            const uint64_t grow = base_row + static_cast<uint64_t>(r);
            uint32_t bucket = 24u; // 24 = NULL hour
            if (!d_ts_valid || d_ts_valid[grow] != 0u) {
                const int64_t raw_v = d_ts_vals[grow];
                const double us_d = (static_cast<double>(raw_v) / div_scale) * 1000000.0;
                if (!isfinite(us_d) || us_d < -9.223372036854774e18 ||
                    us_d >= 9.223372036854774e18) {
                    atomicExch(d_fail_closed, 1u);
                    continue;
                }
                const int64_t ts_us = static_cast<int64_t>(llrint(us_d));
                if (ts_us <= -INT64_MAX || ts_us >= INT64_MAX ||
                    (offset_us > 0LL && ts_us > INT64_MAX - offset_us) ||
                    (offset_us < 0LL && ts_us < INT64_MIN - offset_us)) {
                    atomicExch(d_fail_closed, 1u);
                    continue;
                }
                const int64_t adj = ts_us + offset_us;
                const int64_t q = adj / kMicrosPerHour;
                const int64_t rem = adj % kMicrosPerHour;
                const int64_t h = (rem < 0LL) ? (q - 1LL) : q;
                int64_t hr = h % 24LL;
                if (hr < 0LL) hr += 24LL;
                bucket = static_cast<uint32_t>(hr);
            }
            atomicAdd(&s_hist[static_cast<uint32_t>(gid) * 25u + bucket], 1ULL);
        }
    }

    __syncthreads();
    for (uint32_t b = threadIdx.x; b < total_bins; b += blockDim.x) {
        if (s_hist[b] != 0ULL) atomicAdd(&d_global_hist[b], s_hist[b]);
    }
}

// ============================================================================
// Kernel 3: Fused Filter Count/Compact + High-Card LOCAL_DICT GROUP BY MIN/MAX/COUNT
// ============================================================================

__global__ void FilterCountSegPosKernel(FusedDictFilterDev flt,
                                        const RgRowTile *__restrict__ tiles, uint32_t num_tiles,
                                        uint32_t *__restrict__ d_out_count) {
    __shared__ uint32_t s_sum[256];
    uint32_t local = 0u;
    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const RgRowTile tile = tiles[t];
        const uint32_t seg_idx = tile.seg_idx;
        const uint32_t r_end = tile.row_off + tile.row_cnt;
        for (uint32_t r = tile.row_off + threadIdx.x; r < r_end; r += blockDim.x) {
            if (RowPassesFusedFiltersDev(flt, seg_idx, r)) ++local;
        }
    }
    s_sum[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (threadIdx.x < stride) s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0u && s_sum[0] > 0u) {
        atomicAdd(d_out_count, s_sum[0]);
    }
}

__global__ void FilterCompactSegPosKernel(FusedDictFilterDev flt,
                                          const RgRowTile *__restrict__ tiles, uint32_t num_tiles,
                                          uint64_t *__restrict__ d_out_pos,
                                          uint32_t *__restrict__ d_out_count) {
    __shared__ uint32_t s_local_cnt;
    __shared__ uint32_t s_global_base;
    __shared__ uint64_t s_buf[512];

    for (uint32_t t = blockIdx.x; t < num_tiles; t += gridDim.x) {
        const RgRowTile tile = tiles[t];
        const uint32_t seg_idx = tile.seg_idx;
        const uint32_t r_end = tile.row_off + tile.row_cnt;

        // Process tile in 512-row chunks so shared staging buffer stays tiny (4 KB).
        for (uint32_t base = tile.row_off; base < r_end; base += 512u) {
            if (threadIdx.x == 0u) s_local_cnt = 0u;
            __syncthreads();

            const uint32_t chunk_end = (base + 512u < r_end) ? (base + 512u) : r_end;
            for (uint32_t r = base + threadIdx.x; r < chunk_end; r += blockDim.x) {
                if (RowPassesFusedFiltersDev(flt, seg_idx, r)) {
                    const uint32_t pos = atomicAdd(&s_local_cnt, 1u);
                    s_buf[pos] = (static_cast<uint64_t>(seg_idx) << 32u) | static_cast<uint64_t>(r);
                }
            }
            __syncthreads();

            const uint32_t cnt = s_local_cnt;
            if (cnt > 0u) {
                if (threadIdx.x == 0u) {
                    s_global_base = atomicAdd(d_out_count, cnt);
                }
                __syncthreads();
                const uint32_t gbase = s_global_base;
                for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
                    d_out_pos[gbase + i] = s_buf[i];
                }
            }
            __syncthreads();
        }
    }
}

struct NullGroupAggDev {
    unsigned long long cnt_star;
    unsigned long long cnt_val;
    int64_t min_v;
    int64_t max_v;
    uint32_t has_val;
    uint32_t _pad;
};

__global__ void InitHighCardTableKernel(unsigned long long *__restrict__ d_ht_ref,
                                        int64_t *__restrict__ d_ht_min,
                                        int64_t *__restrict__ d_ht_max,
                                        uint32_t *__restrict__ d_ht_has_val,
                                        unsigned long long *__restrict__ d_ht_cnt_star,
                                        unsigned long long *__restrict__ d_ht_cnt_val,
                                        uint64_t cap, uint32_t agg_mask,
                                        NullGroupAggDev *__restrict__ d_null_grp) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_null_grp->cnt_star = 0ULL;
        d_null_grp->cnt_val = 0ULL;
        d_null_grp->min_v = INT64_MAX;
        d_null_grp->max_v = INT64_MIN;
        d_null_grp->has_val = 0u;
        d_null_grp->_pad = 0u;
    }
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < cap;
         i += stride) {
        d_ht_ref[i] = 0ULL;
        if (agg_mask & kAggBitMin) d_ht_min[i] = INT64_MAX;
        if (agg_mask & kAggBitMax) d_ht_max[i] = INT64_MIN;
        if (agg_mask & (kAggBitMin | kAggBitMax)) d_ht_has_val[i] = 0u;
        if (agg_mask & kAggBitCountStar) d_ht_cnt_star[i] = 0ULL;
        if (agg_mask & kAggBitCountVal) d_ht_cnt_val[i] = 0ULL;
    }
}

__global__ void HighCardDictMinMaxInsertKernel(
    const uint64_t *__restrict__ d_surv_pos, uint32_t surv_count,
    const VarcharNativeSegDesc *__restrict__ key_segs, const uint8_t *__restrict__ key_packed,
    const uint64_t *__restrict__ key_valid_bits, const uint32_t *__restrict__ key_idx,
    const uint8_t *__restrict__ key_bytes, const uint64_t *__restrict__ key_dict_hash,
    const int64_t *__restrict__ d_val_i64, const uint8_t *__restrict__ d_val_valid,
    int32_t has_val_col, uint32_t agg_mask, unsigned long long *__restrict__ d_ht_ref,
    int64_t *__restrict__ d_ht_min, int64_t *__restrict__ d_ht_max,
    uint32_t *__restrict__ d_ht_has_val, unsigned long long *__restrict__ d_ht_cnt_star,
    unsigned long long *__restrict__ d_ht_cnt_val, uint64_t ht_mask,
    NullGroupAggDev *__restrict__ d_null_grp, uint32_t *__restrict__ d_overflow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<uint64_t>(surv_count); i += stride) {
        const uint64_t packed = d_surv_pos[i];
        const uint32_t seg_idx = static_cast<uint32_t>(packed >> 32u);
        const uint32_t lrow = static_cast<uint32_t>(packed & 0xFFFFFFFFu);
        const VarcharNativeSegDesc kseg = key_segs[seg_idx];
        const uint64_t grow = kseg.row_start + static_cast<uint64_t>(lrow);
        const uint32_t kcode = ReadLocalCodeDev(kseg, key_packed, key_valid_bits, lrow);

        const bool v_ok = has_val_col && (!d_val_valid || d_val_valid[grow] != 0u);
        const int64_t v = v_ok ? d_val_i64[grow] : 0LL;

        if (kcode == 0u || kcode >= kseg.num_entries) {
            atomicAdd(&d_null_grp->cnt_star, 1ULL);
            if (v_ok) {
                if (agg_mask & kAggBitMin) AtomicMinI64Dev(&d_null_grp->min_v, v);
                if (agg_mask & kAggBitMax) AtomicMaxI64Dev(&d_null_grp->max_v, v);
                if (agg_mask & (kAggBitMin | kAggBitMax)) atomicOr(&d_null_grp->has_val, 1u);
                if (agg_mask & kAggBitCountVal) atomicAdd(&d_null_grp->cnt_val, 1ULL);
            }
            continue;
        }

        const uint64_t h64 =
            ReadOrComputeDictHash64Dev(kseg, key_idx, key_bytes, key_dict_hash, kcode);
        // seg_idx + 1 guarantees my_ref is strictly non-zero even when seg_idx == 0.
        const unsigned long long my_ref =
            (static_cast<unsigned long long>(seg_idx + 1u) << 24u) |
            static_cast<unsigned long long>(kcode);
        uint64_t slot = MixHash64Dev(h64) & ht_mask;

        uint64_t matched_slot = UINT64_MAX;
        for (uint32_t probe = 0u; probe < 1024u; ++probe) {
            unsigned long long cur = d_ht_ref[slot];
            if (cur == 0ULL) {
                cur = atomicCAS(&d_ht_ref[slot], 0ULL, my_ref);
                if (cur == 0ULL) {
                    matched_slot = slot;
                    break;
                }
            }
            if (cur == my_ref) {
                matched_slot = slot;
                break;
            }
            const uint32_t p_seg = static_cast<uint32_t>(cur >> 24u) - 1u;
            const uint32_t p_code = static_cast<uint32_t>(cur & 0xFFFFFFu);
            const VarcharNativeSegDesc &pseg = key_segs[p_seg];
            const uint64_t p_h64 =
                ReadOrComputeDictHash64Dev(pseg, key_idx, key_bytes, key_dict_hash, p_code);
            if (p_h64 == h64 &&
                VNativeDictEntryEqualsDev(key_segs, key_idx, key_bytes, p_seg, p_code, seg_idx,
                                          kcode)) {
                matched_slot = slot;
                break;
            }
            slot = (slot + 1ULL) & ht_mask;
        }
        if (matched_slot == UINT64_MAX) {
            atomicExch(d_overflow, 1u);
            continue;
        }
        if (agg_mask & kAggBitCountStar) atomicAdd(&d_ht_cnt_star[matched_slot], 1ULL);
        if (v_ok) {
            if (agg_mask & kAggBitMin) AtomicMinI64Dev(&d_ht_min[matched_slot], v);
            if (agg_mask & kAggBitMax) AtomicMaxI64Dev(&d_ht_max[matched_slot], v);
            if (agg_mask & (kAggBitMin | kAggBitMax)) atomicOr(&d_ht_has_val[matched_slot], 1u);
            if (agg_mask & kAggBitCountVal) atomicAdd(&d_ht_cnt_val[matched_slot], 1ULL);
        }
    }
}

__global__ void CompactHighCardSlotsKernel(
    const unsigned long long *__restrict__ d_ht_ref, const int64_t *__restrict__ d_ht_min,
    const int64_t *__restrict__ d_ht_max, const uint32_t *__restrict__ d_ht_has_val,
    const unsigned long long *__restrict__ d_ht_cnt_star,
    const unsigned long long *__restrict__ d_ht_cnt_val, uint64_t cap, uint32_t agg_mask,
    const VarcharNativeSegDesc *__restrict__ key_segs, const uint32_t *__restrict__ key_idx,
    const uint8_t *__restrict__ key_bytes, uint64_t *__restrict__ d_out_refs,
    uint32_t *__restrict__ d_out_lens, int64_t *__restrict__ d_out_min,
    int64_t *__restrict__ d_out_max, uint8_t *__restrict__ d_out_agg_valid,
    int64_t *__restrict__ d_out_cnt_star, int64_t *__restrict__ d_out_cnt_val,
    uint32_t *__restrict__ d_num_groups) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < cap;
         i += stride) {
        const unsigned long long ref = d_ht_ref[i];
        if (ref == 0ULL) continue;
        const uint32_t out_idx = atomicAdd(d_num_groups, 1u);
        d_out_refs[out_idx] = static_cast<uint64_t>(ref);
        const uint32_t s = static_cast<uint32_t>(ref >> 24u) - 1u;
        const uint32_t c = static_cast<uint32_t>(ref & 0xFFFFFFu);
        const uint8_t *p = nullptr;
        uint32_t len = 0u;
        ReadLocalDictEntrySpanDev(key_segs[s], key_idx, key_bytes, c, p, len);
        d_out_lens[out_idx] = len;
        const uint8_t hv = (agg_mask & (kAggBitMin | kAggBitMax))
                               ? ((d_ht_has_val[i] != 0u) ? 1u : 0u)
                               : 1u;
        if (agg_mask & kAggBitMin) d_out_min[out_idx] = hv ? d_ht_min[i] : 0LL;
        if (agg_mask & kAggBitMax) d_out_max[out_idx] = hv ? d_ht_max[i] : 0LL;
        if (d_out_agg_valid) d_out_agg_valid[out_idx] = hv;
        if (agg_mask & kAggBitCountStar) d_out_cnt_star[out_idx] = static_cast<int64_t>(d_ht_cnt_star[i]);
        if (agg_mask & kAggBitCountVal) d_out_cnt_val[out_idx] = static_cast<int64_t>(d_ht_cnt_val[i]);
    }
}

__global__ void GatherHighCardGroupStringsKernel(
    const uint64_t *__restrict__ d_refs, uint64_t num_groups,
    const VarcharNativeSegDesc *__restrict__ key_segs, const uint32_t *__restrict__ key_idx,
    const uint8_t *__restrict__ key_bytes, const uint32_t *__restrict__ d_offsets,
    const uint32_t *__restrict__ d_lengths, uint8_t *__restrict__ d_out_bytes) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_groups;
         i += stride) {
        const uint32_t len = d_lengths[i];
        if (len == 0u) continue;
        const uint64_t ref = d_refs[i];
        if (ref == 0ULL) continue; // SQL NULL key
        const uint32_t s = static_cast<uint32_t>(ref >> 24u) - 1u;
        const uint32_t c = static_cast<uint32_t>(ref & 0xFFFFFFu);
        const uint8_t *src = nullptr;
        uint32_t slen = 0u;
        ReadLocalDictEntrySpanDev(key_segs[s], key_idx, key_bytes, c, src, slen);
        if (src && slen > 0u) {
            CopyBytesFastDev(d_out_bytes + d_offsets[i], src, (slen < len) ? slen : len);
        }
    }
}

__global__ void PackValidBitsFromBytesAndRefKernel(const uint64_t *__restrict__ d_refs,
                                                   const uint8_t *__restrict__ d_agg_valid,
                                                   uint64_t num_groups,
                                                   uint64_t *__restrict__ d_key_vbits,
                                                   uint64_t *__restrict__ d_agg_vbits,
                                                   uint32_t *__restrict__ d_flags) {
    const uint64_t num_words = (num_groups + 63ULL) >> 6u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < num_words;
         w += stride) {
        const uint64_t base = w << 6u;
        const uint32_t lim =
            (base + 64ULL <= num_groups) ? 64u : static_cast<uint32_t>(num_groups - base);
        uint64_t km = 0ULL;
        uint64_t am = 0ULL;
        bool k_null = false;
        bool a_null = false;
        for (uint32_t b = 0u; b < lim; ++b) {
            const uint64_t idx = base + b;
            if (d_refs[idx] != 0ULL) {
                km |= (1ULL << b);
            } else {
                k_null = true;
            }
            if (!d_agg_valid || d_agg_valid[idx] != 0u) {
                am |= (1ULL << b);
            } else {
                a_null = true;
            }
        }
        d_key_vbits[w] = km;
        if (d_agg_vbits) d_agg_vbits[w] = am;
        if (k_null) atomicExch(&d_flags[0], 1u);
        if (a_null) atomicExch(&d_flags[1], 1u);
    }
}

// 3-level exclusive scan of uint32_t lengths -> uint32_t offsets[n+1] (overflow-checked u64).
__global__ void ResAggScanBlockU32Kernel(const uint32_t *__restrict__ in,
                                         uint32_t *__restrict__ out,
                                         uint64_t *__restrict__ blk_sums, uint64_t n) {
    __shared__ uint64_t s[256];
    const uint32_t tx = threadIdx.x;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + tx;
    const uint64_t v = (idx < n) ? static_cast<uint64_t>(in[idx]) : 0ULL;
    s[tx] = v;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint64_t add = (tx >= off) ? s[tx - off] : 0ULL;
        __syncthreads();
        s[tx] += add;
        __syncthreads();
    }
    if (idx < n) out[idx] = static_cast<uint32_t>(s[tx] - v);
    if (tx == 255u) blk_sums[blockIdx.x] = s[255];
}

__global__ void ResAggScanBlockU64Kernel(const uint64_t *__restrict__ in,
                                         uint64_t *__restrict__ out,
                                         uint64_t *__restrict__ blk_sums, uint64_t n) {
    __shared__ uint64_t s[256];
    const uint32_t tx = threadIdx.x;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + tx;
    const uint64_t v = (idx < n) ? in[idx] : 0ULL;
    s[tx] = v;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        const uint64_t add = (tx >= off) ? s[tx - off] : 0ULL;
        __syncthreads();
        s[tx] += add;
        __syncthreads();
    }
    if (idx < n) out[idx] = s[tx] - v;
    if (tx == 255u && blk_sums) blk_sums[blockIdx.x] = s[255];
}

__global__ void ResAggAddU64Kernel(uint64_t *__restrict__ data, const uint64_t *__restrict__ add,
                                   uint64_t n) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < n) data[idx] += add[blockIdx.x];
}

__global__ void ResAggFinalizeU32OffsetsKernel(uint32_t *__restrict__ offsets,
                                               const uint64_t *__restrict__ blk_offs, uint64_t n,
                                               uint64_t total_bytes) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (idx < n) offsets[idx] += static_cast<uint32_t>(blk_offs[blockIdx.x]);
    if (idx == 0ULL) offsets[n] = static_cast<uint32_t>(total_bytes);
}

bool ExclusiveScanU32ToU32Checked(const uint32_t *d_lens, uint32_t *d_offsets, uint64_t n,
                                  uint64_t &out_total, int32_t device_id, hipStream_t stream) {
    out_total = 0ULL;
    if (n == 0ULL) {
        return hipMemsetAsync(d_offsets, 0, sizeof(uint32_t), stream) == hipSuccess;
    }
    const uint64_t b1 = (n + 255ULL) / 256ULL;
    PooledGpuBuf s1, o1;
    if (!s1.Alloc(static_cast<size_t>(b1) * sizeof(uint64_t), device_id) ||
        !o1.Alloc(static_cast<size_t>(b1) * sizeof(uint64_t), device_id)) {
        return false;
    }
    ResAggScanBlockU32Kernel<<<static_cast<unsigned>(b1), 256, 0, stream>>>(
        d_lens, d_offsets, s1.As<uint64_t>(), n);

    if (b1 <= 256ULL) {
        PooledGpuBuf tot;
        if (!tot.Alloc(sizeof(uint64_t), device_id)) return false;
        ResAggScanBlockU64Kernel<<<1, 256, 0, stream>>>(s1.As<uint64_t>(), o1.As<uint64_t>(),
                                                        tot.As<uint64_t>(), b1);
        if (hipMemcpyAsync(&out_total, tot.ptr, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
    } else {
        const uint64_t b2 = (b1 + 255ULL) / 256ULL;
        if (b2 > 256ULL) return false;
        PooledGpuBuf s2, o2, tot;
        if (!s2.Alloc(static_cast<size_t>(b2) * sizeof(uint64_t), device_id) ||
            !o2.Alloc(static_cast<size_t>(b2) * sizeof(uint64_t), device_id) ||
            !tot.Alloc(sizeof(uint64_t), device_id)) {
            return false;
        }
        ResAggScanBlockU64Kernel<<<static_cast<unsigned>(b2), 256, 0, stream>>>(
            s1.As<uint64_t>(), o1.As<uint64_t>(), s2.As<uint64_t>(), b1);
        ResAggScanBlockU64Kernel<<<1, 256, 0, stream>>>(s2.As<uint64_t>(), o2.As<uint64_t>(),
                                                        tot.As<uint64_t>(), b2);
        ResAggAddU64Kernel<<<static_cast<unsigned>(b2), 256, 0, stream>>>(o1.As<uint64_t>(),
                                                                          o2.As<uint64_t>(), b1);
        if (hipMemcpyAsync(&out_total, tot.ptr, sizeof(uint64_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
    }
    if (out_total > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
    ResAggFinalizeU32OffsetsKernel<<<static_cast<unsigned>(b1), 256, 0, stream>>>(
        d_offsets, o1.As<uint64_t>(), n, out_total);
    return hipGetLastError() == hipSuccess;
}

// ============================================================================
// Host Helpers for Alignment, Tiles, Filter Tables, and Low-Card Group Maps
// ============================================================================

bool AllSegsLocalDictAligned(const GpuVarcharNativeCompCol &col,
                             const GpuVarcharNativeCompCol &ref) {
    if (col.num_segs == 0u || col.num_segs != ref.num_segs || col.total_rows != ref.total_rows) {
        return false;
    }
    for (uint32_t s = 0u; s < col.num_segs; ++s) {
        const auto &sg = col.h_segs[s];
        const auto &rs = ref.h_segs[s];
        if (sg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT || sg.row_start != rs.row_start ||
            sg.row_count != rs.row_count || sg.bit_width > 32u) {
            return false;
        }
    }
    return true;
}

bool ColKeyEquals(const ColKey &a, const ColKey &b) {
    return a.table_hash == b.table_hash && a.row_count == b.row_count && a.col_idx == b.col_idx;
}

bool EvalHostStrFilter(const std::string &val, bool is_null, const ResDictFilterCond &fc) {
    if (is_null) return fc.op == kResFiltIsNull;
    if (fc.op == kResFiltIsNull) return false;
    if (fc.op == kResFiltIsNotNull) return true;
    if (fc.op == kResFiltIn) {
        for (uint32_t k = 0u; k < fc.num_lits; ++k) {
            const uint32_t lo = fc.lit_offs[k];
            const uint32_t ll = fc.lit_offs[k + 1u] - lo;
            if (val.size() == ll &&
                (ll == 0u || std::memcmp(val.data(), fc.lit_bytes + lo, ll) == 0)) {
                return true;
            }
        }
        return false;
    }
    if (fc.num_lits == 0u) return false;
    const uint32_t lo = fc.lit_offs[0];
    const uint32_t ll = fc.lit_offs[1] - lo;
    const size_t m = std::min<size_t>(val.size(), ll);
    int cmp = (m > 0u) ? std::memcmp(val.data(), fc.lit_bytes + lo, m) : 0;
    if (cmp == 0 && val.size() != ll) cmp = (val.size() < ll) ? -1 : 1;
    switch (fc.op) {
    case kResFiltEq: return cmp == 0;
    case kResFiltNe: return cmp != 0;
    case kResFiltLt: return cmp < 0;
    case kResFiltLe: return cmp <= 0;
    case kResFiltGt: return cmp > 0;
    case kResFiltGe: return cmp >= 0;
    default: return false;
    }
}

struct PreparedDictFilters {
    FusedDictFilterDev dev{};
    std::vector<std::shared_ptr<GpuColEntry>> entries;
    std::vector<PooledGpuBuf> match_bufs;
};

bool PrepareFusedDictFilters(const ResDictFilterCond *conds, uint32_t num_conds,
                             const GpuVarcharNativeCompCol &ref_vn, const ColKey *skip_key_or_null,
                             PreparedDictFilters &out, int32_t device_id, hipStream_t stream) {
    out.dev.num_filters = 0u;
    if (num_conds == 0u) return true;
    if (!conds) return false;

    for (uint32_t i = 0u; i < num_conds; ++i) {
        const ResDictFilterCond &fc = conds[i];
        if (skip_key_or_null && ColKeyEquals(fc.col_key, *skip_key_or_null)) {
            continue; // Already folded directly into d_key_gid!
        }
        if (out.dev.num_filters >= kMaxFusedDictFilters) return false;
        std::shared_ptr<GpuColEntry> fe = Store().Find(fc.col_key);
        if (!fe || fe->layout != COL_VARCHAR_NATIVE_COMP || !fe->vnative) return false;
        const GpuVarcharNativeCompCol &fvn = *fe->vnative;
        if (!AllSegsLocalDictAligned(fvn, ref_vn) || fvn.total_local_entries == 0ULL) return false;

        const uint32_t total_lit_bytes =
            (fc.num_lits > 0u && fc.lit_offs) ? fc.lit_offs[fc.num_lits] : 0u;
        PooledGpuBuf d_lbytes, d_loffs, d_match;
        if (fc.num_lits > 0u) {
            if (!fc.lit_offs ||
                !d_loffs.Alloc(static_cast<size_t>(fc.num_lits + 1u) * sizeof(uint32_t), device_id)) {
                return false;
            }
            if (hipMemcpyAsync(d_loffs.ptr, fc.lit_offs,
                               static_cast<size_t>(fc.num_lits + 1u) * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess) {
                return false;
            }
            if (total_lit_bytes > 0u) {
                if (!fc.lit_bytes || !d_lbytes.Alloc(total_lit_bytes, device_id) ||
                    hipMemcpyAsync(d_lbytes.ptr, fc.lit_bytes, total_lit_bytes,
                                   hipMemcpyHostToDevice, stream) != hipSuccess) {
                    return false;
                }
            }
        }
        if (!d_match.Alloc(static_cast<size_t>(fvn.total_local_entries), device_id)) return false;

        EvalDictFilterEntriesKernel<<<fvn.num_segs, 256, 0, stream>>>(
            fvn.d_segs, fvn.d_idx, fvn.d_bytes, fvn.num_segs, fc.op, d_lbytes.As<uint8_t>(),
            d_loffs.As<uint32_t>(), fc.num_lits, d_match.As<uint8_t>());
        if (hipGetLastError() != hipSuccess) return false;

        const uint32_t slot = out.dev.num_filters++;
        out.dev.segs[slot] = fvn.d_segs;
        out.dev.packed[slot] = fvn.d_packed;
        out.dev.valid_bits[slot] = fvn.d_valid_bits;
        out.dev.match[slot] = d_match.As<uint8_t>();
        out.entries.push_back(std::move(fe));
        out.match_bufs.push_back(std::move(d_match));
        out.match_bufs.push_back(std::move(d_lbytes));
        out.match_bufs.push_back(std::move(d_loffs));
    }
    return true;
}

struct LowCardGroupMap {
    std::vector<std::string> group_strs;
    std::vector<uint8_t> group_is_null;
    PooledGpuBuf d_key_gid;
};

bool BuildLowCardGroupMap(const GpuVarcharNativeCompCol &kvn, const ColKey &key_col,
                          const ResDictFilterCond *filters, uint32_t num_filters,
                          uint32_t max_groups, LowCardGroupMap &out, int32_t device_id,
                          hipStream_t stream) {
    if (kvn.num_segs == 0u || kvn.total_local_entries == 0ULL ||
        kvn.total_local_entries > (1ULL << 20u) || kvn.bytes_len > (64ULL << 20u)) {
        return false;
    }
    std::vector<uint32_t> h_idx(kvn.idx_count, 0u);
    std::vector<uint8_t> h_bytes(kvn.bytes_len, 0u);
    if (kvn.idx_count > 0u &&
        hipMemcpyAsync(h_idx.data(), kvn.d_idx, kvn.idx_count * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess) {
        return false;
    }
    if (kvn.bytes_len > 0u &&
        hipMemcpyAsync(h_bytes.data(), kvn.d_bytes, kvn.bytes_len, hipMemcpyDeviceToHost,
                       stream) != hipSuccess) {
        return false;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) return false;

    std::unordered_map<std::string, uint16_t> str_to_gid;
    uint16_t null_gid = 0xFFFFu;
    std::vector<uint16_t> h_entry_gid(static_cast<size_t>(kvn.total_local_entries), 0xFFFFu);

    auto passes_self_filters = [&](const std::string &s, bool is_null) -> bool {
        for (uint32_t f = 0u; f < num_filters; ++f) {
            if (ColKeyEquals(filters[f].col_key, key_col)) {
                if (!EvalHostStrFilter(s, is_null, filters[f])) return false;
            }
        }
        return true;
    };

    for (uint32_t s = 0u; s < kvn.num_segs; ++s) {
        const auto &sg = kvn.h_segs[s];
        if (sg.encoding != TQEX_VNATIVE_SEG_LOCAL_DICT) return false;
        for (uint32_t c = 0u; c < sg.num_entries; ++c) {
            const bool is_null = (c == 0u);
            std::string val;
            if (!is_null && c != sg.empty_code) {
                const uint32_t end_off = h_idx[sg.idx_off + c];
                const uint32_t prev_off = h_idx[sg.idx_off + c - 1u];
                const uint32_t len = (end_off >= prev_off) ? (end_off - prev_off) : 0u;
                if (end_off > sg.bytes_len) return false;
                if (len > 0u) {
                    val.assign(reinterpret_cast<const char *>(
                                   h_bytes.data() + sg.bytes_off + (sg.bytes_len - end_off)),
                               len);
                }
            }
            if (!passes_self_filters(val, is_null)) {
                h_entry_gid[sg.weights_off + c] = 0xFFFFu;
                continue;
            }
            if (is_null) {
                if (null_gid == 0xFFFFu) {
                    if (out.group_strs.size() >= max_groups) return false;
                    null_gid = static_cast<uint16_t>(out.group_strs.size());
                    out.group_strs.emplace_back();
                    out.group_is_null.push_back(1u);
                }
                h_entry_gid[sg.weights_off + c] = null_gid;
            } else {
                auto it = str_to_gid.find(val);
                if (it == str_to_gid.end()) {
                    if (out.group_strs.size() >= max_groups) return false;
                    const uint16_t ng = static_cast<uint16_t>(out.group_strs.size());
                    str_to_gid.emplace(val, ng);
                    out.group_strs.push_back(std::move(val));
                    out.group_is_null.push_back(0u);
                    h_entry_gid[sg.weights_off + c] = ng;
                } else {
                    h_entry_gid[sg.weights_off + c] = it->second;
                }
            }
        }
    }

    if (!out.d_key_gid.Alloc(h_entry_gid.size() * sizeof(uint16_t), device_id) ||
        hipMemcpyAsync(out.d_key_gid.ptr, h_entry_gid.data(), h_entry_gid.size() * sizeof(uint16_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return false;
    }
    return true;
}

bool BuildRgTiles(const GpuVarcharNativeCompCol &vn, std::vector<RgRowTile> &h_tiles,
                  PooledGpuBuf &d_tiles, int32_t device_id, hipStream_t stream) {
    h_tiles.clear();
    h_tiles.reserve(static_cast<size_t>(vn.num_segs) * 32u);
    for (uint32_t s = 0u; s < vn.num_segs; ++s) {
        const uint32_t rc = vn.h_segs[s].row_count;
        for (uint32_t off = 0u; off < rc; off += kResAggTileRows) {
            RgRowTile t;
            t.seg_idx = s;
            t.row_off = off;
            t.row_cnt = std::min<uint32_t>(kResAggTileRows, rc - off);
            t._pad = 0u;
            h_tiles.push_back(t);
        }
    }
    if (h_tiles.empty()) return true;
    return d_tiles.Alloc(h_tiles.size() * sizeof(RgRowTile), device_id) &&
           hipMemcpyAsync(d_tiles.ptr, h_tiles.data(), h_tiles.size() * sizeof(RgRowTile),
                          hipMemcpyHostToDevice, stream) == hipSuccess;
}

uint64_t NextPow2U64(uint64_t v) {
    uint64_t p = 1ULL;
    while (p < v && p < (1ULL << 30u)) p <<= 1u;
    return p;
}

} // namespace

// ============================================================================
// Public Internal Entry Points Wired Into GpuColumnStoreAPI
// ============================================================================

int TcrColStoreResFilteredDictGroupedCountDistinct(
    ColKey key_col, ColKey distinct_col, int32_t has_distinct_col, const void *dict_filters,
    uint32_t num_dict_filters,
    int (*emit)(void *user_ctx, const uint8_t *key_bytes, uint32_t key_len, int32_t key_is_null,
                uint64_t count, uint64_t distinct_count),
    void *user_ctx, int32_t device_id) {
    if (!emit) return -1;
    if (device_id >= 0) (void)hipSetDevice(device_id);
    std::shared_ptr<GpuColEntry> ke = Store().Find(key_col);
    if (!ke || ke->layout != COL_VARCHAR_NATIVE_COMP || !ke->vnative) return 1;
    const GpuVarcharNativeCompCol &kvn = *ke->vnative;
    if (kvn.total_rows == 0ULL || kvn.num_segs == 0u || kvn.num_segs > 0xFFFFFu) return 1;
    for (uint32_t s = 0u; s < kvn.num_segs; ++s) {
        if (kvn.h_segs[s].encoding != TQEX_VNATIVE_SEG_LOCAL_DICT) return 1;
    }

    std::shared_ptr<GpuColEntry> ve;
    std::shared_ptr<GpuVarcharHashIndex> vhash_pin;
    const GpuVarcharNativeCompCol *vvn = nullptr;
    const uint64_t *d_vhash = nullptr;
    if (has_distinct_col) {
        ve = Store().Find(distinct_col);
        if (!ve || ve->layout != COL_VARCHAR_NATIVE_COMP || !ve->vnative) return 1;
        vvn = ve->vnative.get();
        vhash_pin = Store().GetLazyHashIndex(ve);
        if (!AllSegsLocalDictAligned(*vvn, kvn)) {
            return 1;
        }
        for (uint32_t s = 0u; s < vvn->num_segs; ++s) {
            if (vvn->h_segs[s].num_entries > 0xFFFFFFu) return 1;
        }
        d_vhash = (vhash_pin && vhash_pin->d_dict_full_hash) ? vhash_pin->d_dict_full_hash : nullptr;
    }

    hipStream_t stream = nullptr;
    const auto *conds = reinterpret_cast<const ResDictFilterCond *>(dict_filters);

    LowCardGroupMap gmap;
    if (!BuildLowCardGroupMap(kvn, key_col, conds, num_dict_filters, 2048u, gmap, device_id,
                              stream)) {
        return 1;
    }
    const uint32_t num_groups = static_cast<uint32_t>(gmap.group_strs.size());
    if (num_groups == 0u) return 0; // All groups filtered out by self-filter on key_col.

    PreparedDictFilters pflt;
    if (!PrepareFusedDictFilters(conds, num_dict_filters, kvn, &key_col, pflt, device_id, stream)) {
        return 1;
    }

    std::vector<RgRowTile> h_tiles;
    PooledGpuBuf d_tiles;
    if (!BuildRgTiles(kvn, h_tiles, d_tiles, device_id, stream)) return -1;
    if (h_tiles.empty()) return 0;

    PooledGpuBuf d_gcnt, d_gdist, d_ovf;
    if (!d_gcnt.Alloc(static_cast<size_t>(num_groups) * sizeof(unsigned long long), device_id) ||
        !d_gdist.Alloc(static_cast<size_t>(num_groups) * sizeof(unsigned long long), device_id) ||
        !d_ovf.Alloc(sizeof(uint32_t), device_id)) {
        return -1;
    }

    uint64_t ht_cap = 1ULL;
    if (has_distinct_col) {
        const uint64_t est = std::min<uint64_t>(kvn.total_rows,
                                                std::max<uint64_t>(vvn->total_local_entries, 65536ULL));
        ht_cap = NextPow2U64(std::max<uint64_t>(65536ULL, est * 2ULL));
        // Cap initial table at 32M slots (256 MiB, still 100% pooled) for >= 4M entries,
        // or 16M slots (128 MiB) for smaller tables, keeping load factor <= 25% on 100M rows.
        const uint64_t init_cap =
            (vvn->total_local_entries > (4ULL << 20u)) ? (1ULL << 25u) : (1ULL << 24u);
        if (ht_cap > init_cap) ht_cap = init_cap;
    }

    const unsigned grid = static_cast<unsigned>(std::min<size_t>(h_tiles.size(), 1024u));
    const bool try_two_stage =
        has_distinct_col && (num_groups <= 32u) && (vvn->total_local_entries > 0ULL) &&
        (vvn->total_local_entries <= (64ULL << 20u)) &&
        (vvn->total_local_entries * 4ULL <= kvn.total_rows * 4ULL);
    PooledGpuBuf d_entry_gmask;
    bool use_two_stage = false;
    if (try_two_stage &&
        d_entry_gmask.Alloc(static_cast<size_t>(vvn->total_local_entries) * sizeof(uint32_t),
                            device_id) &&
        hipMemsetAsync(d_entry_gmask.ptr, 0,
                       static_cast<size_t>(vvn->total_local_entries) * sizeof(uint32_t),
                       stream) == hipSuccess &&
        hipMemsetAsync(d_gcnt.ptr, 0,
                       static_cast<size_t>(num_groups) * sizeof(unsigned long long),
                       stream) == hipSuccess) {
        const size_t s1_smem = static_cast<size_t>(num_groups) * sizeof(unsigned long long);
        MarkDistinctLocalEntriesKernel<<<grid, 256, s1_smem, stream>>>(
            pflt.dev, kvn.d_segs, kvn.d_packed, kvn.d_valid_bits, gmap.d_key_gid.As<uint16_t>(),
            num_groups, vvn->d_segs, vvn->d_packed, vvn->d_valid_bits, d_tiles.As<RgRowTile>(),
            static_cast<uint32_t>(h_tiles.size()), d_entry_gmask.As<uint32_t>(),
            d_gcnt.As<unsigned long long>());
        if (hipGetLastError() == hipSuccess) {
            use_two_stage = true;
        } else {
            d_entry_gmask.Reset();
        }
    }

    const size_t smem_bytes =
        (num_groups <= 256u)
            ? (static_cast<size_t>(num_groups) * (has_distinct_col ? 2u : 1u) *
               sizeof(unsigned long long))
            : 0u;

    for (int attempt = 0; attempt < 2; ++attempt) {
        PooledGpuBuf d_ht_ref;
        if (has_distinct_col) {
            if (!d_ht_ref.Alloc(static_cast<size_t>(ht_cap) * sizeof(unsigned long long),
                                device_id) ||
                hipMemsetAsync(d_ht_ref.ptr, 0,
                               static_cast<size_t>(ht_cap) * sizeof(unsigned long long), stream) !=
                    hipSuccess) {
                return 1;
            }
        }
        if ((!use_two_stage &&
             hipMemsetAsync(d_gcnt.ptr, 0,
                            static_cast<size_t>(num_groups) * sizeof(unsigned long long),
                            stream) != hipSuccess) ||
            hipMemsetAsync(d_gdist.ptr, 0,
                           static_cast<size_t>(num_groups) * sizeof(unsigned long long), stream) !=
                hipSuccess ||
            hipMemsetAsync(d_ovf.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return -1;
        }

        if (use_two_stage) {
            const unsigned sgrid =
                static_cast<unsigned>(std::min<uint32_t>(vvn->num_segs, 1024u));
            const size_t s2_smem = static_cast<size_t>(num_groups) * sizeof(unsigned long long);
            InsertMarkedLocalEntriesDistinctKernel<<<sgrid, 256, s2_smem, stream>>>(
                vvn->d_segs, vvn->num_segs, vvn->d_idx, vvn->d_bytes, d_vhash,
                d_entry_gmask.As<uint32_t>(), num_groups, d_ht_ref.As<unsigned long long>(),
                ht_cap - 1ULL, d_gdist.As<unsigned long long>(), d_ovf.As<uint32_t>());
        } else {
            FusedFilterDictCountDistinctKernel<<<grid, 256, smem_bytes, stream>>>(
                pflt.dev, kvn.d_segs, kvn.d_packed, kvn.d_valid_bits, gmap.d_key_gid.As<uint16_t>(),
                num_groups, has_distinct_col, has_distinct_col ? vvn->d_segs : nullptr,
                has_distinct_col ? vvn->d_packed : nullptr,
                has_distinct_col ? vvn->d_valid_bits : nullptr,
                has_distinct_col ? vvn->d_idx : nullptr, has_distinct_col ? vvn->d_bytes : nullptr,
                d_vhash, d_tiles.As<RgRowTile>(), static_cast<uint32_t>(h_tiles.size()),
                d_ht_ref.As<unsigned long long>(), ht_cap - 1ULL, d_gcnt.As<unsigned long long>(),
                d_gdist.As<unsigned long long>(), d_ovf.As<uint32_t>());
        }

        uint32_t h_ovf = 0u;
        std::vector<unsigned long long> h_cnt(num_groups, 0ULL);
        std::vector<unsigned long long> h_dist(num_groups, 0ULL);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&h_ovf, d_ovf.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipMemcpyAsync(h_cnt.data(), d_gcnt.ptr, num_groups * sizeof(unsigned long long),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            (has_distinct_col &&
             hipMemcpyAsync(h_dist.data(), d_gdist.ptr, num_groups * sizeof(unsigned long long),
                            hipMemcpyDeviceToHost, stream) != hipSuccess) ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (h_ovf != 0u) {
            if (!has_distinct_col || ht_cap >= (1ULL << 27u)) return 1;
            ht_cap <<= 1u;
            continue;
        }

        for (uint32_t g = 0u; g < num_groups; ++g) {
            if (h_cnt[g] == 0ULL) continue;
            const bool is_null = (gmap.group_is_null[g] != 0u);
            const std::string &s = gmap.group_strs[g];
            if (emit(user_ctx,
                     (!is_null && !s.empty()) ? reinterpret_cast<const uint8_t *>(s.data())
                                              : nullptr,
                     is_null ? 0u : static_cast<uint32_t>(s.size()), is_null ? 1 : 0,
                     static_cast<uint64_t>(h_cnt[g]), static_cast<uint64_t>(h_dist[g])) != 0) {
                return -1;
            }
        }
        return 0;
    }
    return 1;
}

int TcrColStoreResFilteredDictHourGroupedCount(
    ColKey key_col, ColKey ts_i64_col, double div_scale, int64_t offset_us,
    const void *dict_filters, uint32_t num_dict_filters,
    int (*emit)(void *user_ctx, const uint8_t *key_bytes, uint32_t key_len, int32_t key_is_null,
                int64_t hour_val, int32_t hour_is_null, uint64_t count),
    void *user_ctx, int32_t device_id) {
    if (!emit || !(div_scale > 0.0) || !std::isfinite(div_scale)) return -1;
    if (device_id >= 0) (void)hipSetDevice(device_id);
    std::shared_ptr<GpuColEntry> ke = Store().Find(key_col);
    std::shared_ptr<GpuColEntry> te = Store().Find(ts_i64_col);
    if (!ke || ke->layout != COL_VARCHAR_NATIVE_COMP || !ke->vnative || !te) return 1;
    const GpuVarcharNativeCompCol &kvn = *ke->vnative;
    if (kvn.total_rows == 0ULL || kvn.num_segs == 0u) return 1;
    for (uint32_t s = 0u; s < kvn.num_segs; ++s) {
        if (kvn.h_segs[s].encoding != TQEX_VNATIVE_SEG_LOCAL_DICT) return 1;
    }

    hipStream_t stream = nullptr;
    std::shared_ptr<GpuFixedCol> ts_flat = ResolveFixedColView(ts_i64_col, te, stream);
    if (!ts_flat || !ts_flat->d_data || ts_flat->width != 8u || ts_flat->rows != kvn.total_rows) {
        return 1;
    }

    const auto *conds = reinterpret_cast<const ResDictFilterCond *>(dict_filters);
    LowCardGroupMap gmap;
    // Cap num_groups <= 128 so num_groups * 25 * 8B <= 25.6 KiB fits in shared memory on all GPUs.
    if (!BuildLowCardGroupMap(kvn, key_col, conds, num_dict_filters, 128u, gmap, device_id,
                              stream)) {
        return 1;
    }
    const uint32_t num_groups = static_cast<uint32_t>(gmap.group_strs.size());
    if (num_groups == 0u) return 0;

    PreparedDictFilters pflt;
    if (!PrepareFusedDictFilters(conds, num_dict_filters, kvn, &key_col, pflt, device_id, stream)) {
        return 1;
    }

    std::vector<RgRowTile> h_tiles;
    PooledGpuBuf d_tiles;
    if (!BuildRgTiles(kvn, h_tiles, d_tiles, device_id, stream)) return -1;
    if (h_tiles.empty()) return 0;

    const uint32_t total_bins = num_groups * 25u;
    PooledGpuBuf d_hist, d_fail;
    if (!d_hist.Alloc(static_cast<size_t>(total_bins) * sizeof(unsigned long long), device_id) ||
        !d_fail.Alloc(sizeof(uint32_t), device_id) ||
        hipMemsetAsync(d_hist.ptr, 0, static_cast<size_t>(total_bins) * sizeof(unsigned long long),
                       stream) != hipSuccess ||
        hipMemsetAsync(d_fail.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }

    const unsigned grid = static_cast<unsigned>(std::min<size_t>(h_tiles.size(), 1024u));
    const size_t smem_bytes = static_cast<size_t>(total_bins) * sizeof(unsigned long long);
    FusedFilterDictHourCountKernel<<<grid, 256, smem_bytes, stream>>>(
        pflt.dev, kvn.d_segs, kvn.d_packed, kvn.d_valid_bits, gmap.d_key_gid.As<uint16_t>(),
        num_groups, reinterpret_cast<const int64_t *>(ts_flat->d_data),
        ts_flat->has_null ? ts_flat->d_valid : nullptr, div_scale, offset_us,
        d_tiles.As<RgRowTile>(), static_cast<uint32_t>(h_tiles.size()),
        d_hist.As<unsigned long long>(), d_fail.As<uint32_t>());

    uint32_t h_fail = 0u;
    std::vector<unsigned long long> h_hist(total_bins, 0ULL);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&h_fail, d_fail.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipMemcpyAsync(h_hist.data(), d_hist.ptr, total_bins * sizeof(unsigned long long),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (h_fail != 0u) return 1; // Non-finite or overflow timestamp -> fail closed.

    for (uint32_t g = 0u; g < num_groups; ++g) {
        const bool is_null = (gmap.group_is_null[g] != 0u);
        const std::string &s = gmap.group_strs[g];
        const uint8_t *sp =
            (!is_null && !s.empty()) ? reinterpret_cast<const uint8_t *>(s.data()) : nullptr;
        const uint32_t sl = is_null ? 0u : static_cast<uint32_t>(s.size());
        for (uint32_t b = 0u; b < 25u; ++b) {
            const uint64_t c = static_cast<uint64_t>(h_hist[g * 25u + b]);
            if (c == 0ULL) continue;
            const int32_t hr_null = (b == 24u) ? 1 : 0;
            const int64_t hr_val = (b == 24u) ? 0LL : static_cast<int64_t>(b);
            if (emit(user_ctx, sp, sl, is_null ? 1 : 0, hr_val, hr_null, c) != 0) return -1;
        }
    }
    return 0;
}

int TcrColStoreResFilteredHighCardDictMinMax(ColKey key_col, ColKey val_i64_col,
                                             int32_t has_val_col, uint32_t agg_mask,
                                             const void *dict_filters, uint32_t num_dict_filters,
                                             void *out_struct, int32_t device_id) {
    if (!out_struct) return -1;
    auto *out = reinterpret_cast<ResHighCardDictAggOut *>(out_struct);
    std::memset(out, 0, sizeof(ResHighCardDictAggOut));
    if (device_id >= 0) (void)hipSetDevice(device_id);

    std::shared_ptr<GpuColEntry> ke = Store().Find(key_col);
    if (!ke || ke->layout != COL_VARCHAR_NATIVE_COMP || !ke->vnative) return 1;
    const GpuVarcharNativeCompCol &kvn = *ke->vnative;
    std::shared_ptr<GpuVarcharHashIndex> khash_pin = Store().GetLazyHashIndex(ke);
    if (kvn.total_rows == 0ULL || kvn.num_segs == 0u) {
        return 1;
    }
    const uint64_t *d_khash =
        (khash_pin && khash_pin->d_dict_full_hash) ? khash_pin->d_dict_full_hash : nullptr;
    for (uint32_t s = 0u; s < kvn.num_segs; ++s) {
        if (kvn.h_segs[s].encoding != TQEX_VNATIVE_SEG_LOCAL_DICT ||
            kvn.h_segs[s].num_entries > 0xFFFFFFu) {
            return 1;
        }
    }

    hipStream_t stream = nullptr;
    std::shared_ptr<GpuColEntry> ve;
    std::shared_ptr<GpuFixedCol> vflat;
    if (has_val_col) {
        ve = Store().Find(val_i64_col);
        if (!ve) return 1;
        vflat = ResolveFixedColView(val_i64_col, ve, stream);
        if (!vflat || !vflat->d_data || vflat->width != 8u || vflat->rows != kvn.total_rows) {
            return 1;
        }
    }

    const auto *conds = reinterpret_cast<const ResDictFilterCond *>(dict_filters);
    PreparedDictFilters pflt;
    if (!PrepareFusedDictFilters(conds, num_dict_filters, kvn, nullptr, pflt, device_id, stream)) {
        return 1;
    }

    std::vector<RgRowTile> h_tiles;
    PooledGpuBuf d_tiles;
    if (!BuildRgTiles(kvn, h_tiles, d_tiles, device_id, stream)) return -1;
    if (h_tiles.empty()) return 0;

    // Step 1: Two-pass exact-size compaction of surviving (seg_idx, local_row) positions directly
    // from compressed filters so high-selectivity filters never allocate total_rows * 8B at 100M/1B.
    PooledGpuBuf d_surv_pos, d_surv_cnt;
    if (!d_surv_cnt.Alloc(sizeof(uint32_t), device_id) ||
        hipMemsetAsync(d_surv_cnt.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return 1;
    }
    const unsigned fgrid = static_cast<unsigned>(std::min<size_t>(h_tiles.size(), 1024u));
    FilterCountSegPosKernel<<<fgrid, 256, 0, stream>>>(
        pflt.dev, d_tiles.As<RgRowTile>(), static_cast<uint32_t>(h_tiles.size()),
        d_surv_cnt.As<uint32_t>());
    uint32_t surv_count = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&surv_count, d_surv_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (surv_count == 0u) return 0;

    if (!d_surv_pos.Alloc(static_cast<size_t>(surv_count) * sizeof(uint64_t), device_id) ||
        hipMemsetAsync(d_surv_cnt.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return 1;
    }
    FilterCompactSegPosKernel<<<fgrid, 256, 0, stream>>>(
        pflt.dev, d_tiles.As<RgRowTile>(), static_cast<uint32_t>(h_tiles.size()),
        d_surv_pos.As<uint64_t>(), d_surv_cnt.As<uint32_t>());
    uint32_t written_count = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&written_count, d_surv_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    if (written_count != surv_count) return -1;

    // Step 2: Hash-insert surviving rows directly via resident d_dict_full_hash + exact bytes.
    uint64_t ht_cap = NextPow2U64(
        std::max<uint64_t>(4096ULL, std::min<uint64_t>(static_cast<uint64_t>(surv_count) * 2ULL,
                                                       kvn.total_local_entries * 2ULL)));
    if (ht_cap > (1ULL << 24u)) ht_cap = (1ULL << 24u);

    PooledGpuBuf d_ht_ref, d_ht_min, d_ht_max, d_ht_has_val, d_ht_cnt_star, d_ht_cnt_val;
    PooledGpuBuf d_null_grp, d_ovf;
    if (!d_null_grp.Alloc(sizeof(NullGroupAggDev), device_id) ||
        !d_ovf.Alloc(sizeof(uint32_t), device_id)) {
        return -1;
    }

    bool inserted_ok = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (!d_ht_ref.Alloc(static_cast<size_t>(ht_cap) * sizeof(unsigned long long), device_id)) {
            return 1;
        }
        if ((agg_mask & kAggBitMin) &&
            !d_ht_min.Alloc(static_cast<size_t>(ht_cap) * sizeof(int64_t), device_id)) {
            return 1;
        }
        if ((agg_mask & kAggBitMax) &&
            !d_ht_max.Alloc(static_cast<size_t>(ht_cap) * sizeof(int64_t), device_id)) {
            return 1;
        }
        if ((agg_mask & (kAggBitMin | kAggBitMax)) &&
            !d_ht_has_val.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint32_t), device_id)) {
            return 1;
        }
        if ((agg_mask & kAggBitCountStar) &&
            !d_ht_cnt_star.Alloc(static_cast<size_t>(ht_cap) * sizeof(unsigned long long),
                                 device_id)) {
            return 1;
        }
        if ((agg_mask & kAggBitCountVal) &&
            !d_ht_cnt_val.Alloc(static_cast<size_t>(ht_cap) * sizeof(unsigned long long),
                                device_id)) {
            return 1;
        }
        if (hipMemsetAsync(d_ovf.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) return -1;

        const unsigned igrid =
            static_cast<unsigned>(std::min<uint64_t>(4096ULL, (ht_cap + 255ULL) / 256ULL));
        InitHighCardTableKernel<<<igrid, 256, 0, stream>>>(
            d_ht_ref.As<unsigned long long>(), d_ht_min.As<int64_t>(), d_ht_max.As<int64_t>(),
            d_ht_has_val.As<uint32_t>(), d_ht_cnt_star.As<unsigned long long>(),
            d_ht_cnt_val.As<unsigned long long>(), ht_cap, agg_mask,
            d_null_grp.As<NullGroupAggDev>());

        const unsigned sgrid = static_cast<unsigned>(
            std::min<uint64_t>(4096ULL, (static_cast<uint64_t>(surv_count) + 255ULL) / 256ULL));
        HighCardDictMinMaxInsertKernel<<<sgrid, 256, 0, stream>>>(
            d_surv_pos.As<uint64_t>(), surv_count, kvn.d_segs, kvn.d_packed, kvn.d_valid_bits,
            kvn.d_idx, kvn.d_bytes, d_khash,
            has_val_col ? reinterpret_cast<const int64_t *>(vflat->d_data) : nullptr,
            (has_val_col && vflat->has_null) ? vflat->d_valid : nullptr, has_val_col, agg_mask,
            d_ht_ref.As<unsigned long long>(), d_ht_min.As<int64_t>(), d_ht_max.As<int64_t>(),
            d_ht_has_val.As<uint32_t>(), d_ht_cnt_star.As<unsigned long long>(),
            d_ht_cnt_val.As<unsigned long long>(), ht_cap - 1ULL, d_null_grp.As<NullGroupAggDev>(),
            d_ovf.As<uint32_t>());

        uint32_t h_ovf = 0u;
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(&h_ovf, d_ovf.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) !=
                hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        if (h_ovf == 0u) {
            inserted_ok = true;
            break;
        }
        if (ht_cap >= (1ULL << 26u)) return 1;
        ht_cap <<= 1u;
    }
    if (!inserted_ok) return 1;

    // Release surviving row buffer before allocating compact output buffers.
    d_surv_pos.Reset();

    // Step 3: Compact occupied hash slots + optional NULL group into dense TCR device buffers.
    NullGroupAggDev h_null{};
    if (hipMemcpyAsync(&h_null, d_null_grp.ptr, sizeof(NullGroupAggDev), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }
    const uint64_t max_out = static_cast<uint64_t>(surv_count) + ((h_null.cnt_star > 0ULL) ? 1ULL : 0ULL);

    PooledGpuBuf d_refs, d_lens, d_agg_vbytes, d_ng_cnt;
    PooledGpuBuf d_out_min, d_out_max, d_out_cstar, d_out_cval;
    if (!d_refs.Alloc(static_cast<size_t>(max_out) * sizeof(uint64_t), device_id) ||
        !d_lens.Alloc(static_cast<size_t>(max_out) * sizeof(uint32_t), device_id) ||
        !d_ng_cnt.Alloc(sizeof(uint32_t), device_id) ||
        hipMemsetAsync(d_ng_cnt.ptr, 0, sizeof(uint32_t), stream) != hipSuccess) {
        return -1;
    }
    if ((agg_mask & (kAggBitMin | kAggBitMax)) &&
        !d_agg_vbytes.Alloc(static_cast<size_t>(max_out), device_id)) {
        return -1;
    }
    if ((agg_mask & kAggBitMin) &&
        !d_out_min.Alloc(static_cast<size_t>(max_out) * sizeof(int64_t), device_id)) {
        return -1;
    }
    if ((agg_mask & kAggBitMax) &&
        !d_out_max.Alloc(static_cast<size_t>(max_out) * sizeof(int64_t), device_id)) {
        return -1;
    }
    if ((agg_mask & kAggBitCountStar) &&
        !d_out_cstar.Alloc(static_cast<size_t>(max_out) * sizeof(int64_t), device_id)) {
        return -1;
    }
    if ((agg_mask & kAggBitCountVal) &&
        !d_out_cval.Alloc(static_cast<size_t>(max_out) * sizeof(int64_t), device_id)) {
        return -1;
    }

    const unsigned cgrid =
        static_cast<unsigned>(std::min<uint64_t>(4096ULL, (ht_cap + 255ULL) / 256ULL));
    CompactHighCardSlotsKernel<<<cgrid, 256, 0, stream>>>(
        d_ht_ref.As<unsigned long long>(), d_ht_min.As<int64_t>(), d_ht_max.As<int64_t>(),
        d_ht_has_val.As<uint32_t>(), d_ht_cnt_star.As<unsigned long long>(),
        d_ht_cnt_val.As<unsigned long long>(), ht_cap, agg_mask, kvn.d_segs, kvn.d_idx, kvn.d_bytes,
        d_refs.As<uint64_t>(), d_lens.As<uint32_t>(), d_out_min.As<int64_t>(),
        d_out_max.As<int64_t>(), d_agg_vbytes.As<uint8_t>(), d_out_cstar.As<int64_t>(),
        d_out_cval.As<int64_t>(), d_ng_cnt.As<uint32_t>());

    uint32_t num_nonnull_groups = 0u;
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(&num_nonnull_groups, d_ng_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                       stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    uint64_t total_groups = static_cast<uint64_t>(num_nonnull_groups);
    if (h_null.cnt_star > 0ULL) {
        const uint64_t zref = 0ULL;
        const uint32_t zlen = 0u;
        const uint8_t hv = (h_null.has_val != 0u) ? 1u : 0u;
        const int64_t mn = hv ? h_null.min_v : 0LL;
        const int64_t mx = hv ? h_null.max_v : 0LL;
        const int64_t cs = static_cast<int64_t>(h_null.cnt_star);
        const int64_t cv = static_cast<int64_t>(h_null.cnt_val);
        if (hipMemcpyAsync(d_refs.As<uint64_t>() + total_groups, &zref, sizeof(zref),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(d_lens.As<uint32_t>() + total_groups, &zlen, sizeof(zlen),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        if ((agg_mask & (kAggBitMin | kAggBitMax)) &&
            hipMemcpyAsync(d_agg_vbytes.As<uint8_t>() + total_groups, &hv, 1u,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        if ((agg_mask & kAggBitMin) &&
            hipMemcpyAsync(d_out_min.As<int64_t>() + total_groups, &mn, sizeof(mn),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        if ((agg_mask & kAggBitMax) &&
            hipMemcpyAsync(d_out_max.As<int64_t>() + total_groups, &mx, sizeof(mx),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        if ((agg_mask & kAggBitCountStar) &&
            hipMemcpyAsync(d_out_cstar.As<int64_t>() + total_groups, &cs, sizeof(cs),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        if ((agg_mask & kAggBitCountVal) &&
            hipMemcpyAsync(d_out_cval.As<int64_t>() + total_groups, &cv, sizeof(cv),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return -1;
        }
        // Synchronize before stack locals go out of scope.
        if (hipStreamSynchronize(stream) != hipSuccess) {
            return -1;
        }
        ++total_groups;
    }

    // Release hash table before gathering strings.
    d_ht_ref.Reset();
    d_ht_min.Reset();
    d_ht_max.Reset();
    d_ht_has_val.Reset();
    d_ht_cnt_star.Reset();
    d_ht_cnt_val.Reset();

    if (total_groups == 0ULL) return 0;

    // Step 4: Exclusive scan key lengths, gather ONLY the `total_groups` unique group key strings,
    // and pack validity bitmasks directly in VRAM.
    PooledGpuBuf d_offsets, d_bytes, d_key_vbits, d_agg_vbits, d_vflags;
    const uint64_t vwords = (total_groups + 63ULL) >> 6u;
    if (!d_offsets.Alloc(static_cast<size_t>(total_groups + 1ULL) * sizeof(uint32_t), device_id) ||
        !d_key_vbits.Alloc(static_cast<size_t>(vwords) * sizeof(uint64_t), device_id) ||
        !d_vflags.Alloc(sizeof(uint32_t) * 2u, device_id) ||
        hipMemsetAsync(d_vflags.ptr, 0, sizeof(uint32_t) * 2u, stream) != hipSuccess) {
        return -1;
    }
    if ((agg_mask & (kAggBitMin | kAggBitMax)) &&
        !d_agg_vbits.Alloc(static_cast<size_t>(vwords) * sizeof(uint64_t), device_id)) {
        return -1;
    }

    uint64_t key_total_bytes = 0ULL;
    if (!ExclusiveScanU32ToU32Checked(d_lens.As<uint32_t>(), d_offsets.As<uint32_t>(), total_groups,
                                      key_total_bytes, device_id, stream)) {
        return 1;
    }
    if (!d_bytes.Alloc(std::max<size_t>(static_cast<size_t>(key_total_bytes), 16u), device_id)) {
        return -1;
    }

    const unsigned ggrid =
        static_cast<unsigned>(std::min<uint64_t>(4096ULL, (total_groups + 255ULL) / 256ULL));
    GatherHighCardGroupStringsKernel<<<ggrid, 256, 0, stream>>>(
        d_refs.As<uint64_t>(), total_groups, kvn.d_segs, kvn.d_idx, kvn.d_bytes,
        d_offsets.As<uint32_t>(), d_lens.As<uint32_t>(), d_bytes.As<uint8_t>());

    const unsigned wgrid =
        static_cast<unsigned>(std::min<uint64_t>(4096ULL, (vwords + 255ULL) / 256ULL));
    PackValidBitsFromBytesAndRefKernel<<<wgrid, 256, 0, stream>>>(
        d_refs.As<uint64_t>(), d_agg_vbytes.As<uint8_t>(), total_groups,
        d_key_vbits.As<uint64_t>(), d_agg_vbits.As<uint64_t>(), d_vflags.As<uint32_t>());

    uint32_t h_vf[2] = {0u, 0u};
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_vf, d_vflags.ptr, sizeof(h_vf), hipMemcpyDeviceToHost, stream) !=
            hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return -1;
    }

    // Hand off pooled TCR-allocated device buffers directly to caller (zero CPU copy!).
    out->num_groups = total_groups;
    out->key_total_bytes = key_total_bytes;
    out->key_has_nulls = (h_vf[0] != 0u) ? 1u : 0u;
    out->agg_has_nulls = (h_vf[1] != 0u) ? 1u : 0u;
    out->d_key_bytes = d_bytes.ReleaseOwnership();
    out->d_key_offsets = d_offsets.ReleaseOwnership();
    out->d_key_lengths = d_lens.ReleaseOwnership();
    out->d_key_valid_bits = d_key_vbits.ReleaseOwnership();
    out->d_min_vals = d_out_min.ReleaseOwnership();
    out->d_max_vals = d_out_max.ReleaseOwnership();
    out->d_agg_valid_bits = d_agg_vbits.ReleaseOwnership();
    out->d_count_star = d_out_cstar.ReleaseOwnership();
    out->d_count_val = d_out_cval.ReleaseOwnership();
    return 0;
}

} // namespace tqex_gpu_store_internal
