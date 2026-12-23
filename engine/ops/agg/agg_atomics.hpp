// SPDX-License-Identifier: Apache-2.0
// Portable lock-free device atomics and key-slot probe/insert helpers (CUDA + ROCm safe).
#pragma once

#include "ops/agg/agg_key_encoding.hpp"

namespace tenzza::agg {

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ inline uint32_t AtomicLoadU32(const uint32_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline uint64_t AtomicLoadU64(const uint64_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline uint64_t AtomicLoadAcquireU64(const uint64_t *ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ inline void AtomicStoreReleaseU64(uint64_t *ptr, uint64_t val) {
#if defined(TENZZA_GPU_BACKEND_CUDA) && defined(__CUDACC__)
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device> ref(*ptr);
    ref.store(val, cuda::memory_order_release);
#else
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#endif
}

// Portable wave32/wave64-safe block-level prefix compaction allocator (kBlockThreads = 256).
// MUST be called uniformly by all threads in the block. Issues at most 1 global atomicAdd per block.
// s_chunk must have at least 17 entries.
__device__ inline uint32_t BlockCompactAlloc256(uint32_t flag, uint32_t *d_cursor,
                                                uint32_t *s_scan, uint32_t *s_chunk,
                                                uint32_t &s_base, uint32_t &block_total_out) {
    const uint32_t tid = threadIdx.x;
    s_scan[tid] = flag;
    __syncthreads();
    if (tid < 16u) {
        const uint32_t off = tid * 16u;
        uint32_t sum = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t v = s_scan[off + j];
            s_scan[off + j] = sum;
            sum += v;
        }
        s_chunk[tid] = sum;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t total = 0u;
#pragma unroll
        for (uint32_t c = 0u; c < 16u; ++c) {
            const uint32_t v = s_chunk[c];
            s_chunk[c] = total;
            total += v;
        }
        s_chunk[16] = total;
        s_base = (total != 0u) ? atomicAdd(d_cursor, total) : 0u;
    }
    __syncthreads();
    block_total_out = s_chunk[16];
    const uint32_t out = s_base + s_chunk[tid >> 4u] + s_scan[tid];
    __syncthreads();
    return out;
}

__device__ inline uint32_t BlockCompactAlloc256(uint32_t flag, uint32_t *d_cursor,
                                                uint32_t *s_scan, uint32_t *s_chunk,
                                                uint32_t &s_base) {
    uint32_t unused_total = 0u;
    return BlockCompactAlloc256(flag, d_cursor, s_scan, s_chunk, s_base, unused_total);
}

__device__ inline uint64_t AtomicAddU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicAdd(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(val)));
}

__device__ inline uint64_t AtomicOrU64(uint64_t *addr, uint64_t val) {
    return static_cast<uint64_t>(atomicOr(reinterpret_cast<unsigned long long *>(addr),
                                          static_cast<unsigned long long>(val)));
}

// Portable wave32/wave64-safe validity bitmask OR over a contiguous block allocation [s_base, s_base + block_total).
// dst_valid must be pre-zeroed; issues at most 5 global AtomicOrU64 per 256 output rows.
__device__ inline void BlockOrValidBits(uint8_t vf, bool active, uint32_t g, uint32_t s_base,
                                        uint32_t block_total, uint64_t capacity_groups,
                                        uint64_t *dst_valid, uint32_t *d_any_null,
                                        uint64_t *s_vmask) {
    if (block_total == 0u) return;
    const uint32_t tid = threadIdx.x;
    if (active && static_cast<uint64_t>(g) < capacity_groups && vf == 0u && d_any_null != nullptr) {
        atomicOr(d_any_null, 1u);
    }
    if (dst_valid == nullptr || static_cast<uint64_t>(s_base) >= capacity_groups) return;
    const uint64_t first_word = static_cast<uint64_t>(s_base) >> 6u;
    const uint64_t max_g = static_cast<uint64_t>(s_base) + static_cast<uint64_t>(block_total) - 1ULL;
    const uint64_t capped_g = (max_g >= capacity_groups) ? (capacity_groups - 1ULL) : max_g;
    const uint32_t num_w = static_cast<uint32_t>((capped_g >> 6u) - first_word + 1ULL);
    if (tid < 5u) s_vmask[tid] = 0ULL;
    __syncthreads();
    if (active && static_cast<uint64_t>(g) < capacity_groups && vf != 0u) {
        const uint32_t widx = static_cast<uint32_t>((static_cast<uint64_t>(g) >> 6u) - first_word);
        AtomicOrU64(&s_vmask[widx], 1ULL << (g & 63u));
    }
    __syncthreads();
    if (tid < num_w && s_vmask[tid] != 0ULL) {
        AtomicOrU64(&dst_valid[first_word + tid], s_vmask[tid]);
    }
    __syncthreads();
}

__device__ inline uint64_t AtomicCasU64(uint64_t *addr, uint64_t expected, uint64_t desired) {
    return static_cast<uint64_t>(atomicCAS(reinterpret_cast<unsigned long long *>(addr),
                                           static_cast<unsigned long long>(expected),
                                           static_cast<unsigned long long>(desired)));
}

// Rare two-pass groups reuse the correction slot as a finite anchor.
// Distinct values at this magnitude produce a nonrepresentable M2. A
// zero cannot be the sole value of an extreme group, so zero remains the
// empty sentinel. No scratch allocation or host synchronization is needed.
__device__ inline bool ObserveVarianceAnchor(const AggSoaPtrs &p, uint32_t g,
                                             double mean, double x) {
    if (!NeedsVarianceAnchor(mean)) return false;
    const uint64_t bits = tenzza::runtime::semantics::DoubleToBits(x);
    const uint64_t prior = AtomicCasU64(reinterpret_cast<uint64_t *>(p.f64_c + g), 0ULL, bits);
    if (!IsFiniteF64(x) || x == 0.0 || (prior != 0ULL && bits != prior))
        AtomicOrU64(reinterpret_cast<uint64_t *>(p.f64_b + g), 0x7FF8000000000000ULL);
    return true;
}

__device__ inline void AtomicAddF64(double *addr, double val) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600) || defined(__HIP_DEVICE_COMPILE__)
    atomicAdd(addr, val);
#else
    auto *uaddr = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *uaddr;
    unsigned long long assumed = 0ULL;
    do {
        assumed = old;
        const double next = __longlong_as_double(static_cast<long long>(assumed)) + val;
        old = atomicCAS(uaddr, assumed, static_cast<unsigned long long>(__double_as_longlong(next)));
    } while (old != assumed);
#endif
}

__device__ inline void AtomicMinU64(uint64_t *addr, uint64_t val) {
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

__device__ inline void AtomicMaxU64(uint64_t *addr, uint64_t val) {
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

// 192-bit lock-free carry-safe signed addition (exact 128-bit overflow verified at finalization).
__device__ inline void AtomicAddI128Checked(uint64_t *lo_ptr, uint64_t *hi_ptr, uint64_t *ext_ptr,
                                            tenzza::runtime::semantics::SignedI128 v) {
    const uint64_t old_lo = AtomicAddU64(lo_ptr, v.lo);
    const uint64_t c0 = ((old_lo + v.lo) < old_lo) ? 1ULL : 0ULL;
    const uint64_t v_hi_u = static_cast<uint64_t>(v.hi);
    const uint64_t v_ext = (v.hi < 0) ? ~0ULL : 0ULL;
    uint64_t c1 = 0ULL;
    if (v_hi_u != 0ULL) {
        const uint64_t old_hi = AtomicAddU64(hi_ptr, v_hi_u);
        if ((old_hi + v_hi_u) < old_hi) c1 += 1ULL;
    }
    if (c0 != 0ULL) {
        const uint64_t old_hi2 = AtomicAddU64(hi_ptr, 1ULL);
        if (old_hi2 == 0xFFFFFFFFFFFFFFFFULL) c1 += 1ULL;
    }
    const uint64_t ext_delta = v_ext + c1;
    if (ext_delta != 0ULL) {
        AtomicAddU64(ext_ptr, ext_delta);
    }
}

// Lock-free CAS loop for VARCHAR (Prefix64 + exact byte) and I128 MIN/MAX via row IDs.
__device__ inline void AtomicMinMaxRowId(uint32_t *best_row_ptr, uint32_t cand_row,
                                         const GaggDeviceCol &col, bool is_min) {
    uint32_t cur = AtomicLoadU32(best_row_ptr);
    for (;;) {
        if (cur != kEmptyRowId) {
            if (cur == cand_row) break;
            const int cmp = CompareSingleValuesNonNull(col, cand_row, cur);
            if (is_min ? (cmp >= 0) : (cmp <= 0)) break;
        }
        const uint32_t prev = atomicCAS(best_row_ptr, cur, cand_row);
        if (prev == cur) break;
        cur = prev;
    }
}

// Wait-free single-CAS publisher for 16-byte (p0, p1) MIN/MAX(VARCHAR) snapshot bound.
// Zero spin-locks; wave32/wave64 safe; paired with acquire loads on the reader hot path.
__device__ inline void TryPublishVarcharSnap(uint64_t *snap_p0_ptr, uint64_t *snap_p1_ptr,
                                             uint64_t *snap_seq_ptr, uint64_t p0, uint64_t p1,
                                             bool is_min) {
    if (snap_seq_ptr == nullptr || snap_p0_ptr == nullptr || snap_p1_ptr == nullptr) return;
    const uint64_t s = AtomicLoadU64(snap_seq_ptr);
    if ((s & 1ULL) == 0ULL && AtomicCasU64(snap_seq_ptr, s, s + 1ULL) == s) {
        __threadfence();
        const uint64_t old_sp0 = *snap_p0_ptr;
        const uint64_t old_sp1 = *snap_p1_ptr;
        const bool better =
            (s == 0ULL) ||
            (is_min ? (p0 < old_sp0 || (p0 == old_sp0 && p1 < old_sp1))
                    : (p0 > old_sp0 || (p0 == old_sp0 && p1 > old_sp1)));
        if (better) {
            *snap_p0_ptr = p0;
            *snap_p1_ptr = p1;
        }
        __threadfence();
        (void)AtomicCasU64(snap_seq_ptr, s + 1ULL, s + 2ULL);
    }
}

// Wait-free 16-byte (p0, p1) fast-reject against global snapshot bound.
// Returns true iff `cand` is provably strictly worse than an already-committed group winner.
__device__ inline bool VarcharFastRejectBySnap128(const uint64_t *snap_p0_ptr,
                                                  const uint64_t *snap_p1_ptr,
                                                  const uint64_t *snap_seq_ptr, uint64_t cand_p0,
                                                  uint64_t cand_p1, bool is_min,
                                                  bool &snap_valid_out, uint64_t &sp0_out,
                                                  uint64_t &sp1_out) {
    snap_valid_out = false;
    sp0_out = 0ULL;
    sp1_out = 0ULL;
    if (snap_seq_ptr == nullptr || snap_p0_ptr == nullptr || snap_p1_ptr == nullptr) return false;
    const uint64_t seq1 = AtomicLoadU64(snap_seq_ptr);
    if (seq1 == 0ULL || (seq1 & 1ULL) != 0ULL) return false;
    const uint64_t sp0 = AtomicLoadU64(snap_p0_ptr);
    const uint64_t sp1 = AtomicLoadU64(snap_p1_ptr);
    const uint64_t seq2 = AtomicLoadU64(snap_seq_ptr);
    if (seq1 != seq2) return false;
    snap_valid_out = true;
    sp0_out = sp0;
    sp1_out = sp1;
    if (cand_p0 != sp0) {
        return is_min ? (cand_p0 > sp0) : (cand_p0 < sp0);
    }
    return is_min ? (cand_p1 > sp1) : (cand_p1 < sp1);
}

// Lock-free 16-byte big-endian prefix (p0, p1) fast-reject + exact CAS loop for MIN/MAX(VARCHAR).
// `best_pref_ptr` is initialized to UINT64_MAX (MIN) or 0ULL (MAX) and ONLY tightened AFTER a
// winning CAS on `best_row_ptr`; the optional wait-free (snap_p0, snap_p1, snap_seq) cache rejects
// shared-8-byte-prefix strings (e.g. URLs/paths) in L2 with zero random string reads or atomics.
__device__ inline void AtomicMinMaxVarcharRowId(uint32_t *best_row_ptr, uint64_t *best_pref_ptr,
                                                uint64_t *snap_p1_ptr, uint64_t *snap_p0_ptr,
                                                uint64_t *snap_seq_ptr, uint32_t cand_row,
                                                uint64_t cand_p0, uint64_t cand_p1,
                                                const GaggDeviceCol &col, bool is_min) {
    if (best_pref_ptr != nullptr) {
        const uint64_t cur_p0 = *reinterpret_cast<const volatile uint64_t *>(best_pref_ptr);
        if (is_min ? (cand_p0 > cur_p0) : (cand_p0 < cur_p0)) return;
    }
    bool snap_valid = false;
    uint64_t sp0 = 0ULL;
    uint64_t sp1 = 0ULL;
    if (VarcharFastRejectBySnap128(snap_p0_ptr, snap_p1_ptr, snap_seq_ptr, cand_p0, cand_p1, is_min,
                                   snap_valid, sp0, sp1)) {
        return;
    }
    uint32_t cur = AtomicLoadU32(best_row_ptr);
    for (;;) {
        if (cur != kEmptyRowId) {
            if (cur == cand_row) break;
            if (best_pref_ptr != nullptr) {
                const uint64_t cur_p0 =
                    *reinterpret_cast<const volatile uint64_t *>(best_pref_ptr);
                if (is_min ? (cand_p0 > cur_p0) : (cand_p0 < cur_p0)) return;
            }
            uint64_t cur_row_p0 = 0ULL;
            uint64_t cur_row_p1 = 0ULL;
            (void)ReadVarcharBe128PrefixAndValid(col, cur, cur_row_p0, cur_row_p1);
            if (cand_p0 != cur_row_p0) {
                if (is_min ? (cand_p0 > cur_row_p0) : (cand_p0 < cur_row_p0)) {
                    if (!snap_valid || cur_row_p0 != sp0 ||
                        (is_min ? (cur_row_p1 < sp1) : (cur_row_p1 > sp1))) {
                        TryPublishVarcharSnap(snap_p0_ptr, snap_p1_ptr, snap_seq_ptr, cur_row_p0,
                                              cur_row_p1, is_min);
                    }
                    return;
                }
            } else if (cand_p1 != cur_row_p1) {
                if (is_min ? (cand_p1 > cur_row_p1) : (cand_p1 < cur_row_p1)) {
                    if (!snap_valid || cur_row_p0 != sp0 ||
                        (is_min ? (cur_row_p1 < sp1) : (cur_row_p1 > sp1))) {
                        TryPublishVarcharSnap(snap_p0_ptr, snap_p1_ptr, snap_seq_ptr, cur_row_p0,
                                              cur_row_p1, is_min);
                    }
                    return;
                }
            } else {
                const int cmp = CompareVarcharRows(col, cand_row, cur);
                if (is_min ? (cmp >= 0) : (cmp <= 0)) break;
            }
        }
        const uint32_t prev = atomicCAS(best_row_ptr, cur, cand_row);
        if (prev == cur) {
            if (best_pref_ptr != nullptr) {
                if (is_min) AtomicMinU64(best_pref_ptr, cand_p0);
                else AtomicMaxU64(best_pref_ptr, cand_p0);
            }
            TryPublishVarcharSnap(snap_p0_ptr, snap_p1_ptr, snap_seq_ptr, cand_p0, cand_p1, is_min);
            break;
        }
        cur = prev;
    }
}

// Lock-free SMEM CAS loop for I128 MIN/MAX stored in a 64-bit SMEM combiner slot
// (lower 32 bits hold winning row ID, initialized to kEmptyRowId; zero spin-locks, wave32/64 safe).
__device__ inline void AtomicMinMaxRowIdSmem(uint64_t *slot_ptr, uint32_t cand_row,
                                             const GaggDeviceCol &col, bool is_min) {
    auto *uaddr = reinterpret_cast<unsigned long long *>(slot_ptr);
    uint64_t cur64 =
        static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr));
    const uint64_t desired64 = static_cast<uint64_t>(cand_row);
    for (;;) {
        const uint32_t cur = static_cast<uint32_t>(cur64);
        if (cur != kEmptyRowId) {
            if (cur == cand_row) break;
            const int cmp = CompareSingleValuesNonNull(col, cand_row, cur);
            if (is_min ? (cmp >= 0) : (cmp <= 0)) break;
        }
        const uint64_t prev64 = static_cast<uint64_t>(
            atomicCAS(uaddr, static_cast<unsigned long long>(cur64),
                      static_cast<unsigned long long>(desired64)));
        if (prev64 == cur64) break;
        cur64 = prev64;
    }
}

// Lock-free SMEM CAS loop for VARCHAR MIN/MAX with 16-byte BE prefix fast-reject against both
// global SoA 16-byte snapshot bound and block-local SMEM prefix bound.
__device__ inline void AtomicMinMaxVarcharRowIdSmem(uint64_t *slot_row_ptr,
                                                    uint64_t *slot_pref_ptr,
                                                    const uint64_t *global_p0_ptr,
                                                    const uint64_t *global_p1_ptr,
                                                    const uint64_t *global_sp0_ptr,
                                                    const uint64_t *global_seq_ptr,
                                                    uint32_t cand_row, uint64_t cand_p0,
                                                    uint64_t cand_p1, const GaggDeviceCol &col,
                                                    bool is_min) {
    if (global_p0_ptr != nullptr) {
        const uint64_t g_pref = *reinterpret_cast<const volatile uint64_t *>(global_p0_ptr);
        if (is_min ? (cand_p0 > g_pref) : (cand_p0 < g_pref)) return;
    }
    bool snap_valid = false;
    uint64_t sp0 = 0ULL;
    uint64_t sp1 = 0ULL;
    if (VarcharFastRejectBySnap128(global_sp0_ptr, global_p1_ptr, global_seq_ptr, cand_p0, cand_p1,
                                   is_min, snap_valid, sp0, sp1)) {
        return;
    }
    const uint64_t s_pref0 = *reinterpret_cast<const volatile uint64_t *>(slot_pref_ptr);
    if (is_min ? (cand_p0 > s_pref0) : (cand_p0 < s_pref0)) return;
    auto *uaddr = reinterpret_cast<unsigned long long *>(slot_row_ptr);
    uint64_t cur64 =
        static_cast<uint64_t>(*reinterpret_cast<const volatile unsigned long long *>(uaddr));
    const uint64_t desired64 = static_cast<uint64_t>(cand_row);
    for (;;) {
        const uint32_t cur = static_cast<uint32_t>(cur64);
        if (cur != kEmptyRowId) {
            if (cur == cand_row) break;
            const uint64_t s_pref = *reinterpret_cast<const volatile uint64_t *>(slot_pref_ptr);
            if (is_min ? (cand_p0 > s_pref) : (cand_p0 < s_pref)) return;
            uint64_t cur_row_p0 = 0ULL;
            uint64_t cur_row_p1 = 0ULL;
            (void)ReadVarcharBe128PrefixAndValid(col, cur, cur_row_p0, cur_row_p1);
            if (cand_p0 != cur_row_p0) {
                if (is_min ? (cand_p0 > cur_row_p0) : (cand_p0 < cur_row_p0)) return;
            } else if (cand_p1 != cur_row_p1) {
                if (is_min ? (cand_p1 > cur_row_p1) : (cand_p1 < cur_row_p1)) return;
            } else {
                const int cmp = CompareVarcharRows(col, cand_row, cur);
                if (is_min ? (cmp >= 0) : (cmp <= 0)) break;
            }
        }
        const uint64_t prev64 = static_cast<uint64_t>(
            atomicCAS(uaddr, static_cast<unsigned long long>(cur64),
                      static_cast<unsigned long long>(desired64)));
        if (prev64 == cur64) {
            if (is_min) AtomicMinU64(slot_pref_ptr, cand_p0);
            else AtomicMaxU64(slot_pref_ptr, cand_p0);
            break;
        }
        cur64 = prev64;
    }
}

// Updates one aggregate `ad` into SoA slot `gid` for one row (lock-free).
__device__ __forceinline__ void AtomicUpdateMinMaxTag(uint64_t *tag_ptr, uint64_t tag) {
    if (tag > *reinterpret_cast<const volatile uint64_t *>(tag_ptr)) {
        AtomicMaxU64(tag_ptr, tag);
    }
}

__device__ __forceinline__ void AtomicMinInlineRep(uint32_t *rep_ptr, uint32_t row) {
    if (row < *reinterpret_cast<const volatile uint32_t *>(rep_ptr)) {
        atomicMin(rep_ptr, row);
    }
}

__device__ __forceinline__ void AtomicMinEntryRowU64(uint64_t *entry_ptr, uint32_t row) {
    uint64_t cur = AtomicLoadU64(entry_ptr);
    while (cur != kEmptyEntryU64) {
        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (row >= crow) break;
        const uint64_t desired = (cur & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(row);
        const uint64_t prev = AtomicCasU64(entry_ptr, cur, desired);
        if (prev == cur) break;
        cur = prev;
    }
}

__device__ __forceinline__ void PublishInline128ReadyPreserveMinRow(uint64_t *entry_ptr,
                                                                   uint64_t expected_pending) {
    __threadfence();
    uint64_t cur = expected_pending;
    for (;;) {
        const uint64_t prev = AtomicCasU64(entry_ptr, cur, cur | (1ULL << 32u));
        if (prev == cur) break;
        cur = prev;
    }
}

__device__ inline void AtomicAccumulateSingleAggToSoa(const GaggAggDesc &ad, const AggSoaPtrs &p,
                                                      uint32_t gid, uint32_t row) {
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) return;
    if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) return;
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
        AtomicAddU64(&p.u64_a[gid], 1ULL);
        return;
    }
    if (IsVarcharMinMaxAgg(ad)) {
        uint64_t p0 = 0ULL;
        uint64_t p1 = 0ULL;
        if (ReadVarcharBe128PrefixAndValid(ad.val_col, row, p0, p1)) {
            AtomicMinMaxVarcharRowId(&p.row_id[gid], p.u64_a ? &p.u64_a[gid] : nullptr,
                                     p.u64_b ? &p.u64_b[gid] : nullptr,
                                     p.u64_c ? &p.u64_c[gid] : nullptr,
                                     p.u64_d ? &p.u64_d[gid] : nullptr, row, p0, p1, ad.val_col,
                                     ad.agg_op == TENZZA_AGG_OP_MIN);
        }
        return;
    }
    bool has_vlen = false;
    int64_t vlen = 0LL;
    if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
        uint32_t seg_hint = 0xFFFFFFFFu;
        vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, seg_hint);
        if (vlen < 0LL) return;
        has_vlen = true;
    } else if (!ColRowValid(ad.val_col, row)) {
        return;
    }
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT:
        AtomicAddU64(&p.u64_a[gid], 1ULL);
        break;
    case TENZZA_AGG_OP_SUM_I128: {
        const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                : LoadNumericAsI128(ad.val_col, row);
        AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_d[gid]) == 0ULL) {
            AtomicAddU64(&p.u64_d[gid], 1ULL);
        }
        break;
    }
    case TENZZA_AGG_OP_SUM_F64:
        AtomicAddF64(&p.f64_a[gid],
                     has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, row));
        if (*reinterpret_cast<const volatile uint64_t *>(&p.u64_b[gid]) == 0ULL) {
            AtomicAddU64(&p.u64_b[gid], 1ULL);
        }
        break;
    case TENZZA_AGG_OP_AVG:
        if (ad.is_int_avg != 0u) {
            const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                    : LoadNumericAsI128(ad.val_col, row);
            AtomicAddI128Checked(&p.u64_a[gid], &p.u64_b[gid], &p.u64_c[gid], v);
            AtomicAddU64(&p.u64_d[gid], 1ULL);
        } else {
            AtomicAddF64(&p.f64_a[gid], has_vlen ? static_cast<double>(vlen)
                                                 : LoadNumericAsDouble(ad.val_col, row));
            AtomicAddU64(&p.u64_b[gid], 1ULL);
        }
        break;
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX: {
        const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
        if (IsRowIdMinMaxCol(ad.val_col)) {
            AtomicMinMaxRowId(&p.row_id[gid], row, ad.val_col, is_min);
        } else {
            const uint64_t ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                                         : EncodeTotalOrderKey64(ad.val_col, row);
            const uint64_t mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTag(ad.val_col, row);
            const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&p.u64_a[gid]);
            if (is_min) {
                if (ok < cur) AtomicMinU64(&p.u64_a[gid], ok);
            } else {
                if (ok > cur) AtomicMaxU64(&p.u64_a[gid], ok);
            }
            AtomicUpdateMinMaxTag(&p.u64_b[gid], mm_tag);
        }
        break;
    }
    case TENZZA_AGG_OP_VAR_SAMP:
    case TENZZA_AGG_OP_VAR_POP:
    case TENZZA_AGG_OP_STDDEV_SAMP:
    case TENZZA_AGG_OP_STDDEV_POP:
        AtomicAddF64(&p.f64_a[gid],
                     has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, row));
        AtomicAddU64(&p.u64_b[gid], 1ULL);
        break;
    default:
        break;
    }
}

// Updates a dense SoA group slot `gid` for one row across all non-DISTINCT aggregates.
[[maybe_unused]] static __device__ __noinline__ void AtomicAccumulateRowToSoa(
    const GaggAggSet &aggs, const AggSoaSet &soa, uint32_t gid, uint32_t row,
    bool skip_varchar_mm = false) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (skip_varchar_mm && IsVarcharMinMaxAgg(ad)) {
            continue;
        }
        AtomicAccumulateSingleAggToSoa(ad, soa.ptrs[a], gid, row);
    }
}

__device__ inline uint32_t ProbeOrInsertKeySlot(const GaggKeySet &keys, uint32_t row, uint64_t h64,
                                                uint64_t *d_entries, uint64_t cap_mask,
                                                uint64_t max_probe,
                                                VNativeSegCursor *seg_cur_or_null = nullptr) {
    const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
    const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(row);
    for (uint64_t step = 0ULL; step < max_probe; ++step) {
        const uint64_t sl = (h64 + step) & cap_mask;
        uint64_t cur = AtomicLoadU64(&d_entries[sl]);
        if (cur == kEmptyEntryU64) {
            const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
            if (prev == kEmptyEntryU64) return static_cast<uint32_t>(sl);
            cur = prev;
        }
        const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (ctag == tag && (seg_cur_or_null != nullptr
                                ? FastKeyTuplesEqualWithCursor(keys, crow, row, *seg_cur_or_null)
                                : KeyTuplesEqual(keys, crow, row))) {
            if (row < crow && KeysHaveFloatDType(keys)) {
                AtomicMinEntryRowU64(&d_entries[sl], row);
            }
            return static_cast<uint32_t>(sl);
        }
    }
    return kEmptyRowId;
}

__device__ inline uint32_t ProbeKeySlotReadOnly(const GaggKeySet &keys, uint32_t row, uint64_t h64,
                                                const uint64_t *d_entries, uint64_t cap_mask) {
    const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
    for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
        const uint64_t sl = (h64 + step) & cap_mask;
        const uint64_t cur = d_entries[sl];
        if (cur == kEmptyEntryU64) return kEmptyRowId;
        const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
        if (ctag == tag && KeyTuplesEqual(keys, crow, row)) return static_cast<uint32_t>(sl);
    }
    return kEmptyRowId;
}

#endif // __CUDACC__ || __HIPCC__

} // namespace tenzza::agg
