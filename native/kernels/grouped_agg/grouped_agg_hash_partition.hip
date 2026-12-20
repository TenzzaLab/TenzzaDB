// SPDX-License-Identifier: Apache-2.0
// Zero-LibTorch Multi-Variant GPU Grouped Aggregation Engine:
//   - Variant A4 (A4_GLOBAL_HASH): Lock-free 64-bit open-addressing multi-key hash table
//   - A2 -> A4 Zero-Rescan Mid-Scan Spill Resume (RunA4FromSpill)
//   - Variant A5 (A5_RADIX_PARTITIONED): Bounded-VRAM streaming tile Radix-partitioned GroupBy
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).

#include "kernels/grouped_agg/grouped_agg_internal.hpp"
#include "kernels/grouped_agg/grouped_agg_l2_radix.hpp"

namespace tqex_gagg {

struct WelfordMergeOp {
    __host__ __device__ inline WelfordState operator()(const WelfordState &a,
                                                       const WelfordState &b) const {
        return WelfordMerge(a, b);
    }
};

namespace {

inline bool SyncStream(hipStream_t stream) {
    return !HipFail(hipStreamSynchronize(stream));
}

inline bool SyncAndReset(hipStream_t stream, DeviceBuf &buf) {
    if (!buf.ptr) return true;
    if (!SyncStream(stream)) return false;
    buf.Reset();
    return true;
}

// ---------------------------------------------------------------------------
// Lock-Free Multi-Key Hash Table Kernels (Single 64-bit Atomic CAS Protocol)
// ---------------------------------------------------------------------------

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

template <bool kFusedCount>
__global__ void A4InsertRowsKernel(GaggKeySet keys, const uint64_t *global_filter,
                                   const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                   uint64_t *d_entries, uint64_t *d_slot_cnt, uint64_t cap_mask,
                                   uint64_t max_probe, uint32_t *d_row_slots,
                                   uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_comb_slot, s_comb_cnt);
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    uint32_t prev_row = kEmptyRowId;
    uint64_t prev_h64 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    VNativeSegCursor seg_cur{};
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if constexpr (!kFusedCount) d_row_slots[i] = kEmptyRowId;
            continue;
        }
        const uint64_t h64 = FastHashKeyWithCursor(keys, r, seg_cur);
        uint32_t sl = kEmptyRowId;
        if (prev_row != kEmptyRowId && h64 == prev_h64 &&
            FastKeyTuplesEqualWithCursor(keys, prev_row, r, seg_cur)) {
            if constexpr (kFusedCount) {
                ++prev_run;
                continue;
            }
            sl = prev_slot;
        } else {
            if constexpr (kFusedCount) {
                if (prev_run != 0ULL) {
                    FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
                    prev_run = 0ULL;
                }
            }
            sl = ProbeOrInsertKeySlot(keys, r, h64, d_entries, cap_mask, max_probe, &seg_cur);
            if (sl == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                aborted = true;
                break;
            }
            prev_row = r;
            prev_h64 = h64;
            prev_slot = sl;
            if constexpr (kFusedCount) {
                prev_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            d_row_slots[i] = sl;
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) {
            FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
        }
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_slot_cnt, d_need_grow);
    }
}

__global__ void A4CountOccupiedSlotsKernel(const uint64_t *d_entries, uint64_t cap,
                                           uint32_t *d_num_groups) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_entries[sl] != kEmptyEntryU64) ++acc;
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void A4CompactSlotsKernel(const uint64_t *d_entries, uint64_t cap, uint32_t *d_slot_gid,
                                     uint32_t *d_rep_rows, uint32_t *d_cursor,
                                     const uint64_t *d_k0_in = nullptr,
                                     const uint64_t *d_k1_in = nullptr,
                                     uint64_t *d_out_k0 = nullptr,
                                     uint64_t *d_out_k1 = nullptr) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_entries[sl] : kEmptyEntryU64;
        const bool active = (sl < cap) && (ent != kEmptyEntryU64);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            if (d_out_k0 != nullptr && d_k0_in != nullptr) d_out_k0[g] = d_k0_in[sl];
            if (d_out_k1 != nullptr && d_k1_in != nullptr) d_out_k1[g] = d_k1_in[sl];
        }
    }
}

__global__ void A4CompactSlotsWithCountKernel(const uint64_t *d_entries, const uint64_t *d_slot_cnt,
                                              uint64_t cap, uint32_t *d_rep_rows,
                                              uint64_t *d_counts_out, uint32_t *d_cursor,
                                              const uint64_t *d_k0_in = nullptr,
                                              const uint64_t *d_k1_in = nullptr,
                                              uint64_t *d_out_k0 = nullptr,
                                              uint64_t *d_out_k1 = nullptr) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_entries[sl] : kEmptyEntryU64;
        const bool active = (sl < cap) && (ent != kEmptyEntryU64);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            d_counts_out[g] = d_slot_cnt[sl];
            if (d_out_k0 != nullptr && d_k0_in != nullptr) d_out_k0[g] = d_k0_in[sl];
            if (d_out_k1 != nullptr && d_k1_in != nullptr) d_out_k1[g] = d_k1_in[sl];
        }
    }
}

// Wait-free inline 128-bit fixed-width hash table (zero KeyTuplesEqual / __noinline__,
// zero spin-locks, zero device-wide __threadfence): bit 32 of d_entries[sl] is published
// with AtomicStoreReleaseU64 and observed with AtomicLoadAcquireU64.
template <bool kFusedCount>
__global__ void A4InsertInline128Kernel(GaggKeySet keys, const uint64_t *global_filter,
                                        const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                        uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1,
                                        uint64_t *d_slot_cnt, uint64_t cap_mask,
                                        uint64_t max_probe, uint32_t *d_row_slots,
                                        uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_comb_slot, s_comb_cnt);
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if constexpr (!kFusedCount) d_row_slots[i] = kEmptyRowId;
            continue;
        }
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        LoadInlineFixed128Key(keys, r, k0, k1);
        uint32_t matched = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            if constexpr (kFusedCount) {
                ++prev_run;
                continue;
            }
            matched = prev_slot;
        } else {
            if constexpr (kFusedCount) {
                if (prev_run != 0ULL) {
                    FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
                    prev_run = 0ULL;
                }
            }
            uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
            h64 = CombineHash64(h64, SplitMix64(k1));
            if (h64 == 0ULL) h64 = 1ULL;
            const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
            const uint64_t desired_pending =
                (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(r);
            const uint64_t desired_ready = desired_pending | (1ULL << 32u);

            uint64_t sl = h64 & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_k0[sl] = k0;
                        d_k1[sl] = k1;
                        AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_entries[sl])
                                                           : prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    if (((cur >> 32u) & 1ULL) != 0ULL) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&d_k0[sl]) == k0 &&
                            *reinterpret_cast<const volatile uint64_t *>(&d_k1[sl]) == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        uint64_t ck0 = 0ULL;
                        uint64_t ck1 = 0ULL;
                        LoadInlineFixed128Key(keys, crow, ck0, ck1);
                        if (ck0 == k0 && ck1 == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                aborted = true;
                break;
            }
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_slot = matched;
            if constexpr (kFusedCount) {
                prev_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            d_row_slots[i] = matched;
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) {
            FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
        }
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_slot_cnt, d_need_grow);
    }
}

// Lock-free 256-slot block SMEM counter combiner (3 KiB SMEM, 1 slot per thread) for A4 inline64
// pure COUNT(*), eliminating direct-mapped collisions across medium-low NDV (65..256 groups).
constexpr uint32_t kA4CountCombSlots = 256u;

__device__ inline void A4CountCombInit256(uint32_t *s_slot, uint64_t *s_cnt) {
    if (threadIdx.x < kA4CountCombSlots) {
        s_slot[threadIdx.x] = kEmptyRowId;
        s_cnt[threadIdx.x] = 0ULL;
    }
    __syncthreads();
}

__device__ inline void A4CountCombAdd256(uint32_t *s_slot, uint64_t *s_cnt, uint64_t *d_slot_cnt,
                                         uint32_t slot, uint64_t delta) {
    const uint32_t cs = (slot ^ (slot >> 8u)) & (kA4CountCombSlots - 1u);
    uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
    if (cur == kEmptyRowId) {
        const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
        cur = (prev == kEmptyRowId) ? slot : prev;
    }
    if (cur == slot) {
        AtomicAddU64(&s_cnt[cs], delta);
    } else {
        AtomicAddU64(&d_slot_cnt[slot], delta);
    }
}

__device__ inline void A4CountCombFlush256(const uint32_t *s_slot, const uint64_t *s_cnt,
                                           uint64_t *d_slot_cnt, const uint32_t *d_need_grow) {
    __syncthreads();
    if (threadIdx.x < kA4CountCombSlots &&
        *reinterpret_cast<const volatile uint32_t *>(d_need_grow) == 0u) {
        const uint32_t sl = s_slot[threadIdx.x];
        const uint64_t c = s_cnt[threadIdx.x];
        if (sl != kEmptyRowId && c != 0ULL) {
            AtomicAddU64(&d_slot_cnt[sl], c);
        }
    }
}

// Leaf inline fixed-width 64-bit key hash table kernels (reserved sentinel slot at index `cap`
// handles keys equal to kEmptyInlineKey across all 2^64 bit patterns; optional `allow_null_key`
// routes NULL single-64-bit keys to dedicated slot `cap + 1` with zero random key reads).
template <bool kPair32, bool kFusedCount>
__global__ void A4InsertInline64Kernel(GaggKeySet keys, const uint64_t *global_filter,
                                       const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                       uint64_t *d_inline_keys, uint32_t *d_inline_rep,
                                       uint64_t *d_inline_cnt, uint64_t cap, uint64_t max_probe,
                                       uint32_t *d_row_slots, uint32_t *d_need_grow,
                                       uint8_t allow_null_key = 0u) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kA4CountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kA4CountCombSlots : 1u];
    if constexpr (kFusedCount) {
        A4CountCombInit256(s_comb_slot, s_comb_cnt);
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    bool has_prev = false;
    bool prev_is_null = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if constexpr (!kFusedCount) d_row_slots[i] = kEmptyRowId;
            continue;
        }
        const bool key_is_null =
            (allow_null_key != 0u && !kPair32 && !ColRowValidFixed(keys.cols[0], r));
        const uint64_t key = key_is_null ? 0ULL : LoadInlineFixed64Key(keys, r, kPair32);
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            if constexpr (kFusedCount) {
                ++prev_run;
                continue;
            }
            matched = prev_slot;
        } else {
            if constexpr (kFusedCount) {
                if (prev_run != 0ULL) {
                    A4CountCombAdd256(s_comb_slot, s_comb_cnt, d_inline_cnt, prev_slot, prev_run);
                    prev_run = 0ULL;
                }
            }
            if (key_is_null) {
                const uint32_t null_slot = sentinel_slot + 1u;
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[null_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[null_slot], kEmptyRowId, r);
                }
                matched = null_slot;
                has_prev = true;
                prev_is_null = true;
                prev_key = 0ULL;
                prev_slot = matched;
            } else if (key == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
                has_prev = true;
                prev_is_null = false;
                prev_key = key;
                prev_slot = matched;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
                has_prev = true;
                prev_is_null = false;
                prev_key = key;
                prev_slot = matched;
            }
            if constexpr (kFusedCount) {
                prev_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            d_row_slots[i] = matched;
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) {
            A4CountCombAdd256(s_comb_slot, s_comb_cnt, d_inline_cnt, prev_slot, prev_run);
        }
        A4CountCombFlush256(s_comb_slot, s_comb_cnt, d_inline_cnt, d_need_grow);
    }
}

__global__ void A4CountOccupiedInline64Kernel(const uint64_t *d_inline_keys,
                                              const uint32_t *d_inline_rep, uint64_t cap,
                                              uint32_t *d_num_groups) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) ++acc;
    }
    if (blockIdx.x == 0u && tid == 0u && d_inline_rep[cap] != kEmptyRowId) {
        ++acc;
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void A4CompactInline64SlotsKernel(const uint64_t *d_inline_keys,
                                             const uint32_t *d_inline_rep, uint64_t cap,
                                             uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                                             uint32_t *d_cursor, uint64_t *d_out_k0 = nullptr,
                                             uint32_t extra_slots = 1u) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t key = (sl < cap) ? d_inline_keys[sl] : kEmptyInlineKey;
        const bool active = (sl < cap) && (key != kEmptyInlineKey);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            d_slot_gid[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
            if (d_out_k0 != nullptr) d_out_k0[g] = key;
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        for (uint32_t e = 0u; e < extra_slots; ++e) {
            const uint32_t srep = d_inline_rep[cap + e];
            if (srep != kEmptyRowId) {
                const uint32_t g = atomicAdd(d_cursor, 1u);
                d_slot_gid[cap + e] = g;
                d_rep_rows[g] = srep;
                if (d_out_k0 != nullptr && e == 0u) d_out_k0[g] = kEmptyInlineKey;
            }
        }
    }
}

__global__ void A4CompactInline64WithCountKernel(const uint64_t *d_inline_keys,
                                                 const uint32_t *d_inline_rep,
                                                 const uint64_t *d_inline_cnt, uint64_t cap,
                                                 uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                                 uint32_t *d_cursor,
                                                 uint64_t *d_out_k0 = nullptr,
                                                 uint32_t extra_slots = 1u) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t key = (sl < cap) ? d_inline_keys[sl] : kEmptyInlineKey;
        const bool active = (sl < cap) && (key != kEmptyInlineKey);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            d_rep_rows[g] = d_inline_rep[sl];
            d_counts_out[g] = d_inline_cnt[sl];
            if (d_out_k0 != nullptr) d_out_k0[g] = key;
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        for (uint32_t e = 0u; e < extra_slots; ++e) {
            const uint32_t srep = d_inline_rep[cap + e];
            if (srep != kEmptyRowId) {
                const uint32_t g = atomicAdd(d_cursor, 1u);
                d_rep_rows[g] = srep;
                d_counts_out[g] = d_inline_cnt[cap + e];
                if (d_out_k0 != nullptr && e == 0u) d_out_k0[g] = kEmptyInlineKey;
            }
        }
    }
}

// Single-pass fused Insert + Multi-Agg kernel for inline fixed-width 64-bit keys (and packed
// pair32 keys): probes/claims slot and accumulates all non-distinct aggregates directly into
// Single-pass fused Insert + Multi-Agg kernel for A4 inline fixed64/pair32 keys: writes directly
// into `slot_soa` using compile-time 512/256/128-slot narrow-64-bit direct-mapped SMEM combiner
// (shared with LocalInsertInline64MultiAggKernel), eliminating `d_row_slots` (when !kWriteRowSlots),
// `MapSlotsToGids`, and `A4AggregateRowsKernel`.
template <bool kPair32, bool kValXform = false, uint32_t kCombSlots = 128u>
__launch_bounds__(256, 4)
__global__ void A4InsertInline64MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_row_ids_or_null, uint64_t num_rows,
    uint64_t *d_inline_keys, uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap,
    uint64_t max_probe, uint32_t *d_row_slots_or_null, uint32_t *d_need_grow,
    uint8_t allow_null_key = 0u) {
    __shared__ uint32_t s_comb_slot[kCombSlots];
    __shared__ SmemWord64 s_comb_pool[kLocalMultiCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ uint8_t s_agg_mode[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    constexpr uint8_t kMaxCoal = kValXform ? 1u : 2u;
    const bool narrow_rows_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(aggs);
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, kMaxCoal);
    const bool comb_on =
        (LocalMultiCombSetup<kCombSlots, kLocalMultiCombPoolWords>(
             aggs, narrow_rows_ok, first_cstar, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode) !=
         0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    bool has_prev = false;
    bool prev_is_null = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    RegCoalSlot s1{};
    (void)s1;
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        const bool key_is_null =
            (allow_null_key != 0u && !kPair32 && !ColRowValidFixed(keys.cols[0], r));
        const uint64_t key = key_is_null ? 0ULL : LoadInlineFixed64Key(keys, r, kPair32);
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                if constexpr (kMaxCoal >= 2u) {
                    LocalMultiCombFlushReg<kCombSlots>(
                        aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                        comb_on, prev_slot, prev_cstar_run, s0, s1);
                } else {
                    LocalMultiCombFlushRegSingle<kCombSlots>(
                        aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                        comb_on, prev_slot, prev_cstar_run, s0);
                }
            }
            if (key_is_null) {
                const uint32_t null_slot = sentinel_slot + 1u;
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[null_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[null_slot], kEmptyRowId, r);
                }
                matched = null_slot;
            } else if (key == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
            }
            has_prev = true;
            prev_is_null = key_is_null;
            prev_key = key;
            prev_slot = matched;
        }
        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<kValXform ? 1 : 0>(aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if constexpr (kMaxCoal >= 2u) {
            if (rp.num_coal >= 2u) {
                RegCoalAccumSlot<0>(aggs.aggs[rp.coal_idx[1]], s1, r, &vlen_seg_hint);
            }
        }
        if (rp.direct_mask != 0u) {
            LocalMultiCombAccumDirectMask<kValXform ? 1 : 0, kCombSlots>(
                aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                comb_on, matched, r, &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        if constexpr (kMaxCoal >= 2u) {
            LocalMultiCombFlushReg<kCombSlots>(
                aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode, comb_on,
                prev_slot, prev_cstar_run, s0, s1);
        } else {
            LocalMultiCombFlushRegSingle<kCombSlots>(
                aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode, comb_on,
                prev_slot, prev_cstar_run, s0);
        }
    }
    LocalMultiCombFlushToSoa<kCombSlots>(aggs, slot_soa, first_cstar, s_comb_slot, s_comb_pool,
                                         s_agg_off, s_agg_mode, comb_on, d_need_grow);
}

// Single-pass fused Insert + Multi-Agg variant supporting MIN/MAX(VARCHAR) alongside fixed aggs.
__launch_bounds__(256)
__global__ void A4InsertInline64MultiAggVarcharKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_row_ids_or_null, uint64_t num_rows,
    uint64_t *d_inline_keys, uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap,
    uint64_t max_probe, uint32_t *d_row_slots_or_null, uint32_t *d_need_grow, uint8_t is_pair32,
    uint8_t allow_null_key = 0u) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u);
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;
    VNativePrefCursor vn_pref_cur{};

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    bool has_prev = false;
    bool prev_is_null = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        const bool key_is_null =
            (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(keys.cols[0], r));
        const uint64_t key = key_is_null ? 0ULL : LoadInlineFixed64Key(keys, r, is_pair32 != 0u);
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                             s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
            }
            if (key_is_null) {
                const uint32_t null_slot = sentinel_slot + 1u;
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[null_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[null_slot], kEmptyRowId, r);
                }
                matched = null_slot;
            } else if (key == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
            }
            has_prev = true;
            prev_is_null = key_is_null;
            prev_key = key;
            prev_slot = matched;
        }
        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.has_varchar_mm != 0u) {
            AccumulateVarcharMmWithCursor(aggs, slot_soa, rp.first_vn_mm_agg, matched, r,
                                          vn_pref_cur);
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<1>(aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask<1>(aggs, slot_soa, rp.direct_mask, s_comb_slot,
                                             s_comb_pool, s_agg_off, comb_on, matched, r,
                                             &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                     comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

// Single-pass fused Insert + Multi-Agg kernel for wait-free inline 2-key 128-bit fixed keys.
template <bool kValXform = false>
__launch_bounds__(256, 4)
__global__ void A4InsertInline128MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_row_ids_or_null, uint64_t num_rows,
    uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1, AggSoaSet slot_soa, uint64_t cap_mask,
    uint64_t max_probe, uint32_t *d_row_slots_or_null, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u);
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        LoadInlineFixed128Key(keys, r, k0, k1);
        uint32_t matched = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                             s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
            }
            uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
            h64 = CombineHash64(h64, SplitMix64(k1));
            if (h64 == 0ULL) h64 = 1ULL;
            const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
            const uint64_t desired_pending =
                (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(r);
            const uint64_t desired_ready = desired_pending | (1ULL << 32u);

            uint64_t sl = h64 & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_k0[sl] = k0;
                        d_k1[sl] = k1;
                        AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_entries[sl])
                                                           : prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    if (((cur >> 32u) & 1ULL) != 0ULL) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&d_k0[sl]) == k0 &&
                            *reinterpret_cast<const volatile uint64_t *>(&d_k1[sl]) == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        uint64_t ck0 = 0ULL;
                        uint64_t ck1 = 0ULL;
                        LoadInlineFixed128Key(keys, crow, ck0, ck1);
                        if (ck0 == k0 && ck1 == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                aborted = true;
                break;
            }
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_slot = matched;
        }
        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<kValXform ? 1 : 0>(aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask<kValXform ? 1 : 0>(
                aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                matched, r, &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                     comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

__global__ void A4CompactInline64MultiAggKernel(
    GaggAggSet aggs, const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
    AggSoaSet slot_soa, uint64_t cap, uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
    AggSoaSet dst_soa, uint32_t *d_cursor, uint64_t *d_out_k0 = nullptr) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t key = (sl < cap) ? d_inline_keys[sl] : kEmptyInlineKey;
        const bool active = (sl < cap) && (key != kEmptyInlineKey);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
            if (d_out_k0 != nullptr) d_out_k0[g] = key;
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(sl), dst_soa, g);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[cap] = g;
            d_rep_rows[g] = srep;
            if (d_out_k0 != nullptr) d_out_k0[g] = kEmptyInlineKey;
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(cap), dst_soa, g);
        }
    }
}

__global__ void A4CompactSlotsMultiAggKernel(
    GaggAggSet aggs, const uint64_t *d_entries, AggSoaSet slot_soa, uint64_t cap,
    uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows, AggSoaSet dst_soa, uint32_t *d_cursor,
    const uint64_t *d_k0_in = nullptr, const uint64_t *d_k1_in = nullptr,
    uint64_t *d_out_k0 = nullptr, uint64_t *d_out_k1 = nullptr) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_entries[sl] : kEmptyEntryU64;
        const bool active = (sl < cap) && (ent != kEmptyEntryU64);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            if (d_out_k0 != nullptr && d_k0_in != nullptr) d_out_k0[g] = d_k0_in[sl];
            if (d_out_k1 != nullptr && d_k1_in != nullptr) d_out_k1[g] = d_k1_in[sl];
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(sl), dst_soa, g);
        }
    }
}

// ---------------------------------------------------------------------------
// F2 Inline E3 Filter/Key/Agg-Input Fused A4 Kernels (Zero Temp Materialization)
// ---------------------------------------------------------------------------

struct FilterProgSmem {
    TqexExprProgramDesc prog;
    tqex_expr::ExprProgramMeta meta;
    tqex_expr::ExprDeviceCol inputs[tqex_expr_inline::kInlineMaxInputs];
};

struct EmptyFilterSmem {
    uint32_t unused;
};

__global__ void A4CountOccupiedInline64ExtraKernel(const uint64_t *d_inline_keys,
                                                   const uint32_t *d_inline_rep, uint64_t cap,
                                                   uint32_t extra_slots, uint32_t *d_num_groups) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t sl = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; sl < cap;
         sl += stride) {
        if (d_inline_keys[sl] != kEmptyInlineKey) ++acc;
    }
    if (blockIdx.x == 0u && tid == 0u) {
        for (uint32_t e = 0u; e < extra_slots; ++e) {
            if (d_inline_rep[cap + e] != kEmptyRowId) ++acc;
        }
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_num_groups, s_cnt[0]);
}

__global__ void A4CompactInline64MultiAggExtraKernel(
    GaggAggSet aggs, const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
    AggSoaSet slot_soa, uint64_t cap, uint32_t extra_slots, uint32_t *d_slot_gid_or_null,
    uint32_t *d_rep_rows, AggSoaSet dst_soa, uint32_t *d_cursor) {
    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const bool active = (sl < cap) && (d_inline_keys[sl] != kEmptyInlineKey);
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(sl), dst_soa, g);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        for (uint32_t e = 0u; e < extra_slots; ++e) {
            const uint32_t srep = d_inline_rep[cap + e];
            if (srep != kEmptyRowId) {
                const uint32_t g = atomicAdd(d_cursor, 1u);
                if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[cap + e] = g;
                d_rep_rows[g] = srep;
                CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(cap + e), dst_soa, g);
            }
        }
    }
}

__device__ inline uint64_t LoadInlineFixed64KeyCols(const GaggDeviceCol &c0,
                                                    const GaggDeviceCol &c1, uint32_t r,
                                                    bool is_pair32) {
    if (is_pair32) {
        const uint64_t a = EncodeTotalOrderKey64Fixed(c0, r) & 0xFFFFFFFFULL;
        const uint64_t b = EncodeTotalOrderKey64Fixed(c1, r) & 0xFFFFFFFFULL;
        return (a << 32u) | b;
    }
    return EncodeTotalOrderKey64Fixed(c0, r);
}

template <bool kInlineFilter, bool kInlineAggExpr>
__launch_bounds__(256)
__global__ void A4InsertInline64MultiAggFusedKernel(
    GaggDeviceCol key0, GaggDeviceCol key1, GaggAggSet aggs,
    const GaggInlineAggExprSet *d_inline_exprs, uint8_t is_pair32, uint8_t allow_null_key,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *d_row_slots_or_null, uint32_t *d_need_grow, uint32_t *d_overflow) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ std::conditional_t<kInlineFilter, FilterProgSmem, EmptyFilterSmem> s_filt;
    if constexpr (kInlineFilter) {
        tqex_expr_inline::LoadInlineProgramToShared(d_inline_exprs->filter_prog, s_filt.prog,
                                                    s_filt.meta, s_filt.inputs);
    }
    const uint32_t inline_key_mask = kInlineAggExpr ? d_inline_exprs->inline_key_mask : 0u;
    const uint32_t inline_agg_mask = kInlineAggExpr ? d_inline_exprs->inline_agg_mask : 0u;
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u, inline_agg_mask);
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    bool fast_cmp_filter = false;
    uint8_t fc_col_idx = 0u;
    uint8_t fc_cmp_op = 0u;
    uint8_t fc_cmp_dt = 0u;
    bool fc_swapped = false;
    uint64_t fc_cval = 0ULL;
    if constexpr (kInlineFilter) {
        const uint16_t ni = s_filt.prog.num_instructions;
        if (ni == 3u || ni == 4u) {
            const auto &ins_cmp = s_filt.prog.instructions[ni - 1u];
            const uint8_t op = ins_cmp.opcode;
            const bool is_cmp = (op == TQEX_EOP_EQUAL || op == TQEX_EOP_NOT_EQUAL ||
                                 op == TQEX_EOP_LESS_THAN || op == TQEX_EOP_LESS_THAN_OR_EQUAL ||
                                 op == TQEX_EOP_GREATER_THAN ||
                                 op == TQEX_EOP_GREATER_THAN_OR_EQUAL);
            const uint8_t cdt = s_filt.meta.src0_dtype[ni - 1u];
            if (is_cmp && ins_cmp.dst_reg == s_filt.prog.output_reg &&
                tqex_expr::IsIntegerDType(cdt)) {
                auto int_rank = [](uint8_t dt) -> uint8_t {
                    switch (dt) {
                    case TQEX_TCR_I8:  case TQEX_TCR_U8:  return 1u;
                    case TQEX_TCR_I16: case TQEX_TCR_U16: return 2u;
                    case TQEX_TCR_I32: case TQEX_TCR_U32: return 4u;
                    case TQEX_TCR_I64: case TQEX_TCR_U64: return 8u;
                    default: return 0u;
                    }
                };
                auto is_widening_noop = [&](uint8_t src_dt, uint8_t dst_dt) -> bool {
                    const uint8_t sr = int_rank(src_dt);
                    const uint8_t dr = int_rank(dst_dt);
                    if (sr == 0u || dr == 0u) return false;
                    if (tqex_expr::IsSignedIntDType(src_dt) && tqex_expr::IsSignedIntDType(dst_dt))
                        return dr >= sr;
                    if (tqex_expr::IsUnsignedIntDType(src_dt) && tqex_expr::IsUnsignedIntDType(dst_dt))
                        return dr >= sr;
                    if (tqex_expr::IsUnsignedIntDType(src_dt) && tqex_expr::IsSignedIntDType(dst_dt))
                        return dr > sr;
                    return false;
                };
                int col_reg = -1;
                int const_reg = -1;
                uint8_t col_in = 0u;
                uint64_t cv = 0ULL;
                bool cv_ok = false;
                bool ok = true;
                for (uint16_t pc = 0u; pc + 1u < ni; ++pc) {
                    const auto &ins = s_filt.prog.instructions[pc];
                    if (ins.opcode == TQEX_EOP_COLUMN && col_reg < 0) {
                        col_reg = ins.dst_reg;
                        col_in = ins.src0_reg;
                    } else if (ins.opcode == TQEX_EOP_CONSTANT && const_reg < 0) {
                        tqex_expr::EvalConstScalar64(ins, cv, cv_ok);
                        if (!cv_ok) { ok = false; break; }
                        const_reg = ins.dst_reg;
                    } else if (ins.opcode == TQEX_EOP_CAST && col_reg >= 0 &&
                               ins.src0_reg == static_cast<uint8_t>(col_reg) &&
                               is_widening_noop(s_filt.meta.src0_dtype[pc], ins.result_type)) {
                        col_reg = ins.dst_reg;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if (ok && col_reg >= 0 && const_reg >= 0) {
                    if (ins_cmp.src0_reg == static_cast<uint8_t>(col_reg) &&
                        ins_cmp.src1_reg == static_cast<uint8_t>(const_reg)) {
                        fast_cmp_filter = true;
                        fc_col_idx = col_in;
                        fc_cmp_op = op;
                        fc_cmp_dt = cdt;
                        fc_swapped = false;
                        fc_cval = cv;
                    } else if (ins_cmp.src1_reg == static_cast<uint8_t>(col_reg) &&
                               ins_cmp.src0_reg == static_cast<uint8_t>(const_reg)) {
                        fast_cmp_filter = true;
                        fc_col_idx = col_in;
                        fc_cmp_op = op;
                        fc_cmp_dt = cdt;
                        fc_swapped = true;
                        fc_cval = cv;
                    }
                }
            }
        }
    }

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    const uint32_t null_slot = static_cast<uint32_t>(cap + 1ULL);
    bool has_prev = false;
    bool prev_is_null = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
              *reinterpret_cast<const volatile uint32_t *>(d_overflow)) != 0u)) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        if constexpr (kInlineFilter) {
            if (fast_cmp_filter) {
                uint64_t fval = 0ULL;
                bool fv = false;
                tqex_expr::LoadScalar64FromCol(s_filt.inputs[fc_col_idx], r, fval, fv);
                const bool pass =
                    fv && (fc_swapped
                               ? tqex_expr::EvalCompare64(fc_cmp_op, fc_cmp_dt, fc_cval, fval)
                               : tqex_expr::EvalCompare64(fc_cmp_op, fc_cmp_dt, fval, fc_cval));
                if (!pass) {
                    if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
                    continue;
                }
            } else {
                const auto fres = tqex_expr_inline::EvalFixedExprRow64Call(
                    &s_filt.prog, &s_filt.meta, s_filt.inputs, r);
                if (fres.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    aborted = true;
                    break;
                }
                if (fres.valid == 0u || fres.val == 0ULL) {
                    if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
                    continue;
                }
            }
        }

        uint64_t key = 0ULL;
        bool key_is_null = false;
        if constexpr (kInlineAggExpr) {
            if ((inline_key_mask & 1u) != 0u) {
                const auto &kref = d_inline_exprs->key_progs[0];
                const auto kres = tqex_expr_inline::EvalFixedExprRow64Call(
                    kref.d_prog, kref.d_meta, kref.d_inputs, r);
                if (kres.overflow != 0u) {
                    atomicOr(d_overflow, 1u);
                    aborted = true;
                    break;
                }
                if (kres.valid == 0u) {
                    key_is_null = true;
                } else {
                    key = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(kref.output_dtype,
                                                                              kres.val);
                }
            } else if (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(key0, r)) {
                key_is_null = true;
            } else {
                key = LoadInlineFixed64KeyCols(key0, key1, r, is_pair32 != 0u);
            }
        } else {
            if (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(key0, r)) {
                key_is_null = true;
            } else {
                key = LoadInlineFixed64KeyCols(key0, key1, r, is_pair32 != 0u);
            }
        }

        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                             s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
            }
            if (key_is_null) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[null_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[null_slot], kEmptyRowId, r);
                }
                matched = null_slot;
            } else if (key == kEmptyInlineKey) {
                if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) ==
                    kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
            }
            has_prev = true;
            prev_is_null = key_is_null;
            prev_key = key;
            prev_slot = matched;
        }

        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask(aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool,
                                          s_agg_off, comb_on, matched, r);
        }
        if constexpr (kInlineAggExpr) {
            if (inline_agg_mask != 0u) {
                const uint32_t cs =
                    comb_on ? FusedMultiCombLookup(s_comb_slot, matched) : kFusedMultiCombSlots;
                uint32_t am = inline_agg_mask;
                bool agg_ovf = false;
                while (am != 0u) {
                    const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
                    am &= (am - 1u);
                    if (aggs.aggs[a].has_filter != 0u && !RowIsValid(aggs.aggs[a].filter_bits, r)) {
                        continue;
                    }
                    const auto &aref = d_inline_exprs->agg_progs[a];
                    const auto ares = tqex_expr_inline::EvalFixedExprRow64Call(
                        aref.d_prog, aref.d_meta, aref.d_inputs, r);
                    if (ares.overflow != 0u) {
                        atomicOr(d_overflow, 1u);
                        agg_ovf = true;
                        break;
                    }
                    if (ares.valid != 0u) {
                        FusedMultiCombAccumInlineScalar(aggs.aggs[a], slot_soa.ptrs[a],
                                                        aref.output_dtype, ares.val, cs,
                                                        s_comb_pool, s_agg_off[a], matched);
                    }
                }
                if (agg_ovf) {
                    aborted = true;
                    break;
                }
            }
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                     comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

template <bool kInlineAggExpr>
__device__ inline bool EvalKey128Fused(const GaggDeviceCol &key0, const GaggDeviceCol &key1,
                                       const GaggInlineAggExprSet *d_inline_exprs,
                                       uint32_t inline_key_mask, uint32_t r, uint64_t &k0_out,
                                       uint64_t &k1_out, uint32_t &nm_out, bool &ovf_out) {
    bool n0 = false;
    bool n1 = false;
    if constexpr (kInlineAggExpr) {
        if ((inline_key_mask & 1u) != 0u) {
            const auto &kr0 = d_inline_exprs->key_progs[0];
            const auto r0 =
                tqex_expr_inline::EvalFixedExprRow64Call(kr0.d_prog, kr0.d_meta, kr0.d_inputs, r);
            if (r0.overflow != 0u) {
                ovf_out = true;
                return false;
            }
            if (r0.valid == 0u) {
                n0 = true;
                k0_out = 0ULL;
            } else {
                k0_out = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(kr0.output_dtype,
                                                                             r0.val);
            }
        } else if (!ColRowValidFixed(key0, r)) {
            n0 = true;
            k0_out = 0ULL;
        } else {
            k0_out = EncodeTotalOrderKey64Fixed(key0, r);
        }
        if ((inline_key_mask & 2u) != 0u) {
            const auto &kr1 = d_inline_exprs->key_progs[1];
            const auto r1 =
                tqex_expr_inline::EvalFixedExprRow64Call(kr1.d_prog, kr1.d_meta, kr1.d_inputs, r);
            if (r1.overflow != 0u) {
                ovf_out = true;
                return false;
            }
            if (r1.valid == 0u) {
                n1 = true;
                k1_out = 0ULL;
            } else {
                k1_out = tqex_expr_inline::EncodeInlineScalarTotalOrderKey64(kr1.output_dtype,
                                                                             r1.val);
            }
        } else if (!ColRowValidFixed(key1, r)) {
            n1 = true;
            k1_out = 0ULL;
        } else {
            k1_out = EncodeTotalOrderKey64Fixed(key1, r);
        }
    } else {
        if (!ColRowValidFixed(key0, r)) {
            n0 = true;
            k0_out = 0ULL;
        } else {
            k0_out = EncodeTotalOrderKey64Fixed(key0, r);
        }
        if (!ColRowValidFixed(key1, r)) {
            n1 = true;
            k1_out = 0ULL;
        } else {
            k1_out = EncodeTotalOrderKey64Fixed(key1, r);
        }
    }
    nm_out = (n0 ? 1u : 0u) | (n1 ? 2u : 0u);
    return true;
}

template <bool kInlineFilter, bool kInlineAggExpr>
__launch_bounds__(256)
__global__ void A4InsertInline128MultiAggFusedKernel(
    GaggDeviceCol key0, GaggDeviceCol key1, GaggAggSet aggs,
    const GaggInlineAggExprSet *d_inline_exprs, const uint32_t *d_row_ids_or_null,
    uint64_t num_rows, uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1, AggSoaSet slot_soa,
    uint64_t cap_mask, uint64_t max_probe, uint32_t *d_row_slots_or_null, uint32_t *d_need_grow,
    uint32_t *d_overflow) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ std::conditional_t<kInlineFilter, FilterProgSmem, EmptyFilterSmem> s_filt;
    if constexpr (kInlineFilter) {
        tqex_expr_inline::LoadInlineProgramToShared(d_inline_exprs->filter_prog, s_filt.prog,
                                                    s_filt.meta, s_filt.inputs);
    }
    const uint32_t inline_key_mask = kInlineAggExpr ? d_inline_exprs->inline_key_mask : 0u;
    const uint32_t inline_agg_mask = kInlineAggExpr ? d_inline_exprs->inline_agg_mask : 0u;
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u, inline_agg_mask);
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_nm = 0u;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            ((*reinterpret_cast<const volatile uint32_t *>(d_need_grow) |
              *reinterpret_cast<const volatile uint32_t *>(d_overflow)) != 0u)) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        if constexpr (kInlineFilter) {
            const auto fres = tqex_expr_inline::EvalFixedExprRow64Call(
                &s_filt.prog, &s_filt.meta, s_filt.inputs, r);
            if (fres.overflow != 0u) {
                atomicOr(d_overflow, 1u);
                aborted = true;
                break;
            }
            if (fres.valid == 0u || fres.val == 0ULL) {
                if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
                continue;
            }
        }

        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        uint32_t nm = 0u;
        bool kovf = false;
        if (!EvalKey128Fused<kInlineAggExpr>(key0, key1, d_inline_exprs, inline_key_mask, r, k0, k1,
                                             nm, kovf)) {
            if (kovf) atomicOr(d_overflow, 1u);
            aborted = true;
            break;
        }

        uint32_t matched = kEmptyRowId;
        if (has_prev && nm == prev_nm && k0 == prev_k0 && k1 == prev_k1) {
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                             s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
            }
            uint64_t h64 = CombineHash64(
                0x243F6A8885A308D3ULL,
                ((nm & 1u) != 0u) ? 0xD1B54A32D192ED03ULL : SplitMix64(k0));
            h64 = CombineHash64(
                h64, ((nm & 2u) != 0u) ? 0xD1B54A32D192ED02ULL : SplitMix64(k1));
            if (h64 == 0ULL) h64 = 1ULL;
            const uint32_t tag31 =
                (nm << 29u) | (static_cast<uint32_t>(h64 >> 35u) & 0x1FFFFFFFu);
            const uint64_t desired_pending =
                (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(r);
            const uint64_t desired_ready = desired_pending | (1ULL << 32u);

            uint64_t sl = h64 & cap_mask;
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                uint64_t cur = AtomicLoadAcquireU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev =
                        AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired_pending);
                    if (prev == kEmptyEntryU64) {
                        d_k0[sl] = k0;
                        d_k1[sl] = k1;
                        AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_entries[sl])
                                                           : prev;
                }
                if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                    if (((cur >> 32u) & 1ULL) != 0ULL) {
                        if (*reinterpret_cast<const volatile uint64_t *>(&d_k0[sl]) == k0 &&
                            *reinterpret_cast<const volatile uint64_t *>(&d_k1[sl]) == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        uint64_t ck0 = 0ULL;
                        uint64_t ck1 = 0ULL;
                        uint32_t cnm = 0u;
                        bool dummy_ovf = false;
                        if (EvalKey128Fused<kInlineAggExpr>(key0, key1, d_inline_exprs,
                                                            inline_key_mask, crow, ck0, ck1, cnm,
                                                            dummy_ovf) &&
                            cnm == nm && ck0 == k0 && ck1 == k1) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                }
                sl = (sl + 1ULL) & cap_mask;
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                aborted = true;
                break;
            }
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_nm = nm;
            prev_slot = matched;
        }

        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) RegCoalAccumSlot(aggs.aggs[rp.coal_idx[0]], s0, r);
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask(aggs, slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool,
                                          s_agg_off, comb_on, matched, r);
        }
        if constexpr (kInlineAggExpr) {
            if (inline_agg_mask != 0u) {
                const uint32_t cs =
                    comb_on ? FusedMultiCombLookup(s_comb_slot, matched) : kFusedMultiCombSlots;
                uint32_t am = inline_agg_mask;
                bool agg_ovf = false;
                while (am != 0u) {
                    const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(am)) - 1);
                    am &= (am - 1u);
                    if (aggs.aggs[a].has_filter != 0u && !RowIsValid(aggs.aggs[a].filter_bits, r)) {
                        continue;
                    }
                    const auto &aref = d_inline_exprs->agg_progs[a];
                    const auto ares = tqex_expr_inline::EvalFixedExprRow64Call(
                        aref.d_prog, aref.d_meta, aref.d_inputs, r);
                    if (ares.overflow != 0u) {
                        atomicOr(d_overflow, 1u);
                        agg_ovf = true;
                        break;
                    }
                    if (ares.valid != 0u) {
                        FusedMultiCombAccumInlineScalar(aggs.aggs[a], slot_soa.ptrs[a],
                                                        aref.output_dtype, ares.val, cs,
                                                        s_comb_pool, s_agg_off[a], matched);
                    }
                }
                if (agg_ovf) {
                    aborted = true;
                    break;
                }
            }
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                     comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa(aggs, slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

__launch_bounds__(256)
__global__ void A4AggregateRowsKernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                      uint64_t num_rows, uint64_t num_groups, AggSoaSet soa) {
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    // High-group bypass (> 4096 groups): skip the 256-slot SMEM table completely and use
    // barrier-free 1-entry per-thread register coalescing + direct inline typed atomics.
    if (num_groups > static_cast<uint64_t>(kAggCombMaxGroups)) {
        const RegCoalPlan rp = MakeRegCoalPlan(aggs);
        VNativePrefCursor vn_pref_cur{};
        uint32_t prev_gid = kInvalidGroupId;
        uint64_t prev_cstar_run = 0ULL;
        RegCoalSlot s0{};
        RegCoalSlot s1{};
        uint32_t vlen_seg_hint = 0xFFFFFFFFu;

        for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
            const uint32_t sl = d_row_slots[i];
            if (sl == kEmptyRowId) continue;
            const uint32_t r =
                d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
            const uint32_t gid = d_slot_gid[sl];
            if (gid != prev_gid) {
                if (prev_gid != kInvalidGroupId) {
                    RegCoalFlushToSoa(aggs, soa, rp, prev_gid, prev_cstar_run, s0, s1);
                }
                prev_gid = gid;
            }
            if (rp.cstar_mask != 0u) ++prev_cstar_run;
            if (rp.num_coal >= 1u) {
                RegCoalAccumSlot<2>(aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
            }
            if (rp.num_coal >= 2u) {
                RegCoalAccumSlot<2>(aggs.aggs[rp.coal_idx[1]], s1, r, &vlen_seg_hint);
            }
            if (rp.direct_mask != 0u) {
                uint32_t m = rp.direct_mask;
                while (m != 0u) {
                    const uint32_t a = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                    AtomicAccumulateSingleAggToSoa(aggs.aggs[a], soa.ptrs[a], gid, r);
                    m &= (m - 1u);
                }
            }
            if (rp.has_varchar_mm != 0u) {
                AccumulateVarcharMmWithCursor(aggs, soa, rp.first_vn_mm_agg, gid, r, vn_pref_cur);
            }
        }
        if (prev_gid != kInvalidGroupId) {
            RegCoalFlushToSoa(aggs, soa, rp, prev_gid, prev_cstar_run, s0, s1);
        }
        return;
    }

    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TQEX_GROUPED_AGG_MAX_AGGS];
    __shared__ uint32_t s_miss_cnt;
    const uint32_t comb_slots = SmemCombSetup(aggs, s_gid, s_pool, s_agg_off, false);
    if (threadIdx.x == 0u) s_miss_cnt = 0u;
    __syncthreads();

    uint32_t tile_idx = 0u;
    for (uint64_t base = row_begin; base < row_end; base += kBlockThreads, ++tile_idx) {
        const uint64_t i = base + threadIdx.x;
        if (i < row_end) {
            const uint32_t sl = d_row_slots[i];
            if (sl != kEmptyRowId) {
                const uint32_t r =
                    d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
                const uint32_t gid = d_slot_gid[sl];
                if (!SmemCombAccumulateRow(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, gid, r,
                                           false)) {
                    if ((threadIdx.x & 7u) == 0u) atomicAdd(&s_miss_cnt, 1u);
                }
            }
        }
        if (comb_slots != 0u && (tile_idx & 15u) == 15u) {
            __syncthreads();
            if (s_miss_cnt >= kAggCombResetMissThresh) {
                SmemCombFlushToSoaNoSync(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, false);
                __syncthreads();
                SmemCombResetNoSync(aggs, s_gid, s_pool, s_agg_off, comb_slots, false);
                if (threadIdx.x == 0u) s_miss_cnt = 0u;
                __syncthreads();
            }
        }
    }
    SmemCombFlushToSoa(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, false);
}

__global__ void A4VariancePass2Kernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                      uint64_t num_rows, AggSoaSet soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_var_off[TQEX_GROUPED_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemVar2Setup(aggs, s_gid, s_pool, s_var_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t sl = d_row_slots[i];
        if (sl == kEmptyRowId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        const uint32_t gid = d_slot_gid[sl];
        SmemVar2AccumulateRow(aggs, soa, s_gid, s_pool, s_var_off, comb_slots, gid, r);
    }
    SmemVar2FlushToSoa(aggs, soa, s_gid, s_pool, s_var_off, comb_slots);
}

__global__ void MapSlotsToGidsKernel(const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                     uint64_t num_rows, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t sl = d_row_slots[i];
        d_row_gids[i] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
    }
}

// ---------------------------------------------------------------------------
// A2 -> A4 Zero-Rescan Mid-Scan Spill Kernels
// ---------------------------------------------------------------------------

__global__ void SpillInsertFlushedKernel(GaggKeySet keys, const FlushedSmemKey *d_flushed,
                                         uint64_t num_flushed, uint64_t *d_entries,
                                         uint64_t cap_mask, uint64_t max_probe,
                                         uint32_t *d_flushed_slots, uint32_t *d_need_grow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < num_flushed;
         f += stride) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
        const uint32_t r = d_flushed[f].owner_row;
        const uint64_t h64 = d_flushed[f].hash64;
        const uint32_t sl = ProbeOrInsertKeySlot(keys, r, h64, d_entries, cap_mask, max_probe);
        if (sl == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            return;
        }
        d_flushed_slots[f] = sl;
    }
}

__global__ void SpillCollectUnclaimedRowsKernel(const uint64_t *global_filter,
                                                const uint32_t *d_active_rows_or_null,
                                                uint64_t num_rows, const uint8_t *d_tile_done,
                                                uint32_t tile_rows, uint32_t *d_out_rows,
                                                uint32_t *d_out_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        if (d_tile_done[i / tile_rows] != 0u) continue; // Already aggregated in SMEM (ZERO rescan!)
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const uint32_t pos = atomicAdd(d_out_cnt, 1u);
        d_out_rows[pos] = static_cast<uint32_t>(r);
    }
}

__global__ void SpillMergeFlushedPartialsKernel(GaggAggSet aggs,
                                                const GaggPartialAggState *d_flushed_aggs,
                                                const uint32_t *d_flushed_slots,
                                                const uint32_t *d_slot_gid, uint64_t num_flushed,
                                                AggSoaSet soa) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < num_flushed;
         f += stride) {
        const uint32_t sl = d_flushed_slots[f];
        if (sl == kEmptyRowId) continue;
        const uint32_t gid = d_slot_gid[sl];
        AtomicMergePartialToSoa(aggs, soa, gid,
                                d_flushed_aggs + static_cast<size_t>(f) * aggs.num_aggs);
    }
}

__global__ void SpillExtractFlushedWelfordKernel(const GaggPartialAggState *d_flushed_aggs,
                                                 const uint32_t *d_flushed_slots,
                                                 const uint32_t *d_slot_gid, uint64_t num_flushed,
                                                 uint32_t num_aggs, uint32_t agg_idx,
                                                 uint32_t *d_out_gids, uint32_t *d_out_fidx) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t f = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; f < num_flushed;
         f += stride) {
        const uint32_t sl = d_flushed_slots[f];
        d_out_gids[f] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
        d_out_fidx[f] = static_cast<uint32_t>(f);
        (void)d_flushed_aggs;
        (void)num_aggs;
        (void)agg_idx;
    }
}

__global__ void SpillGatherFlushedWelfordValsKernel(const GaggPartialAggState *d_flushed_aggs,
                                                    const uint32_t *d_sorted_fidx,
                                                    uint64_t num_flushed, uint32_t num_aggs,
                                                    uint32_t agg_idx, WelfordState *d_out_wf) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_flushed;
         i += stride) {
        const uint32_t f = d_sorted_fidx[i];
        const GaggPartialAggState &st = d_flushed_aggs[static_cast<size_t>(f) * num_aggs + agg_idx];
        d_out_wf[i] = WelfordState{st.u3, st.d0, st.d1};
    }
}

__global__ void SpillConvertCompensatedToWelfordKernel(uint64_t num_groups, AggSoaPtrs p,
                                                       WelfordState *d_wf_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_groups;
         g += stride) {
        d_wf_out[g] = FinishTwoPassVariance(p.u64_b[g], p.f64_a[g], p.f64_b[g], p.f64_c[g]);
    }
}

__global__ void SpillMergeReducedWelfordKernel(const uint32_t *d_unique_gids,
                                               const WelfordState *d_reduced_wf, uint64_t num_runs,
                                               WelfordState *d_dst_wf) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_runs;
         i += stride) {
        const uint32_t g = d_unique_gids[i];
        if (g == kInvalidGroupId) continue;
        d_dst_wf[g] = WelfordMerge(d_dst_wf[g], d_reduced_wf[i]);
    }
}

__global__ void ProbeAllRowsToGidKernel(GaggKeySet keys, const uint64_t *global_filter,
                                        const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                        const uint64_t *d_entries, uint64_t cap_mask,
                                        const uint32_t *d_slot_gid, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_gids[i] = kInvalidGroupId;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t sl = ProbeKeySlotReadOnly(keys, static_cast<uint32_t>(r), h64, d_entries,
                                                 cap_mask);
        d_row_gids[i] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
    }
}

// ---------------------------------------------------------------------------
// Variant A5: Bounded-VRAM Streaming Tile Radix-Partitioned Kernels
// ---------------------------------------------------------------------------

__global__ void A5GlobalHistogramKernel(GaggKeySet keys, const uint64_t *global_filter,
                                        const uint32_t *d_src_rows_or_null, uint64_t num_rows,
                                        uint32_t bit_shift, uint32_t num_parts,
                                        uint16_t *d_row_part_or_null, uint32_t *d_part_counts) {
    __shared__ uint32_t s_hist[1024u];
    const uint32_t tid = threadIdx.x;
    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) s_hist[p] = 0u;
    __syncthreads();

    const uint32_t part_mask = num_parts - 1u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint32_t r = d_src_rows_or_null ? d_src_rows_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if (d_row_part_or_null != nullptr) d_row_part_or_null[i] = 0xFFFFu;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t p = static_cast<uint32_t>((h64 >> bit_shift) & part_mask);
        if (d_row_part_or_null != nullptr) d_row_part_or_null[i] = static_cast<uint16_t>(p);
        atomicAdd(&s_hist[p], 1u);
    }
    __syncthreads();

    for (uint32_t p = tid; p < num_parts; p += kBlockThreads) {
        const uint32_t c = s_hist[p];
        if (c != 0u) atomicAdd(&d_part_counts[p], c);
    }
}

__global__ void A5GlobalScatterKernel(GaggKeySet keys, const uint64_t *global_filter,
                                      const uint32_t *d_src_rows_or_null, uint64_t num_rows,
                                      uint32_t bit_shift, uint32_t part_mask,
                                      const uint16_t *d_row_part_or_null,
                                      uint32_t *d_part_cursors, uint32_t *d_out_rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t r = d_src_rows_or_null ? d_src_rows_or_null[i] : static_cast<uint32_t>(i);
        uint32_t p = 0u;
        if (d_row_part_or_null != nullptr) {
            const uint16_t pp = d_row_part_or_null[i];
            if (pp == 0xFFFFu) continue;
            p = static_cast<uint32_t>(pp);
        } else {
            if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
            const uint64_t h64 = HashKeyTuple(keys, r);
            p = static_cast<uint32_t>((h64 >> bit_shift) & part_mask);
        }
        const uint32_t pos = atomicAdd(&d_part_cursors[p], 1u);
        d_out_rows[pos] = r;
    }
}

__global__ void A5PackValidSliceKernel(const uint8_t *d_val_u8, uint64_t out_offset,
                                       uint64_t part_groups, uint64_t *dst_valid,
                                       uint32_t *d_any_null) {
    if (part_groups == 0ULL) return;
    const uint64_t out_end = out_offset + part_groups;
    const uint64_t w_start = out_offset >> 6u;
    const uint64_t w_end = (out_end - 1ULL) >> 6u;
    const uint64_t num_words = w_end - w_start + 1ULL;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t k = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < num_words;
         k += stride) {
        const uint64_t w = w_start + k;
        const uint64_t w_base = w << 6u;
        uint64_t mask = 0ULL;
        uint32_t local_null = 0u;
        for (uint32_t b = 0u; b < 64u; ++b) {
            const uint64_t gi = w_base + b;
            if (gi >= out_offset && gi < out_end) {
                if (d_val_u8[gi - out_offset] != 0u) {
                    mask |= (1ULL << b);
                } else {
                    local_null = 1u;
                }
            }
        }
        if (dst_valid != nullptr && mask != 0ULL) {
            atomicOr(reinterpret_cast<unsigned long long *>(&dst_valid[w]),
                     static_cast<unsigned long long>(mask));
        }
        if (local_null != 0u && d_any_null != nullptr) {
            atomicOr(d_any_null, 1u);
        }
    }
}

__global__ void A5TileHistogramKernel(GaggKeySet keys, const uint64_t *global_filter,
                                      const uint32_t *d_src_rows_or_null, uint64_t base_row,
                                      uint64_t tile_len, uint32_t bit_shift, uint32_t part_mask,
                                      uint16_t *d_tile_part, uint32_t *d_part_counts) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tile_len;
         i += stride) {
        const uint32_t r =
            d_src_rows_or_null ? d_src_rows_or_null[i] : static_cast<uint32_t>(base_row + i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_tile_part[i] = 0xFFFFu;
            continue;
        }
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t p = static_cast<uint32_t>((h64 >> bit_shift) & part_mask);
        d_tile_part[i] = static_cast<uint16_t>(p);
        atomicAdd(&d_part_counts[p], 1u);
    }
}

__global__ void A5SmallExclusiveSumKernel(const uint32_t *d_counts, uint32_t num_parts,
                                          uint32_t *d_offsets, uint32_t *d_cursors) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        uint32_t acc = 0u;
        for (uint32_t p = 0u; p < num_parts; ++p) {
            d_offsets[p] = acc;
            d_cursors[p] = acc;
            acc += d_counts[p];
        }
        d_offsets[num_parts] = acc;
    }
}

__global__ void A5TileScatterKernel(const uint32_t *d_src_rows_or_null, uint64_t base_row,
                                    uint64_t tile_len, const uint16_t *d_tile_part,
                                    uint32_t *d_cursors, uint32_t *d_sorted_rows) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tile_len;
         i += stride) {
        const uint16_t p = d_tile_part[i];
        if (p == 0xFFFFu) continue;
        const uint32_t pos = atomicAdd(&d_cursors[p], 1u);
        d_sorted_rows[pos] =
            d_src_rows_or_null ? d_src_rows_or_null[i] : static_cast<uint32_t>(base_row + i);
    }
}

__global__ void A5WritePartitionAggSliceKernel(GaggAggDesc ad, AggSoaPtrs p, uint64_t part_groups,
                                               uint64_t out_offset, void *dst_data,
                                               int32_t dst_dtype, uint8_t *d_valid_u8_out,
                                               uint32_t *d_overflow) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < part_groups;
         g += stride) {
        d_valid_u8_out[g] = FinalizeSingleAggToDst(ad, p, static_cast<uint32_t>(g), out_offset + g,
                                                   0u, dst_data, dst_dtype, d_overflow);
    }
}

template <typename T>
__global__ void A5GatherFixedSliceKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                         uint64_t count, uint64_t out_offset, T *dst_data,
                                         uint8_t *d_valid_u8_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        const uint32_t r = row_ids[i];
        const uint64_t dst_i = out_offset + i;
        if (r == kEmptyRowId || !ColRowValid(src, r)) {
            dst_data[dst_i] = T{};
            d_valid_u8_out[i] = 0u;
        } else {
            T val = ReadFixedTyped<T>(src, r);
            if constexpr (std::is_same_v<T, float>) {
                val = tqex_semantics::CanonicalizeF32(val);
            } else if constexpr (std::is_same_v<T, double>) {
                val = tqex_semantics::CanonicalizeF64(val);
            }
            dst_data[dst_i] = val;
            d_valid_u8_out[i] = 1u;
        }
    }
}

__global__ void A5VarcharLensChunkKernel(GaggDeviceCol src, const uint32_t *row_ids, uint64_t count,
                                         uint32_t *d_lens_out, uint8_t *d_valid_out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        const uint32_t r = row_ids[i];
        uint32_t len = 0u;
        if (r == kEmptyRowId || !GetVarcharRowLenAndValid(src, r, len)) {
            d_lens_out[i] = 0u;
            d_valid_out[i] = 0u;
        } else {
            d_lens_out[i] = len;
            d_valid_out[i] = 1u;
        }
    }
}

__global__ void A5VarcharCopyChunkKernel(GaggDeviceCol src, const uint32_t *row_ids,
                                         const uint32_t *d_chunk_offsets,
                                         const uint32_t *d_chunk_lens, uint64_t count,
                                         uint8_t *dst_chars) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += stride) {
        const uint32_t len = d_chunk_lens[i];
        if (len == 0u) continue;
        const uint32_t r = row_ids[i];
        CopyVarcharRowBytes(src, r, dst_chars, d_chunk_offsets[i], len);
    }
}

// Packs a host vector of 0/1 validity flags into LSB-first uint64 words and uploads to dst_valid.
int32_t UploadPackedValidityMask(hipStream_t stream, const std::vector<uint8_t> &valid_flags,
                                 uint64_t *dst_valid, uint8_t &has_nulls_out) {
    const uint64_t n = valid_flags.size();
    const uint64_t nwords = NumBitmaskWords(n);
    std::vector<uint64_t> words(static_cast<size_t>(nwords), 0ULL);
    bool any_null = false;
    for (uint64_t i = 0ULL; i < n; ++i) {
        if (valid_flags[static_cast<size_t>(i)] != 0u) {
            words[static_cast<size_t>(i >> 6u)] |= (1ULL << (i & 63u));
        } else {
            any_null = true;
        }
    }
    has_nulls_out = any_null ? 1u : 0u;
    if (dst_valid != nullptr && nwords > 0ULL) {
        if (HipFail(hipMemcpyAsync(dst_valid, words.data(),
                                   static_cast<size_t>(nwords) * sizeof(uint64_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    return TQEX_GAGG_OK;
}

// Bounded-scratch streaming VARCHAR gather for A5 (uses <= ~256 KiB device scratch regardless of G).
int32_t A5StreamGatherVarchar(hipStream_t stream, const GaggDeviceCol &src,
                              const std::vector<uint32_t> &h_row_ids, TqexTcrColumnView *dst_out,
                              ScratchBudgetTracker &tracker) {
    const uint64_t n = h_row_ids.size();
    if (!dst_out->offsets) return TQEX_GAGG_ERR_INVALID_ARG;
    if (n == 0ULL) {
        dst_out->row_count = 0ULL;
        dst_out->byte_count = 0ULL;
        dst_out->has_nulls = 0u;
        return HipFail(hipMemsetAsync(dst_out->offsets, 0, sizeof(uint32_t), stream))
                   ? TQEX_GAGG_ERR_KERNEL_LAUNCH
                   : TQEX_GAGG_OK;
    }

    const uint64_t chunk_cap = std::min<uint64_t>(n, 16384ULL);
    DeviceBuf d_rids;
    DeviceBuf d_lens;
    DeviceBuf d_offs;
    DeviceBuf d_val;
    if (!d_rids.Alloc(static_cast<size_t>(chunk_cap) * sizeof(uint32_t), &tracker) ||
        !d_lens.Alloc(static_cast<size_t>(chunk_cap) * sizeof(uint32_t), &tracker) ||
        !d_offs.Alloc(static_cast<size_t>(chunk_cap) * sizeof(uint32_t), &tracker) ||
        !d_val.Alloc(static_cast<size_t>(chunk_cap), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    std::vector<uint32_t> h_lens(static_cast<size_t>(chunk_cap));
    std::vector<uint32_t> h_offs(static_cast<size_t>(chunk_cap));
    std::vector<uint8_t> h_chunk_val(static_cast<size_t>(chunk_cap));
    std::vector<uint8_t> h_all_val(static_cast<size_t>(n), 0u);
    uint64_t running_bytes = 0ULL;

    for (uint64_t off = 0ULL; off < n; off += chunk_cap) {
        const uint64_t m = std::min<uint64_t>(chunk_cap, n - off);
        if (HipFail(hipMemcpyAsync(d_rids.ptr, h_row_ids.data() + off,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        A5VarcharLensChunkKernel<<<std::max<uint32_t>(1u, GridBlocksFor(m)), kBlockThreads, 0,
                                   stream>>>(src, d_rids.As<uint32_t>(), m, d_lens.As<uint32_t>(),
                                             d_val.As<uint8_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_lens.data(), d_lens.ptr,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_chunk_val.data(), d_val.ptr, static_cast<size_t>(m),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        for (uint64_t i = 0ULL; i < m; ++i) {
            h_offs[static_cast<size_t>(i)] = static_cast<uint32_t>(running_bytes);
            running_bytes += static_cast<uint64_t>(h_lens[static_cast<size_t>(i)]);
            h_all_val[static_cast<size_t>(off + i)] = h_chunk_val[static_cast<size_t>(i)];
        }
        if (running_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return TQEX_GAGG_ERR_OVERFLOW;
        }
        if (dst_out->byte_count > 0ULL && running_bytes > dst_out->byte_count) {
            return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
        }
        if (HipFail(hipMemcpyAsync(d_offs.ptr, h_offs.data(),
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemcpyAsync(dst_out->offsets + off, h_offs.data(),
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        if (dst_out->lengths != nullptr) {
            if (HipFail(hipMemcpyAsync(dst_out->lengths + off, h_lens.data(),
                                       static_cast<size_t>(m) * sizeof(uint32_t),
                                       hipMemcpyHostToDevice, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (running_bytes > 0ULL) {
            if (!dst_out->data) {
                dst_out->byte_count = running_bytes;
                return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
            }
            A5VarcharCopyChunkKernel<<<std::max<uint32_t>(1u, GridBlocksFor(m)), kBlockThreads, 0,
                                       stream>>>(src, d_rids.As<uint32_t>(), d_offs.As<uint32_t>(),
                                                 d_lens.As<uint32_t>(), m,
                                                 static_cast<uint8_t *>(dst_out->data));
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    const uint32_t final_off = static_cast<uint32_t>(running_bytes);
    if (HipFail(hipMemcpyAsync(dst_out->offsets + n, &final_off, sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    uint8_t has_nulls = 0u;
    const int32_t vrc = UploadPackedValidityMask(stream, h_all_val, dst_out->valid_bits, has_nulls);
    if (vrc != TQEX_GAGG_OK) return vrc;
    dst_out->row_count = n;
    dst_out->byte_count = running_bytes;
    dst_out->has_nulls = has_nulls;
    return TQEX_GAGG_OK;
}

// Bounded-scratch streaming fixed-width key gather for A5.
int32_t A5StreamGatherFixed(hipStream_t stream, const GaggDeviceCol &src,
                            const std::vector<uint32_t> &h_row_ids, TqexTcrColumnView *dst_out,
                            ScratchBudgetTracker &tracker) {
    const uint64_t n = h_row_ids.size();
    if (!dst_out->data) return TQEX_GAGG_ERR_INVALID_ARG;
    const uint64_t chunk_cap = std::min<uint64_t>(n, 16384ULL);
    DeviceBuf d_rids;
    DeviceBuf d_val;
    if (!d_rids.Alloc(static_cast<size_t>(chunk_cap) * sizeof(uint32_t), &tracker) ||
        !d_val.Alloc(static_cast<size_t>(chunk_cap), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    std::vector<uint8_t> h_all_val(static_cast<size_t>(n), 0u);
    for (uint64_t off = 0ULL; off < n; off += chunk_cap) {
        const uint64_t m = std::min<uint64_t>(chunk_cap, n - off);
        if (HipFail(hipMemcpyAsync(d_rids.ptr, h_row_ids.data() + off,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(m));
        auto launch = [&](auto tag) {
            using T = decltype(tag);
            A5GatherFixedSliceKernel<T><<<grid, kBlockThreads, 0, stream>>>(
                src, d_rids.As<uint32_t>(), m, off, static_cast<T *>(dst_out->data),
                d_val.As<uint8_t>());
        };
        switch (src.dtype) {
        case TQEX_TCR_I8:   launch(int8_t{}); break;
        case TQEX_TCR_I16:  launch(int16_t{}); break;
        case TQEX_TCR_I32:  launch(int32_t{}); break;
        case TQEX_TCR_I64:  launch(int64_t{}); break;
        case TQEX_TCR_U8:
        case TQEX_TCR_BOOL: launch(uint8_t{}); break;
        case TQEX_TCR_U16:  launch(uint16_t{}); break;
        case TQEX_TCR_U32:  launch(uint32_t{}); break;
        case TQEX_TCR_U64:  launch(uint64_t{}); break;
        case TQEX_TCR_F32:  launch(float{}); break;
        case TQEX_TCR_F64:  launch(double{}); break;
        case TQEX_TCR_I128: launch(TqexTcrI128{}); break;
        default: return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_all_val.data() + off, d_val.ptr, static_cast<size_t>(m),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    uint8_t has_nulls = 0u;
    const int32_t vrc = UploadPackedValidityMask(stream, h_all_val, dst_out->valid_bits, has_nulls);
    if (vrc != TQEX_GAGG_OK) return vrc;
    dst_out->row_count = n;
    dst_out->has_nulls = has_nulls;
    return TQEX_GAGG_OK;
}

// Pure-GPU sub-partitioning of a skewed device partition slice (zero host row-ID bounce).
int32_t SubPartitionGpuOnDevice(hipStream_t stream, uint8_t *h_meta,
                                const GaggResolvedContext &ctx, const uint32_t *d_bucket_rows,
                                uint64_t np, uint32_t bit_shift, uint32_t sub_bits,
                                DeviceBuf &d_sub_rows_out, std::vector<uint32_t> &h_sub_off_out,
                                ScratchBudgetTracker &tracker) {
    const uint32_t sub_p = 1u << sub_bits;
    h_sub_off_out.assign(sub_p + 1u, 0u);
    if (np == 0ULL) return TQEX_GAGG_OK;

    DeviceBuf d_cnt;
    DeviceBuf d_off;
    DeviceBuf d_cur;
    if (!d_cnt.Alloc(static_cast<size_t>(sub_p) * sizeof(uint32_t), &tracker) ||
        !d_off.Alloc(static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t), &tracker) ||
        !d_cur.Alloc(static_cast<size_t>(sub_p) * sizeof(uint32_t), &tracker) ||
        !d_sub_rows_out.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_cnt.ptr, 0, static_cast<size_t>(sub_p) * sizeof(uint32_t),
                               stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(np));
    A5GlobalHistogramKernel<<<grid, kBlockThreads, 0, stream>>>(
        ctx.keys, nullptr, d_bucket_rows, np, bit_shift, sub_p, nullptr, d_cnt.As<uint32_t>());
    A5SmallExclusiveSumKernel<<<1u, 1u, 0, stream>>>(
        d_cnt.As<uint32_t>(), sub_p, d_off.As<uint32_t>(), d_cur.As<uint32_t>());
    A5GlobalScatterKernel<<<grid, kBlockThreads, 0, stream>>>(
        ctx.keys, nullptr, d_bucket_rows, np, bit_shift, sub_p - 1u, nullptr,
        d_cur.As<uint32_t>(), d_sub_rows_out.As<uint32_t>());
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_off.ptr,
                               static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_sub_off_out.data(), h_meta,
                static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t));
    return TQEX_GAGG_OK;
}

// Reduces one contiguous GPU partition slice `d_part_rows[0..np)` entirely on device (zero H2D/D2H
// row bounce; packs output validity directly into GPU bitmasks when `d_agg_any_null != nullptr`).
int32_t ReduceOnePartitionDevice(
    hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
    const uint32_t *d_part_rows, uint64_t np, uint64_t &total_out_groups,
    TqexGroupAggResultDesc *result, uint32_t *d_all_rep_rows_or_null,
    std::vector<uint32_t> *h_all_rep_rows_or_null, uint32_t *d_agg_any_null_or_null,
    std::vector<std::vector<uint8_t>> *h_agg_valid_or_null,
    const std::vector<uint32_t *> &d_varchar_best_ptrs,
    std::vector<std::vector<uint32_t>> *h_varchar_best_or_null, ScratchBudgetTracker &tracker) {
    if (np == 0ULL) return TQEX_GAGG_OK;

    bool use_fused_cstar = IsPureFusedCountStar(ctx.aggs);
    bool fused_ma_has_vmm = false;
    bool use_fused_multi_agg =
        !use_fused_cstar && CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm);
    GaggAggSet part_aggs = ctx.aggs;
    part_aggs.global_filter = nullptr;
    DeviceBuf d_row_slots;
    DeviceBuf d_flags;
    if (!d_flags.Alloc(sizeof(uint32_t) * 3u, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (!use_fused_cstar && (!use_fused_multi_agg || ctx.has_any_distinct)) {
        if (!d_row_slots.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    }

    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, np * 2ULL));
    const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, np * 4ULL));
    bool inline_pair32 = false;
    bool use_inline64 = CanUseInlineFixed64Key(ctx.keys, inline_pair32);
    bool use_inline128 = !use_inline64 && CanUseInlineFixed2Key128(ctx.keys);
    DeviceBuf d_entries;
    DeviceBuf d_k0;
    DeviceBuf d_k1;
    DeviceBuf d_inline_keys;
    DeviceBuf d_inline_rep;
    DeviceBuf d_slot_cnt;
    DeviceBuf d_slot_soa_buf;
    AggSoaSet slot_soa{};
    uint32_t part_groups = 0u;
    for (;;) {
        if (use_inline64) {
            const size_t per_slot = sizeof(uint64_t) + sizeof(uint32_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            if (ht_cap >= 0xFFFFFFFFULL) {
                use_inline64 = false;
            } else if (tracker.budget_bytes > 0ULL) {
                size_t need_inline = 0u;
                if (!CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_inline) ||
                    !tracker.CanReserve(need_inline + 65536u)) {
                    use_inline64 = false;
                }
            }
            if (use_inline64) {
                if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_inline_rep.Alloc(static_cast<size_t>(ht_cap + 1ULL) * sizeof(uint32_t),
                                        &tracker)) {
                    d_inline_keys.Reset();
                    d_inline_rep.Reset();
                    use_inline64 = false;
                }
            }
        }
        if (!use_inline64 && use_inline128) {
            const size_t per_slot = 3u * sizeof(uint64_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            if (ht_cap >= 0xFFFFFFFFULL) {
                use_inline128 = false;
            } else if (tracker.budget_bytes > 0ULL) {
                size_t need_128 = 0u;
                if (!CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_128) ||
                    !tracker.CanReserve(need_128 + 65536u)) {
                    use_inline128 = false;
                }
            }
            if (use_inline128) {
                if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_k0.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_k1.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                    d_entries.Reset();
                    d_k0.Reset();
                    d_k1.Reset();
                    use_inline128 = false;
                }
            }
        }
        if (!use_inline64 && !use_inline128) {
            if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
        }
        if (use_fused_multi_agg) {
            bool ma_ok = (use_inline64 || (use_inline128 && !fused_ma_has_vmm)) &&
                         (ht_cap <= kFusedMultiAggMaxCap);
            const uint64_t slot_soa_slots = use_inline64 ? (ht_cap + 1ULL) : ht_cap;
            const size_t slot_soa_bytes =
                ma_ok ? EstimateAggSoaBytes(part_aggs, slot_soa_slots, /*alloc_welford=*/false,
                                            /*skip_distinct=*/true)
                      : 0u;
            if (ma_ok && static_cast<uint64_t>(slot_soa_bytes) > kFusedMultiAggMaxSoaBytes) {
                ma_ok = false;
            }
            if (ma_ok && tracker.budget_bytes > 0ULL) {
                if (!tracker.CanReserve(static_cast<uint64_t>(slot_soa_bytes) + 65536ULL)) {
                    ma_ok = false;
                }
            } else if (ma_ok && slot_soa_bytes > (64ULL << 20)) {
                const uint64_t total_b = tqex_hw::GetGpuDeviceProfile(-1).total_vram_bytes;
                if (total_b > 0ULL && static_cast<uint64_t>(slot_soa_bytes) > total_b / 16ULL) {
                    ma_ok = false;
                }
            }
            if (ma_ok && d_slot_soa_buf.Alloc(slot_soa_bytes, &tracker)) {
                BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
                if (!AllocAndInitAggSoa(part_aggs, slot_soa_slots, sba, stream, slot_soa,
                                        /*alloc_welford=*/false, /*skip_distinct=*/true)) {
                    d_slot_soa_buf.Reset();
                    ma_ok = false;
                }
            } else {
                d_slot_soa_buf.Reset();
                ma_ok = false;
            }
            if (!ma_ok) {
                use_fused_multi_agg = false;
                if (!d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        if (use_fused_cstar) {
            const size_t cnt_slots = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (!d_slot_cnt.Alloc(cnt_slots * sizeof(uint64_t), &tracker)) {
                use_fused_cstar = false;
                if (!d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);
        const uint32_t igrid = std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(np)));
        if (use_fused_cstar) {
            const size_t cnt_slots = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0, cnt_slots * sizeof(uint64_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        uint32_t *ma_row_slots = ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr;
        if (use_inline64) {
            if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_inline_rep.As<uint32_t>() + ht_cap, 0xFF, sizeof(uint32_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 3u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_cstar) {
                if (inline_pair32) {
                    A4InsertInline64Kernel<true, true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, nullptr, d_part_rows, np, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), d_slot_cnt.As<uint64_t>(), ht_cap, max_probe,
                        nullptr, &flags[0]);
                } else {
                    A4InsertInline64Kernel<false, true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, nullptr, d_part_rows, np, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), d_slot_cnt.As<uint64_t>(), ht_cap, max_probe,
                        nullptr, &flags[0]);
                }
            } else if (use_fused_multi_agg) {
                const bool has_vx = HasAnyValTransform(part_aggs);
                if (fused_ma_has_vmm) {
                    A4InsertInline64MultiAggVarcharKernel<<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, part_aggs, d_part_rows, np, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe, ma_row_slots,
                        &flags[0], inline_pair32 ? 1u : 0u);
                } else {
                    const uint32_t comb_wps =
                        LocalCombTotalWords(part_aggs, np <= kLocalMultiNarrowMaxRows);
                    auto launch_a4_ma = [&](auto p32_tag, auto vx_tag) {
                        constexpr bool kP32 = decltype(p32_tag)::value;
                        constexpr bool kVx = decltype(vx_tag)::value;
                        if (comb_wps > 0u && comb_wps * 512u <= kLocalMultiCombPoolWords) {
                            A4InsertInline64MultiAggKernel<kP32, kVx, 512u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, part_aggs, d_part_rows, np,
                                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                                    slot_soa, ht_cap, max_probe, ma_row_slots, &flags[0]);
                        } else if (comb_wps > 0u && comb_wps * 256u <= kLocalMultiCombPoolWords) {
                            A4InsertInline64MultiAggKernel<kP32, kVx, 256u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, part_aggs, d_part_rows, np,
                                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                                    slot_soa, ht_cap, max_probe, ma_row_slots, &flags[0]);
                        } else {
                            A4InsertInline64MultiAggKernel<kP32, kVx, 128u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, part_aggs, d_part_rows, np,
                                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                                    slot_soa, ht_cap, max_probe, ma_row_slots, &flags[0]);
                        }
                    };
                    if (inline_pair32) {
                        if (has_vx) launch_a4_ma(std::true_type{}, std::true_type{});
                        else launch_a4_ma(std::true_type{}, std::false_type{});
                    } else {
                        if (has_vx) launch_a4_ma(std::false_type{}, std::true_type{});
                        else launch_a4_ma(std::false_type{}, std::false_type{});
                    }
                }
            } else if (inline_pair32) {
                A4InsertInline64Kernel<true, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, nullptr, d_part_rows, np, d_inline_keys.As<uint64_t>(),
                    d_inline_rep.As<uint32_t>(), nullptr, ht_cap, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0]);
            } else {
                A4InsertInline64Kernel<false, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, nullptr, d_part_rows, np, d_inline_keys.As<uint64_t>(),
                    d_inline_rep.As<uint32_t>(), nullptr, ht_cap, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0]);
            }
            A4CountOccupiedInline64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                            kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, &flags[1]);
        } else if (use_inline128) {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 3u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_cstar) {
                A4InsertInline128Kernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, nullptr, d_part_rows, np, d_entries.As<uint64_t>(),
                    d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), d_slot_cnt.As<uint64_t>(),
                    ht_cap - 1ULL, max_probe, nullptr, &flags[0]);
            } else if (use_fused_multi_agg) {
                if (HasAnyValTransform(part_aggs)) {
                    A4InsertInline128MultiAggKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, part_aggs, d_part_rows, np, d_entries.As<uint64_t>(),
                        d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), slot_soa, ht_cap - 1ULL,
                        max_probe, ma_row_slots, &flags[0]);
                } else {
                    A4InsertInline128MultiAggKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, part_aggs, d_part_rows, np, d_entries.As<uint64_t>(),
                        d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), slot_soa, ht_cap - 1ULL,
                        max_probe, ma_row_slots, &flags[0]);
                }
            } else {
                A4InsertInline128Kernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, nullptr, d_part_rows, np, d_entries.As<uint64_t>(),
                    d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), nullptr, ht_cap - 1ULL, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0]);
            }
            A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                         kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        } else {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 3u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_cstar) {
                A4InsertRowsKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, nullptr, d_part_rows, np, d_entries.As<uint64_t>(),
                    d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL, max_probe, nullptr, &flags[0]);
            } else {
                A4InsertRowsKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, nullptr, d_part_rows, np, d_entries.As<uint64_t>(), nullptr,
                    ht_cap - 1ULL, max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
            }
            A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                         kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        }
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, h_meta, sizeof(h_f));
        if (h_f[0] != 0u) {
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_slot_cnt.Reset();
            d_slot_soa_buf.Reset();
            ht_cap <<= 1u;
            if (ht_cap > max_ht) return TQEX_GAGG_ERR_OVERFLOW;
            continue;
        }
        part_groups = h_f[1];
        break;
    }

    if (part_groups == 0u) return TQEX_GAGG_OK;
    if (total_out_groups + static_cast<uint64_t>(part_groups) > result->capacity_groups) {
        result->out_num_groups = total_out_groups + static_cast<uint64_t>(part_groups);
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows;
    if (!d_rep_rows.Alloc(static_cast<size_t>(part_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, part_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, part_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_slot_gid;
    StreamSyncGuard part_guard;
    const bool eager_free = (tracker.budget_bytes > 0ULL);
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    part_guard.Arm(stream);
    if (use_fused_cstar) {
        if (use_inline64) {
            A4CompactInline64WithCountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                               kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                d_slot_cnt.As<uint64_t>(), ht_cap, d_rep_rows.As<uint32_t>(), soa.ptrs[0].u64_a,
                &flags[1]);
        } else {
            A4CompactSlotsWithCountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                            kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap,
                d_rep_rows.As<uint32_t>(), soa.ptrs[0].u64_a, &flags[1]);
        }
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            part_guard.Disarm();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_slot_cnt.Reset();
        }
    } else if (use_fused_multi_agg) {
        if (ctx.has_any_var) {
            const int32_t vrc =
                use_inline64
                    ? LaunchInline64VarPass2(stream, ctx.keys, part_aggs, nullptr, d_part_rows, np,
                                             d_inline_keys.As<uint64_t>(), ht_cap, slot_soa)
                    : LaunchInline128VarPass2(stream, ctx.keys, part_aggs, nullptr, d_part_rows, np,
                                              d_entries.As<uint64_t>(), d_k0.As<uint64_t>(),
                                              d_k1.As<uint64_t>(), ht_cap, slot_soa);
            if (vrc != TQEX_GAGG_OK) return vrc;
        }
        if (ctx.has_any_distinct) {
            const size_t slot_gid_count =
                static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
        }
        if (use_inline64) {
            A4CompactInline64MultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                              kBlockThreads, 0, stream>>>(
                part_aggs, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa,
                ht_cap, ctx.has_any_distinct ? d_slot_gid.As<uint32_t>() : nullptr,
                d_rep_rows.As<uint32_t>(), soa, &flags[1]);
        } else {
            A4CompactSlotsMultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                           kBlockThreads, 0, stream>>>(
                part_aggs, d_entries.As<uint64_t>(), slot_soa, ht_cap,
                ctx.has_any_distinct ? d_slot_gid.As<uint32_t>() : nullptr,
                d_rep_rows.As<uint32_t>(), soa, &flags[1]);
        }
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            part_guard.Disarm();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_slot_soa_buf.Reset();
        }
        if (ctx.has_any_distinct) {
            const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(np));
            MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), np,
                d_row_slots.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            part_guard.Arm(stream);
            if (eager_free) {
                if (!SyncAndReset(stream, d_slot_gid)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, h_meta, ctx.aggs.aggs[a], nullptr, d_part_rows,
                    d_row_slots.As<uint32_t>(), np, part_groups, soa.ptrs[a].u64_a, tracker);
                if (drc != TQEX_GAGG_OK) return drc;
            }
            if (eager_free) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
                d_row_slots.Reset();
            }
        }
    } else {
        const size_t slot_gid_count = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
        if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (use_inline64) {
            A4CompactInline64SlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                           kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap,
                d_slot_gid.As<uint32_t>(), d_rep_rows.As<uint32_t>(), &flags[1]);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            if (eager_free) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
                d_inline_keys.Reset();
                d_inline_rep.Reset();
            }
        } else {
            A4CompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                                   stream>>>(d_entries.As<uint64_t>(), ht_cap,
                                             d_slot_gid.As<uint32_t>(), d_rep_rows.As<uint32_t>(),
                                             &flags[1]);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            if (eager_free) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
                d_entries.Reset();
                d_k0.Reset();
                d_k1.Reset();
            }
        }

        const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(np));
        const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
        if (HasAnyNonDistinctAgg(part_aggs)) {
            A4AggregateRowsKernel<<<agrid, kBlockThreads, 0, stream>>>(
                part_aggs, d_part_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), np,
                part_groups, soa);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            part_guard.Arm(stream);
        }

        if (ctx.has_any_var) {
            A4VariancePass2Kernel<<<agrid, kBlockThreads, 0, stream>>>(
                part_aggs, d_part_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), np,
                soa);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            part_guard.Arm(stream);
        }

        if (ctx.has_any_distinct) {
            // Reuse d_row_slots in-place to hold compact partition-local group IDs!
            MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), np,
                d_row_slots.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            part_guard.Arm(stream);
            if (eager_free) {
                if (!SyncAndReset(stream, d_slot_gid)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, h_meta, ctx.aggs.aggs[a], nullptr, d_part_rows,
                    d_row_slots.As<uint32_t>(), np, part_groups, soa.ptrs[a].u64_a, tracker);
                if (drc != TQEX_GAGG_OK) return drc;
            }
            if (eager_free) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                part_guard.Disarm();
                d_row_slots.Reset();
            }
        } else if (eager_free) {
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            part_guard.Disarm();
            d_slot_gid.Reset();
            d_row_slots.Reset();
        }
    }

    // Persist partition representative row IDs directly on GPU (or host fallback if budget-bound).
    if (d_all_rep_rows_or_null != nullptr) {
        if (HipFail(hipMemcpyAsync(d_all_rep_rows_or_null + total_out_groups, d_rep_rows.ptr,
                                   static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        part_guard.Arm(stream);
    } else if (h_all_rep_rows_or_null != nullptr) {
        const size_t prev_sz = h_all_rep_rows_or_null->size();
        h_all_rep_rows_or_null->resize(prev_sz + part_groups);
        if (HipFail(hipMemcpyAsync(h_all_rep_rows_or_null->data() + prev_sz, d_rep_rows.ptr,
                                   static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        part_guard.Arm(stream);
    }
    if (result->d_rep_row_ids_out != nullptr &&
        result->d_rep_row_ids_out != d_all_rep_rows_or_null) {
        if (HipFail(hipMemcpyAsync(result->d_rep_row_ids_out + total_out_groups, d_rep_rows.ptr,
                                   static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        part_guard.Arm(stream);
    }
    if (eager_free) {
        if (!SyncAndReset(stream, d_rep_rows)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        part_guard.Disarm();
    }

    // Write each aggregate's partition slice directly into result->out_agg_cols[a] at total_out_groups.
    DeviceBuf d_val_u8;
    if (!d_val_u8.Alloc(static_cast<size_t>(part_groups), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(&flags[2], 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    part_guard.Arm(stream);
    const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(part_groups));
    const uint64_t w_start = total_out_groups >> 6u;
    const uint64_t w_end = (total_out_groups + static_cast<uint64_t>(part_groups) - 1ULL) >> 6u;
    const uint32_t vgrid = std::max<uint32_t>(1u, GridBlocksFor(w_end - w_start + 1ULL));

    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (IsVarcharMinMaxAgg(ad)) {
            if (d_varchar_best_ptrs[a] != nullptr) {
                if (HipFail(hipMemcpyAsync(d_varchar_best_ptrs[a] + total_out_groups,
                                           soa.ptrs[a].row_id,
                                           static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                           hipMemcpyDeviceToDevice, stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            } else if (h_varchar_best_or_null != nullptr) {
                const size_t vsz = (*h_varchar_best_or_null)[a].size();
                (*h_varchar_best_or_null)[a].resize(vsz + part_groups);
                if (HipFail(hipMemcpyAsync((*h_varchar_best_or_null)[a].data() + vsz,
                                           soa.ptrs[a].row_id,
                                           static_cast<size_t>(part_groups) * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            }
            continue;
        }
        TqexTcrColumnView *dst = &result->out_agg_cols[a];
        if (!dst->data) return TQEX_GAGG_ERR_INVALID_ARG;
        A5WritePartitionAggSliceKernel<<<ggrid, kBlockThreads, 0, stream>>>(
            ad, soa.ptrs[a], part_groups, total_out_groups, dst->data, dst->dtype,
            d_val_u8.As<uint8_t>(), &flags[2]);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (d_agg_any_null_or_null != nullptr) {
            A5PackValidSliceKernel<<<vgrid, kBlockThreads, 0, stream>>>(
                d_val_u8.As<uint8_t>(), total_out_groups, part_groups, dst->valid_bits,
                &d_agg_any_null_or_null[a]);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        } else if (h_agg_valid_or_null != nullptr) {
            const size_t asz = (*h_agg_valid_or_null)[a].size();
            (*h_agg_valid_or_null)[a].resize(asz + part_groups);
            if (HipFail(hipMemcpyAsync((*h_agg_valid_or_null)[a].data() + asz, d_val_u8.ptr,
                                       static_cast<size_t>(part_groups), hipMemcpyDeviceToHost,
                                       stream)) ||
                !SyncStream(stream)) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    uint32_t h_ovf = 0u;
    if (HipFail(hipMemcpyAsync(h_meta, &flags[2], sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        !SyncStream(stream)) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    part_guard.Disarm();
    std::memcpy(&h_ovf, h_meta, sizeof(uint32_t));
    if (h_ovf != 0u) return TQEX_GAGG_ERR_OVERFLOW;

    total_out_groups += static_cast<uint64_t>(part_groups);
    return TQEX_GAGG_OK;
}

// Host-spilled fallback wrapper for extreme tight VRAM budgets where N*4B exceeds VRAM budget/2.
int32_t ReduceOnePartitionHostFallback(
    hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
    const std::vector<uint32_t> &part_rows, uint64_t &total_out_groups,
    TqexGroupAggResultDesc *result, std::vector<uint32_t> &h_all_rep_rows,
    std::vector<std::vector<uint8_t>> &h_agg_valid,
    std::vector<std::vector<uint32_t>> &h_varchar_best, ScratchBudgetTracker &tracker) {
    const uint64_t np = part_rows.size();
    if (np == 0ULL) return TQEX_GAGG_OK;
    DeviceBuf d_part_rows;
    if (!d_part_rows.Alloc(static_cast<size_t>(np) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemcpyAsync(d_part_rows.ptr, part_rows.data(),
                               static_cast<size_t>(np) * sizeof(uint32_t), hipMemcpyHostToDevice,
                               stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::vector<uint32_t *> no_gpu_vbest(ctx.aggs.num_aggs, nullptr);
    const int32_t rc = ReduceOnePartitionDevice(
        stream, h_meta, ctx, d_part_rows.As<uint32_t>(), np, total_out_groups, result, nullptr,
        &h_all_rep_rows, nullptr, &h_agg_valid, no_gpu_vbest, &h_varchar_best, tracker);
    if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    return rc;
}

// Helper: repartitions a single skewed host row-ID bucket using higher hash bits if needed.
int32_t SubPartitionBucketOnDevice(hipStream_t stream, uint8_t *h_meta,
                                   const GaggResolvedContext &ctx,
                                   const std::vector<uint32_t> &bucket_rows, uint32_t bit_shift,
                                   uint32_t sub_bits, uint32_t tile_rows,
                                   std::vector<std::vector<uint32_t>> &sub_out,
                                   ScratchBudgetTracker &tracker) {
    const uint32_t sub_p = 1u << sub_bits;
    sub_out.assign(sub_p, {});
    const uint64_t n = bucket_rows.size();
    if (n == 0ULL) return TQEX_GAGG_OK;

    const uint64_t t_cap = std::min<uint64_t>(n, static_cast<uint64_t>(tile_rows));
    DeviceBuf d_src;
    DeviceBuf d_part;
    DeviceBuf d_cnt;
    DeviceBuf d_off;
    DeviceBuf d_cur;
    DeviceBuf d_dst;
    if (!d_src.Alloc(static_cast<size_t>(t_cap) * sizeof(uint32_t), &tracker) ||
        !d_part.Alloc(static_cast<size_t>(t_cap) * sizeof(uint16_t), &tracker) ||
        !d_cnt.Alloc(static_cast<size_t>(sub_p) * sizeof(uint32_t), &tracker) ||
        !d_off.Alloc(static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t), &tracker) ||
        !d_cur.Alloc(static_cast<size_t>(sub_p) * sizeof(uint32_t), &tracker) ||
        !d_dst.Alloc(static_cast<size_t>(t_cap) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    std::vector<uint32_t> h_off(sub_p + 1u);
    std::vector<uint32_t> h_dst(static_cast<size_t>(t_cap));
    (void)h_meta;
    for (uint64_t start = 0ULL; start < n; start += t_cap) {
        const uint64_t m = std::min<uint64_t>(t_cap, n - start);
        if (HipFail(hipMemcpyAsync(d_src.ptr, bucket_rows.data() + start,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyHostToDevice, stream)) ||
            HipFail(hipMemsetAsync(d_cnt.ptr, 0, static_cast<size_t>(sub_p) * sizeof(uint32_t),
                                   stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(m));
        A5TileHistogramKernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys, nullptr, d_src.As<uint32_t>(), 0ULL, m, bit_shift, sub_p - 1u,
            d_part.As<uint16_t>(), d_cnt.As<uint32_t>());
        A5SmallExclusiveSumKernel<<<1u, 1u, 0, stream>>>(
            d_cnt.As<uint32_t>(), sub_p, d_off.As<uint32_t>(), d_cur.As<uint32_t>());
        A5TileScatterKernel<<<grid, kBlockThreads, 0, stream>>>(
            d_src.As<uint32_t>(), 0ULL, m, d_part.As<uint16_t>(), d_cur.As<uint32_t>(),
            d_dst.As<uint32_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_off.data(), d_off.ptr,
                                   static_cast<size_t>(sub_p + 1u) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_dst.data(), d_dst.ptr,
                                   static_cast<size_t>(m) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        for (uint32_t p = 0u; p < sub_p; ++p) {
            const uint32_t b = h_off[p];
            const uint32_t e = h_off[p + 1u];
            if (e > b) {
                sub_out[p].insert(sub_out[p].end(), h_dst.begin() + b, h_dst.begin() + e);
            }
        }
    }
    return TQEX_GAGG_OK;
}

} // namespace

// ---------------------------------------------------------------------------
// Variant A4: Global Lock-Free Open-Addressing Hash Aggregation
// ---------------------------------------------------------------------------

int32_t RunA4GlobalHash(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                        TqexGroupAggResultDesc *result, int32_t device_id,
                        ScratchBudgetTracker &tracker) {
    const auto &prof = tqex_hw::GetGpuDeviceProfile(device_id);
    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH, result);
    }

    const uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n) : std::min<uint64_t>(n, 65536ULL);
    const bool l2_eligible_shape =
        (plan->variant_hint == TQEX_GAGG_VARIANT_AUTO) && !ctx.has_inline_filter &&
        !ctx.has_inline_key_expr && !ctx.has_inline_agg_expr &&
        (BuildInlineKeyPackPlan(ctx.keys).mode != 0u);
    if (l2_eligible_shape && (plan->ndv_hint == 0ULL || plan->ndv_hint >= 1000000ULL) && n >= 4000000ULL) {
        const uint64_t sampled = SampleEstimateGroupNdv(stream, sc.h_meta(), ctx, tracker);
        if (sampled > 0ULL) {
            est_ndv = std::min<uint64_t>(n, sampled);
        }
    }
    if (l2_eligible_shape && !ctx.has_any_distinct && n >= 16000000ULL && est_ndv >= 4000000ULL &&
        result->capacity_groups >= est_ndv) {
        const uint64_t est_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
        if (EstimateSingleTableGroupByBytes(ctx, est_cap) > prof.L2PartitionTargetBytes() * 4ULL) {
            sc.Release();
            bool l2_handled = false;
            const int32_t l2_rc = TryRunL2RadixGroupBy(ctx, plan, result, device_id, tracker,
                                                       est_ndv, l2_handled);
            if (l2_rc != TQEX_GAGG_OK || l2_handled) return l2_rc;
            sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                      device_id);
            if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
            stream = sc.stream();
            if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }
    const uint64_t target_slots =
        (est_ndv >= 1000000ULL) ? ((est_ndv * 7ULL + 3ULL) / 4ULL) : (est_ndv * 2ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, target_slots));
    const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, n * 4ULL));

    bool use_fused_cstar = IsPureFusedCountStar(ctx.aggs);
    bool inline_pair32 = false;
    bool use_inline64 = CanUseInlineFixed64Key(ctx.keys, inline_pair32);
    const bool single_nullable_fixed64 =
        !use_inline64 && ctx.keys.num_keys == 1u && ctx.keys.cols[0].is_flex_varchar == 0u &&
        ctx.keys.cols[0].data != nullptr && IsFixed64EncodableDType(ctx.keys.cols[0].dtype) &&
        ctx.keys.cols[0].has_nulls != 0u;
    if (single_nullable_fixed64) {
        use_inline64 = true;
        inline_pair32 = false;
    }
    const uint32_t inline64_extra = single_nullable_fixed64 ? 2u : 1u;
    bool use_inline128 = !use_inline64 && CanUseInlineFixed2Key128(ctx.keys);
    bool fused_ma_has_vmm = false;
    bool use_fused_multi_agg =
        !use_fused_cstar && (use_inline64 || use_inline128) &&
        CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm) &&
        !(use_inline128 && fused_ma_has_vmm);

    DeviceBuf d_row_slots;
    auto *d_flags_ptr = reinterpret_cast<uint32_t *>(sc.d_base());
    const bool need_row_slots_init =
        (!use_fused_cstar && !use_fused_multi_agg) || (use_fused_multi_agg && ctx.has_any_distinct);
    if (need_row_slots_init) {
        if (!d_row_slots.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    }

    DeviceBuf d_entries;
    DeviceBuf d_k0;
    DeviceBuf d_k1;
    DeviceBuf d_inline_keys;
    DeviceBuf d_inline_rep;
    DeviceBuf d_slot_cnt;
    DeviceBuf d_slot_soa_buf;
    AggSoaSet slot_soa{};
    uint32_t out_groups = 0u;
    for (;;) {
        if (use_inline64) {
            const size_t per_slot = sizeof(uint64_t) + sizeof(uint32_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            if (ht_cap >= 0xFFFFFFFFULL - inline64_extra) {
                use_inline64 = false;
            } else if (tracker.budget_bytes > 0ULL) {
                size_t need_inline = 0u;
                if (!CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_inline) ||
                    !tracker.CanReserve(need_inline + 65536u)) {
                    use_inline64 = false;
                }
            }
            if (use_inline64) {
                if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_inline_rep.Alloc(static_cast<size_t>(ht_cap + inline64_extra) * sizeof(uint32_t),
                                        &tracker)) {
                    d_inline_keys.Reset();
                    d_inline_rep.Reset();
                    use_inline64 = false;
                }
            }
        }
        if (!use_inline64 && use_inline128) {
            const size_t per_slot = 3u * sizeof(uint64_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            size_t need_128 = 0u;
            if (ht_cap >= 0xFFFFFFFFULL ||
                !CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_128)) {
                use_inline128 = false;
            } else if (tracker.budget_bytes > 0ULL) {
                if (!tracker.CanReserve(need_128 + 65536u)) use_inline128 = false;
            } else if (need_128 > (64ULL << 20)) {
                const uint64_t total_b = prof.total_vram_bytes;
                if (total_b > 0ULL && static_cast<uint64_t>(need_128) > total_b / 12ULL) {
                    use_inline128 = false;
                }
            }
            if (use_inline128) {
                if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_k0.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                    !d_k1.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                    d_entries.Reset();
                    d_k0.Reset();
                    d_k1.Reset();
                    use_inline128 = false;
                }
            }
        }
        if (!use_inline64 && !use_inline128) {
            if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
        }
        if (use_fused_multi_agg) {
            constexpr uint64_t kFusedMultiAggDynMaxCap = 1ULL << 26u; // up to 64M slots when VRAM permits
            bool ma_ok = (use_inline64 || (use_inline128 && !fused_ma_has_vmm)) &&
                         (ht_cap <= kFusedMultiAggDynMaxCap);
            const uint64_t slot_soa_slots = use_inline64 ? (ht_cap + inline64_extra) : ht_cap;
            const size_t slot_soa_bytes =
                ma_ok ? EstimateAggSoaBytes(ctx.aggs, slot_soa_slots, /*alloc_welford=*/false,
                                            /*skip_distinct=*/true)
                      : 0u;
            if (ma_ok && tracker.budget_bytes > 0ULL) {
                if (!tracker.CanReserve(static_cast<uint64_t>(slot_soa_bytes) + 65536ULL)) {
                    ma_ok = false;
                }
            } else if (ma_ok && (slot_soa_bytes > (64ULL << 20) || ht_cap > kFusedMultiAggMaxCap)) {
                const uint64_t total_b = prof.total_vram_bytes;
                uint64_t max_soa_b = (total_b > 0ULL) ? (total_b / 4ULL) : (2ULL << 30);
                size_t free_b = 0u;
                size_t tot_mem = 0u;
                if (!HipFail(hipMemGetInfo(&free_b, &tot_mem))) {
                    const uint64_t eff_free =
                        static_cast<uint64_t>(free_b) + tqex_tcr_pool_idle_bytes_v1(device_id);
                    if (eff_free > 0ULL) {
                        const uint64_t min_res =
                            std::min<uint64_t>(prof.ScratchReserveBytes(), 512ULL << 20);
                        const uint64_t avail_b =
                            (eff_free > min_res) ? (eff_free - min_res) : 0ULL;
                        max_soa_b = std::min<uint64_t>(max_soa_b, avail_b / 2ULL);
                    }
                }
                if (static_cast<uint64_t>(slot_soa_bytes) > max_soa_b) {
                    ma_ok = false;
                }
            }
            if (ma_ok && d_slot_soa_buf.Alloc(slot_soa_bytes, &tracker)) {
                BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
                if (!AllocAndInitAggSoa(ctx.aggs, slot_soa_slots, sba, stream, slot_soa,
                                        /*alloc_welford=*/false, /*skip_distinct=*/true)) {
                    d_slot_soa_buf.Reset();
                    ma_ok = false;
                }
            } else {
                d_slot_soa_buf.Reset();
                ma_ok = false;
            }
            if (!ma_ok) {
                use_fused_multi_agg = false;
                if (!d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        if (use_fused_cstar) {
            const size_t cnt_slots =
                static_cast<size_t>(use_inline64 ? (ht_cap + inline64_extra) : ht_cap);
            if (!d_slot_cnt.Alloc(cnt_slots * sizeof(uint64_t), &tracker)) {
                use_fused_cstar = false;
                if (!d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        auto *flags = d_flags_ptr;
        const uint64_t max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);
        const uint32_t igrid = std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(n)));
        if (use_fused_cstar) {
            const size_t cnt_slots =
                static_cast<size_t>(use_inline64 ? (ht_cap + inline64_extra) : ht_cap);
            if (HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0, cnt_slots * sizeof(uint64_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (use_inline64) {
            const uint8_t allow_null_u8 = single_nullable_fixed64 ? 1u : 0u;
            if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_inline_rep.As<uint32_t>() + ht_cap, 0xFF,
                                       static_cast<size_t>(inline64_extra) * sizeof(uint32_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                uint32_t *d_rs_ptr = ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr;
                const bool has_vx = HasAnyValTransform(ctx.aggs);
                if (fused_ma_has_vmm) {
                    A4InsertInline64MultiAggVarcharKernel<<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe, d_rs_ptr,
                        &flags[0], inline_pair32 ? 1u : 0u, allow_null_u8);
                } else {
                    const uint32_t comb_wps =
                        LocalCombTotalWords(ctx.aggs, n <= kLocalMultiNarrowMaxRows);
                    auto launch_a4_ma = [&](auto p32_tag, auto vx_tag) {
                        constexpr bool kP32 = decltype(p32_tag)::value;
                        constexpr bool kVx = decltype(vx_tag)::value;
                        if (comb_wps > 0u && comb_wps * 512u <= kLocalMultiCombPoolWords) {
                            A4InsertInline64MultiAggKernel<kP32, kVx, 512u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe,
                                    d_rs_ptr, &flags[0], allow_null_u8);
                        } else if (comb_wps > 0u && comb_wps * 256u <= kLocalMultiCombPoolWords) {
                            A4InsertInline64MultiAggKernel<kP32, kVx, 256u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe,
                                    d_rs_ptr, &flags[0], allow_null_u8);
                        } else {
                            A4InsertInline64MultiAggKernel<kP32, kVx, 128u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe,
                                    d_rs_ptr, &flags[0], allow_null_u8);
                        }
                    };
                    if (inline_pair32) {
                        if (has_vx) launch_a4_ma(std::true_type{}, std::true_type{});
                        else launch_a4_ma(std::true_type{}, std::false_type{});
                    } else {
                        if (has_vx) launch_a4_ma(std::false_type{}, std::true_type{});
                        else launch_a4_ma(std::false_type{}, std::false_type{});
                    }
                }
            } else if (use_fused_cstar) {
                if (inline_pair32) {
                    A4InsertInline64Kernel<true, true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, n,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                        d_slot_cnt.As<uint64_t>(), ht_cap, max_probe, nullptr, &flags[0],
                        allow_null_u8);
                } else {
                    A4InsertInline64Kernel<false, true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, n,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                        d_slot_cnt.As<uint64_t>(), ht_cap, max_probe, nullptr, &flags[0],
                        allow_null_u8);
                }
            } else if (inline_pair32) {
                A4InsertInline64Kernel<true, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                    d_inline_rep.As<uint32_t>(), nullptr, ht_cap, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0], allow_null_u8);
            } else {
                A4InsertInline64Kernel<false, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                    d_inline_rep.As<uint32_t>(), nullptr, ht_cap, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0], allow_null_u8);
            }
            if (inline64_extra > 1u) {
                A4CountOccupiedInline64ExtraKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                     kBlockThreads, 0, stream>>>(
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap,
                    inline64_extra, &flags[1]);
            } else {
                A4CountOccupiedInline64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                kBlockThreads, 0, stream>>>(
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, &flags[1]);
            }
        } else if (use_inline128) {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                if (HasAnyValTransform(ctx.aggs)) {
                    A4InsertInline128MultiAggKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, d_act_rows, n, d_entries.As<uint64_t>(),
                        d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), slot_soa, ht_cap - 1ULL,
                        max_probe, ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr,
                        &flags[0]);
                } else {
                    A4InsertInline128MultiAggKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, d_act_rows, n, d_entries.As<uint64_t>(),
                        d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), slot_soa, ht_cap - 1ULL,
                        max_probe, ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr,
                        &flags[0]);
                }
            } else if (use_fused_cstar) {
                A4InsertInline128Kernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                    d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), d_slot_cnt.As<uint64_t>(),
                    ht_cap - 1ULL, max_probe, nullptr, &flags[0]);
            } else {
                A4InsertInline128Kernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                    d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), nullptr, ht_cap - 1ULL, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0]);
            }
            A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                         kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        } else {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_cstar) {
                A4InsertRowsKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                    d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL, max_probe, nullptr, &flags[0]);
            } else {
                A4InsertRowsKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                    nullptr, ht_cap - 1ULL, max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
            }
            A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                         kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        }
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        ctx.pending_default_stream_work = false;
        if (h_f[0] != 0u) {
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_slot_cnt.Reset();
            d_slot_soa_buf.Reset();
            const uint64_t grow_shift = (ht_cap * 4ULL <= max_ht && ht_cap < n) ? 2u : 1u;
            ht_cap <<= grow_shift;
            if (ht_cap > max_ht) {
                return TQEX_GAGG_ERR_OVERFLOW;
            }
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows;
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_compact_k0;
    DeviceBuf d_compact_k1;
    InlineKeyMaterializeView inline_key_view{};
    bool decode_inline_keys = false;
    if (result->out_key_cols != nullptr && (use_inline64 || use_inline128)) {
        bool any_fixed_key = false;
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (ctx.keys.cols[k].dtype != TQEX_TCR_VARCHAR) any_fixed_key = true;
        }
        if (any_fixed_key) {
            const InlineKeyPackPlan kp = BuildInlineKeyPackPlan(ctx.keys);
            if ((use_inline64 && !single_nullable_fixed64 && kp.mode == 1u) ||
                (use_inline128 && kp.mode == 2u)) {
                const size_t kbytes = static_cast<size_t>(out_groups) * sizeof(uint64_t);
                const bool k_ok =
                    d_compact_k0.Alloc(kbytes, &tracker) &&
                    (!use_inline128 || d_compact_k1.Alloc(kbytes, &tracker));
                if (k_ok) {
                    decode_inline_keys = true;
                    inline_key_view.plan = kp;
                    inline_key_view.d_k0 = d_compact_k0.As<uint64_t>();
                    inline_key_view.d_k1 = use_inline128 ? d_compact_k1.As<uint64_t>() : nullptr;
                } else {
                    d_compact_k0.Reset();
                    d_compact_k1.Reset();
                }
            }
        }
    }
    uint64_t *d_ck0_ptr = decode_inline_keys ? d_compact_k0.As<uint64_t>() : nullptr;
    uint64_t *d_ck1_ptr =
        (decode_inline_keys && use_inline128) ? d_compact_k1.As<uint64_t>() : nullptr;

    DeviceBuf d_slot_gid;
    StreamSyncGuard stream_guard;
    auto *flags = d_flags_ptr;
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    stream_guard.Arm(stream);
    const bool eager_free = (tracker.budget_bytes > 0ULL);

    if (use_fused_multi_agg) {
        if (ctx.has_any_var) {
            const int32_t vrc =
                use_inline64
                    ? LaunchInline64VarPass2(stream, ctx.keys, ctx.aggs, ctx.aggs.global_filter,
                                             d_act_rows, n, d_inline_keys.As<uint64_t>(), ht_cap,
                                             slot_soa)
                    : LaunchInline128VarPass2(stream, ctx.keys, ctx.aggs, ctx.aggs.global_filter,
                                              d_act_rows, n, d_entries.As<uint64_t>(),
                                              d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), ht_cap,
                                              slot_soa);
            if (vrc != TQEX_GAGG_OK) return vrc;
        }
        if (ctx.has_any_distinct) {
            const size_t slot_gid_count =
                static_cast<size_t>(use_inline64 ? (ht_cap + inline64_extra) : ht_cap);
            if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
        }
        uint32_t *d_sg_ptr = ctx.has_any_distinct ? d_slot_gid.As<uint32_t>() : nullptr;
        if (use_inline64) {
            if (inline64_extra > 1u) {
                A4CompactInline64MultiAggExtraKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                       kBlockThreads, 0, stream>>>(
                    ctx.aggs, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa,
                    ht_cap, inline64_extra, d_sg_ptr, d_rep_rows.As<uint32_t>(), soa, &flags[1]);
            } else {
                A4CompactInline64MultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                  kBlockThreads, 0, stream>>>(
                    ctx.aggs, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa,
                    ht_cap, d_sg_ptr, d_rep_rows.As<uint32_t>(), soa, &flags[1], d_ck0_ptr);
            }
        } else {
            A4CompactSlotsMultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                           kBlockThreads, 0, stream>>>(
                ctx.aggs, d_entries.As<uint64_t>(), slot_soa, ht_cap, d_sg_ptr,
                d_rep_rows.As<uint32_t>(), soa, &flags[1],
                use_inline128 ? d_k0.As<uint64_t>() : nullptr,
                use_inline128 ? d_k1.As<uint64_t>() : nullptr, d_ck0_ptr, d_ck1_ptr);
        }
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_slot_soa_buf.Reset();
        }
        if (ctx.has_any_distinct) {
            const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(n));
            MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                d_row_slots.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
            const bool reclaim_before_distinct =
                eager_free || (d_slot_soa_buf.bytes >= (128ULL << 20));
            if (reclaim_before_distinct) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_inline_keys.Reset();
                d_inline_rep.Reset();
                d_entries.Reset();
                d_k0.Reset();
                d_k1.Reset();
                d_slot_soa_buf.Reset();
                d_slot_gid.Reset();
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, d_act_rows,
                    d_row_slots.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
                if (drc != TQEX_GAGG_OK) return drc;
            }
            if (eager_free) {
                if (!SyncAndReset(stream, d_row_slots)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
            }
        }
    } else if (use_fused_cstar) {
        if (use_inline64) {
            A4CompactInline64WithCountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                               kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                d_slot_cnt.As<uint64_t>(), ht_cap, d_rep_rows.As<uint32_t>(), soa.ptrs[0].u64_a,
                &flags[1], d_ck0_ptr, inline64_extra);
        } else {
            A4CompactSlotsWithCountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                            kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap,
                d_rep_rows.As<uint32_t>(), soa.ptrs[0].u64_a, &flags[1],
                use_inline128 ? d_k0.As<uint64_t>() : nullptr,
                use_inline128 ? d_k1.As<uint64_t>() : nullptr, d_ck0_ptr, d_ck1_ptr);
        }
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_slot_cnt.Reset();
        }
    } else {
        const size_t slot_gid_count =
            static_cast<size_t>(use_inline64 ? (ht_cap + inline64_extra) : ht_cap);
        if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (use_inline64) {
            A4CompactInline64SlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                           kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap,
                d_slot_gid.As<uint32_t>(), d_rep_rows.As<uint32_t>(), &flags[1], d_ck0_ptr,
                inline64_extra);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            if (eager_free) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_inline_keys.Reset();
                d_inline_rep.Reset();
            }
        } else {
            A4CompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                                   stream>>>(d_entries.As<uint64_t>(), ht_cap,
                                             d_slot_gid.As<uint32_t>(), d_rep_rows.As<uint32_t>(),
                                             &flags[1],
                                             use_inline128 ? d_k0.As<uint64_t>() : nullptr,
                                             use_inline128 ? d_k1.As<uint64_t>() : nullptr,
                                             d_ck0_ptr, d_ck1_ptr);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            if (eager_free) {
                if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_entries.Reset();
                d_k0.Reset();
                d_k1.Reset();
            }
        }

        const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(n));
        const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
        if (HasAnyNonDistinctAgg(ctx.aggs)) {
            A4AggregateRowsKernel<<<agrid, kBlockThreads, 0, stream>>>(
                ctx.aggs, d_act_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                out_groups, soa);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
        }

        if (ctx.has_any_var) {
            A4VariancePass2Kernel<<<agrid, kBlockThreads, 0, stream>>>(
                ctx.aggs, d_act_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                soa);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
        }

        if (ctx.has_any_distinct) {
            MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                d_row_slots.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
            if (eager_free) {
                if (!SyncAndReset(stream, d_slot_gid)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, d_act_rows,
                    d_row_slots.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
                if (drc != TQEX_GAGG_OK) return drc;
            }
        }
        if (eager_free) {
            if (!SyncStream(stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_slot_gid.Reset();
            d_row_slots.Reset();
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(
        stream, sc.h_meta(), ctx, out_groups, d_rep_rows.As<uint32_t>(), soa, nullptr,
        /*use_welford_soa=*/false, result, tracker, nullptr,
        decode_inline_keys ? &inline_key_view : nullptr);
    if (mrc != TQEX_GAGG_OK) return mrc;
    stream_guard.Disarm();
    result->executed_variant = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

int32_t RunA4GlobalHashFused(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                             TqexGroupAggResultDesc *result, int32_t device_id,
                             ScratchBudgetTracker &tracker) {
    if (!ctx.has_inline_filter && !ctx.has_inline_key_expr && !ctx.has_inline_agg_expr) {
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }
    if (ctx.keys.num_keys == 0u || ctx.keys.num_keys > 2u ||
        ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > kFusedMultiAggMaxAggrs ||
        ctx.has_any_var) {
        return TQEX_GAGG_ERR_UNSUPPORTED;
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        const bool is_inline_agg = ((ctx.inline_exprs.inline_agg_mask & (1u << a)) != 0u);
        if (ad.has_filter != 0u) return TQEX_GAGG_ERR_UNSUPPORTED;
        if (ad.agg_op == TQEX_GAGG_OP_COUNT_DISTINCT) {
            if (is_inline_agg) return TQEX_GAGG_ERR_UNSUPPORTED;
            continue;
        }
        if (IsVarOrStdOp(ad.agg_op)) return TQEX_GAGG_ERR_UNSUPPORTED;
        if (ad.agg_op == TQEX_GAGG_OP_COUNT && !is_inline_agg && ad.val_col.is_flex_varchar != 0u &&
            ad.val_transform == TQEX_GAGG_VAL_IDENTITY) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (IsMinMaxOp(ad.agg_op) && !is_inline_agg && IsRowIdMinMaxCol(ad.val_col)) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
    }

    auto key_is_fixed64_ok = [&](uint32_t k) -> bool {
        if ((ctx.inline_exprs.inline_key_mask & (1u << k)) != 0u) {
            return IsFixed64EncodableDType(
                static_cast<int32_t>(ctx.inline_exprs.key_progs[k].output_dtype));
        }
        return ctx.keys.cols[k].is_flex_varchar == 0u &&
               IsFixed64EncodableDType(ctx.keys.cols[k].dtype);
    };
    for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
        if (!key_is_fixed64_ok(k)) return TQEX_GAGG_ERR_UNSUPPORTED;
    }

    bool inline_pair32 = false;
    bool use_inline64 = false;
    bool allow_null_key = false;
    if (ctx.keys.num_keys == 1u) {
        use_inline64 = true;
        allow_null_key = ((ctx.inline_exprs.inline_key_mask & 1u) != 0u) ||
                         (ctx.keys.cols[0].has_nulls != 0u);
    } else if (ctx.inline_exprs.inline_key_mask == 0u &&
               CanUseSimpleFixedInline64Key(ctx.keys, inline_pair32) && inline_pair32) {
        use_inline64 = true;
        allow_null_key = false;
    }
    const bool use_inline128 = !use_inline64 && (ctx.keys.num_keys == 2u);
    if (!use_inline64 && !use_inline128) return TQEX_GAGG_ERR_UNSUPPORTED;

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        ctx.pending_default_stream_work = false;
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH, result);
    }

    const uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    const uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n)
                                : std::min<uint64_t>(n, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
    if (ht_cap > kFusedMultiAggMaxCap) return TQEX_GAGG_ERR_UNSUPPORTED;

    auto *d_flags_ptr = reinterpret_cast<uint32_t *>(sc.d_base());
    DeviceBuf d_row_slots;
    if (ctx.has_any_distinct) {
        if (!d_row_slots.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    }

    const uint32_t extra_slots = allow_null_key ? 2u : 1u;
    const bool has_filt = ctx.has_inline_filter;
    const bool has_ekey_or_eagg = (ctx.has_inline_key_expr || ctx.has_inline_agg_expr);

    DeviceBuf d_entries;
    DeviceBuf d_k0;
    DeviceBuf d_k1;
    DeviceBuf d_inline_keys;
    DeviceBuf d_inline_rep;
    DeviceBuf d_slot_soa_buf;
    AggSoaSet slot_soa{};
    uint32_t out_groups = 0u;

    if (ctx.d_inline_exprs == nullptr) return TQEX_GAGG_ERR_UNSUPPORTED;
    const GaggDeviceCol key0 = ctx.keys.cols[0];
    const GaggDeviceCol key1 = (ctx.keys.num_keys >= 2u) ? ctx.keys.cols[1] : GaggDeviceCol{};

    for (;;) {
        if (ht_cap > kFusedMultiAggMaxCap) return TQEX_GAGG_ERR_UNSUPPORTED;
        const uint64_t slot_soa_slots = use_inline64 ? (ht_cap + extra_slots) : ht_cap;
        const size_t slot_soa_bytes = EstimateAggSoaBytes(ctx.aggs, slot_soa_slots,
                                                          /*alloc_welford=*/false,
                                                          /*skip_distinct=*/true);
        if (static_cast<uint64_t>(slot_soa_bytes) > kFusedMultiAggMaxSoaBytes) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }
        if (tracker.budget_bytes > 0ULL &&
            !tracker.CanReserve(static_cast<uint64_t>(slot_soa_bytes) + 65536ULL)) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }

        if (use_inline64) {
            if (!d_inline_keys.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                !d_inline_rep.Alloc(static_cast<size_t>(ht_cap + extra_slots) * sizeof(uint32_t),
                                    &tracker)) {
                return TQEX_GAGG_ERR_UNSUPPORTED;
            }
        } else {
            if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                !d_k0.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
                !d_k1.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
                return TQEX_GAGG_ERR_UNSUPPORTED;
            }
        }
        if (!d_slot_soa_buf.Alloc(slot_soa_bytes, &tracker)) return TQEX_GAGG_ERR_UNSUPPORTED;
        BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
        if (!AllocAndInitAggSoa(ctx.aggs, slot_soa_slots, sba, stream, slot_soa,
                                /*alloc_welford=*/false, /*skip_distinct=*/true)) {
            return TQEX_GAGG_ERR_UNSUPPORTED;
        }

        auto *flags = d_flags_ptr;
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        const uint32_t igrid =
            std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(n)));
        uint32_t *d_rs_ptr = ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr;

        if (use_inline64) {
            if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_inline_rep.As<uint32_t>() + ht_cap, 0xFF,
                                       static_cast<size_t>(extra_slots) * sizeof(uint32_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            const uint8_t p32 = inline_pair32 ? 1u : 0u;
            const uint8_t anull = allow_null_key ? 1u : 0u;
            if (has_filt && has_ekey_or_eagg) {
                A4InsertInline64MultiAggFusedKernel<true, true><<<igrid, kBlockThreads, 0, stream>>>(
                    key0, key1, ctx.aggs, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                    max_probe, d_rs_ptr, &flags[0], &flags[2]);
            } else if (has_filt) {
                A4InsertInline64MultiAggFusedKernel<true, false><<<igrid, kBlockThreads, 0, stream>>>(
                    key0, key1, ctx.aggs, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                    max_probe, d_rs_ptr, &flags[0], &flags[2]);
            } else {
                A4InsertInline64MultiAggFusedKernel<false, true><<<igrid, kBlockThreads, 0, stream>>>(
                    key0, key1, ctx.aggs, ctx.d_inline_exprs, p32, anull, d_act_rows, n,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                    max_probe, d_rs_ptr, &flags[0], &flags[2]);
            }
            A4CountOccupiedInline64ExtraKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                 kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, extra_slots,
                &flags[1]);
        } else {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            if (has_filt && has_ekey_or_eagg) {
                A4InsertInline128MultiAggFusedKernel<true, true>
                    <<<igrid, kBlockThreads, 0, stream>>>(
                        key0, key1, ctx.aggs, ctx.d_inline_exprs, d_act_rows, n,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        slot_soa, ht_cap - 1ULL, max_probe, d_rs_ptr, &flags[0], &flags[2]);
            } else if (has_filt) {
                A4InsertInline128MultiAggFusedKernel<true, false>
                    <<<igrid, kBlockThreads, 0, stream>>>(
                        key0, key1, ctx.aggs, ctx.d_inline_exprs, d_act_rows, n,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        slot_soa, ht_cap - 1ULL, max_probe, d_rs_ptr, &flags[0], &flags[2]);
            } else {
                A4InsertInline128MultiAggFusedKernel<false, true>
                    <<<igrid, kBlockThreads, 0, stream>>>(
                        key0, key1, ctx.aggs, ctx.d_inline_exprs, d_act_rows, n,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        slot_soa, ht_cap - 1ULL, max_probe, d_rs_ptr, &flags[0], &flags[2]);
            }
            A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                         kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        }

        uint32_t h_f[3] = {0u, 0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        ctx.pending_default_stream_work = false;
        if (h_f[2] != 0u) {
            if (ctx.d_external_overflow_flag != nullptr) {
                const uint32_t one = 1u;
                (void)StageH2DAsync(ctx.d_external_overflow_flag, &one, sizeof(uint32_t), stream);
            }
            return TQEX_GAGG_ERR_OVERFLOW;
        }
        if (h_f[0] != 0u) {
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_slot_soa_buf.Reset();
            const uint64_t grow_shift =
                (ht_cap * 4ULL <= kFusedMultiAggMaxCap && ht_cap < n) ? 2u : 1u;
            ht_cap <<= grow_shift;
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A4_GLOBAL_HASH, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows;
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_slot_gid;
    StreamSyncGuard stream_guard;
    auto *flags = d_flags_ptr;
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    stream_guard.Arm(stream);

    if (ctx.has_any_distinct) {
        const size_t slot_gid_count =
            static_cast<size_t>(use_inline64 ? (ht_cap + extra_slots) : ht_cap);
        if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
    }
    uint32_t *d_sg_ptr = ctx.has_any_distinct ? d_slot_gid.As<uint32_t>() : nullptr;
    if (use_inline64) {
        A4CompactInline64MultiAggExtraKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                               kBlockThreads, 0, stream>>>(
            ctx.aggs, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
            extra_slots, d_sg_ptr, d_rep_rows.As<uint32_t>(), soa, &flags[1]);
    } else {
        A4CompactSlotsMultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                       kBlockThreads, 0, stream>>>(
            ctx.aggs, d_entries.As<uint64_t>(), slot_soa, ht_cap, d_sg_ptr,
            d_rep_rows.As<uint32_t>(), soa, &flags[1]);
    }
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_distinct) {
        const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(n));
        MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n, d_row_slots.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ctx.aggs.aggs[a], nullptr, d_act_rows,
                d_row_slots.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr,
                                                /*use_welford_soa=*/false, result, tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    stream_guard.Disarm();
    result->executed_variant = TQEX_GAGG_VARIANT_A4_GLOBAL_HASH;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// A2 -> A4 Zero-Rescan Mid-Scan Spill Merger
// ---------------------------------------------------------------------------

int32_t RunA4FromSpill(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                       TqexGroupAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker, const SpillHandoff &handoff,
                       hipStream_t stream, uint8_t *h_meta) {
    (void)device_id;
    const uint64_t n = ctx.active_row_count;
    // Collect ONLY unclaimed tile rows (rows in tiles with tile_done == 0; NEVER rescans SMEM rows!).
    DeviceBuf d_unclaimed_rows;
    DeviceBuf d_unclaimed_cnt;
    if (!d_unclaimed_rows.Alloc(static_cast<size_t>(std::max<uint64_t>(1ULL, n)) * sizeof(uint32_t),
                                &tracker) ||
        !d_unclaimed_cnt.Alloc(sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_unclaimed_cnt.ptr, 0, sizeof(uint32_t), stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    SpillCollectUnclaimedRowsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0,
                                      stream>>>(
        ctx.aggs.global_filter, ctx.d_active_rows, n, handoff.d_tile_done, handoff.tile_rows,
        d_unclaimed_rows.As<uint32_t>(), d_unclaimed_cnt.As<uint32_t>());
    uint32_t num_unclaimed = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(h_meta, d_unclaimed_cnt.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&num_unclaimed, h_meta, sizeof(uint32_t));
    d_unclaimed_cnt.Reset();

    // Concatenate overflow_rows + unclaimed_rows into a single remaining-rows vector (zero SMEM rows!).
    const uint64_t num_rem = handoff.num_overflow_rows + static_cast<uint64_t>(num_unclaimed);
    DeviceBuf d_rem_rows;
    if (num_rem > 0ULL) {
        if (!d_rem_rows.Alloc(static_cast<size_t>(num_rem) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (handoff.num_overflow_rows > 0ULL) {
            if (HipFail(hipMemcpyAsync(d_rem_rows.ptr, handoff.d_overflow_rows,
                                       static_cast<size_t>(handoff.num_overflow_rows) *
                                           sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (num_unclaimed > 0u) {
            if (HipFail(hipMemcpyAsync(d_rem_rows.As<uint32_t>() + handoff.num_overflow_rows,
                                       d_unclaimed_rows.ptr,
                                       static_cast<size_t>(num_unclaimed) * sizeof(uint32_t),
                                       hipMemcpyDeviceToDevice, stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
        }
    }
    if (tracker.budget_bytes > 0ULL) {
        if (!SyncAndReset(stream, d_unclaimed_rows)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    const uint64_t total_probes = handoff.num_flushed + num_rem;
    if (total_probes == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A2_SMEM_SPILL, result);
    }

    const uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, total_probes)
                                : std::min<uint64_t>(total_probes, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));

    DeviceBuf d_flushed_slots;
    DeviceBuf d_rem_slots;
    DeviceBuf d_flags;
    if ((handoff.num_flushed > 0ULL &&
         !d_flushed_slots.Alloc(static_cast<size_t>(handoff.num_flushed) * sizeof(uint32_t),
                                &tracker)) ||
        (num_rem > 0ULL &&
         !d_rem_slots.Alloc(static_cast<size_t>(num_rem) * sizeof(uint32_t), &tracker)) ||
        !d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_entries;
    uint32_t out_groups = 0u;
    for (;;) {
        if (!d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF, static_cast<size_t>(ht_cap) * sizeof(uint64_t),
                                   stream)) ||
            HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = std::min<uint64_t>(ht_cap, 256ULL);
        if (handoff.num_flushed > 0ULL) {
            SpillInsertFlushedKernel<<<std::max<uint32_t>(1u, GridBlocksFor(handoff.num_flushed)),
                                       kBlockThreads, 0, stream>>>(
                ctx.keys, handoff.d_flushed_keys, handoff.num_flushed, d_entries.As<uint64_t>(),
                ht_cap - 1ULL, max_probe, d_flushed_slots.As<uint32_t>(), &flags[0]);
        }
        if (num_rem > 0ULL) {
            const uint32_t igrid =
                std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rem)));
            A4InsertRowsKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                ctx.keys, nullptr, d_rem_rows.As<uint32_t>(), num_rem, d_entries.As<uint64_t>(),
                nullptr, ht_cap - 1ULL, max_probe, d_rem_slots.As<uint32_t>(), &flags[0]);
        }
        A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                     0, stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_f, h_meta, sizeof(h_f));
        if (h_f[0] != 0u) {
            d_entries.Reset();
            const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, total_probes * 4ULL));
            const uint64_t grow_shift = (ht_cap * 4ULL <= max_ht && ht_cap < total_probes) ? 2u : 1u;
            ht_cap <<= grow_shift;
            if (ht_cap > max_ht) {
                return TQEX_GAGG_ERR_OVERFLOW;
            }
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A2_SMEM_SPILL, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TQEX_GAGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_slot_gid;
    DeviceBuf d_rep_rows;
    if (!d_slot_gid.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint32_t), &tracker) ||
        !d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }
    A4CompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                           stream>>>(d_entries.As<uint64_t>(), ht_cap, d_slot_gid.As<uint32_t>(),
                                     d_rep_rows.As<uint32_t>(), &flags[1]);
    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TQEX_GAGG_ERR_DEVICE_ALLOC;
    }

    // Step 1: Merge flushed SMEM partial states (ZERO rescan of SMEM rows!).
    if (handoff.num_flushed > 0ULL) {
        SpillMergeFlushedPartialsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(handoff.num_flushed)),
                                          kBlockThreads, 0, stream>>>(
            ctx.aggs, handoff.d_flushed_aggs, d_flushed_slots.As<uint32_t>(),
            d_slot_gid.As<uint32_t>(), handoff.num_flushed, soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
    }

    // Step 2: Aggregate ONLY remaining rows (overflow + unclaimed tiles) into the same SoA!
    if (num_rem > 0ULL) {
        const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(num_rem));
        const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
        A4AggregateRowsKernel<<<agrid, kBlockThreads, 0, stream>>>(
            ctx.aggs, d_rem_rows.As<uint32_t>(), d_rem_slots.As<uint32_t>(),
            d_slot_gid.As<uint32_t>(), num_rem, out_groups, soa);
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        if (ctx.has_any_var) {
            A4VariancePass2Kernel<<<agrid, kBlockThreads, 0, stream>>>(
                ctx.aggs, d_rem_rows.As<uint32_t>(), d_rem_slots.As<uint32_t>(),
                d_slot_gid.As<uint32_t>(), num_rem, soa);
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
    }

    // Step 3: Exact parallel Welford merge of flushed SMEM variance partials + remaining rows!
    std::vector<DeviceBuf> wf_bufs;
    if (ctx.has_any_var) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (!IsVarOrStdOp(ctx.aggs.aggs[a].agg_op)) continue;
            DeviceBuf wf_dst;
            if (!wf_dst.Alloc(static_cast<size_t>(out_groups) * sizeof(WelfordState), &tracker)) {
                return TQEX_GAGG_ERR_DEVICE_ALLOC;
            }
            SpillConvertCompensatedToWelfordKernel<<<std::max<uint32_t>(1u, GridBlocksFor(out_groups)),
                                                     kBlockThreads, 0, stream>>>(
                out_groups, soa.ptrs[a], wf_dst.As<WelfordState>());
            if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

            if (handoff.num_flushed > 0ULL) {
                const size_t nf = static_cast<size_t>(handoff.num_flushed);
                DeviceBuf d_fgids;
                DeviceBuf d_fgids_s;
                DeviceBuf d_fidx;
                DeviceBuf d_fidx_s;
                DeviceBuf d_fwf;
                DeviceBuf d_ugid;
                DeviceBuf d_rwf;
                DeviceBuf d_nruns;
                size_t sort_tmp = 0u;
                size_t red_tmp = 0u;
                if (HipFail(tqex_tcr_prim::RadixSortPairs(
                        nullptr, sort_tmp, static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), nf, false, nullptr)) ||
                    HipFail(tqex_tcr_prim::ReduceByKey(
                        nullptr, red_tmp, static_cast<const uint32_t *>(nullptr),
                        static_cast<uint32_t *>(nullptr), static_cast<const WelfordState *>(nullptr),
                        static_cast<WelfordState *>(nullptr), static_cast<uint32_t *>(nullptr),
                        WelfordMergeOp{}, nf, nullptr))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                DeviceBuf d_tmp;
                const size_t tmp_sz = std::max<size_t>(kScratchAlign, std::max(sort_tmp, red_tmp));
                if (!d_fgids.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fgids_s.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fidx.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fidx_s.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_fwf.Alloc(nf * sizeof(WelfordState), &tracker) ||
                    !d_ugid.Alloc(nf * sizeof(uint32_t), &tracker) ||
                    !d_rwf.Alloc(nf * sizeof(WelfordState), &tracker) ||
                    !d_nruns.Alloc(sizeof(uint32_t), &tracker) ||
                    !d_tmp.Alloc(tmp_sz, &tracker)) {
                    return TQEX_GAGG_ERR_DEVICE_ALLOC;
                }
                const uint32_t fgrid = std::max<uint32_t>(1u, GridBlocksFor(nf));
                SpillExtractFlushedWelfordKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    handoff.d_flushed_aggs, d_flushed_slots.As<uint32_t>(),
                    d_slot_gid.As<uint32_t>(), nf, ctx.aggs.num_aggs, a, d_fgids.As<uint32_t>(),
                    d_fidx.As<uint32_t>());
                size_t st = d_tmp.bytes;
                if (HipFail(tqex_tcr_prim::RadixSortPairs(
                        d_tmp.ptr, st, d_fgids.As<uint32_t>(), d_fgids_s.As<uint32_t>(),
                        d_fidx.As<uint32_t>(), d_fidx_s.As<uint32_t>(), nf, false, stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                SpillGatherFlushedWelfordValsKernel<<<fgrid, kBlockThreads, 0, stream>>>(
                    handoff.d_flushed_aggs, d_fidx_s.As<uint32_t>(), nf, ctx.aggs.num_aggs, a,
                    d_fwf.As<WelfordState>());
                size_t rt = d_tmp.bytes;
                if (HipFail(tqex_tcr_prim::ReduceByKey(
                        d_tmp.ptr, rt, d_fgids_s.As<uint32_t>(), d_ugid.As<uint32_t>(),
                        d_fwf.As<WelfordState>(), d_rwf.As<WelfordState>(), d_nruns.As<uint32_t>(),
                        WelfordMergeOp{}, nf, stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                uint32_t nruns = 0u;
                if (HipFail(hipMemcpyAsync(h_meta, d_nruns.ptr, sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    HipFail(hipStreamSynchronize(stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
                std::memcpy(&nruns, h_meta, sizeof(uint32_t));
                if (nruns > 0u) {
                    SpillMergeReducedWelfordKernel<<<std::max<uint32_t>(1u, GridBlocksFor(nruns)),
                                                     kBlockThreads, 0, stream>>>(
                        d_ugid.As<uint32_t>(), d_rwf.As<WelfordState>(), nruns,
                        wf_dst.As<WelfordState>());
                    if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            }
            soa.ptrs[a].wf = wf_dst.As<WelfordState>();
            wf_bufs.push_back(std::move(wf_dst));
        }
    }

    // Step 4: COUNT(DISTINCT) if requested (needs per-row group_ids).
    if (ctx.has_any_distinct) {
        DeviceBuf d_all_gids;
        if (!d_all_gids.Alloc(static_cast<size_t>(n) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        ProbeAllRowsToGidKernel<<<std::max<uint32_t>(1u, GridBlocksFor(n)), kBlockThreads, 0,
                                  stream>>>(
            ctx.keys, ctx.aggs.global_filter, ctx.d_active_rows, n, d_entries.As<uint64_t>(),
            ht_cap - 1ULL, d_slot_gid.As<uint32_t>(), d_all_gids.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TQEX_GAGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.d_active_rows,
                d_all_gids.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TQEX_GAGG_OK) return drc;
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, h_meta, ctx, out_groups,
                                                d_rep_rows.As<uint32_t>(), soa, nullptr,
                                                /*use_welford_soa=*/ctx.has_any_var, result,
                                                tracker);
    if (mrc != TQEX_GAGG_OK) return mrc;
    result->partitions_processed = 0u;
    return TQEX_GAGG_OK;
}

// ---------------------------------------------------------------------------
// Variant A5: Bounded-VRAM Streaming Tile Radix-Partitioned GroupBy
// ---------------------------------------------------------------------------

int32_t RunA5RadixPartitioned(const GaggResolvedContext &ctx, const TqexGroupAggPlanDesc *plan,
                              TqexGroupAggResultDesc *result, int32_t device_id,
                              ScratchBudgetTracker &tracker) {
    if (ctx.active_row_count > 0ULL && !ctx.has_any_distinct) {
        bool l2_handled = false;
        const int32_t l2_rc = TryRunL2RadixGroupBy(ctx, plan, result, device_id, tracker,
                                                   plan->ndv_hint, l2_handled);
        if (l2_rc != TQEX_GAGG_OK || l2_handled) return l2_rc;
    }

    DefaultStreamFence fence;
    auto sc = tqex_arena_pool::ArenaPool().Acquire(tqex_arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 8192u, device_id)) return TQEX_GAGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED, result);
    }

    uint8_t *h_meta = sc.h_meta();

    const uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    uint64_t eff_budget = plan->vram_budget_bytes;
    if (eff_budget == 0ULL) {
        const uint64_t total_b = tqex_hw::GetGpuDeviceProfile(device_id).total_vram_bytes;
        if (total_b > 0ULL) {
            eff_budget = std::max<uint64_t>(256ULL << 20, total_b / 8ULL);
        } else {
            eff_budget = 256ULL << 20;
        }
    }

    // Choose partition_bits (6..10 -> 64..1024 partitions) so each partition fits L2 & VRAM budget.
    uint32_t pbits = plan->partition_bits;
    if (pbits == 0u) {
        if (n <= 500000ULL) pbits = 6u;
        else if (n <= 2000000ULL) pbits = 7u;
        else pbits = 8u;
        while (pbits < 10u) {
            const uint64_t est_np = (n + (1ULL << pbits) - 1ULL) >> pbits;
            const uint64_t est_part_bytes =
                est_np * 12ULL + NextPow2(std::max<uint64_t>(64ULL, est_np * 2ULL)) * 12ULL +
                EstimateAggSoaBytes(ctx.aggs, est_np, false) + 65536ULL;
            if (est_part_bytes * 2ULL <= eff_budget && est_part_bytes <= (4ULL << 20)) break;
            ++pbits;
        }
    } else {
        pbits = std::max<uint32_t>(2u, std::min<uint32_t>(10u, pbits));
    }
    const uint32_t num_parts = 1u << pbits;

    // Phase 1: Pure-GPU global histogram + exclusive scan + contiguous VRAM scatter (zero CPU
    // tile/partition D2H/H2D round-trips whenever partitioned row IDs fit inside budget/2).
    std::vector<uint32_t> h_part_offsets(num_parts + 1u, 0u);
    DeviceBuf d_all_part_rows;
    bool pure_gpu_mode = false;
    {
        DeviceBuf d_counts;
        DeviceBuf d_offsets;
        DeviceBuf d_cursors;
        if (!d_counts.Alloc(static_cast<size_t>(num_parts) * sizeof(uint32_t), &tracker) ||
            !d_offsets.Alloc(static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t), &tracker) ||
            !d_cursors.Alloc(static_cast<size_t>(num_parts) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        if (HipFail(hipMemsetAsync(d_counts.ptr, 0,
                                   static_cast<size_t>(num_parts) * sizeof(uint32_t), stream))) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_row_part;
        const size_t rp_bytes = AlignUp(static_cast<size_t>(n) * sizeof(uint16_t));
        if (static_cast<uint64_t>(rp_bytes) <= eff_budget / 8ULL && tracker.CanReserve(rp_bytes)) {
            (void)d_row_part.Alloc(static_cast<size_t>(n) * sizeof(uint16_t), &tracker);
        }

        const uint32_t ngrid = std::max<uint32_t>(1u, GridBlocksFor(n));
        A5GlobalHistogramKernel<<<ngrid, kBlockThreads, 0, stream>>>(
            ctx.keys, ctx.aggs.global_filter, d_act_rows, n, 0u, num_parts,
            d_row_part.ptr ? d_row_part.As<uint16_t>() : nullptr, d_counts.As<uint32_t>());
        A5SmallExclusiveSumKernel<<<1u, 1u, 0, stream>>>(
            d_counts.As<uint32_t>(), num_parts, d_offsets.As<uint32_t>(), d_cursors.As<uint32_t>());
        const size_t part_off_bytes = static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, d_offsets.ptr, part_off_bytes,
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_part_offsets.data(), h_meta, part_off_bytes);
        ctx.pending_default_stream_work = false;

        const uint32_t total_passing = h_part_offsets[num_parts];
        if (total_passing == 0u) {
            return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED, result);
        }

        const uint64_t part_rows_bytes =
            static_cast<uint64_t>(AlignUp(static_cast<size_t>(total_passing) * sizeof(uint32_t)));
        if (part_rows_bytes <= eff_budget / 2ULL &&
            tracker.CanReserve(part_rows_bytes + 65536ULL) &&
            d_all_part_rows.Alloc(static_cast<size_t>(total_passing) * sizeof(uint32_t), &tracker)) {
            A5GlobalScatterKernel<<<ngrid, kBlockThreads, 0, stream>>>(
                ctx.keys, ctx.aggs.global_filter, d_act_rows, n, 0u, num_parts - 1u,
                d_row_part.ptr ? d_row_part.As<uint16_t>() : nullptr, d_cursors.As<uint32_t>(),
                d_all_part_rows.As<uint32_t>());
            if (HipFail(hipGetLastError()) || !SyncStream(stream)) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            pure_gpu_mode = true;
        }
    } // Temporary histogram/cursor/row_part buffers released immediately here.

    uint64_t total_out_groups = 0ULL;
    uint32_t partitions_processed = 0u;

    if (pure_gpu_mode) {
        // Pure-GPU Phase 2: reduce contiguous VRAM partitions directly with zero CPU round-trips.
        DeviceBuf d_agg_any_null;
        if (!d_agg_any_null.Alloc(static_cast<size_t>(ctx.aggs.num_aggs) * sizeof(uint32_t),
                                  &tracker) ||
            HipFail(hipMemsetAsync(d_agg_any_null.ptr, 0,
                                   static_cast<size_t>(ctx.aggs.num_aggs) * sizeof(uint32_t),
                                   stream))) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        const uint64_t cap_words = NumBitmaskWords(result->capacity_groups);
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (IsVarcharMinMaxAgg(ad)) continue;
            if (result->out_agg_cols[a].valid_bits != nullptr && cap_words > 0ULL) {
                if (HipFail(hipMemsetAsync(result->out_agg_cols[a].valid_bits, 0,
                                           static_cast<size_t>(cap_words) * sizeof(uint64_t),
                                           stream))) {
                    return TQEX_GAGG_ERR_KERNEL_LAUNCH;
                }
            }
        }

        DeviceBuf d_owned_rep_rows;
        uint32_t *d_rep_gpu = result->d_rep_row_ids_out;
        std::vector<uint32_t> h_all_rep_rows;
        if (result->out_key_cols != nullptr && d_rep_gpu == nullptr && result->capacity_groups > 0ULL) {
            const uint64_t rep_bytes =
                static_cast<uint64_t>(AlignUp(static_cast<size_t>(result->capacity_groups) * sizeof(uint32_t)));
            if (rep_bytes <= eff_budget / 8ULL && tracker.CanReserve(rep_bytes) &&
                d_owned_rep_rows.Alloc(static_cast<size_t>(result->capacity_groups) * sizeof(uint32_t),
                                       &tracker)) {
                d_rep_gpu = d_owned_rep_rows.As<uint32_t>();
            }
        }

        std::vector<DeviceBuf> d_owned_vbest(ctx.aggs.num_aggs);
        std::vector<uint32_t *> d_vbest_ptrs(ctx.aggs.num_aggs, nullptr);
        std::vector<std::vector<uint32_t>> h_varchar_best(ctx.aggs.num_aggs);
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (!IsVarcharMinMaxAgg(ctx.aggs.aggs[a])) {
                continue;
            }
            if (result->capacity_groups > 0ULL) {
                const uint64_t vb_bytes = static_cast<uint64_t>(
                    AlignUp(static_cast<size_t>(result->capacity_groups) * sizeof(uint32_t)));
                if (vb_bytes <= eff_budget / 16ULL && tracker.CanReserve(vb_bytes) &&
                    d_owned_vbest[a].Alloc(
                        static_cast<size_t>(result->capacity_groups) * sizeof(uint32_t), &tracker)) {
                    d_vbest_ptrs[a] = d_owned_vbest[a].As<uint32_t>();
                }
            }
        }

        for (uint32_t p = 0u; p < num_parts; ++p) {
            const uint32_t b = h_part_offsets[p];
            const uint32_t e = h_part_offsets[p + 1u];
            if (e <= b) continue;
            const uint64_t np = static_cast<uint64_t>(e - b);
            const uint32_t *d_prows = d_all_part_rows.As<uint32_t>() + b;

            const uint64_t est_need =
                np * 12ULL + NextPow2(std::max<uint64_t>(64ULL, np * 2ULL)) * 12ULL +
                EstimateAggSoaBytes(ctx.aggs, np, false) + 65536ULL;
            if (plan->vram_budget_bytes > 0ULL && est_need > (eff_budget * 3ULL) / 4ULL &&
                pbits + 4u <= 60u &&
                tracker.CanReserve(static_cast<uint64_t>(AlignUp(static_cast<size_t>(np) * sizeof(uint32_t))) +
                                   4096ULL)) {
                DeviceBuf d_sub_rows;
                std::vector<uint32_t> h_sub_off;
                const int32_t src = SubPartitionGpuOnDevice(
                    stream, h_meta, ctx, d_prows, np, pbits, 4u, d_sub_rows, h_sub_off, tracker);
                if (src != TQEX_GAGG_OK) return src;
                for (uint32_t sp = 0u; sp < 16u; ++sp) {
                    const uint32_t sb = h_sub_off[sp];
                    const uint32_t se = h_sub_off[sp + 1u];
                    if (se <= sb) continue;
                    const int32_t rrc = ReduceOnePartitionDevice(
                        stream, h_meta, ctx, d_sub_rows.As<uint32_t>() + sb,
                        static_cast<uint64_t>(se - sb), total_out_groups, result, d_rep_gpu,
                        (result->out_key_cols != nullptr && d_rep_gpu == nullptr) ? &h_all_rep_rows
                                                                                  : nullptr,
                        d_agg_any_null.As<uint32_t>(), nullptr, d_vbest_ptrs, &h_varchar_best,
                        tracker);
                    if (rrc != TQEX_GAGG_OK) return rrc;
                    ++partitions_processed;
                }
            } else {
                const int32_t rrc = ReduceOnePartitionDevice(
                    stream, h_meta, ctx, d_prows, np, total_out_groups, result, d_rep_gpu,
                    (result->out_key_cols != nullptr && d_rep_gpu == nullptr) ? &h_all_rep_rows
                                                                              : nullptr,
                    d_agg_any_null.As<uint32_t>(), nullptr, d_vbest_ptrs, &h_varchar_best, tracker);
                if (rrc != TQEX_GAGG_OK) return rrc;
                ++partitions_processed;
            }
        }

        if (partitions_processed == 0u) {
            if (!SyncAndReset(stream, d_all_part_rows)) return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        } else {
            d_all_part_rows.Reset();
        }
        if (total_out_groups == 0ULL) {
            return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED, result);
        }

        std::vector<uint32_t> h_any_null(ctx.aggs.num_aggs, 0u);
        if (HipFail(hipMemcpyAsync(h_meta, d_agg_any_null.ptr,
                                   static_cast<size_t>(ctx.aggs.num_aggs) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TQEX_GAGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(h_any_null.data(), h_meta,
                    static_cast<size_t>(ctx.aggs.num_aggs) * sizeof(uint32_t));
        d_agg_any_null.Reset();

        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            TqexTcrColumnView *dst = &result->out_agg_cols[a];
            if (IsVarcharMinMaxAgg(ad)) {
                const int32_t vrc =
                    (d_vbest_ptrs[a] != nullptr)
                        ? GatherSingleColumnByRowIds(stream, h_meta, ad.val_col, d_vbest_ptrs[a],
                                                     total_out_groups, dst, tracker)
                        : A5StreamGatherVarchar(stream, ad.val_col, h_varchar_best[a], dst, tracker);
                if (vrc != TQEX_GAGG_OK) return vrc;
                d_owned_vbest[a].Reset();
            } else {
                dst->row_count = total_out_groups;
                dst->has_nulls = (h_any_null[a] != 0u) ? 1u : 0u;
            }
        }

        if (result->out_key_cols != nullptr) {
            for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                int32_t krc = TQEX_GAGG_OK;
                if (d_rep_gpu != nullptr) {
                    krc = GatherSingleColumnByRowIds(stream, h_meta, ctx.keys.cols[k], d_rep_gpu,
                                                     total_out_groups, &result->out_key_cols[k],
                                                     tracker);
                } else {
                    krc = (ctx.keys.cols[k].dtype == TQEX_TCR_VARCHAR)
                              ? A5StreamGatherVarchar(stream, ctx.keys.cols[k], h_all_rep_rows,
                                                      &result->out_key_cols[k], tracker)
                              : A5StreamGatherFixed(stream, ctx.keys.cols[k], h_all_rep_rows,
                                                    &result->out_key_cols[k], tracker);
                }
                if (krc != TQEX_GAGG_OK) return krc;
            }
        }

        result->out_num_groups = total_out_groups;
        result->executed_variant = TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED;
        result->spill_triggered = 0u;
        result->partitions_processed = partitions_processed;
        return TQEX_GAGG_OK;
    }

    // Ultra-tight VRAM budget fallback: tiled host-spilled buckets when N*4B > vram_budget_bytes/2.
    uint32_t tile_rows = (plan->tile_rows > 0u) ? plan->tile_rows : 32768u;
    const uint64_t max_tile_by_budget = std::max<uint64_t>(1024ULL, (eff_budget / 8ULL) / 8ULL);
    if (static_cast<uint64_t>(tile_rows) > max_tile_by_budget) {
        tile_rows = static_cast<uint32_t>(max_tile_by_budget);
    }
    if (static_cast<uint64_t>(tile_rows) > n) tile_rows = static_cast<uint32_t>(n);

    std::vector<std::vector<uint32_t>> h_buckets(num_parts);
    {
        DeviceBuf d_tile_part;
        DeviceBuf d_counts;
        DeviceBuf d_offsets;
        DeviceBuf d_cursors;
        DeviceBuf d_sorted;
        if (!d_tile_part.Alloc(static_cast<size_t>(tile_rows) * sizeof(uint16_t), &tracker) ||
            !d_counts.Alloc(static_cast<size_t>(num_parts) * sizeof(uint32_t), &tracker) ||
            !d_offsets.Alloc(static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t), &tracker) ||
            !d_cursors.Alloc(static_cast<size_t>(num_parts) * sizeof(uint32_t), &tracker) ||
            !d_sorted.Alloc(static_cast<size_t>(tile_rows) * sizeof(uint32_t), &tracker)) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        PinnedHostBuf h_off_pin;
        PinnedHostBuf h_sorted_pin;
        if (!h_off_pin.Alloc(static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t)) ||
            !h_sorted_pin.Alloc(static_cast<size_t>(tile_rows) * sizeof(uint32_t))) {
            return TQEX_GAGG_ERR_DEVICE_ALLOC;
        }
        auto *h_off = h_off_pin.As<uint32_t>();
        auto *h_sorted = h_sorted_pin.As<uint32_t>();

        for (uint64_t start = 0ULL; start < n; start += tile_rows) {
            const uint64_t m = std::min<uint64_t>(static_cast<uint64_t>(tile_rows), n - start);
            if (HipFail(hipMemsetAsync(d_counts.ptr, 0,
                                       static_cast<size_t>(num_parts) * sizeof(uint32_t), stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t grid = std::max<uint32_t>(1u, GridBlocksFor(m));
            const uint32_t *tile_src = d_act_rows ? (d_act_rows + start) : nullptr;
            A5TileHistogramKernel<<<grid, kBlockThreads, 0, stream>>>(
                ctx.keys, ctx.aggs.global_filter, tile_src, start, m, 0u, num_parts - 1u,
                d_tile_part.As<uint16_t>(), d_counts.As<uint32_t>());
            A5SmallExclusiveSumKernel<<<1u, 1u, 0, stream>>>(
                d_counts.As<uint32_t>(), num_parts, d_offsets.As<uint32_t>(),
                d_cursors.As<uint32_t>());
            A5TileScatterKernel<<<grid, kBlockThreads, 0, stream>>>(
                tile_src, start, m, d_tile_part.As<uint16_t>(), d_cursors.As<uint32_t>(),
                d_sorted.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_off, d_offsets.ptr,
                                       static_cast<size_t>(num_parts + 1u) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t passing = h_off[num_parts];
            if (passing == 0u) continue;
            if (HipFail(hipMemcpyAsync(h_sorted, d_sorted.ptr,
                                       static_cast<size_t>(passing) * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TQEX_GAGG_ERR_KERNEL_LAUNCH;
            }
            for (uint32_t p = 0u; p < num_parts; ++p) {
                const uint32_t b = h_off[p];
                const uint32_t e = h_off[p + 1u];
                if (e > b) {
                    h_buckets[p].insert(h_buckets[p].end(), h_sorted + b, h_sorted + e);
                }
            }
        }
    }

    std::vector<uint32_t> h_all_rep_rows;
    std::vector<std::vector<uint8_t>> h_agg_valid(ctx.aggs.num_aggs);
    std::vector<std::vector<uint32_t>> h_varchar_best(ctx.aggs.num_aggs);

    for (uint32_t p = 0u; p < num_parts; ++p) {
        if (h_buckets[p].empty()) continue;

        const uint64_t np = h_buckets[p].size();
        const uint64_t est_need =
            np * 12ULL + NextPow2(std::max<uint64_t>(64ULL, np * 2ULL)) * 12ULL +
            EstimateAggSoaBytes(ctx.aggs, np, false) + 65536ULL;
        if (plan->vram_budget_bytes > 0ULL && est_need > (eff_budget * 3ULL) / 4ULL &&
            pbits + 4u <= 60u) {
            std::vector<std::vector<uint32_t>> sub_buckets;
            const int32_t src = SubPartitionBucketOnDevice(stream, h_meta, ctx, h_buckets[p], pbits,
                                                           4u, tile_rows, sub_buckets, tracker);
            if (src != TQEX_GAGG_OK) return src;
            h_buckets[p].clear();
            h_buckets[p].shrink_to_fit();
            for (auto &sb : sub_buckets) {
                if (sb.empty()) continue;
                const int32_t rrc = ReduceOnePartitionHostFallback(
                    stream, h_meta, ctx, sb, total_out_groups, result, h_all_rep_rows, h_agg_valid,
                    h_varchar_best, tracker);
                if (rrc != TQEX_GAGG_OK) return rrc;
                ++partitions_processed;
            }
        } else {
            const int32_t rrc = ReduceOnePartitionHostFallback(
                stream, h_meta, ctx, h_buckets[p], total_out_groups, result, h_all_rep_rows,
                h_agg_valid, h_varchar_best, tracker);
            if (rrc != TQEX_GAGG_OK) return rrc;
            h_buckets[p].clear();
            h_buckets[p].shrink_to_fit();
            ++partitions_processed;
        }
    }

    if (total_out_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED, result);
    }

    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        TqexTcrColumnView *dst = &result->out_agg_cols[a];
        if (IsVarcharMinMaxAgg(ad)) {
            const int32_t vrc =
                A5StreamGatherVarchar(stream, ad.val_col, h_varchar_best[a], dst, tracker);
            if (vrc != TQEX_GAGG_OK) return vrc;
        } else {
            uint8_t has_nulls = 0u;
            const int32_t vrc =
                UploadPackedValidityMask(stream, h_agg_valid[a], dst->valid_bits, has_nulls);
            if (vrc != TQEX_GAGG_OK) return vrc;
            dst->row_count = total_out_groups;
            dst->has_nulls = has_nulls;
        }
    }

    if (result->out_key_cols != nullptr) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            const int32_t krc =
                (ctx.keys.cols[k].dtype == TQEX_TCR_VARCHAR)
                    ? A5StreamGatherVarchar(stream, ctx.keys.cols[k], h_all_rep_rows,
                                            &result->out_key_cols[k], tracker)
                    : A5StreamGatherFixed(stream, ctx.keys.cols[k], h_all_rep_rows,
                                          &result->out_key_cols[k], tracker);
            if (krc != TQEX_GAGG_OK) return krc;
        }
    }

    result->out_num_groups = total_out_groups;
    result->executed_variant = TQEX_GAGG_VARIANT_A5_RADIX_PARTITIONED;
    result->spill_triggered = 0u;
    result->partitions_processed = partitions_processed;
    return TQEX_GAGG_OK;
}

} // namespace tqex_gagg
