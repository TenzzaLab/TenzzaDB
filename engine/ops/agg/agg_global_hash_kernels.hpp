// SPDX-License-Identifier: Apache-2.0
// GPU device combiners, inline hash probers, and Variant A4 global hash kernels.
// Included exclusively by engine/ops/agg/agg_global_hash_a4.hip.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "ops/agg/agg_smem_preagg.hpp"
#include "ops/agg/grouped_agg_internal.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/gpu_device_profile.hpp"

namespace tenzza::agg {
namespace {

inline uint32_t A4MaxGridBlocks(const tenzza::runtime::hw::GpuDeviceProfile &prof) {
    return std::max<uint32_t>(256u, prof.multiprocessor_count * 8u);
}
inline uint64_t A4L2Bytes(const tenzza::runtime::hw::GpuDeviceProfile &prof) {
    return (prof.l2_cache_bytes > 0ULL) ? prof.l2_cache_bytes : (32ULL << 20);
}
inline uint32_t A4DynPoolWordCap(const tenzza::runtime::hw::GpuDeviceProfile &prof,
                                 uint32_t static_smem_bytes, uint32_t max_words) {
    const uint32_t smem_cap = std::min<uint32_t>(
        45056u,
        (prof.max_shared_mem_per_block > 4096u) ? (prof.max_shared_mem_per_block - 4096u)
                                                : 32768u);
    if (smem_cap <= static_smem_bytes) return 0u;
    return std::min<uint32_t>(
        max_words, (smem_cap - static_smem_bytes) / static_cast<uint32_t>(sizeof(SmemWord64)));
}

template <bool kFusedCount>
__global__ void A4InsertRowsKernel(GaggKeySet keys, const uint64_t *global_filter,
                                   const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                   uint64_t *d_entries, uint64_t *d_slot_cnt, uint64_t cap_mask,
                                   uint64_t max_probe, uint32_t *d_row_slots,
                                   uint32_t *d_need_grow,
                                   const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ GaggKeySet s_keys;
    __shared__ InlineKeyPackPlan s_kp;
    if (threadIdx.x == 0u) {
        s_keys = keys;
        BuildInlineKeyPackPlanInPlace(s_keys, s_kp);
    }
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_comb_slot, s_comb_cnt);
    } else {
        __syncthreads();
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    uint32_t prev_row = kEmptyRowId;
    uint64_t prev_h64 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    VNativeSegCursor seg_cur{};
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u ||
            (iter > 0u && (iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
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
            if (d_row_ids_or_null != nullptr && r < prev_row && KeysHaveFloatDType(s_keys)) {
                AtomicMinEntryRowU64(&d_entries[prev_slot], r);
                prev_row = r;
            }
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

// Wait-free inline 128-bit fixed-width (or ShortStrKey128 composite) hash table
// (zero KeyTuplesEqual / __noinline__, zero spin-locks, zero device-wide __threadfence):
// bit 32 of d_entries[sl] is published with AtomicStoreReleaseU64 and observed with AtomicLoadAcquireU64.
template <bool kFusedCount, bool kShortStr = false>
__global__ void A4InsertInline128Kernel(GaggKeySet keys, const uint64_t *global_filter,
                                        const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                        uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1,
                                        uint64_t *d_slot_cnt, uint64_t cap_mask,
                                        uint64_t max_probe, uint32_t *d_row_slots,
                                        uint32_t *d_need_grow,
                                        const volatile uint32_t *d_abort_flag = nullptr,
                                        ShortStrCompositePlan short_plan = {},
                                        uint32_t *d_str_overflow = nullptr) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ GaggKeySet s_keys;
    __shared__ InlineKeyPackPlan s_kp;
    __shared__ ShortStrCompositePlan s_sp;
    (void)short_plan;
    (void)d_str_overflow;
    if (threadIdx.x == 0u) {
        s_keys = keys;
        if constexpr (kShortStr) s_sp = short_plan;
        else BuildInlineKeyPackPlanInPlace(s_keys, s_kp);
    }
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_comb_slot, s_comb_cnt);
    } else {
        __syncthreads();
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const bool track_min_rep = KeysHaveFloatDType(s_keys);
    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    std::conditional_t<kShortStr, VNativeSegSlot, uint8_t> str_seg_slot{};
    (void)str_seg_slot;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if (((iter & 15u) == 0u &&
             (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u ||
              (kShortStr && *reinterpret_cast<const volatile uint32_t *>(d_str_overflow) != 0u))) ||
            (iter > 0u && (iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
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
        if constexpr (kShortStr) {
            if (!TryPackShortStrComposite128Dev(s_keys, s_sp, r, &str_seg_slot, k0, k1)) {
                atomicOr(d_str_overflow, 1u);
                aborted = true;
                break;
            }
        } else {
            LoadInlineFixed128KeyWithPlan(s_keys, s_kp, r, k0, k1);
        }
        uint32_t matched = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[prev_slot], r);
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
                        if (track_min_rep) PublishInline128ReadyPreserveMinRow(&d_entries[sl], desired_pending);
                        else AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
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
                            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[sl], r);
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        uint64_t ck0 = 0ULL;
                        uint64_t ck1 = 0ULL;
                        bool cok = true;
                        if constexpr (kShortStr) {
                            cok = TryPackShortStrComposite128Dev(s_keys, s_sp, crow, nullptr, ck0, ck1);
                        } else {
                            LoadInlineFixed128KeyWithPlan(s_keys, s_kp, crow, ck0, ck1);
                        }
                        if (cok && ck0 == k0 && ck1 == k1) {
                            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[sl], r);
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
    const AggWarpMask am = AggWarpActiveMask();
    const AggWarpMask peer = AggWarpMatchAnyU32(am, slot);
    const uint64_t sum_delta = AggWarpPeerReduceSumU64(peer, delta);
    if (!AggWarpPeerIsLeader(peer) || sum_delta == 0ULL) return;
    constexpr uint32_t kReps = kAggCombMaxWaveReps;
    constexpr uint32_t kSubSlots = kA4CountCombSlots / kReps;
    const uint32_t sub_base = AggCombSubRepId(kReps) * kSubSlots;
    uint32_t off = (slot ^ (slot >> 5u)) & (kSubSlots - 1u);
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t cs = sub_base + off;
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
        if (cur == slot) {
            AtomicAddU64(&s_cnt[cs], sum_delta);
            return;
        }
        if (cur == kEmptyRowId) {
            const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
            if (prev == kEmptyRowId || prev == slot) {
                AtomicAddU64(&s_cnt[cs], sum_delta);
                return;
            }
        }
        off = (off + 1u) & (kSubSlots - 1u);
    }
    AtomicAddU64(&d_slot_cnt[slot], sum_delta);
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

__device__ __forceinline__ uint32_t A4ProbeInline64Slot(
    uint64_t *d_inline_keys, uint32_t *d_inline_rep, uint64_t cap, uint64_t cap_mask,
    uint64_t max_probe, uint64_t key, bool key_is_null, uint32_t r, bool track_min_rep,
    uint32_t *d_need_grow) {
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    if (key_is_null) {
        const uint32_t null_slot = sentinel_slot + 1u;
        if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[null_slot], r);
        else if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[null_slot]) == kEmptyRowId) {
            (void)atomicCAS(&d_inline_rep[null_slot], kEmptyRowId, r);
        }
        return null_slot;
    }
    if (key == kEmptyInlineKey) {
        if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sentinel_slot], r);
        else if (*reinterpret_cast<const volatile uint32_t *>(&d_inline_rep[sentinel_slot]) == kEmptyRowId) {
            (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
        }
        return sentinel_slot;
    }
    uint64_t sl = SplitMix64(key) & cap_mask;
    for (uint64_t step = 0ULL; step < max_probe; ++step) {
        const uint64_t cur = d_inline_keys[sl];
        if (cur == key) {
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
            return static_cast<uint32_t>(sl);
        }
        if (cur == kEmptyInlineKey) {
            const uint64_t prev = AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
            if (prev == kEmptyInlineKey) {
                if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                else d_inline_rep[sl] = r;
                return static_cast<uint32_t>(sl);
            }
            if (prev == key) {
                if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                return static_cast<uint32_t>(sl);
            }
        }
        sl = (sl + 1ULL) & cap_mask;
    }
    atomicOr(d_need_grow, 1u);
    return kEmptyRowId;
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
                                       uint8_t allow_null_key = 0u,
                                       const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kA4CountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kA4CountCombSlots : 1u];
    __shared__ std::conditional_t<kPair32, GaggKeySet, uint32_t> s_keys;
    __shared__ std::conditional_t<kPair32, InlineKeyPackPlan, uint32_t> s_kp;
    if constexpr (kPair32) {
        if (threadIdx.x == 0u) {
            s_keys = keys;
            BuildInlineKeyPackPlanInPlace(s_keys, s_kp);
        }
    }
    if constexpr (kFusedCount) {
        A4CountCombInit256(s_comb_slot, s_comb_cnt);
    } else if constexpr (kPair32) {
        __syncthreads();
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const bool track_min_rep = KeysHaveFloatDType(keys);
    bool has_prev = false;
    bool prev_is_null = false;
    uint64_t prev_key = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if (((iter & 15u) == 0u &&
             *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) ||
            (iter > 0u && (iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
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
        uint64_t key = 0ULL;
        if (!key_is_null) {
            if constexpr (kPair32) {
                key = LoadInlineFixed64KeyWithPlan(s_keys, s_kp, r);
            } else {
                key = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
            }
        }
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[prev_slot], r);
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
            matched = A4ProbeInline64Slot(d_inline_keys, d_inline_rep, cap, cap_mask, max_probe,
                                          key, key_is_null, r, track_min_rep, d_need_grow);
            if (matched == kEmptyRowId) {
                aborted = true;
                break;
            }
            has_prev = true;
            prev_is_null = key_is_null;
            prev_key = key_is_null ? 0ULL : key;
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
__launch_bounds__(256, 2)
__global__ void A4InsertInline64MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_row_ids_or_null, uint64_t num_rows,
    uint64_t *d_inline_keys, uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap,
    uint64_t max_probe, uint32_t comb_pool_words, uint32_t *d_row_slots_or_null,
    uint32_t *d_need_grow, uint8_t allow_null_key = 0u,
    const volatile uint32_t *d_abort_flag = nullptr) {
    extern __shared__ SmemWord64 s_comb_pool[];
    __shared__ uint32_t s_comb_slot[kCombSlots];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ uint8_t s_agg_mode[TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ GaggAggSet s_aggs;
    __shared__ AggSoaSet s_slot_soa;
    __shared__ std::conditional_t<kPair32, GaggKeySet, uint32_t> s_keys;
    __shared__ std::conditional_t<kPair32, InlineKeyPackPlan, uint32_t> s_kp;
    constexpr uint8_t kMaxCoal = kValXform ? 1u : 2u;
    if (threadIdx.x == 0u) {
        s_aggs = aggs;
        s_slot_soa = slot_soa;
        if constexpr (kPair32) {
            s_keys = keys;
            BuildInlineKeyPackPlanInPlace(s_keys, s_kp);
        }
        s_rp = MakeRegCoalPlan(s_aggs, kMaxCoal);
    }
    __syncthreads();
    const bool narrow_rows_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(s_aggs);
    const bool comb_on =
        (LocalMultiCombSetupDyn<kCombSlots>(s_aggs, narrow_rows_ok, first_cstar, s_comb_slot,
                                            s_comb_pool, comb_pool_words, s_agg_off, s_agg_mode) !=
         0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const bool track_min_rep = KeysHaveFloatDType(keys);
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
        if (((iter & 15u) == 0u &&
             *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) ||
            (iter > 0u && (iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (s_aggs.global_filter != nullptr && !RowIsValid(s_aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        const bool key_is_null =
            (allow_null_key != 0u && !kPair32 && !ColRowValidFixed(keys.cols[0], r));
        uint64_t key = 0ULL;
        if (!key_is_null) {
            if constexpr (kPair32) {
                key = LoadInlineFixed64KeyWithPlan(s_keys, s_kp, r);
            } else {
                key = EncodeTotalOrderKey64Fixed(keys.cols[0], r);
            }
        }
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            matched = prev_slot;
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[matched], r);
        } else {
            if (has_prev) {
                if constexpr (kMaxCoal >= 2u) {
                    LocalMultiCombFlushReg<kCombSlots>(
                        s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                        comb_on, prev_slot, prev_cstar_run, s0, s1);
                } else {
                    LocalMultiCombFlushRegSingle<kCombSlots>(
                        s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                        comb_on, prev_slot, prev_cstar_run, s0);
                }
            }
            matched = A4ProbeInline64Slot(d_inline_keys, d_inline_rep, cap, cap_mask, max_probe,
                                          key, key_is_null, r, track_min_rep, d_need_grow);
            if (matched == kEmptyRowId) {
                aborted = true;
                break;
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
            RegCoalAccumSlot<kValXform ? 1 : 0>(s_aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if constexpr (kMaxCoal >= 2u) {
            if (rp.num_coal >= 2u) {
                RegCoalAccumSlot<0>(s_aggs.aggs[rp.coal_idx[1]], s1, r, &vlen_seg_hint);
            }
        }
        if (rp.direct_mask != 0u) {
            LocalMultiCombAccumDirectMask<kValXform ? 1 : 0, kCombSlots>(
                s_aggs, s_slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                comb_on, matched, r, &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        if constexpr (kMaxCoal >= 2u) {
            LocalMultiCombFlushReg<kCombSlots>(
                s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode, comb_on,
                prev_slot, prev_cstar_run, s0, s1);
        } else {
            LocalMultiCombFlushRegSingle<kCombSlots>(
                s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode, comb_on,
                prev_slot, prev_cstar_run, s0);
        }
    }
    LocalMultiCombFlushToSoa<kCombSlots>(s_aggs, s_slot_soa, first_cstar, s_comb_slot, s_comb_pool,
                                         s_agg_off, s_agg_mode, comb_on, d_need_grow);
}

// Single-pass fused Insert + Multi-Agg variant supporting MIN/MAX(VARCHAR) alongside fixed aggs.
__launch_bounds__(256)
__global__ void A4InsertInline64MultiAggVarcharKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_row_ids_or_null, uint64_t num_rows,
    uint64_t *d_inline_keys, uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap,
    uint64_t max_probe, uint32_t *d_row_slots_or_null, uint32_t *d_need_grow, uint8_t is_pair32,
    uint8_t allow_null_key = 0u, const volatile uint32_t *d_abort_flag = nullptr) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ GaggKeySet s_keys;
    __shared__ GaggAggSet s_aggs;
    __shared__ AggSoaSet s_slot_soa;
    __shared__ InlineKeyPackPlan s_kp;
    if (threadIdx.x == 0u) {
        s_keys = keys;
        s_aggs = aggs;
        s_slot_soa = slot_soa;
        BuildInlineKeyPackPlanInPlace(s_keys, s_kp);
        s_rp = MakeRegCoalPlan(s_aggs, 1u);
    }
    __syncthreads();
    const bool comb_on = (FusedMultiCombSetup(s_aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;
    VNativePrefCursor vn_pref_cur{};

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const bool track_min_rep = KeysHaveFloatDType(s_keys);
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
        if (((iter & 15u) == 0u &&
             *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) ||
            (iter > 0u && (iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (s_aggs.global_filter != nullptr && !RowIsValid(s_aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        const bool key_is_null =
            (allow_null_key != 0u && is_pair32 == 0u && !ColRowValidFixed(s_keys.cols[0], r));
        const uint64_t key =
            key_is_null ? 0ULL
                        : (is_pair32 != 0u ? LoadInlineFixed64KeyWithPlan(s_keys, s_kp, r)
                                           : EncodeTotalOrderKey64Fixed(s_keys.cols[0], r));
        uint32_t matched = kEmptyRowId;
        if (has_prev && key_is_null == prev_is_null && (key_is_null || key == prev_key)) {
            matched = prev_slot;
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[matched], r);
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool,
                                             s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
            }
            matched = A4ProbeInline64Slot(d_inline_keys, d_inline_rep, cap, cap_mask, max_probe,
                                          key, key_is_null, r, track_min_rep, d_need_grow);
            if (matched == kEmptyRowId) {
                aborted = true;
                break;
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
            AccumulateVarcharMmWithCursor(s_aggs, s_slot_soa, rp.first_vn_mm_agg, matched, r,
                                          vn_pref_cur);
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<1>(s_aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask<1>(s_aggs, s_slot_soa, rp.direct_mask, s_comb_slot,
                                             s_comb_pool, s_agg_off, comb_on, matched, r,
                                             &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle(s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off,
                                     comb_on, prev_slot, prev_cstar_run, s0);
    }
    FusedMultiCombFlushToSoa(s_aggs, s_slot_soa, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                             d_need_grow);
}

// Single-pass fused Insert + Multi-Agg kernel for wait-free inline 128-bit (or ShortStrKey128) keys.
template <bool kValXform = false, uint32_t kCombSlots = 256u, bool kShortStr = false>
__launch_bounds__(256, 2)
__global__ void A4InsertInline128MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_row_ids_or_null, uint64_t num_rows,
    uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1, AggSoaSet slot_soa, uint64_t cap_mask,
    uint64_t max_probe, uint32_t comb_pool_words, uint32_t *d_row_slots_or_null,
    uint32_t *d_need_grow, const volatile uint32_t *d_abort_flag = nullptr,
    ShortStrCompositePlan short_plan = {}, uint32_t *d_str_overflow = nullptr) {
    extern __shared__ SmemWord64 s_comb_pool[];
    __shared__ uint32_t s_comb_slot[kCombSlots];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ GaggKeySet s_keys;
    __shared__ GaggAggSet s_aggs;
    __shared__ AggSoaSet s_slot_soa;
    __shared__ InlineKeyPackPlan s_kp;
    __shared__ ShortStrCompositePlan s_sp;
    __shared__ uint32_t s_stop;
    (void)short_plan;
    (void)d_str_overflow;
    (void)s_stop;
    if (threadIdx.x == 0u) {
        s_keys = keys;
        s_aggs = aggs;
        s_slot_soa = slot_soa;
        if constexpr (kShortStr) s_sp = short_plan;
        else BuildInlineKeyPackPlanInPlace(s_keys, s_kp);
        s_rp = MakeRegCoalPlan(s_aggs, 1u);
    }
    __syncthreads();
    const bool comb_on =
        (FusedMultiCombSetupDyn<kCombSlots>(s_aggs, s_comb_slot, s_comb_pool, comb_pool_words,
                                            s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const bool track_min_rep = KeysHaveFloatDType(s_keys);
    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    std::conditional_t<kShortStr, VNativeSegSlot, uint8_t> str_seg_slot{};
    (void)str_seg_slot;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads, ++iter) {
        if (((iter & 15u) == 0u &&
             (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u ||
              (kShortStr && *reinterpret_cast<const volatile uint32_t *>(d_str_overflow) != 0u))) ||
            (iter > 0u && (iter & 1023u) == 0u && tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (s_aggs.global_filter != nullptr && !RowIsValid(s_aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        if constexpr (kShortStr) {
            if (!TryPackShortStrComposite128Dev(s_keys, s_sp, r, &str_seg_slot, k0, k1)) {
                atomicOr(d_str_overflow, 1u);
                aborted = true;
                break;
            }
        } else {
            LoadInlineFixed128KeyWithPlan(s_keys, s_kp, r, k0, k1);
        }
        uint32_t matched = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            matched = prev_slot;
            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[matched], r);
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle<kCombSlots>(s_aggs, s_slot_soa, rp, s_comb_slot,
                                                         s_comb_pool, s_agg_off, comb_on, prev_slot,
                                                         prev_cstar_run, s0);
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
                        if (track_min_rep) PublishInline128ReadyPreserveMinRow(&d_entries[sl], desired_pending);
                        else AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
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
                            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[sl], r);
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    } else {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        uint64_t ck0 = 0ULL;
                        uint64_t ck1 = 0ULL;
                        bool cok = true;
                        if constexpr (kShortStr) {
                            cok = TryPackShortStrComposite128Dev(s_keys, s_sp, crow, nullptr, ck0, ck1);
                        } else {
                            LoadInlineFixed128KeyWithPlan(s_keys, s_kp, crow, ck0, ck1);
                        }
                        if (cok && ck0 == k0 && ck1 == k1) {
                            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[sl], r);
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
            RegCoalAccumSlot<kValXform ? 1 : 0>(s_aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask<kValXform ? 1 : 0, kCombSlots>(
                s_aggs, s_slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool, s_agg_off, comb_on,
                matched, r, &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        FusedMultiCombFlushRegSingle<kCombSlots>(s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool,
                                                 s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
    }
    if constexpr (kShortStr) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            s_stop = *reinterpret_cast<const volatile uint32_t *>(d_str_overflow);
        }
        __syncthreads();
        if (s_stop != 0u) return;
    }
    FusedMultiCombFlushToSoa<kCombSlots>(s_aggs, s_slot_soa, s_comb_slot, s_comb_pool, s_agg_off,
                                         comb_on, d_need_grow);
}

// Single-pass fused Insert + Multi-Agg kernel for generic/VARCHAR keys with lock-free 256-slot
// SMEM (hash64 -> global_slot) read-through cache + narrow64/f64 SMEM accumulator combiner.
template <bool kValXform = false, bool kHasVarcharMm = false, uint32_t kCombSlots = 128u>
__launch_bounds__(256, 2)
__global__ void A4InsertFusedMultiAggGenericKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_row_ids_or_null, uint64_t num_rows,
    uint64_t *d_entries, AggSoaSet slot_soa, uint64_t cap_mask, uint64_t max_probe,
    uint32_t comb_pool_words, uint32_t *d_row_slots_or_null, uint32_t *d_need_grow,
    const volatile uint32_t *d_abort_flag = nullptr) {
    constexpr uint32_t kCacheSlots = 256u;
    constexpr uint32_t kCacheMask = kCacheSlots - 1u;
    extern __shared__ SmemWord64 s_comb_pool[];
    __shared__ uint64_t s_cache_meta[kCacheSlots];
    __shared__ uint32_t s_cache_gslot[kCacheSlots];
    __shared__ uint32_t s_comb_slot[kCombSlots];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ uint8_t s_agg_mode[TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ GaggKeySet s_keys;
    __shared__ GaggAggSet s_aggs;
    __shared__ AggSoaSet s_slot_soa;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_keys = keys;
        s_aggs = aggs;
        s_slot_soa = slot_soa;
        s_rp = MakeRegCoalPlan(s_aggs, 1u);
    }
    for (uint32_t c = tid; c < kCacheSlots; c += kBlockThreads) {
        s_cache_meta[c] = kEmptyEntryU64;
        s_cache_gslot[c] = kEmptyRowId;
    }
    __syncthreads();
    const bool narrow_rows_ok = (num_rows <= kLocalMultiNarrowMaxRows);
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(s_aggs);
    const bool comb_on =
        (LocalMultiCombSetupDyn<kCombSlots>(s_aggs, narrow_rows_ok, first_cstar, s_comb_slot,
                                            s_comb_pool, comb_pool_words, s_agg_off, s_agg_mode) !=
         0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const bool track_min_rep = KeysHaveFloatDType(s_keys);
    VNativeSegCursor seg_cur{};
    std::conditional_t<kHasVarcharMm, VNativePrefCursor, uint8_t> vn_pref_cur{};
    (void)vn_pref_cur;
    uint32_t prev_row = kEmptyRowId;
    uint64_t prev_h64 = 0ULL;
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads, ++iter) {
        if (((iter & 15u) == 0u &&
             *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) ||
            (iter > 0u && (iter & 1023u) == 0u &&
             tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
            aborted = true;
            break;
        }
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (s_aggs.global_filter != nullptr && !RowIsValid(s_aggs.global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        const uint64_t h64 = FastHashKeyWithCursor(s_keys, r, seg_cur);
        uint32_t matched = kEmptyRowId;
        if (prev_row != kEmptyRowId && h64 == prev_h64 &&
            FastKeyTuplesEqualWithCursor(s_keys, prev_row, r, seg_cur)) {
            matched = prev_slot;
            if (track_min_rep && r < prev_row) {
                AtomicMinEntryRowU64(&d_entries[matched], r);
                prev_row = r;
            }
        } else {
            if (prev_row != kEmptyRowId) {
                LocalMultiCombFlushRegSingle<kCombSlots>(s_aggs, s_slot_soa, rp, s_comb_slot,
                                                         s_comb_pool, s_agg_off, s_agg_mode,
                                                         comb_on, prev_slot, prev_cstar_run, s0);
            }
            const uint32_t tag32 = static_cast<uint32_t>(h64 >> 32u);
            const uint32_t ci = static_cast<uint32_t>(h64) & kCacheMask;
            const uint32_t cgsl = *reinterpret_cast<const volatile uint32_t *>(&s_cache_gslot[ci]);
            if (cgsl != kEmptyRowId) {
                const uint64_t cm = *reinterpret_cast<const volatile uint64_t *>(&s_cache_meta[ci]);
                if (cm != kEmptyEntryU64 && static_cast<uint32_t>(cm >> 32u) == tag32) {
                    const uint32_t crow = static_cast<uint32_t>(cm & 0xFFFFFFFFULL);
                    if (FastKeyTuplesEqualWithCursor(s_keys, crow, r, seg_cur)) {
                        matched = cgsl;
                        if (track_min_rep && r < crow) AtomicMinEntryRowU64(&d_entries[matched], r);
                    }
                }
            }
            if (matched == kEmptyRowId) {
                matched = ProbeOrInsertKeySlot(s_keys, r, h64, d_entries, cap_mask, max_probe,
                                               &seg_cur);
                if (matched == kEmptyRowId) {
                    atomicOr(d_need_grow, 1u);
                    aborted = true;
                    break;
                }
                if (cgsl == kEmptyRowId) {
                    const uint64_t desired_meta =
                        (static_cast<uint64_t>(tag32) << 32u) | static_cast<uint64_t>(r);
                    if (AtomicCasU64(&s_cache_meta[ci], kEmptyEntryU64, desired_meta) ==
                        kEmptyEntryU64) {
                        __threadfence_block();
                        (void)atomicExch(&s_cache_gslot[ci], matched);
                    }
                }
            }
            prev_row = r;
            prev_h64 = h64;
            prev_slot = matched;
        }
        if (d_row_slots_or_null != nullptr) {
            d_row_slots_or_null[i] = matched;
        }
        if constexpr (kHasVarcharMm) {
            if (rp.has_varchar_mm != 0u) {
                AccumulateVarcharMmWithCursor(s_aggs, s_slot_soa, rp.first_vn_mm_agg, matched, r,
                                              vn_pref_cur);
            }
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<kValXform ? 1 : 0>(s_aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if (rp.direct_mask != 0u) {
            LocalMultiCombAccumDirectMask<kValXform ? 1 : 0, kCombSlots>(
                s_aggs, s_slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                comb_on, matched, r, &vlen_seg_hint);
        }
    }

    if (!aborted && prev_row != kEmptyRowId) {
        LocalMultiCombFlushRegSingle<kCombSlots>(s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool,
                                                 s_agg_off, s_agg_mode, comb_on, prev_slot,
                                                 prev_cstar_run, s0);
    }
    LocalMultiCombFlushToSoa<kCombSlots>(s_aggs, s_slot_soa, first_cstar, s_comb_slot, s_comb_pool,
                                         s_agg_off, s_agg_mode, comb_on, d_need_grow);
}

// Read-only probe Variance Pass-2 kernels for generic and ShortStr128 hash tables (zero d_row_slots).
__global__ void GenericVarPass2Kernel(GaggKeySet keys, GaggAggSet aggs,
                                      const uint64_t *global_filter,
                                      const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                      const uint64_t *d_entries, uint64_t ht_cap,
                                      AggSoaSet slot_soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_var_off[TENZZA_AGG_MAX_AGGS];
    const uint32_t comb_slots =
        (ht_cap <= 4096ULL) ? SmemVar2Setup(aggs, s_gid, s_pool, s_var_off) : 0u;
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const uint64_t cap_mask = ht_cap - 1ULL;
    VNativeSegCursor seg_cur{};
    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const uint64_t h64 = FastHashKeyWithCursor(keys, r, seg_cur);
        const uint32_t sl = ProbeKeySlotReadOnly(keys, r, h64, d_entries, cap_mask);
        if (sl == kEmptyRowId) continue;
        if (comb_slots != 0u) {
            SmemVar2AccumulateRow(aggs, slot_soa, s_gid, s_pool, s_var_off, comb_slots, sl, r);
        } else {
            for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                const GaggAggDesc &ad = aggs.aggs[a];
                if (!IsVarOrStdOp(ad.agg_op)) continue;
                if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
                double xv = 0.0;
                if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                    uint32_t sh = 0xFFFFFFFFu;
                    const int64_t vl = LoadVarcharTransformedLenDevWithHint(ad.val_col, r, sh);
                    if (vl < 0LL) continue;
                    xv = static_cast<double>(vl);
                } else {
                    if (!ColRowValid(ad.val_col, r)) continue;
                    xv = LoadNumericAsDouble(ad.val_col, r);
                }
                const AggSoaPtrs &p = slot_soa.ptrs[a];
                const uint64_t cnt = p.u64_b[sl];
                if (cnt < 2ULL) continue;
                const double mean = p.f64_a[sl] / static_cast<double>(cnt);
                if (ObserveVarianceAnchor(p, sl, mean, xv)) continue;
                const double d = xv - mean;
                AtomicAddF64(&p.f64_b[sl], d * d);
                AtomicAddF64(&p.f64_c[sl], d);
            }
        }
    }
    if (comb_slots != 0u) SmemVar2FlushToSoa(aggs, slot_soa, s_gid, s_pool, s_var_off, comb_slots);
}

__global__ void ShortStr128VarPass2Kernel(GaggKeySet keys, ShortStrCompositePlan sp,
                                          GaggAggSet aggs, const uint64_t *global_filter,
                                          const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                          const uint64_t *d_entries, const uint64_t *d_k0,
                                          const uint64_t *d_k1, uint64_t ht_cap,
                                          AggSoaSet slot_soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_var_off[TENZZA_AGG_MAX_AGGS];
    const uint32_t comb_slots =
        (ht_cap <= 4096ULL) ? SmemVar2Setup(aggs, s_gid, s_pool, s_var_off) : 0u;
    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const uint64_t cap_mask = ht_cap - 1ULL;
    VNativeSegSlot str_seg_slot{};
    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        uint64_t k0 = 0ULL, k1 = 0ULL;
        if (!TryPackShortStrComposite128Dev(keys, sp, r, &str_seg_slot, k0, k1)) continue;
        uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
        h64 = CombineHash64(h64, SplitMix64(k1));
        if (h64 == 0ULL) h64 = 1ULL;
        const uint32_t tag31 = static_cast<uint32_t>(h64 >> 33u);
        uint32_t sl = kEmptyRowId;
        uint64_t pos = h64 & cap_mask;
        for (uint64_t step = 0ULL; step < ht_cap; ++step) {
            const uint64_t ent = ReadOnlyLoadU64(&d_entries[pos]);
            if (ent == kEmptyEntryU64) break;
            if (static_cast<uint32_t>(ent >> 33u) == tag31 &&
                ReadOnlyLoadU64(&d_k0[pos]) == k0 && ReadOnlyLoadU64(&d_k1[pos]) == k1) {
                sl = static_cast<uint32_t>(pos);
                break;
            }
            pos = (pos + 1ULL) & cap_mask;
        }
        if (sl == kEmptyRowId) continue;
        if (comb_slots != 0u) {
            SmemVar2AccumulateRow(aggs, slot_soa, s_gid, s_pool, s_var_off, comb_slots, sl, r);
        } else {
            for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                const GaggAggDesc &ad = aggs.aggs[a];
                if (!IsVarOrStdOp(ad.agg_op)) continue;
                if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, r)) continue;
                double xv = 0.0;
                if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                    uint32_t sh = 0xFFFFFFFFu;
                    const int64_t vl = LoadVarcharTransformedLenDevWithHint(ad.val_col, r, sh);
                    if (vl < 0LL) continue;
                    xv = static_cast<double>(vl);
                } else {
                    if (!ColRowValid(ad.val_col, r)) continue;
                    xv = LoadNumericAsDouble(ad.val_col, r);
                }
                const AggSoaPtrs &p = slot_soa.ptrs[a];
                const uint64_t cnt = p.u64_b[sl];
                if (cnt < 2ULL) continue;
                const double mean = p.f64_a[sl] / static_cast<double>(cnt);
                if (ObserveVarianceAnchor(p, sl, mean, xv)) continue;
                const double d = xv - mean;
                AtomicAddF64(&p.f64_b[sl], d * d);
                AtomicAddF64(&p.f64_c[sl], d);
            }
        }
    }
    if (comb_slots != 0u) SmemVar2FlushToSoa(aggs, slot_soa, s_gid, s_pool, s_var_off, comb_slots);
}

// Batched A5 single-pass fused Insert + Multi-Agg kernel across all 4 key modes:
//   kKeyMode == 0: generic/VARCHAR keys (with 128-slot SMEM read-through cache)
//   kKeyMode == 1: inline fixed64/pair32/vdict keys
//   kKeyMode == 2: inline fixed128 keys
//   kKeyMode == 3: ShortStrKey128 composite keys (with d_str_ovf fallback)
template <int kKeyMode, bool kValXform = false, bool kHasVarcharMm = false, uint32_t kCombSlots = 64u>
__launch_bounds__(256, 2)
__global__ void A5BatchInsertMultiAggKernel(
    GaggKeySet keys, InlineKeyPackPlan kp, ShortStrCompositePlan sp, GaggAggSet aggs,
    const uint32_t *d_batch_rows, const A5BatchPartDesc *d_parts, uint64_t *d_main,
    uint32_t *d_inline_rep, uint64_t *d_k0, uint64_t *d_k1, AggSoaSet slot_soa,
    uint32_t comb_pool_words, uint32_t *d_row_slots_or_null, uint32_t *d_part_ovf,
    uint32_t *d_str_ovf_or_null, uint64_t batch_rows,
    const volatile uint32_t *d_abort_flag = nullptr) {
    (void)kp; (void)sp; (void)d_inline_rep; (void)d_k0; (void)d_k1; (void)d_str_ovf_or_null;
    constexpr uint32_t kCacheSlots = (kKeyMode == 0) ? 128u : 1u;
    constexpr uint32_t kCacheMask = kCacheSlots - 1u;
    extern __shared__ SmemWord64 s_comb_pool[];
    __shared__ uint64_t s_cache_meta[kCacheSlots];
    __shared__ uint32_t s_cache_gslot[kCacheSlots];
    __shared__ uint32_t s_comb_slot[kCombSlots];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ uint8_t s_agg_mode[TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    __shared__ GaggKeySet s_keys;
    __shared__ GaggAggSet s_aggs;
    __shared__ AggSoaSet s_slot_soa;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        s_keys = keys;
        s_aggs = aggs;
        s_slot_soa = slot_soa;
        s_rp = MakeRegCoalPlan(s_aggs, 1u);
    }
    if constexpr (kKeyMode == 0) {
        for (uint32_t c = tid; c < kCacheSlots; c += kBlockThreads) {
            s_cache_meta[c] = kEmptyEntryU64;
            s_cache_gslot[c] = kEmptyRowId;
        }
    }
    __syncthreads();

    const uint32_t b = blockIdx.y;
    const A5BatchPartDesc pd = d_parts[b];
    const uint64_t np = static_cast<uint64_t>(pd.row_end - pd.row_begin);
    const bool narrow_rows_ok = (batch_rows <= kLocalMultiNarrowMaxRows);
    const int8_t first_cstar = LocalFindFirstUnfilteredCstar(s_aggs);
    const bool comb_on =
        (np > 0ULL) &&
        (LocalMultiCombSetupDyn<kCombSlots>(s_aggs, narrow_rows_ok, first_cstar, s_comb_slot,
                                            s_comb_pool, comb_pool_words, s_agg_off, s_agg_mode) !=
         0u);
    if (np == 0ULL) return;

    const RegCoalPlan &rp = s_rp;
    uint64_t *d_p_main = d_main + pd.ht_off;
    uint32_t *d_p_rep = (kKeyMode == 1) ? (d_inline_rep + pd.slot_off) : nullptr;
    uint64_t *d_p_k0 = (kKeyMode == 2 || kKeyMode == 3) ? (d_k0 + pd.ht_off) : nullptr;
    uint64_t *d_p_k1 = (kKeyMode == 2 || kKeyMode == 3) ? (d_k1 + pd.ht_off) : nullptr;
    uint32_t *d_p_ovf = &d_part_ovf[b];
    const uint64_t cap = pd.ht_cap, cap_mask = cap - 1ULL, max_probe = pd.max_probe;
    const uint32_t slot_base = static_cast<uint32_t>(pd.slot_off);
    const bool track_min_rep = KeysHaveFloatDType(s_keys);

    uint64_t rb = 0ULL, re = 0ULL;
    ComputeBlockRowChunk(np, rb, re);

    bool has_prev = false, aborted = false;
    uint64_t prev_k0 = 0ULL, prev_k1 = 0ULL, prev_cstar_run = 0ULL;
    uint32_t prev_row = kEmptyRowId, prev_wslot = kEmptyRowId, iter = 0u;
    RegCoalSlot s0{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    std::conditional_t<kKeyMode == 0, VNativeSegCursor, uint8_t> seg_cur{};
    std::conditional_t<kKeyMode == 3, VNativeSegSlot, uint8_t> str_seg_slot{};
    std::conditional_t<kHasVarcharMm, VNativePrefCursor, uint8_t> vn_pref_cur{};
    (void)seg_cur; (void)str_seg_slot; (void)vn_pref_cur; (void)prev_k1; (void)prev_row;

    for (uint64_t li = rb + tid; li < re; li += kBlockThreads, ++iter) {
        if (((iter & 15u) == 0u &&
             (*reinterpret_cast<const volatile uint32_t *>(d_p_ovf) != 0u ||
              (kKeyMode == 3 && *reinterpret_cast<const volatile uint32_t *>(d_str_ovf_or_null) != 0u))) ||
            (iter > 0u && (iter & 1023u) == 0u &&
             tenzza::runtime::DeviceCancelFlagTripped(d_abort_flag))) {
            aborted = true;
            break;
        }
        const uint32_t wi = pd.row_begin + static_cast<uint32_t>(li);
        const uint32_t r = d_batch_rows[wi];
        uint32_t wslot = kEmptyRowId;

        if constexpr (kKeyMode == 1) {
            const uint64_t key = LoadInlineFixed64KeyWithPlan(s_keys, kp, r);
            if (has_prev && key == prev_k0) {
                wslot = prev_wslot;
                if (track_min_rep) AtomicMinInlineRep(&d_p_rep[wslot - slot_base], r);
            } else {
                if (has_prev) {
                    LocalMultiCombFlushRegSingle<kCombSlots>(
                        s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                        comb_on, prev_wslot, prev_cstar_run, s0);
                }
                const uint32_t matched = A4ProbeInline64Slot(
                    d_p_main, d_p_rep, cap, cap_mask, max_probe, key, false, r, track_min_rep,
                    d_p_ovf);
                if (matched == kEmptyRowId) { aborted = true; break; }
                wslot = slot_base + matched;
                has_prev = true; prev_k0 = key; prev_wslot = wslot;
            }
        } else if constexpr (kKeyMode == 2 || kKeyMode == 3) {
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if constexpr (kKeyMode == 3) {
                if (!TryPackShortStrComposite128Dev(s_keys, sp, r, &str_seg_slot, k0, k1)) {
                    atomicOr(d_str_ovf_or_null, 1u);
                    atomicOr(d_p_ovf, 1u);
                    aborted = true;
                    break;
                }
            } else {
                LoadInlineFixed128KeyWithPlan(s_keys, kp, r, k0, k1);
            }
            if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
                wslot = prev_wslot;
                if (track_min_rep) AtomicMinEntryRowU64(&d_p_main[wslot - slot_base], r);
            } else {
                if (has_prev) {
                    LocalMultiCombFlushRegSingle<kCombSlots>(
                        s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                        comb_on, prev_wslot, prev_cstar_run, s0);
                }
                const uint32_t matched = PreAggProbeGlobalInline128<kKeyMode == 3>(
                    s_keys, kp, d_p_main, d_p_k0, d_p_k1, cap_mask, max_probe, k0, k1, r, d_p_ovf,
                    track_min_rep, (kKeyMode == 3) ? &sp : nullptr);
                if (matched == kEmptyRowId) { aborted = true; break; }
                wslot = slot_base + matched;
                has_prev = true; prev_k0 = k0; prev_k1 = k1; prev_wslot = wslot;
            }
        } else {
            const uint64_t h64 = FastHashKeyWithCursor(s_keys, r, seg_cur);
            if (has_prev && h64 == prev_k0 &&
                FastKeyTuplesEqualWithCursor(s_keys, prev_row, r, seg_cur)) {
                wslot = prev_wslot;
                if (track_min_rep && r < prev_row) {
                    AtomicMinEntryRowU64(&d_p_main[wslot - slot_base], r);
                    prev_row = r;
                }
            } else {
                if (has_prev) {
                    LocalMultiCombFlushRegSingle<kCombSlots>(
                        s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                        comb_on, prev_wslot, prev_cstar_run, s0);
                }
                const uint32_t tag32 = static_cast<uint32_t>(h64 >> 32u);
                const uint32_t ci = static_cast<uint32_t>(h64) & kCacheMask;
                const uint32_t cgsl =
                    *reinterpret_cast<const volatile uint32_t *>(&s_cache_gslot[ci]);
                uint32_t matched = kEmptyRowId;
                if (cgsl != kEmptyRowId) {
                    const uint64_t cm =
                        *reinterpret_cast<const volatile uint64_t *>(&s_cache_meta[ci]);
                    if (cm != kEmptyEntryU64 && static_cast<uint32_t>(cm >> 32u) == tag32) {
                        const uint32_t crow = static_cast<uint32_t>(cm & 0xFFFFFFFFULL);
                        if (FastKeyTuplesEqualWithCursor(s_keys, crow, r, seg_cur)) {
                            matched = cgsl;
                            if (track_min_rep && r < crow) {
                                AtomicMinEntryRowU64(&d_p_main[matched], r);
                            }
                        }
                    }
                }
                if (matched == kEmptyRowId) {
                    matched = ProbeOrInsertKeySlot(s_keys, r, h64, d_p_main, cap_mask, max_probe,
                                                   &seg_cur);
                    if (matched == kEmptyRowId) {
                        atomicOr(d_p_ovf, 1u);
                        aborted = true;
                        break;
                    }
                    if (cgsl == kEmptyRowId) {
                        const uint64_t dm =
                            (static_cast<uint64_t>(tag32) << 32u) | static_cast<uint64_t>(r);
                        if (AtomicCasU64(&s_cache_meta[ci], kEmptyEntryU64, dm) == kEmptyEntryU64) {
                            __threadfence_block();
                            (void)atomicExch(&s_cache_gslot[ci], matched);
                        }
                    }
                }
                wslot = slot_base + matched;
                has_prev = true; prev_k0 = h64; prev_row = r; prev_wslot = wslot;
            }
        }
        if (d_row_slots_or_null != nullptr) d_row_slots_or_null[wi] = wslot;
        if constexpr (kHasVarcharMm) {
            if (rp.has_varchar_mm != 0u) {
                AccumulateVarcharMmWithCursor(s_aggs, s_slot_soa, rp.first_vn_mm_agg, wslot, r,
                                              vn_pref_cur);
            }
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<kValXform ? 1 : 0>(s_aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if (rp.direct_mask != 0u) {
            LocalMultiCombAccumDirectMask<kValXform ? 1 : 0, kCombSlots>(
                s_aggs, s_slot_soa, rp.direct_mask, s_comb_slot, s_comb_pool, s_agg_off, s_agg_mode,
                comb_on, wslot, r, &vlen_seg_hint);
        }
    }

    if (!aborted && has_prev) {
        LocalMultiCombFlushRegSingle<kCombSlots>(s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool,
                                                 s_agg_off, s_agg_mode, comb_on, prev_wslot,
                                                 prev_cstar_run, s0);
    }
    LocalMultiCombFlushToSoa<kCombSlots>(s_aggs, s_slot_soa, first_cstar, s_comb_slot, s_comb_pool,
                                         s_agg_off, s_agg_mode, comb_on, d_p_ovf);
}

template <int kKeyMode>
__global__ void A5BatchCompactMultiAggKernel(
    GaggAggSet aggs, const A5BatchPartDesc *d_parts, const uint64_t *d_main,
    const uint32_t *d_inline_rep, AggSoaSet slot_soa, const uint32_t *d_part_ovf,
    uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows, AggSoaSet dst_soa, uint32_t *d_cursor) {
    (void)d_inline_rep;
    const uint32_t b = blockIdx.y;
    if (d_part_ovf[b] != 0u) return;
    const A5BatchPartDesc pd = d_parts[b];
    const uint64_t cap = pd.ht_cap;
    const uint64_t *d_p_main = d_main + pd.ht_off;
    const uint32_t *d_p_rep = (kKeyMode == 1) ? (d_inline_rep + pd.slot_off) : nullptr;
    const uint32_t slot_base = static_cast<uint32_t>(pd.slot_off);
    __shared__ uint32_t s_scan[kBlockThreads], s_chunk[17], s_base;
    const uint32_t tid = threadIdx.x;
    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        const uint64_t ent = (sl < cap) ? d_p_main[sl] : kEmptyEntryU64;
        const bool active =
            (sl < cap) && ((kKeyMode == 1) ? (ent != kEmptyInlineKey) : (ent != kEmptyEntryU64));
        const uint32_t g = BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base);
        if (active) {
            const uint32_t wslot = slot_base + static_cast<uint32_t>(sl);
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[wslot] = g;
            d_rep_rows[g] =
                (kKeyMode == 1) ? d_p_rep[sl] : static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            CopySoaSlotToGroup(aggs, slot_soa, wslot, dst_soa, g);
        }
    }
    if constexpr (kKeyMode == 1) {
        if (blockIdx.x == 0u && tid == 0u && d_p_rep[cap] != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            const uint32_t wslot = slot_base + static_cast<uint32_t>(cap);
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[wslot] = g;
            d_rep_rows[g] = d_p_rep[cap];
            CopySoaSlotToGroup(aggs, slot_soa, wslot, dst_soa, g);
        }
    }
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

// Dedicated zero-stack-spill high-NDV (> 4096 groups) aggregation kernel:
// stages GaggAggSet/AggSoaSet in SMEM (eliminating 3.2 KiB per-thread stack copy), runs
// barrier-free per-thread register coalescing + 4x16 replicated hot-key SMEM combiner +
// O(1) VNativePrefCursor & vlen_seg_hint (absorbing heavy hitters in SMEM with 2x SM occupancy).
__launch_bounds__(256, 2)
__global__ void A4AggregateRowsHighNdvKernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                             const uint32_t *d_row_slots,
                                             const uint32_t *d_slot_gid, uint64_t num_rows,
                                             AggSoaSet soa) {
    constexpr uint32_t kHighNdvPoolWords = 1024u;
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kHighNdvPoolWords];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ GaggAggSet s_aggs;
    __shared__ AggSoaSet s_soa;
    __shared__ RegCoalPlan s_rp;
    if (threadIdx.x == 0u) {
        s_aggs = aggs;
        s_soa = soa;
        s_rp = MakeRegCoalPlan(s_aggs, 2u);
    }
    __syncthreads();
    const bool comb_on =
        (FusedMultiCombSetup<kFusedMultiCombSlots, kHighNdvPoolWords>(
             s_aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    VNativePrefCursor vn_pref_cur{};
    uint32_t prev_gid = kInvalidGroupId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    RegCoalSlot s1{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t sl = d_row_slots[i];
        if (sl == kEmptyRowId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        const uint32_t gid = d_slot_gid[sl];
        if (gid != prev_gid) {
            if (prev_gid != kInvalidGroupId) {
                FusedMultiCombFlushReg<kFusedMultiCombSlots>(
                    s_aggs, s_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, comb_on, prev_gid,
                    prev_cstar_run, s0, s1);
            }
            prev_gid = gid;
        }
        if (rp.cstar_mask != 0u) ++prev_cstar_run;
        if (rp.num_coal >= 1u) {
            RegCoalAccumSlot<2>(s_aggs.aggs[rp.coal_idx[0]], s0, r, &vlen_seg_hint);
        }
        if (rp.num_coal >= 2u) {
            RegCoalAccumSlot<2>(s_aggs.aggs[rp.coal_idx[1]], s1, r, &vlen_seg_hint);
        }
        if (rp.direct_mask != 0u) {
            FusedMultiCombAccumDirectMask<2, kFusedMultiCombSlots>(
                s_aggs, s_soa, rp.direct_mask, s_comb_slot, s_comb_pool, s_agg_off, comb_on, gid, r,
                &vlen_seg_hint);
        }
        if (rp.has_varchar_mm != 0u) {
            AccumulateVarcharMmWithCursor(s_aggs, s_soa, rp.first_vn_mm_agg, gid, r, vn_pref_cur);
        }
    }
    if (prev_gid != kInvalidGroupId) {
        FusedMultiCombFlushReg<kFusedMultiCombSlots>(
            s_aggs, s_soa, rp, s_comb_slot, s_comb_pool, s_agg_off, comb_on, prev_gid,
            prev_cstar_run, s0, s1);
    }
    FusedMultiCombFlushToSoa<kFusedMultiCombSlots>(s_aggs, s_soa, s_comb_slot, s_comb_pool,
                                                   s_agg_off, comb_on, nullptr);
}

__global__ void A4AggregateRowsKernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                      const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                      uint64_t num_rows, uint64_t num_groups, AggSoaSet soa) {
    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ uint32_t s_miss_cnt;

    // Replicated SMEM combiner + warp pre-dedup for low/medium group counts (<= 4096).
    const uint32_t comb_slots =
        SmemCombSetup(aggs, s_gid, s_pool, s_agg_off, false, num_groups);
    const bool allow_reset =
        (comb_slots != 0u && !SmemCombIsReplicated(comb_slots) &&
         num_groups <= static_cast<uint64_t>(kAggCombMaxGroups));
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
                    if (allow_reset && (threadIdx.x & 7u) == 0u) atomicAdd(&s_miss_cnt, 1u);
                }
            }
        }
        if (allow_reset && (tile_idx & 15u) == 15u) {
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
    __shared__ uint16_t s_var_off[TENZZA_AGG_MAX_AGGS];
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


} // namespace

} // namespace tenzza::agg
