// SPDX-License-Identifier: Apache-2.0
// Variant A4 global lock-free open-addressing hash aggregation kernels, host driver, and L2-radix bridge.

#include "ops/agg/agg_smem_preagg.hpp"
#include "ops/agg/grouped_agg_internal.hpp"
#include "ops/agg/grouped_agg_l2_radix.hpp"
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

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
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
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        LoadInlineFixed128KeyWithPlan(s_keys, s_kp, r, k0, k1);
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
                        LoadInlineFixed128KeyWithPlan(s_keys, s_kp, crow, ck0, ck1);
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
    uint32_t cs = (slot ^ (slot >> 8u)) & (kA4CountCombSlots - 1u);
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_slot[cs]);
        if (cur == slot) {
            AtomicAddU64(&s_cnt[cs], delta);
            return;
        }
        if (cur == kEmptyRowId) {
            const uint32_t prev = atomicCAS(&s_slot[cs], kEmptyRowId, slot);
            if (prev == kEmptyRowId || prev == slot) {
                AtomicAddU64(&s_cnt[cs], delta);
                return;
            }
        }
        cs = (cs + 1u) & (kA4CountCombSlots - 1u);
    }
    AtomicAddU64(&d_slot_cnt[slot], delta);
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
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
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
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(s_aggs, s_slot_soa, rp, s_comb_slot, s_comb_pool,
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

// Single-pass fused Insert + Multi-Agg kernel for wait-free inline 2-key 128-bit fixed keys.
template <bool kValXform = false, uint32_t kCombSlots = 256u>
__launch_bounds__(256, 2)
__global__ void A4InsertInline128MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_row_ids_or_null, uint64_t num_rows,
    uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1, AggSoaSet slot_soa, uint64_t cap_mask,
    uint64_t max_probe, uint32_t comb_pool_words, uint32_t *d_row_slots_or_null,
    uint32_t *d_need_grow, const volatile uint32_t *d_abort_flag = nullptr) {
    extern __shared__ SmemWord64 s_comb_pool[];
    __shared__ uint32_t s_comb_slot[kCombSlots];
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
    const bool comb_on =
        (FusedMultiCombSetupDyn<kCombSlots>(s_aggs, s_comb_slot, s_comb_pool, comb_pool_words,
                                            s_agg_off) != 0u);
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
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        LoadInlineFixed128KeyWithPlan(s_keys, s_kp, r, k0, k1);
        uint32_t matched = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            matched = prev_slot;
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
                        LoadInlineFixed128KeyWithPlan(s_keys, s_kp, crow, ck0, ck1);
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
    FusedMultiCombFlushToSoa<kCombSlots>(s_aggs, s_slot_soa, s_comb_slot, s_comb_pool, s_agg_off,
                                         comb_on, d_need_grow);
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
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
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

// ---------------------------------------------------------------------------
// Variant A4: Global Lock-Free Open-Addressing Hash Aggregation
// ---------------------------------------------------------------------------

inline int32_t NormalizeVarcharBufferShortage(const GaggResolvedContext &ctx,
                                              TenzzaAggResultDesc *result, int32_t rc,
                                              bool backfill_zero_groups) {
    if (rc != TENZZA_AGG_ERR_BUFFER_TOO_SMALL || !result) return rc;
    constexpr uint64_t kMaxFlatVarcharCap = 0xF0000000ULL;
    bool has_v_out = false;
    for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
        if (ctx.keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR) {
            has_v_out = true;
            if (result->out_key_cols && result->out_key_cols[k].byte_count > kMaxFlatVarcharCap) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
        }
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (ctx.aggs.aggs[a].val_col.dtype == TENZZA_DTYPE_VARCHAR &&
            (ctx.aggs.aggs[a].agg_op == TENZZA_AGG_OP_MIN ||
             ctx.aggs.aggs[a].agg_op == TENZZA_AGG_OP_MAX)) {
            has_v_out = true;
            if (result->out_agg_cols && result->out_agg_cols[a].byte_count > kMaxFlatVarcharCap) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
        }
    }
    if (backfill_zero_groups && has_v_out && result->out_num_groups == 0ULL &&
        result->capacity_groups > 0ULL) {
        result->out_num_groups = result->capacity_groups;
    }
    return rc;
}

int32_t RunA4GlobalHash(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                        TenzzaAggResultDesc *result, int32_t device_id,
                        ScratchBudgetTracker &tracker) {
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint32_t max_grid = A4MaxGridBlocks(prof);
    const uint64_t l2_bytes = A4L2Bytes(prof);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (ctx.active_row_count == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, result);
    }

    const uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    uint64_t est_ndv =
        (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n) : std::min<uint64_t>(n, 65536ULL);
    const bool l2_requested = (plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX);
    const bool l2_eligible_shape =
        (plan->variant_hint == TENZZA_AGG_VARIANT_AUTO || l2_requested) &&
        !ctx.has_inline_key_expr && !ctx.has_inline_agg_expr;
    if (!ctx.has_inline_key_expr && n >= 262144ULL &&
        (plan->ndv_hint == 0ULL || plan->ndv_hint > 64ULL)) {
        const uint64_t sampled = SampleEstimateGroupNdv(stream, sc.h_meta(), ctx, tracker);
        if (sampled > 0ULL) {
            est_ndv = std::min<uint64_t>(n, sampled);
        }
    }
    if (l2_eligible_shape && !ctx.has_inline_filter && result->capacity_groups > 0ULL) {
        const uint64_t est_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
        const uint64_t l2_trigger_bytes =
            std::max<uint64_t>(l2_bytes, prof.L2PartitionTargetBytes() * 2ULL);
        const bool exceeds_l2 =
            (n >= 1048576ULL && EstimateSingleTableGroupByBytes(ctx, est_cap) > l2_trigger_bytes);
        const bool high_card_distinct =
            (ctx.has_any_distinct && n >= 1048576ULL && est_ndv >= 65536ULL);
        if (l2_requested || exceeds_l2 || high_card_distinct) {
            sc.Release();
            bool l2_handled = false;
            const int32_t l2_rc =
                ctx.has_any_distinct
                    ? TryRunL2RadixDistinctGroupBy(ctx, plan, result, device_id, tracker, est_ndv,
                                                   l2_handled)
                    : TryRunL2RadixGroupBy(ctx, plan, result, device_id, tracker, est_ndv,
                                           l2_handled);
            if (l2_rc != TENZZA_AGG_OK || l2_handled) {
                return NormalizeVarcharBufferShortage(ctx, result, l2_rc,
                                                      /*backfill_zero_groups=*/true);
            }
            sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                      device_id);
            if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
            stream = sc.stream();
            if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    const uint64_t target_slots =
        (est_ndv >= 1000000ULL) ? ((est_ndv * 7ULL + 3ULL) / 4ULL) : (est_ndv * 2ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, target_slots));
    const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, n * 4ULL));
    if (n >= 1000000ULL && ht_cap < 32768ULL) {
        uint64_t floor_cap = std::min<uint64_t>(max_ht, 32768ULL);
        if (tracker.budget_bytes > 0ULL) {
            while (floor_cap > ht_cap &&
                   EstimateSingleTableGroupByBytes(ctx, floor_cap) + 65536ULL >
                       tracker.budget_bytes) {
                floor_cap >>= 1u;
            }
        }
        ht_cap = std::max<uint64_t>(ht_cap, floor_cap);
    }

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
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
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
    const volatile uint32_t *d_cancel_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    for (uint32_t attempt = 0u;; ++attempt) {
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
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
            } else if (need_128 > std::max<uint64_t>(l2_bytes, 32ULL << 20)) {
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
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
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
            } else if (ma_ok && (slot_soa_bytes > std::max<uint64_t>(l2_bytes, 32ULL << 20) ||
                                 ht_cap > kFusedMultiAggMaxCap)) {
                const uint64_t total_b = prof.total_vram_bytes;
                uint64_t max_soa_b = (total_b > 0ULL) ? (total_b / 4ULL) : (2ULL << 30);
                size_t free_b = 0u;
                size_t tot_mem = 0u;
                if (!HipFail(hipMemGetInfo(&free_b, &tot_mem))) {
                    const uint64_t eff_free =
                        static_cast<uint64_t>(free_b) + tenzza_pool_idle_bytes(device_id);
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
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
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
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        auto *flags = d_flags_ptr;
        const uint64_t max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);
        const uint32_t igrid = std::min<uint32_t>(max_grid, std::max<uint32_t>(1u, GridBlocksFor(n)));
        if (use_fused_cstar) {
            const size_t cnt_slots =
                static_cast<size_t>(use_inline64 ? (ht_cap + inline64_extra) : ht_cap);
            if (HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0, cnt_slots * sizeof(uint64_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                uint32_t *d_rs_ptr = ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr;
                const bool has_vx = HasAnyValTransform(ctx.aggs);
                bool launched_preagg = false;
                if (attempt == 0u && !fused_ma_has_vmm && !ctx.has_any_distinct && est_ndv > 0ULL &&
                    est_ndv <= kPreAggMaxNdv) {
                    launched_preagg = TryLaunchA4SmemPreAggInline64(
                        stream, igrid, ctx.keys, ctx.aggs, d_act_rows, n, est_ndv, inline_pair32,
                        single_nullable_fixed64, has_vx, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe, &flags[0],
                        d_cancel_flag);
                }
                if (launched_preagg) {
                    // Handled by block-local key-indexed SMEM pre-aggregator.
                } else if (fused_ma_has_vmm) {
                    A4InsertInline64MultiAggVarcharKernel<<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe, d_rs_ptr,
                        &flags[0], inline_pair32 ? 1u : 0u, allow_null_u8, d_cancel_flag);
                } else {
                    const uint32_t comb_wps =
                        LocalCombTotalWords(ctx.aggs, n <= kLocalMultiNarrowMaxRows);
                    const uint32_t a4_max_dyn_words = A4DynPoolWordCap(prof, 8192u, 4608u);
                    auto launch_a4_ma = [&](auto p32_tag, auto vx_tag) {
                        constexpr bool kP32 = decltype(p32_tag)::value;
                        constexpr bool kVx = decltype(vx_tag)::value;
                        auto go_cs = [&](auto cs_tag) {
                            constexpr uint32_t kCS = decltype(cs_tag)::value;
                            const uint32_t pw =
                                (comb_wps > 0u && comb_wps * kCS <= a4_max_dyn_words)
                                    ? (comb_wps * kCS)
                                    : 0u;
                            const size_t dsm = static_cast<size_t>(pw) * sizeof(SmemWord64);
                            A4InsertInline64MultiAggKernel<kP32, kVx, kCS>
                                <<<igrid, kBlockThreads, dsm, stream>>>(
                                    ctx.keys, ctx.aggs, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe, pw,
                                    d_rs_ptr, &flags[0], allow_null_u8, d_cancel_flag);
                        };
                        if (comb_wps > 0u && comb_wps * 512u <= a4_max_dyn_words) {
                            go_cs(std::integral_constant<uint32_t, 512u>{});
                        } else if (comb_wps > 0u && comb_wps * 256u <= a4_max_dyn_words) {
                            go_cs(std::integral_constant<uint32_t, 256u>{});
                        } else if (comb_wps > 0u && comb_wps * 128u <= a4_max_dyn_words) {
                            go_cs(std::integral_constant<uint32_t, 128u>{});
                        } else if (comb_wps > 0u && comb_wps * 64u <= a4_max_dyn_words) {
                            go_cs(std::integral_constant<uint32_t, 64u>{});
                        } else {
                            go_cs(std::integral_constant<uint32_t, 32u>{});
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
                bool launched_preagg = false;
                if (attempt == 0u && est_ndv > 0ULL && est_ndv <= kPreAggMaxNdv) {
                    AggSoaSet cstar_soa{};
                    cstar_soa.ptrs[0].u64_a = d_slot_cnt.As<uint64_t>();
                    launched_preagg = TryLaunchA4SmemPreAggInline64(
                        stream, igrid, ctx.keys, ctx.aggs, d_act_rows, n, est_ndv, inline_pair32,
                        single_nullable_fixed64, false, d_inline_keys.As<uint64_t>(),
                        d_inline_rep.As<uint32_t>(), cstar_soa, ht_cap, max_probe, &flags[0],
                        d_cancel_flag);
                }
                if (!launched_preagg) {
                    if (inline_pair32) {
                        A4InsertInline64Kernel<true, true><<<igrid, kBlockThreads, 0, stream>>>(
                            ctx.keys, ctx.aggs.global_filter, d_act_rows, n,
                            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                            d_slot_cnt.As<uint64_t>(), ht_cap, max_probe, nullptr, &flags[0],
                            allow_null_u8, d_cancel_flag);
                    } else {
                        A4InsertInline64Kernel<false, true><<<igrid, kBlockThreads, 0, stream>>>(
                            ctx.keys, ctx.aggs.global_filter, d_act_rows, n,
                            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                            d_slot_cnt.As<uint64_t>(), ht_cap, max_probe, nullptr, &flags[0],
                            allow_null_u8, d_cancel_flag);
                    }
                }
            } else if (inline_pair32) {
                A4InsertInline64Kernel<true, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                    d_inline_rep.As<uint32_t>(), nullptr, ht_cap, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0], allow_null_u8, d_cancel_flag);
            } else {
                A4InsertInline64Kernel<false, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_inline_keys.As<uint64_t>(),
                    d_inline_rep.As<uint32_t>(), nullptr, ht_cap, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0], allow_null_u8, d_cancel_flag);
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
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                const bool has_vx = HasAnyValTransform(ctx.aggs);
                bool launched_preagg = false;
                if (attempt == 0u && !ctx.has_any_distinct && est_ndv > 0ULL &&
                    est_ndv <= kPreAggMaxNdv) {
                    launched_preagg = TryLaunchA4SmemPreAggInline128(
                        stream, igrid, ctx.keys, ctx.aggs, d_act_rows, n, est_ndv, has_vx,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        slot_soa, ht_cap, max_probe, &flags[0], d_cancel_flag);
                }
                if (!launched_preagg) {
                    uint32_t wps128 = 0u;
                    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                        wps128 += AggCombWordsPerSlot(ctx.aggs.aggs[a], true);
                    }
                    const uint32_t a4_128_max_dyn_words = A4DynPoolWordCap(prof, 12288u, 4096u);
                    auto go128 = [&](auto vx_tag, auto cs_tag) {
                        constexpr bool kVx = decltype(vx_tag)::value;
                        constexpr uint32_t kCS = decltype(cs_tag)::value;
                        const uint32_t pw = (wps128 > 0u && wps128 * kCS <= a4_128_max_dyn_words)
                                                ? (wps128 * kCS)
                                                : 0u;
                        const size_t dsm = static_cast<size_t>(pw) * sizeof(SmemWord64);
                        A4InsertInline128MultiAggKernel<kVx, kCS>
                            <<<igrid, kBlockThreads, dsm, stream>>>(
                                ctx.keys, ctx.aggs, d_act_rows, n, d_entries.As<uint64_t>(),
                                d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), slot_soa, ht_cap - 1ULL,
                                max_probe, pw, ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr,
                                &flags[0], d_cancel_flag);
                    };
                    auto disp128 = [&](auto vx_tag) {
                        if (wps128 > 0u && wps128 * 256u <= a4_128_max_dyn_words) {
                            go128(vx_tag, std::integral_constant<uint32_t, 256u>{});
                        } else if (wps128 > 0u && wps128 * 128u <= a4_128_max_dyn_words) {
                            go128(vx_tag, std::integral_constant<uint32_t, 128u>{});
                        } else {
                            go128(vx_tag, std::integral_constant<uint32_t, 64u>{});
                        }
                    };
                    if (has_vx) disp128(std::true_type{});
                    else disp128(std::false_type{});
                }
            } else if (use_fused_cstar) {
                bool launched_preagg = false;
                if (attempt == 0u && est_ndv > 0ULL && est_ndv <= kPreAggMaxNdv) {
                    AggSoaSet cstar_soa{};
                    cstar_soa.ptrs[0].u64_a = d_slot_cnt.As<uint64_t>();
                    launched_preagg = TryLaunchA4SmemPreAggInline128(
                        stream, igrid, ctx.keys, ctx.aggs, d_act_rows, n, est_ndv, false,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        cstar_soa, ht_cap, max_probe, &flags[0], d_cancel_flag);
                }
                if (!launched_preagg) {
                    A4InsertInline128Kernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                        d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), d_slot_cnt.As<uint64_t>(),
                        ht_cap - 1ULL, max_probe, nullptr, &flags[0], d_cancel_flag);
                }
            } else {
                A4InsertInline128Kernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                    d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), nullptr, ht_cap - 1ULL, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0], d_cancel_flag);
            }
            A4CountOccupiedSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                         kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        } else {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_cstar) {
                A4InsertRowsKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                    d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL, max_probe, nullptr, &flags[0],
                    d_cancel_flag);
            } else {
                A4InsertRowsKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                    nullptr, ht_cap - 1ULL, max_probe, d_row_slots.As<uint32_t>(), &flags[0],
                    d_cancel_flag);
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
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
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
                return TENZZA_AGG_ERR_OVERFLOW;
            }
            continue;
        }
        out_groups = h_f[1];
        break;
    }

    if (out_groups == 0u) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH, result);
    }
    if (static_cast<uint64_t>(out_groups) > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    DeviceBuf d_rep_rows;
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf;
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_compact_k0;
    DeviceBuf d_compact_k1;
    InlineKeyMaterializeView inline_key_view{};
    bool decode_inline_keys = false;
    if (result->out_key_cols != nullptr && (use_inline64 || use_inline128)) {
        bool any_fixed_key = false;
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (ctx.keys.cols[k].dtype != TENZZA_DTYPE_VARCHAR) any_fixed_key = true;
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
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
            if (vrc != TENZZA_AGG_OK) return vrc;
        }
        if (ctx.has_any_distinct) {
            const size_t slot_gid_count =
                static_cast<size_t>(use_inline64 ? (ht_cap + inline64_extra) : ht_cap);
            if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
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
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
            const bool reclaim_before_distinct =
                eager_free || (d_slot_soa_buf.bytes >= (128ULL << 20));
            if (reclaim_before_distinct) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
                if (tenzza::runtime::IsActiveThreadCancelled()) {
                    return TENZZA_ERR_CANCELLED;
                }
                if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, d_act_rows,
                    d_row_slots.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
                if (drc != TENZZA_AGG_OK) return drc;
            }
            if (eager_free) {
                if (!SyncAndReset(stream, d_row_slots)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (use_inline64) {
            A4CompactInline64SlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                           kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap,
                d_slot_gid.As<uint32_t>(), d_rep_rows.As<uint32_t>(), &flags[1], d_ck0_ptr,
                inline64_extra);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (eager_free) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (eager_free) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_entries.Reset();
                d_k0.Reset();
                d_k1.Reset();
            }
        }

        const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(n));
        const uint32_t agrid = std::min<uint32_t>(max_grid, rgrid);
        if (HasAnyNonDistinctAgg(ctx.aggs)) {
            A4AggregateRowsKernel<<<agrid, kBlockThreads, 0, stream>>>(
                ctx.aggs, d_act_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                out_groups, soa);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
        }

        if (ctx.has_any_var) {
            A4VariancePass2Kernel<<<agrid, kBlockThreads, 0, stream>>>(
                ctx.aggs, d_act_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                soa);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
        }

        if (ctx.has_any_distinct) {
            MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                d_row_slots.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
            if (eager_free) {
                if (!SyncAndReset(stream, d_slot_gid)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (tenzza::runtime::IsActiveThreadCancelled()) {
                    return TENZZA_ERR_CANCELLED;
                }
                if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, d_act_rows,
                    d_row_slots.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker);
                if (drc != TENZZA_AGG_OK) return drc;
            }
        }
        if (eager_free) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_slot_gid.Reset();
            d_row_slots.Reset();
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(
        stream, sc.h_meta(), ctx, out_groups, d_rep_rows.As<uint32_t>(), soa, nullptr,
        /*use_welford_soa=*/false, result, tracker, nullptr,
        decode_inline_keys ? &inline_key_view : nullptr);
    if (mrc != TENZZA_AGG_OK) {
        return NormalizeVarcharBufferShortage(ctx, result, mrc, /*backfill_zero_groups=*/false);
    }
    stream_guard.Disarm();
    result->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}


int32_t RunL2RadixGroupBy(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                          TenzzaAggResultDesc *result, int32_t device_id,
                          ScratchBudgetTracker &tracker, uint64_t est_ndv, bool &handled_out) {
    const int32_t rc =
        ctx.has_any_distinct
            ? TryRunL2RadixDistinctGroupBy(ctx, plan, result, device_id, tracker, est_ndv,
                                           handled_out)
            : TryRunL2RadixGroupBy(ctx, plan, result, device_id, tracker, est_ndv, handled_out);
    return NormalizeVarcharBufferShortage(ctx, result, rc, /*backfill_zero_groups=*/true);
}

bool LaunchA4InsertInline64(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                            const GaggAggSet &aggs, const uint64_t *global_filter_or_null,
                            const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                            uint64_t *d_inline_keys, uint32_t *d_inline_rep,
                            uint64_t *d_slot_cnt_or_null, const AggSoaSet *slot_soa_or_null,
                            uint64_t ht_cap, uint64_t max_probe, uint32_t *d_row_slots_or_null,
                            uint32_t *d_need_grow, bool inline_pair32, bool use_fused_cstar,
                            bool use_fused_multi_agg, bool fused_ma_has_vmm) {
    if (use_fused_cstar) {
        if (inline_pair32) {
            A4InsertInline64Kernel<true, true><<<grid, kBlockThreads, 0, stream>>>(
                keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_inline_keys,
                d_inline_rep, d_slot_cnt_or_null, ht_cap, max_probe, nullptr, d_need_grow);
        } else {
            A4InsertInline64Kernel<false, true><<<grid, kBlockThreads, 0, stream>>>(
                keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_inline_keys,
                d_inline_rep, d_slot_cnt_or_null, ht_cap, max_probe, nullptr, d_need_grow);
        }
    } else if (use_fused_multi_agg && slot_soa_or_null != nullptr) {
        const bool has_vx = HasAnyValTransform(aggs);
        if (fused_ma_has_vmm) {
            A4InsertInline64MultiAggVarcharKernel<<<grid, kBlockThreads, 0, stream>>>(
                keys, aggs, d_row_ids_or_null, num_rows, d_inline_keys, d_inline_rep,
                *slot_soa_or_null, ht_cap, max_probe, d_row_slots_or_null, d_need_grow,
                inline_pair32 ? 1u : 0u);
        } else {
            const uint32_t comb_wps =
                LocalCombTotalWords(aggs, num_rows <= kLocalMultiNarrowMaxRows);
            const auto &cur_prof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
            const uint32_t a4_max_dyn_words = A4DynPoolWordCap(cur_prof, 8192u, 4608u);
            auto launch_a4_ma = [&](auto p32_tag, auto vx_tag) {
                constexpr bool kP32 = decltype(p32_tag)::value;
                constexpr bool kVx = decltype(vx_tag)::value;
                auto go_cs = [&](auto cs_tag) {
                    constexpr uint32_t kCS = decltype(cs_tag)::value;
                    const uint32_t pw = (comb_wps > 0u && comb_wps * kCS <= a4_max_dyn_words)
                                            ? (comb_wps * kCS)
                                            : 0u;
                    const size_t dsm = static_cast<size_t>(pw) * sizeof(SmemWord64);
                    A4InsertInline64MultiAggKernel<kP32, kVx, kCS>
                        <<<grid, kBlockThreads, dsm, stream>>>(
                            keys, aggs, d_row_ids_or_null, num_rows, d_inline_keys, d_inline_rep,
                            *slot_soa_or_null, ht_cap, max_probe, pw, d_row_slots_or_null,
                            d_need_grow);
                };
                if (comb_wps > 0u && comb_wps * 512u <= a4_max_dyn_words) {
                    go_cs(std::integral_constant<uint32_t, 512u>{});
                } else if (comb_wps > 0u && comb_wps * 256u <= a4_max_dyn_words) {
                    go_cs(std::integral_constant<uint32_t, 256u>{});
                } else if (comb_wps > 0u && comb_wps * 128u <= a4_max_dyn_words) {
                    go_cs(std::integral_constant<uint32_t, 128u>{});
                } else if (comb_wps > 0u && comb_wps * 64u <= a4_max_dyn_words) {
                    go_cs(std::integral_constant<uint32_t, 64u>{});
                } else {
                    go_cs(std::integral_constant<uint32_t, 32u>{});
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
        A4InsertInline64Kernel<true, false><<<grid, kBlockThreads, 0, stream>>>(
            keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_inline_keys, d_inline_rep,
            nullptr, ht_cap, max_probe, d_row_slots_or_null, d_need_grow);
    } else {
        A4InsertInline64Kernel<false, false><<<grid, kBlockThreads, 0, stream>>>(
            keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_inline_keys, d_inline_rep,
            nullptr, ht_cap, max_probe, d_row_slots_or_null, d_need_grow);
    }
    return !HipFail(hipGetLastError());
}

bool LaunchA4InsertInline128(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                             const GaggAggSet &aggs, const uint64_t *global_filter_or_null,
                             const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                             uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1,
                             uint64_t *d_slot_cnt_or_null, const AggSoaSet *slot_soa_or_null,
                             uint64_t cap_mask, uint64_t max_probe, uint32_t *d_row_slots_or_null,
                             uint32_t *d_need_grow, bool use_fused_cstar,
                             bool use_fused_multi_agg) {
    if (use_fused_cstar) {
        A4InsertInline128Kernel<true><<<grid, kBlockThreads, 0, stream>>>(
            keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_entries, d_k0, d_k1,
            d_slot_cnt_or_null, cap_mask, max_probe, nullptr, d_need_grow);
    } else if (use_fused_multi_agg && slot_soa_or_null != nullptr) {
        uint32_t wps128 = 0u;
        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            wps128 += AggCombWordsPerSlot(aggs.aggs[a], true);
        }
        const auto &cur_prof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
        const uint32_t a4_128_max_dyn_words = A4DynPoolWordCap(cur_prof, 12288u, 4096u);
        auto go128 = [&](auto vx_tag, auto cs_tag) {
            constexpr bool kVx = decltype(vx_tag)::value;
            constexpr uint32_t kCS = decltype(cs_tag)::value;
            const uint32_t pw = (wps128 > 0u && wps128 * kCS <= a4_128_max_dyn_words)
                                    ? (wps128 * kCS)
                                    : 0u;
            const size_t dsm = static_cast<size_t>(pw) * sizeof(SmemWord64);
            A4InsertInline128MultiAggKernel<kVx, kCS><<<grid, kBlockThreads, dsm, stream>>>(
                keys, aggs, d_row_ids_or_null, num_rows, d_entries, d_k0, d_k1, *slot_soa_or_null,
                cap_mask, max_probe, pw, d_row_slots_or_null, d_need_grow);
        };
        auto disp128 = [&](auto vx_tag) {
            if (wps128 > 0u && wps128 * 256u <= a4_128_max_dyn_words) {
                go128(vx_tag, std::integral_constant<uint32_t, 256u>{});
            } else if (wps128 > 0u && wps128 * 128u <= a4_128_max_dyn_words) {
                go128(vx_tag, std::integral_constant<uint32_t, 128u>{});
            } else {
                go128(vx_tag, std::integral_constant<uint32_t, 64u>{});
            }
        };
        if (HasAnyValTransform(aggs)) disp128(std::true_type{});
        else disp128(std::false_type{});
    } else {
        A4InsertInline128Kernel<false><<<grid, kBlockThreads, 0, stream>>>(
            keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_entries, d_k0, d_k1,
            nullptr, cap_mask, max_probe, d_row_slots_or_null, d_need_grow);
    }
    return !HipFail(hipGetLastError());
}

bool LaunchA4InsertRows(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                        const uint64_t *global_filter_or_null, const uint32_t *d_row_ids_or_null,
                        uint64_t num_rows, uint64_t *d_entries, uint64_t *d_slot_cnt_or_null,
                        uint64_t cap_mask, uint64_t max_probe, uint32_t *d_row_slots_or_null,
                        uint32_t *d_need_grow, bool fused_count) {
    if (fused_count) {
        A4InsertRowsKernel<true><<<grid, kBlockThreads, 0, stream>>>(
            keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_entries, d_slot_cnt_or_null,
            cap_mask, max_probe, nullptr, d_need_grow);
    } else {
        A4InsertRowsKernel<false><<<grid, kBlockThreads, 0, stream>>>(
            keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_entries, nullptr, cap_mask,
            max_probe, d_row_slots_or_null, d_need_grow);
    }
    return !HipFail(hipGetLastError());
}

bool LaunchA4CountOccupiedSlots(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                                uint64_t cap, uint32_t *d_num_groups) {
    A4CountOccupiedSlotsKernel<<<grid, kBlockThreads, 0, stream>>>(d_entries, cap, d_num_groups);
    return !HipFail(hipGetLastError());
}

bool LaunchA4CountOccupiedInline64(hipStream_t stream, uint32_t grid, const uint64_t *d_inline_keys,
                                   const uint32_t *d_inline_rep, uint64_t cap,
                                   uint32_t *d_num_groups) {
    A4CountOccupiedInline64Kernel<<<grid, kBlockThreads, 0, stream>>>(d_inline_keys, d_inline_rep,
                                                                      cap, d_num_groups);
    return !HipFail(hipGetLastError());
}

bool LaunchA4CountOccupiedInline64Extra(hipStream_t stream, uint32_t grid,
                                        const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
                                        uint64_t cap, uint32_t extra_slots,
                                        uint32_t *d_num_groups) {
    A4CountOccupiedInline64ExtraKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_inline_keys, d_inline_rep, cap, extra_slots, d_num_groups);
    return !HipFail(hipGetLastError());
}

bool LaunchA4CompactSlots(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                          uint64_t cap, uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                          uint32_t *d_cursor, const uint64_t *d_k0_in, const uint64_t *d_k1_in,
                          uint64_t *d_out_k0, uint64_t *d_out_k1) {
    A4CompactSlotsKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_entries, cap, d_slot_gid, d_rep_rows, d_cursor, d_k0_in, d_k1_in, d_out_k0, d_out_k1);
    return !HipFail(hipGetLastError());
}

bool LaunchA4CompactSlotsWithCount(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                                   const uint64_t *d_slot_cnt, uint64_t cap, uint32_t *d_rep_rows,
                                   uint64_t *d_counts_out, uint32_t *d_cursor,
                                   const uint64_t *d_k0_in, const uint64_t *d_k1_in,
                                   uint64_t *d_out_k0, uint64_t *d_out_k1) {
    A4CompactSlotsWithCountKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_entries, d_slot_cnt, cap, d_rep_rows, d_counts_out, d_cursor, d_k0_in, d_k1_in, d_out_k0,
        d_out_k1);
    return !HipFail(hipGetLastError());
}

bool LaunchA4CompactSlotsMultiAgg(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                                  const uint64_t *d_entries, const AggSoaSet &slot_soa,
                                  uint64_t cap, uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
                                  const AggSoaSet &dst_soa, uint32_t *d_cursor,
                                  const uint64_t *d_k0_in, const uint64_t *d_k1_in,
                                  uint64_t *d_out_k0, uint64_t *d_out_k1) {
    A4CompactSlotsMultiAggKernel<<<grid, kBlockThreads, 0, stream>>>(
        aggs, d_entries, slot_soa, cap, d_slot_gid_or_null, d_rep_rows, dst_soa, d_cursor, d_k0_in,
        d_k1_in, d_out_k0, d_out_k1);
    return !HipFail(hipGetLastError());
}

bool LaunchA4CompactInline64Slots(hipStream_t stream, uint32_t grid, const uint64_t *d_inline_keys,
                                  const uint32_t *d_inline_rep, uint64_t cap, uint32_t *d_slot_gid,
                                  uint32_t *d_rep_rows, uint32_t *d_cursor, uint64_t *d_out_k0,
                                  uint32_t extra_slots) {
    A4CompactInline64SlotsKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_inline_keys, d_inline_rep, cap, d_slot_gid, d_rep_rows, d_cursor, d_out_k0, extra_slots);
    return !HipFail(hipGetLastError());
}

bool LaunchA4CompactInline64WithCount(hipStream_t stream, uint32_t grid,
                                      const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
                                      const uint64_t *d_inline_cnt, uint64_t cap,
                                      uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                      uint32_t *d_cursor, uint64_t *d_out_k0,
                                      uint32_t extra_slots) {
    A4CompactInline64WithCountKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_inline_keys, d_inline_rep, d_inline_cnt, cap, d_rep_rows, d_counts_out, d_cursor,
        d_out_k0, extra_slots);
    return !HipFail(hipGetLastError());
}

bool LaunchA4CompactInline64MultiAgg(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                                     const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
                                     const AggSoaSet &slot_soa, uint64_t cap,
                                     uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
                                     const AggSoaSet &dst_soa, uint32_t *d_cursor,
                                     uint64_t *d_out_k0) {
    A4CompactInline64MultiAggKernel<<<grid, kBlockThreads, 0, stream>>>(
        aggs, d_inline_keys, d_inline_rep, slot_soa, cap, d_slot_gid_or_null, d_rep_rows, dst_soa,
        d_cursor, d_out_k0);
    return !HipFail(hipGetLastError());
}

bool LaunchA4CompactInline64MultiAggExtra(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                                          const uint64_t *d_inline_keys,
                                          const uint32_t *d_inline_rep, const AggSoaSet &slot_soa,
                                          uint64_t cap, uint32_t extra_slots,
                                          uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
                                          const AggSoaSet &dst_soa, uint32_t *d_cursor) {
    A4CompactInline64MultiAggExtraKernel<<<grid, kBlockThreads, 0, stream>>>(
        aggs, d_inline_keys, d_inline_rep, slot_soa, cap, extra_slots, d_slot_gid_or_null,
        d_rep_rows, dst_soa, d_cursor);
    return !HipFail(hipGetLastError());
}

bool LaunchA4AggregateRows(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                           const uint32_t *d_row_ids_or_null, const uint32_t *d_row_slots,
                           const uint32_t *d_slot_gid, uint64_t num_rows, uint64_t num_groups,
                           const AggSoaSet &soa) {
    A4AggregateRowsKernel<<<grid, kBlockThreads, 0, stream>>>(aggs, d_row_ids_or_null, d_row_slots,
                                                              d_slot_gid, num_rows, num_groups,
                                                              soa);
    return !HipFail(hipGetLastError());
}

bool LaunchA4VariancePass2(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                           const uint32_t *d_row_ids_or_null, const uint32_t *d_row_slots,
                           const uint32_t *d_slot_gid, uint64_t num_rows, const AggSoaSet &soa) {
    A4VariancePass2Kernel<<<grid, kBlockThreads, 0, stream>>>(aggs, d_row_ids_or_null, d_row_slots,
                                                              d_slot_gid, num_rows, soa);
    return !HipFail(hipGetLastError());
}

bool LaunchMapSlotsToGids(hipStream_t stream, uint32_t grid, const uint32_t *d_row_slots,
                          const uint32_t *d_slot_gid, uint64_t num_rows, uint32_t *d_row_gids) {
    MapSlotsToGidsKernel<<<grid, kBlockThreads, 0, stream>>>(d_row_slots, d_slot_gid, num_rows,
                                                             d_row_gids);
    return !HipFail(hipGetLastError());
}

} // namespace tenzza::agg
