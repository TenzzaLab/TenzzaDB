// SPDX-License-Identifier: Apache-2.0
// Local hash-aggregation kernels and AggregateRowsIntoSoa shared by A7 and A8.

#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {
namespace {

// Local hash-aggregation kernels shared by A7 candidate/full path and A8.
template <bool kFusedCount>
__global__ void LocalInsertRowsKernel(GaggKeySet keys, const uint64_t *global_filter,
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

    const bool track_min_rep = KeysHaveFloatDType(keys);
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
            if constexpr (!kFusedCount) {
                if (d_row_slots != nullptr) d_row_slots[i] = kEmptyRowId;
            }
            continue;
        }
        const uint64_t h64 = FastHashKeyWithCursor(keys, r, seg_cur);
        uint32_t matched = kEmptyRowId;
        if (prev_row != kEmptyRowId && h64 == prev_h64 &&
            FastKeyTuplesEqualWithCursor(keys, prev_row, r, seg_cur)) {
            if (track_min_rep && r < prev_row) {
                AtomicMinEntryRowU64(&d_entries[prev_slot], r);
                prev_row = r;
            }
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
            const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
            const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
            for (uint64_t step = 0ULL; step < max_probe; ++step) {
                const uint64_t sl = (h64 + step) & cap_mask;
                uint64_t cur = AtomicLoadU64(&d_entries[sl]);
                if (cur == kEmptyEntryU64) {
                    const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                    if (prev == kEmptyEntryU64) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    cur = prev;
                }
                const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
                const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                if (ctag == tag && KeyTuplesEqual(keys, crow, r)) {
                    if (track_min_rep && r < crow) AtomicMinEntryRowU64(&d_entries[sl], r);
                    matched = static_cast<uint32_t>(sl);
                    break;
                }
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_need_grow, 1u);
                aborted = true;
                break;
            }
            prev_row = r;
            prev_h64 = h64;
            prev_slot = matched;
            if constexpr (kFusedCount) {
                prev_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            if (d_row_slots != nullptr) d_row_slots[i] = matched;
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) {
            FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
        }
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_slot_cnt, d_need_grow);
    }
}

__global__ void LocalCountOccupiedKernel(const uint64_t *d_entries, uint64_t cap,
                                         uint32_t *d_cnt) {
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
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_cnt, s_cnt[0]);
}

__global__ void LocalCompactSlotsKernel(const uint64_t *d_entries, uint64_t cap,
                                        uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                                        uint32_t *d_cursor) {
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
            if (d_slot_gid) d_slot_gid[sl] = g;
            d_rep_rows[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        }
    }
}

__global__ void LocalCompactSlotsWithCountKernel(const uint64_t *d_entries,
                                                 const uint64_t *d_slot_cnt, uint64_t cap,
                                                 uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                                 uint32_t *d_cursor) {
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
        }
    }
}

// Wait-free inline 128-bit local hash table (zero KeyTuplesEqual, zero __threadfence, zero spin).
template <bool kFusedCount>
__global__ void LocalInsertInline128Kernel(GaggKeySet keys, const uint64_t *global_filter,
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

    const bool track_min_rep = KeysHaveFloatDType(keys);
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
            if constexpr (!kFusedCount) {
                if (d_row_slots != nullptr) d_row_slots[i] = kEmptyRowId;
            }
            continue;
        }
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        LoadInlineFixed128Key(keys, r, k0, k1);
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
                        if (track_min_rep) {
                            PublishInline128ReadyPreserveMinRow(&d_entries[sl], desired_pending);
                        } else {
                            AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
                        }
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
                        LoadInlineFixed128Key(keys, crow, ck0, ck1);
                        if (ck0 == k0 && ck1 == k1) {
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
            if (d_row_slots != nullptr) d_row_slots[i] = matched;
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) {
            FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_slot_cnt, prev_slot, prev_run);
        }
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_slot_cnt, d_need_grow);
    }
}

// Leaf inline fixed-width 64-bit key local hash table kernels (reserved sentinel slot at `cap`).
template <bool kPair32, bool kFusedCount>
__global__ void LocalInsertInline64Kernel(GaggKeySet keys, const uint64_t *global_filter,
                                          const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                          uint64_t *d_inline_keys, uint32_t *d_inline_rep,
                                          uint64_t *d_inline_cnt, uint64_t cap, uint64_t max_probe,
                                          uint32_t *d_row_slots, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ uint64_t s_comb_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_comb_slot, s_comb_cnt);
    }

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const uint64_t cap_mask = cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(cap);
    const bool track_min_rep = KeysHaveFloatDType(keys);
    bool has_prev = false;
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
            if constexpr (!kFusedCount) {
                if (d_row_slots != nullptr) d_row_slots[i] = kEmptyRowId;
            }
            continue;
        }
        const uint64_t key = LoadInlineFixed64Key(keys, r, kPair32);
        uint32_t matched = kEmptyRowId;
        if (has_prev && key == prev_key) {
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[prev_slot], r);
            if constexpr (kFusedCount) {
                ++prev_run;
                continue;
            }
            matched = prev_slot;
        } else {
            if constexpr (kFusedCount) {
                if (prev_run != 0ULL) {
                    FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_inline_cnt, prev_slot, prev_run);
                    prev_run = 0ULL;
                }
            }
            if (key == kEmptyInlineKey) {
                if (track_min_rep) {
                    AtomicMinInlineRep(&d_inline_rep[sentinel_slot], r);
                } else if (d_inline_rep[sentinel_slot] == kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
                has_prev = true;
                prev_key = key;
                prev_slot = matched;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                            else d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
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
                prev_key = key;
                prev_slot = matched;
            }
            if constexpr (kFusedCount) {
                prev_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            if (d_row_slots != nullptr) d_row_slots[i] = matched;
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_run != 0ULL) {
            FusedCountCombAdd(s_comb_slot, s_comb_cnt, d_inline_cnt, prev_slot, prev_run);
        }
        FusedCountCombFlush(s_comb_slot, s_comb_cnt, d_inline_cnt, d_need_grow);
    }
}

__global__ void LocalCountOccupiedInline64Kernel(const uint64_t *d_inline_keys,
                                                 const uint32_t *d_inline_rep, uint64_t cap,
                                                 uint32_t *d_cnt) {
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
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_cnt, s_cnt[0]);
}

__global__ void LocalCompactInline64SlotsKernel(const uint64_t *d_inline_keys,
                                                const uint32_t *d_inline_rep, uint64_t cap,
                                                uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                                                uint32_t *d_cursor) {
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
            if (d_slot_gid) d_slot_gid[sl] = g;
            d_rep_rows[g] = d_inline_rep[sl];
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            if (d_slot_gid) d_slot_gid[cap] = g;
            d_rep_rows[g] = srep;
        }
    }
}

__global__ void LocalCompactInline64WithCountKernel(const uint64_t *d_inline_keys,
                                                    const uint32_t *d_inline_rep,
                                                    const uint64_t *d_inline_cnt, uint64_t cap,
                                                    uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                                    uint32_t *d_cursor) {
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
            d_rep_rows[g] = d_inline_rep[sl];
            d_counts_out[g] = d_inline_cnt[sl];
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            d_rep_rows[g] = srep;
            d_counts_out[g] = d_inline_cnt[cap];
        }
    }
}

template <bool kPair32, bool kValXform = false, uint32_t kCombSlots = 128u>
__launch_bounds__(256, 4)
__global__ void LocalInsertInline64MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint64_t *global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *d_row_slots_or_null, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kCombSlots];
    __shared__ SmemWord64 s_comb_pool[kLocalMultiCombPoolWords];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ uint8_t s_agg_mode[TENZZA_AGG_MAX_AGGS];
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
    const bool track_min_rep = KeysHaveFloatDType(keys);
    bool has_prev = false;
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
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        const uint64_t key = LoadInlineFixed64Key(keys, r, kPair32);
        uint32_t matched = kEmptyRowId;
        if (has_prev && key == prev_key) {
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[prev_slot], r);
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
            if (key == kEmptyInlineKey) {
                if (track_min_rep) {
                    AtomicMinInlineRep(&d_inline_rep[sentinel_slot], r);
                } else if (*reinterpret_cast<const volatile uint32_t *>(
                               &d_inline_rep[sentinel_slot]) == kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                            else d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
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

__launch_bounds__(256)
__global__ void LocalInsertInline64MultiAggVarcharKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint64_t *global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_inline_keys,
    uint32_t *d_inline_rep, AggSoaSet slot_soa, uint64_t cap, uint64_t max_probe,
    uint32_t *d_row_slots_or_null, uint32_t *d_need_grow, uint8_t is_pair32) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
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
    const bool track_min_rep = KeysHaveFloatDType(keys);
    bool has_prev = false;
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
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        const uint64_t key = LoadInlineFixed64Key(keys, r, is_pair32 != 0u);
        uint32_t matched = kEmptyRowId;
        if (has_prev && key == prev_key) {
            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[prev_slot], r);
            matched = prev_slot;
        } else {
            if (has_prev) {
                FusedMultiCombFlushRegSingle(aggs, slot_soa, rp, s_comb_slot, s_comb_pool,
                                             s_agg_off, comb_on, prev_slot, prev_cstar_run, s0);
            }
            if (key == kEmptyInlineKey) {
                if (track_min_rep) {
                    AtomicMinInlineRep(&d_inline_rep[sentinel_slot], r);
                } else if (*reinterpret_cast<const volatile uint32_t *>(
                               &d_inline_rep[sentinel_slot]) == kEmptyRowId) {
                    (void)atomicCAS(&d_inline_rep[sentinel_slot], kEmptyRowId, r);
                }
                matched = sentinel_slot;
            } else {
                const uint64_t h64 = SplitMix64(key);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    const uint64_t cur = d_inline_keys[sl];
                    if (cur == key) {
                        if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    if (cur == kEmptyInlineKey) {
                        const uint64_t prev =
                            AtomicCasU64(&d_inline_keys[sl], kEmptyInlineKey, key);
                        if (prev == kEmptyInlineKey) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
                            else d_inline_rep[sl] = r;
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (prev == key) {
                            if (track_min_rep) AtomicMinInlineRep(&d_inline_rep[sl], r);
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

template <bool kValXform = false>
__launch_bounds__(256, 4)
__global__ void LocalInsertInline128MultiAggKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint64_t *global_filter,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, uint64_t *d_entries, uint64_t *d_k0,
    uint64_t *d_k1, AggSoaSet slot_soa, uint64_t cap_mask, uint64_t max_probe,
    uint32_t *d_row_slots_or_null, uint32_t *d_need_grow) {
    __shared__ uint32_t s_comb_slot[kFusedMultiCombSlots];
    __shared__ SmemWord64 s_comb_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;
    if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u);
    const bool comb_on = (FusedMultiCombSetup(aggs, s_comb_slot, s_comb_pool, s_agg_off) != 0u);
    const RegCoalPlan &rp = s_rp;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    const bool track_min_rep = KeysHaveFloatDType(keys);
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
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            if (d_row_slots_or_null != nullptr) d_row_slots_or_null[i] = kEmptyRowId;
            continue;
        }
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        LoadInlineFixed128Key(keys, r, k0, k1);
        uint32_t matched = kEmptyRowId;
        if (has_prev && k0 == prev_k0 && k1 == prev_k1) {
            if (track_min_rep) AtomicMinEntryRowU64(&d_entries[prev_slot], r);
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
                        if (track_min_rep) {
                            PublishInline128ReadyPreserveMinRow(&d_entries[sl], desired_pending);
                        } else {
                            AtomicStoreReleaseU64(&d_entries[sl], desired_ready);
                        }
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
                        LoadInlineFixed128Key(keys, crow, ck0, ck1);
                        if (ck0 == k0 && ck1 == k1) {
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

__global__ void LocalCompactInline64MultiAggKernel(
    GaggAggSet aggs, const uint64_t *d_inline_keys, const uint32_t *d_inline_rep,
    AggSoaSet slot_soa, uint64_t cap, uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
    AggSoaSet dst_soa, uint32_t *d_cursor) {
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
        const uint32_t srep = d_inline_rep[cap];
        if (srep != kEmptyRowId) {
            const uint32_t g = atomicAdd(d_cursor, 1u);
            if (d_slot_gid_or_null != nullptr) d_slot_gid_or_null[cap] = g;
            d_rep_rows[g] = srep;
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(cap), dst_soa, g);
        }
    }
}

__global__ void LocalCompactSlotsMultiAggKernel(
    GaggAggSet aggs, const uint64_t *d_entries, AggSoaSet slot_soa, uint64_t cap,
    uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows, AggSoaSet dst_soa, uint32_t *d_cursor) {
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
            CopySoaSlotToGroup(aggs, slot_soa, static_cast<uint32_t>(sl), dst_soa, g);
        }
    }
}

__launch_bounds__(256)
__global__ void LocalAggregateRowsKernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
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

__global__ void LocalVariancePass2Kernel(GaggAggSet aggs, const uint32_t *d_row_ids_or_null,
                                         const uint32_t *d_row_gids, uint64_t num_rows,
                                         AggSoaSet soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_var_off[TENZZA_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemVar2Setup(aggs, s_gid, s_pool, s_var_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint32_t gid = d_row_gids[i];
        if (gid == kInvalidGroupId) continue;
        const uint32_t r = d_row_ids_or_null ? d_row_ids_or_null[i] : static_cast<uint32_t>(i);
        SmemVar2AccumulateRow(aggs, soa, s_gid, s_pool, s_var_off, comb_slots, gid, r);
    }
    SmemVar2FlushToSoa(aggs, soa, s_gid, s_pool, s_var_off, comb_slots);
}

__global__ void LocalMapSlotsToGidsKernel(const uint32_t *d_row_slots, const uint32_t *d_slot_gid,
                                          uint64_t num_rows, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint32_t sl = d_row_slots[i];
        d_row_gids[i] = (sl == kEmptyRowId) ? kInvalidGroupId : d_slot_gid[sl];
    }
}

// ---------------------------------------------------------------------------
// 2-Level Per-RG LocalDict SMEM Pre-Aggregation (Zero N*4B Global Code Alloc)
// ---------------------------------------------------------------------------

constexpr uint32_t kLocalDictTwoLevelMaxRgEntries = 4096u;
constexpr uint32_t kLocalDictTwoLevelMaxSmemBytes = 45056u;

__host__ __device__ inline uint32_t LocalDictAggWordsForOp(const GaggAggDesc &ad) {
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR || ad.agg_op == TENZZA_AGG_OP_COUNT) return 1u;
    if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
        (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
        return 4u;
    }
    if (ad.agg_op == TENZZA_AGG_OP_SUM_F64 || ad.agg_op == TENZZA_AGG_OP_AVG ||
        ad.agg_op == TENZZA_AGG_OP_MIN || ad.agg_op == TENZZA_AGG_OP_MAX) {
        return 2u;
    }
    return 0u;
}

__host__ __device__ inline uint32_t LocalDictComputeLayout(const GaggAggSet &aggs,
                                                           uint16_t agg_off[TENZZA_AGG_MAX_AGGS]) {
    uint32_t off = 0u;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        agg_off[a] = static_cast<uint16_t>(off);
        const uint32_t w = LocalDictAggWordsForOp(aggs.aggs[a]);
        if (w == 0u) return 0u;
        off += w;
    }
    return off;
}

__device__ inline void AtomicAddI192(uint64_t *lo_ptr, uint64_t *hi_ptr, uint64_t *ext_ptr,
                                     uint64_t v_lo, uint64_t v_hi, uint64_t v_ext) {
    uint64_t c0 = 0ULL;
    if (v_lo != 0ULL) {
        const uint64_t old_lo = AtomicAddU64(lo_ptr, v_lo);
        if ((old_lo + v_lo) < old_lo) c0 = 1ULL;
    }
    uint64_t c1 = 0ULL;
    if (v_hi != 0ULL) {
        const uint64_t old_hi = AtomicAddU64(hi_ptr, v_hi);
        if ((old_hi + v_hi) < old_hi) c1 += 1ULL;
    }
    if (c0 != 0ULL && AtomicAddU64(hi_ptr, 1ULL) == 0xFFFFFFFFFFFFFFFFULL) c1 += 1ULL;
    if (const uint64_t ext_delta = v_ext + c1; ext_delta != 0ULL) AtomicAddU64(ext_ptr, ext_delta);
}

__device__ inline void LocalDictInitPool(const GaggAggSet &aggs,
                                         const uint16_t agg_off[TENZZA_AGG_MAX_AGGS],
                                         uint64_t *s_pool, uint32_t stride_slots) {
    const uint32_t tid = threadIdx.x;
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        const uint32_t w = LocalDictAggWordsForOp(ad);
        const uint32_t base = static_cast<uint32_t>(agg_off[a]) * stride_slots;
        for (uint32_t f = 0u; f < w; ++f) {
            const uint64_t init_val =
                (ad.agg_op == TENZZA_AGG_OP_MIN && f == 0u) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
            uint64_t *dst = s_pool + base + f * stride_slots;
            for (uint32_t s = tid; s < stride_slots; s += kBlockThreads) dst[s] = init_val;
        }
    }
}

__device__ inline void LocalDictAccumRowIntoPool(const GaggAggSet &aggs,
                                                 const uint16_t agg_off[TENZZA_AGG_MAX_AGGS],
                                                 uint64_t *s_pool, uint32_t stride_slots,
                                                 uint32_t slot, uint32_t row) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.has_filter != 0u && !RowIsValid(ad.filter_bits, row)) continue;
        uint64_t *base = s_pool + static_cast<uint32_t>(agg_off[a]) * stride_slots;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            AtomicAddU64(&base[slot], 1ULL);
            continue;
        }
        if (!ColRowValidFixed(ad.val_col, row)) continue;
        if (ad.agg_op == TENZZA_AGG_OP_COUNT) {
            AtomicAddU64(&base[slot], 1ULL);
        } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                   (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
            AtomicAddI128Checked(&base[slot], &base[stride_slots + slot],
                                 &base[2u * stride_slots + slot],
                                 LoadNumericAsI128Fixed(ad.val_col, row));
            AtomicAddU64(&base[3u * stride_slots + slot], 1ULL);
        } else if (ad.agg_op == TENZZA_AGG_OP_SUM_F64 || ad.agg_op == TENZZA_AGG_OP_AVG) {
            AtomicAddF64(reinterpret_cast<double *>(&base[slot]),
                         LoadNumericAsDoubleFixed(ad.val_col, row));
            AtomicAddU64(&base[stride_slots + slot], 1ULL);
        } else if (ad.agg_op == TENZZA_AGG_OP_MIN || ad.agg_op == TENZZA_AGG_OP_MAX) {
            const uint64_t ok = EncodeTotalOrderKey64Fixed(ad.val_col, row);
            if (ad.agg_op == TENZZA_AGG_OP_MIN) AtomicMinU64(&base[slot], ok);
            else AtomicMaxU64(&base[slot], ok);
            AtomicUpdateMinMaxTag(&base[stride_slots + slot],
                                  EncodeMinMaxRowTagFixed(ad.val_col, row));
        }
    }
}

__device__ inline void LocalDictMergeSingleAggToSoa(const GaggAggDesc &ad, const AggSoaPtrs &p,
                                                    uint32_t dst_slot, uint64_t u0, uint64_t u1,
                                                    uint64_t u2, uint64_t u3, double f0) {
    if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR || ad.agg_op == TENZZA_AGG_OP_COUNT) {
        if (u0 != 0ULL) AtomicAddU64(&p.u64_a[dst_slot], u0);
    } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
               (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
        if (u3 != 0ULL) {
            AtomicAddI192(&p.u64_a[dst_slot], &p.u64_b[dst_slot], &p.u64_c[dst_slot], u0, u1, u2);
            AtomicAddU64(&p.u64_d[dst_slot], u3);
        }
    } else if (ad.agg_op == TENZZA_AGG_OP_SUM_F64 || ad.agg_op == TENZZA_AGG_OP_AVG) {
        if (u1 != 0ULL) {
            AtomicAddF64(&p.f64_a[dst_slot], f0);
            AtomicAddU64(&p.u64_b[dst_slot], u1);
        }
    } else if (ad.agg_op == TENZZA_AGG_OP_MIN || ad.agg_op == TENZZA_AGG_OP_MAX) {
        if (u1 != 0ULL) {
            if (ad.agg_op == TENZZA_AGG_OP_MIN) AtomicMinU64(&p.u64_a[dst_slot], u0);
            else AtomicMaxU64(&p.u64_a[dst_slot], u0);
            AtomicUpdateMinMaxTag(&p.u64_b[dst_slot], u1);
        }
    }
}

__device__ inline void LocalDictMergePoolSlotToSoa(const GaggAggSet &aggs,
                                                   const uint16_t agg_off[TENZZA_AGG_MAX_AGGS],
                                                   const uint64_t *s_pool, uint32_t stride_slots,
                                                   uint32_t src_slot, const AggSoaSet &dst_soa,
                                                   uint32_t dst_slot) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        const uint32_t w = LocalDictAggWordsForOp(ad);
        const uint64_t *b = s_pool + static_cast<uint32_t>(agg_off[a]) * stride_slots;
        const uint64_t u0 = b[src_slot];
        const uint64_t u1 = (w >= 2u) ? b[stride_slots + src_slot] : 0ULL;
        const uint64_t u2 = (w >= 4u) ? b[2u * stride_slots + src_slot] : 0ULL;
        const uint64_t u3 = (w >= 4u) ? b[3u * stride_slots + src_slot] : 0ULL;
        const double f0 = (ad.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                           (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg == 0u))
                              ? *reinterpret_cast<const double *>(&b[src_slot])
                              : 0.0;
        LocalDictMergeSingleAggToSoa(ad, dst_soa.ptrs[a], dst_slot, u0, u1, u2, u3, f0);
    }
}

__device__ inline void LocalDictMergeSoaSlotToSoa(const GaggAggSet &aggs, const AggSoaSet &src_soa,
                                                  uint32_t src_slot, const AggSoaSet &dst_soa,
                                                  uint32_t dst_slot) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        const AggSoaPtrs &sp = src_soa.ptrs[a];
        const uint64_t u0 = sp.u64_a ? sp.u64_a[src_slot] : 0ULL;
        const uint64_t u1 = sp.u64_b ? sp.u64_b[src_slot] : 0ULL;
        const uint64_t u2 = sp.u64_c ? sp.u64_c[src_slot] : 0ULL;
        const uint64_t u3 = sp.u64_d ? sp.u64_d[src_slot] : 0ULL;
        const double f0 = sp.f64_a ? sp.f64_a[src_slot] : 0.0;
        LocalDictMergeSingleAggToSoa(ad, dst_soa.ptrs[a], dst_slot, u0, u1, u2, u3, f0);
    }
}

__device__ inline uint64_t LocalDictResolveCodeHash64(const GaggFlexVarcharRef &fref,
                                                      uint32_t seg_idx, uint32_t code) {
    uint64_t term = 0xD1B54A32D192ED03ULL;
    if (code != 0u) {
        bool used_eph = false;
        if (fref.d_ephemeral_dict_h64 != nullptr && fref.d_ephemeral_seg_dict_base != nullptr &&
            seg_idx < fref.ephemeral_num_segs) {
            const uint32_t seg_base = ReadOnlyLoadU32(&fref.d_ephemeral_seg_dict_base[seg_idx]);
            if (seg_base != 0xFFFFFFFFu) {
                term = ReadOnlyLoadU64(&fref.d_ephemeral_dict_h64[seg_base + code]);
                used_eph = true;
            }
        }
        if (!used_eph) {
            const uint64_t *sym = nullptr;
            const uint8_t *slen = nullptr;
            const auto sp =
                ReadVNativeDictSpanByCodeWithSym(fref.flex.vn, seg_idx, code, sym, slen);
            if (sp.is_null == 0u) term = FastVNativeRowHash64Dev(sp, sym, slen);
        }
    }
    const uint64_t h = CombineHash64(0x243F6A8885A308D3ULL, term);
    return (h == 0ULL) ? 1ULL : h;
}

__device__ inline uint32_t LocalDictProbeOrInsertGlobalSlot(const GaggDeviceCol &key_col,
                                                            uint32_t rep_row, uint64_t h64,
                                                            uint64_t *d_entries, uint64_t cap_mask,
                                                            uint64_t max_probe) {
    const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
    const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(rep_row);
    for (uint64_t step = 0ULL; step < max_probe; ++step) {
        const uint64_t sl = (h64 + step) & cap_mask;
        uint64_t cur = AtomicLoadU64(&d_entries[sl]);
        if (cur == kEmptyEntryU64) {
            const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
            if (prev == kEmptyEntryU64) return static_cast<uint32_t>(sl);
            cur = prev;
        }
        if (static_cast<uint32_t>(cur >> 32u) == tag &&
            VarcharRowsEqual(key_col, static_cast<uint32_t>(cur & 0xFFFFFFFFULL), rep_row)) {
            return static_cast<uint32_t>(sl);
        }
    }
    return kEmptyRowId;
}

// Level-1 + Level-2 Fused Direct-SMEM Per-RG LocalDict Pre-Agg Kernel.
__launch_bounds__(256)
__global__ void LocalDictRgDirectSmemTwoLevelKernel(
    GaggDeviceCol key_col, GaggAggSet aggs, const uint64_t *global_filter, uint32_t chunks_per_seg,
    uint64_t *d_entries, AggSoaSet slot_soa, uint64_t cap_mask, uint64_t max_probe,
    uint32_t *d_need_grow) {
    extern __shared__ uint64_t s_dyn[];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    const uint32_t tid = threadIdx.x;
    const uint32_t seg_idx = blockIdx.y;
    const auto &fref = *key_col.d_flex;
    const auto &vn = fref.flex.vn;
    const auto &seg = vn.d_segs[seg_idx];
    const uint32_t d_rg = (seg.num_entries > 0u) ? seg.num_entries : 1u;
    if (tid == 0u) (void)LocalDictComputeLayout(aggs, s_agg_off);
    __syncthreads();

    auto *s_rep = reinterpret_cast<uint32_t *>(s_dyn);
    uint64_t *s_pool = s_dyn + ((d_rg + 1u) >> 1u);
    for (uint32_t c = tid; c < d_rg; c += kBlockThreads) s_rep[c] = kEmptyRowId;
    LocalDictInitPool(aggs, s_agg_off, s_pool, d_rg);
    __syncthreads();

    const uint64_t rows_per_chunk =
        (static_cast<uint64_t>(seg.row_count) + static_cast<uint64_t>(chunks_per_seg) - 1ULL) /
        static_cast<uint64_t>(chunks_per_seg);
    const uint64_t r_beg64 = static_cast<uint64_t>(blockIdx.x) * rows_per_chunk;
    const uint64_t seg_rows64 = static_cast<uint64_t>(seg.row_count);
    const uint32_t r_beg =
        (r_beg64 < seg_rows64) ? static_cast<uint32_t>(r_beg64) : seg.row_count;
    const uint32_t r_end =
        (r_beg64 + rows_per_chunk < seg_rows64) ? static_cast<uint32_t>(r_beg64 + rows_per_chunk)
                                                : seg.row_count;
    const auto sv = tenzza::storage::VNativeDictSegView::FromColView(vn, seg);
    const uint64_t seg_row_start = seg.row_start;
    for (uint32_t r_in = r_beg + tid; r_in < r_end; r_in += kBlockThreads) {
        const uint32_t r32 = static_cast<uint32_t>(seg_row_start + static_cast<uint64_t>(r_in));
        if (global_filter != nullptr && !RowIsValid(global_filter, r32)) continue;
        const uint32_t code = sv.ReadCode(r_in);
        atomicMin(&s_rep[code], r32);
        LocalDictAccumRowIntoPool(aggs, s_agg_off, s_pool, d_rg, code, r32);
    }
    __syncthreads();

    for (uint32_t c = tid; c < d_rg; c += kBlockThreads) {
        if (*reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) break;
        const uint32_t rep = s_rep[c];
        if (rep == kEmptyRowId) continue;
        const uint64_t h64 = LocalDictResolveCodeHash64(fref, seg_idx, c);
        const uint32_t sl =
            LocalDictProbeOrInsertGlobalSlot(key_col, rep, h64, d_entries, cap_mask, max_probe);
        if (sl == kEmptyRowId) {
            atomicOr(d_need_grow, 1u);
            break;
        }
        LocalDictMergePoolSlotToSoa(aggs, s_agg_off, s_pool, d_rg, c, slot_soa, sl);
    }
}

// Level-1 Tiled SMEM Combiner Kernel (used when D_rg <= 4096 exceeds direct 44 KiB SMEM).
__launch_bounds__(256)
__global__ void LocalDictRgSmemCombLevel1Kernel(
    GaggDeviceCol key_col, GaggAggSet aggs, const uint64_t *global_filter,
    const uint32_t *d_seg_entry_off, uint32_t chunks_per_seg, uint32_t smem_cap,
    uint32_t *d_rg_rep, AggSoaSet rg_soa) {
    extern __shared__ uint64_t s_dyn[];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    const uint32_t tid = threadIdx.x;
    const uint32_t seg_idx = blockIdx.y;
    const auto &fref = *key_col.d_flex;
    const auto &vn = fref.flex.vn;
    const auto &seg = vn.d_segs[seg_idx];
    const uint32_t seg_entry_base = d_seg_entry_off[seg_idx];
    if (tid == 0u) (void)LocalDictComputeLayout(aggs, s_agg_off);
    __syncthreads();

    auto *s_code = reinterpret_cast<uint32_t *>(s_dyn);
    auto *s_rep = s_code + smem_cap;
    uint64_t *s_pool = s_dyn + smem_cap;
    for (uint32_t s = tid; s < smem_cap; s += kBlockThreads) {
        s_code[s] = kEmptyRowId;
        s_rep[s] = kEmptyRowId;
    }
    LocalDictInitPool(aggs, s_agg_off, s_pool, smem_cap);
    __syncthreads();

    const uint32_t smem_mask = smem_cap - 1u;
    const uint64_t rows_per_chunk =
        (static_cast<uint64_t>(seg.row_count) + static_cast<uint64_t>(chunks_per_seg) - 1ULL) /
        static_cast<uint64_t>(chunks_per_seg);
    const uint64_t r_beg64 = static_cast<uint64_t>(blockIdx.x) * rows_per_chunk;
    const uint64_t seg_rows64 = static_cast<uint64_t>(seg.row_count);
    const uint32_t r_beg =
        (r_beg64 < seg_rows64) ? static_cast<uint32_t>(r_beg64) : seg.row_count;
    const uint32_t r_end =
        (r_beg64 + rows_per_chunk < seg_rows64) ? static_cast<uint32_t>(r_beg64 + rows_per_chunk)
                                                : seg.row_count;
    const auto sv = tenzza::storage::VNativeDictSegView::FromColView(vn, seg);
    const uint64_t seg_row_start = seg.row_start;
    for (uint32_t r_in = r_beg + tid; r_in < r_end; r_in += kBlockThreads) {
        const uint32_t r32 = static_cast<uint32_t>(seg_row_start + static_cast<uint64_t>(r_in));
        if (global_filter != nullptr && !RowIsValid(global_filter, r32)) continue;
        const uint32_t code = sv.ReadCode(r_in);
        const uint32_t slot = code & smem_mask;
        uint32_t cur = *reinterpret_cast<const volatile uint32_t *>(&s_code[slot]);
        if (cur == kEmptyRowId) {
            const uint32_t prev = atomicCAS(&s_code[slot], kEmptyRowId, code);
            cur = (prev == kEmptyRowId) ? code : prev;
        }
        if (cur == code) {
            atomicMin(&s_rep[slot], r32);
            LocalDictAccumRowIntoPool(aggs, s_agg_off, s_pool, smem_cap, slot, r32);
        } else {
            const uint32_t eidx = seg_entry_base + code;
            atomicMin(&d_rg_rep[eidx], r32);
            for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                AtomicAccumulateSingleAggToSoa(aggs.aggs[a], rg_soa.ptrs[a], eidx, r32);
            }
        }
    }
    __syncthreads();

    for (uint32_t s = tid; s < smem_cap; s += kBlockThreads) {
        const uint32_t code = s_code[s];
        const uint32_t rep = s_rep[s];
        if (code == kEmptyRowId || rep == kEmptyRowId) continue;
        const uint32_t eidx = seg_entry_base + code;
        atomicMin(&d_rg_rep[eidx], rep);
        LocalDictMergePoolSlotToSoa(aggs, s_agg_off, s_pool, smem_cap, s, rg_soa, eidx);
    }
}

// Level-2 Cross-RG Merge Kernel (O(sum(D_rg)) threads): merges active RG entries into global HT.
__launch_bounds__(256)
__global__ void LocalDictMergeRgEntriesLevel2Kernel(
    GaggDeviceCol key_col, GaggAggSet aggs, const uint32_t *d_seg_entry_off,
    const uint32_t *d_rg_rep, AggSoaSet rg_soa, uint64_t *d_entries, AggSoaSet slot_soa,
    uint64_t cap_mask, uint64_t max_probe, uint32_t *d_need_grow) {
    const uint32_t seg_idx = blockIdx.y;
    const uint32_t code = blockIdx.x * kBlockThreads + threadIdx.x;
    const auto &fref = *key_col.d_flex;
    const auto &seg = fref.flex.vn.d_segs[seg_idx];
    const uint32_t d_rg = (seg.num_entries > 0u) ? seg.num_entries : 1u;
    if (code >= d_rg || *reinterpret_cast<const volatile uint32_t *>(d_need_grow) != 0u) return;
    const uint32_t eidx = d_seg_entry_off[seg_idx] + code;
    const uint32_t rep = d_rg_rep[eidx];
    if (rep == kEmptyRowId) return;
    const uint64_t h64 = LocalDictResolveCodeHash64(fref, seg_idx, code);
    const uint32_t sl =
        LocalDictProbeOrInsertGlobalSlot(key_col, rep, h64, d_entries, cap_mask, max_probe);
    if (sl == kEmptyRowId) {
        atomicOr(d_need_grow, 1u);
        return;
    }
    LocalDictMergeSoaSlotToSoa(aggs, rg_soa, eidx, slot_soa, sl);
}


} // namespace

// Engine-side 2-level per-RG LocalDict SMEM pre-aggregation (zero N*4B global code allocation).
int32_t TryAggregateLocalDictTwoLevelSmem(
    hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, const uint64_t *global_filter_or_null,
    uint64_t expected_ndv, uint64_t &out_groups, DeviceBuf &d_rep_rows_out,
    DeviceBuf &d_soa_buf_out, AggSoaSet &soa_out, ScratchBudgetTracker &tracker,
    DeviceBuf *d_row_gids_out, std::vector<DeviceBuf> *deferred_free_or_null, bool skip_distinct,
    bool &handled_out) {
    handled_out = false;
    if (num_rows == 0ULL || d_row_ids_or_null != nullptr || d_row_gids_out != nullptr ||
        ctx.keys.num_keys != 1u || ctx.has_any_var || (ctx.has_any_distinct && !skip_distinct) ||
        ctx.aggs.num_aggs == 0u || ctx.aggs.num_aggs > TENZZA_AGG_MAX_AGGS) {
        return TENZZA_AGG_OK;
    }
    const GaggDeviceCol &key_col = ctx.keys.cols[0];
    const auto *vn = ctx.key_host_vnative[0];
    if (key_col.is_flex_varchar != 1u || key_col.d_flex == nullptr || vn == nullptr ||
        vn->num_segs == 0u || vn->num_segs > 65535u || vn->h_segs.size() != vn->num_segs ||
        vn->total_rows != num_rows) {
        return TENZZA_AGG_OK;
    }

    uint16_t agg_off[TENZZA_AGG_MAX_AGGS]{};
    const uint32_t wps = LocalDictComputeLayout(ctx.aggs, agg_off);
    if (wps == 0u) return TENZZA_AGG_OK;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) return TENZZA_AGG_OK;
        if (ad.agg_op != TENZZA_AGG_OP_COUNT_STAR &&
            (ad.val_col.is_flex_varchar != 0u || ad.val_col.data == nullptr ||
             ((ad.agg_op == TENZZA_AGG_OP_MIN || ad.agg_op == TENZZA_AGG_OP_MAX) &&
              IsRowIdMinMaxCol(ad.val_col)))) {
            return TENZZA_AGG_OK;
        }
    }

    std::vector<uint32_t> h_seg_entry_off(vn->num_segs + 1u, 0u);
    uint32_t max_d_rg = 0u;
    uint32_t max_seg_rows = 0u;
    uint64_t total_entries = 0ULL;
    for (uint32_t s = 0u; s < vn->num_segs; ++s) {
        const auto &seg = vn->h_segs[s];
        if (!tenzza::storage::IsStrictDictSeg(seg, vn->d_fsst_syms, vn->d_fsst_slens)) {
            return TENZZA_AGG_OK;
        }
        const uint32_t d_rg = (seg.num_entries > 0u) ? seg.num_entries : 1u;
        if (d_rg > kLocalDictTwoLevelMaxRgEntries) return TENZZA_AGG_OK;
        h_seg_entry_off[s] = static_cast<uint32_t>(total_entries);
        total_entries += static_cast<uint64_t>(d_rg);
        if (total_entries > 16777216ULL) return TENZZA_AGG_OK;
        max_d_rg = std::max(max_d_rg, d_rg);
        max_seg_rows = std::max(max_seg_rows, seg.row_count);
    }
    h_seg_entry_off[vn->num_segs] = static_cast<uint32_t>(total_entries);
    if (total_entries == 0ULL || total_entries > num_rows + static_cast<uint64_t>(vn->num_segs)) {
        return TENZZA_AGG_OK;
    }

    const size_t direct_smem_bytes =
        static_cast<size_t>((max_d_rg + 1u) >> 1u) * sizeof(uint64_t) +
        static_cast<size_t>(max_d_rg) * static_cast<size_t>(wps) * sizeof(uint64_t);
    const bool use_direct_smem = (direct_smem_bytes <= kLocalDictTwoLevelMaxSmemBytes);

    uint32_t comb_smem_cap = 0u;
    size_t comb_smem_bytes = 0u;
    if (!use_direct_smem) {
        const size_t bytes_per_slot = (static_cast<size_t>(wps) + 1u) * sizeof(uint64_t);
        const uint32_t max_slots =
            static_cast<uint32_t>(kLocalDictTwoLevelMaxSmemBytes / bytes_per_slot);
        comb_smem_cap = 512u;
        while (comb_smem_cap > 32u && comb_smem_cap > max_slots) comb_smem_cap >>= 1u;
        if (comb_smem_cap < 32u || comb_smem_cap > max_slots) return TENZZA_AGG_OK;
        comb_smem_bytes = static_cast<size_t>(comb_smem_cap) * bytes_per_slot;
        const size_t rg_soa_est =
            EstimateAggSoaBytes(ctx.aggs, total_entries, false, true) +
            static_cast<size_t>(total_entries) * sizeof(uint32_t);
        if (static_cast<uint64_t>(rg_soa_est) > kFusedMultiAggMaxSoaBytes ||
            (tracker.budget_bytes > 0ULL && !tracker.CanReserve(rg_soa_est + 65536u))) {
            return TENZZA_AGG_OK;
        }
    }

    uint32_t chunks_per_seg = 1u;
    if (vn->num_segs < 64u && max_seg_rows >= 32768u) {
        chunks_per_seg = std::min<uint32_t>(
            std::min<uint32_t>(32u, std::max<uint32_t>(1u, 128u / vn->num_segs)),
            std::max<uint32_t>(1u, max_seg_rows / 16384u));
    }

    DeviceBuf d_flags, d_seg_entry_off, d_rg_rep, d_rg_soa_buf, d_entries, d_slot_soa_buf;
    StreamSyncGuard stream_guard;
    if (!d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;

    AggSoaSet rg_soa{};
    if (!use_direct_smem) {
        const size_t off_bytes = h_seg_entry_off.size() * sizeof(uint32_t);
        const size_t rep_bytes = static_cast<size_t>(total_entries) * sizeof(uint32_t);
        const size_t rg_soa_bytes = EstimateAggSoaBytes(ctx.aggs, total_entries, false, true);
        if (!d_seg_entry_off.Alloc(off_bytes, &tracker) || !d_rg_rep.Alloc(rep_bytes, &tracker) ||
            !d_rg_soa_buf.Alloc(rg_soa_bytes, &tracker)) {
            return TENZZA_AGG_OK;
        }
        BumpAlloc rba(d_rg_soa_buf.As<uint8_t>(), d_rg_soa_buf.bytes);
        if (!AllocAndInitAggSoa(ctx.aggs, total_entries, rba, stream, rg_soa, false, true) ||
            !StageH2DAsync(d_seg_entry_off.ptr, h_seg_entry_off.data(), off_bytes, stream) ||
            HipFail(hipMemsetAsync(d_rg_rep.ptr, 0xFF, rep_bytes, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        stream_guard.Arm(stream);
        dim3 grid1(chunks_per_seg, vn->num_segs, 1u);
        LocalDictRgSmemCombLevel1Kernel<<<grid1, kBlockThreads, comb_smem_bytes, stream>>>(
            key_col, ctx.aggs, global_filter_or_null, d_seg_entry_off.As<uint32_t>(),
            chunks_per_seg, comb_smem_cap, d_rg_rep.As<uint32_t>(), rg_soa);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const uint64_t seed_ndv = std::max<uint64_t>(
        static_cast<uint64_t>(max_d_rg),
        (expected_ndv > 0ULL) ? std::min<uint64_t>(expected_ndv, total_entries) : 64ULL);
    const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, total_entries * 4ULL));
    uint64_t ht_cap = std::min<uint64_t>(max_ht, NextPow2(std::max<uint64_t>(64ULL, seed_ndv * 2ULL)));

    AggSoaSet slot_soa{};
    uint32_t ng = 0u;
    for (;;) {
        const size_t slot_soa_bytes = EstimateAggSoaBytes(ctx.aggs, ht_cap, false, true);
        if (ht_cap > kFusedMultiAggMaxCap ||
            static_cast<uint64_t>(slot_soa_bytes) > kFusedMultiAggMaxSoaBytes ||
            (tracker.budget_bytes > 0ULL &&
             !tracker.CanReserve(slot_soa_bytes + static_cast<size_t>(ht_cap) * sizeof(uint64_t) +
                                 65536u)) ||
            !d_entries.Alloc(static_cast<size_t>(ht_cap) * sizeof(uint64_t), &tracker) ||
            !d_slot_soa_buf.Alloc(slot_soa_bytes, &tracker)) {
            return TENZZA_AGG_OK;
        }
        BumpAlloc sba(d_slot_soa_buf.As<uint8_t>(), d_slot_soa_buf.bytes);
        if (!AllocAndInitAggSoa(ctx.aggs, ht_cap, sba, stream, slot_soa, false, true) ||
            HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                   static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        stream_guard.Arm(stream);
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);
        if (use_direct_smem) {
            dim3 grid(chunks_per_seg, vn->num_segs, 1u);
            LocalDictRgDirectSmemTwoLevelKernel<<<grid, kBlockThreads, direct_smem_bytes, stream>>>(
                key_col, ctx.aggs, global_filter_or_null, chunks_per_seg, d_entries.As<uint64_t>(),
                slot_soa, ht_cap - 1ULL, max_probe, &flags[0]);
        } else {
            const uint32_t bx = std::max<uint32_t>(1u, (max_d_rg + kBlockThreads - 1u) / kBlockThreads);
            dim3 grid2(bx, vn->num_segs, 1u);
            LocalDictMergeRgEntriesLevel2Kernel<<<grid2, kBlockThreads, 0, stream>>>(
                key_col, ctx.aggs, d_seg_entry_off.As<uint32_t>(), d_rg_rep.As<uint32_t>(), rg_soa,
                d_entries.As<uint64_t>(), slot_soa, ht_cap - 1ULL, max_probe, &flags[0]);
        }
        LocalCountOccupiedKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                                   stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        stream_guard.Disarm();
        std::memcpy(h_f, h_meta, sizeof(h_f));
        if (h_f[0] != 0u) {
            d_entries.Reset();
            d_slot_soa_buf.Reset();
            ht_cap <<= 1u;
            if (ht_cap > max_ht) return TENZZA_AGG_ERR_OVERFLOW;
            continue;
        }
        ng = h_f[1];
        break;
    }

    handled_out = true;
    out_groups = ng;
    if (ng == 0u) return TENZZA_AGG_OK;

    if (!d_rep_rows_out.Alloc(static_cast<size_t>(ng) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, ng, false);
    if (!d_soa_buf_out.Alloc(soa_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf_out.As<uint8_t>(), d_soa_buf_out.bytes);
    if (!AllocAndInitAggSoa(ctx.aggs, ng, ba, stream, soa_out, false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    stream_guard.Arm(stream);
    LocalCompactSlotsMultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                      0, stream>>>(
        ctx.aggs, d_entries.As<uint64_t>(), slot_soa, ht_cap, nullptr,
        d_rep_rows_out.As<uint32_t>(), soa_out, &flags[1]);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const bool eager_free = (tracker.budget_bytes > 0ULL);
    if (deferred_free_or_null != nullptr && !eager_free) {
        auto defer_buf = [&](DeviceBuf &b) {
            if (b.ptr != nullptr) deferred_free_or_null->push_back(std::move(b));
        };
        defer_buf(d_slot_soa_buf);
        defer_buf(d_entries);
        defer_buf(d_rg_soa_buf);
        defer_buf(d_rg_rep);
        defer_buf(d_seg_entry_off);
        defer_buf(d_flags);
        stream_guard.Disarm();
        return TENZZA_AGG_OK;
    }
    if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    stream_guard.Disarm();
    return TENZZA_AGG_OK;
}

int32_t AggregateRowsIntoSoa(hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
                             const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                             const uint64_t *global_filter_or_null, uint64_t expected_ndv,
                             uint64_t &out_groups, DeviceBuf &d_rep_rows_out,
                             DeviceBuf &d_soa_buf_out, AggSoaSet &soa_out,
                             ScratchBudgetTracker &tracker,
                             DeviceBuf *d_row_gids_out,
                             std::vector<DeviceBuf> *deferred_free_or_null,
                             bool skip_distinct) {
    out_groups = 0ULL;
    if (d_row_gids_out != nullptr) d_row_gids_out->Reset();
    if (num_rows == 0ULL) return TENZZA_AGG_OK;

    // 2-Level Per-RG LocalDict SMEM Pre-Agg (zero N*4B global code/slot allocation).
    bool local_dict_handled = false;
    const int32_t ld_rc = TryAggregateLocalDictTwoLevelSmem(
        stream, h_meta, ctx, d_row_ids_or_null, num_rows, global_filter_or_null, expected_ndv,
        out_groups, d_rep_rows_out, d_soa_buf_out, soa_out, tracker, d_row_gids_out,
        deferred_free_or_null, skip_distinct, local_dict_handled);
    if (local_dict_handled || ld_rc != TENZZA_AGG_OK) return ld_rc;

    bool use_fused_cstar = IsPureFusedCountStar(ctx.aggs) && (d_row_gids_out == nullptr);
    bool inline_pair32 = false;
    bool use_inline64 = CanUseInlineFixed64Key(ctx.keys, inline_pair32);
    bool use_inline128 = !use_inline64 && CanUseInlineFixed2Key128(ctx.keys);
    bool fused_ma_has_vmm = false;
    bool use_fused_multi_agg =
        !use_fused_cstar && (use_inline64 || use_inline128) &&
        CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm) &&
        !(use_inline128 && fused_ma_has_vmm);
    const bool ma_write_slots =
        (ctx.has_any_distinct && !skip_distinct) || (d_row_gids_out != nullptr);
    bool skip_row_slots_inline64_distinct = false;
    if (use_inline64 && !use_fused_cstar && d_row_gids_out == nullptr && !ctx.has_any_var &&
        ctx.has_any_distinct && !skip_distinct && num_rows >= 65536ULL &&
        num_rows < 0xFFFFFFFFULL && (use_fused_multi_agg || !HasAnyNonDistinctAgg(ctx.aggs))) {
        bool all_direct_fixed64 = true;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (ad.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            if (ad.distinct_tier_hint == TENZZA_AGG_DISTINCT_SORT_DEDUP ||
                ad.val_col.dtype == TENZZA_DTYPE_I128 ||
                ad.val_transform != TENZZA_AGG_VAL_IDENTITY ||
                ad.val_col.is_flex_varchar != 0u || ad.val_col.data == nullptr ||
                !IsFixed64EncodableDType(ad.val_col.dtype) ||
                CanPackDistinctValAsU32(ad.val_col)) {
                all_direct_fixed64 = false;
                break;
            }
        }
        skip_row_slots_inline64_distinct = all_direct_fixed64;
    }

    DeviceBuf d_row_slots;
    DeviceBuf d_flags;
    if (!d_flags.Alloc(sizeof(uint32_t) * 2u, &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const bool need_row_slots_init =
        !skip_row_slots_inline64_distinct &&
        ((!use_fused_cstar && !use_fused_multi_agg) || (use_fused_multi_agg && ma_write_slots));
    if (need_row_slots_init) {
        if (!d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }

    const uint64_t init_slot_bytes =
        use_inline64 ? (sizeof(uint64_t) + sizeof(uint32_t) + (use_fused_cstar ? sizeof(uint64_t) : 0u))
                     : (use_inline128 ? (3u * sizeof(uint64_t) + (use_fused_cstar ? sizeof(uint64_t) : 0u))
                                      : (sizeof(uint64_t) + (use_fused_cstar ? sizeof(uint64_t) : 0u)));

    const uint64_t init_ndv = (expected_ndv > 0ULL) ? std::min<uint64_t>(expected_ndv, num_rows)
                                                    : std::min<uint64_t>(num_rows, 65536ULL);
    uint64_t ht_cap = NextPow2(std::max<uint64_t>(64ULL, init_ndv * 2ULL));
    if (tracker.budget_bytes > 0ULL && tracker.budget_bytes > tracker.current_bytes) {
        const uint64_t max_init_cap =
            ((tracker.budget_bytes - tracker.current_bytes) / 2ULL) / init_slot_bytes;
        while (ht_cap > 64ULL && ht_cap > max_init_cap) ht_cap >>= 1u;
    } else if (tracker.budget_bytes == 0ULL) {
        const uint64_t total_b = CachedDeviceTotalVramBytes();
        if (total_b > 0ULL) {
            const uint64_t max_init_cap = (total_b / 8ULL) / init_slot_bytes;
            while (ht_cap > 64ULL && ht_cap > max_init_cap) ht_cap >>= 1u;
        }
    }
    const uint64_t max_ht = NextPow2(std::max<uint64_t>(128ULL, num_rows * 4ULL));
    DeviceBuf d_entries;
    DeviceBuf d_k0;
    DeviceBuf d_k1;
    DeviceBuf d_inline_keys;
    DeviceBuf d_inline_rep;
    DeviceBuf d_slot_cnt;
    DeviceBuf d_slot_soa_buf;
    AggSoaSet slot_soa{};
    uint32_t ng = 0u;
    const uint32_t igrid =
        std::min<uint32_t>(kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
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
        if (!use_inline64 && skip_row_slots_inline64_distinct) {
            skip_row_slots_inline64_distinct = false;
            if (!d_row_slots.ptr &&
                !d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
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
                const uint64_t total_b = CachedDeviceTotalVramBytes();
                if (total_b > 0ULL && static_cast<uint64_t>(need_128) > total_b / 6ULL) {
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
            bool ma_ok = (use_inline64 || (use_inline128 && !fused_ma_has_vmm)) &&
                         (ht_cap <= kFusedMultiAggMaxCap);
            const uint64_t slot_soa_slots = use_inline64 ? (ht_cap + 1ULL) : ht_cap;
            const size_t slot_soa_bytes =
                ma_ok ? EstimateAggSoaBytes(ctx.aggs, slot_soa_slots, /*alloc_welford=*/false,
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
                const uint64_t total_b = CachedDeviceTotalVramBytes();
                if (total_b > 0ULL && static_cast<uint64_t>(slot_soa_bytes) > total_b / 8ULL) {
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
                if (HasAnyNonDistinctAgg(ctx.aggs)) {
                    skip_row_slots_inline64_distinct = false;
                }
                if (!skip_row_slots_inline64_distinct && !d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        if (use_fused_cstar) {
            const size_t cnt_slots = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (!d_slot_cnt.Alloc(cnt_slots * sizeof(uint64_t), &tracker)) {
                use_fused_cstar = false;
                if (!d_row_slots.ptr &&
                    !d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t), &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        auto *flags = d_flags.As<uint32_t>();
        const uint64_t max_probe = (ht_cap >= max_ht) ? ht_cap : std::min<uint64_t>(ht_cap, 256ULL);
        if (use_fused_cstar) {
            const size_t cnt_slots = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (HipFail(hipMemsetAsync(d_slot_cnt.ptr, 0, cnt_slots * sizeof(uint64_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        if (use_inline64) {
            if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_inline_rep.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap + 1ULL) * sizeof(uint32_t),
                                       stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                uint32_t *d_rs_ptr = ma_write_slots ? d_row_slots.As<uint32_t>() : nullptr;
                const bool has_vx = HasAnyValTransform(ctx.aggs);
                if (fused_ma_has_vmm) {
                    LocalInsertInline64MultiAggVarcharKernel<<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa, ht_cap,
                        max_probe, d_rs_ptr, &flags[0], inline_pair32 ? 1u : 0u);
                } else {
                    const uint32_t comb_wps =
                        LocalCombTotalWords(ctx.aggs, num_rows <= kLocalMultiNarrowMaxRows);
                    auto launch_local_ma = [&](auto p32_tag, auto vx_tag) {
                        constexpr bool kP32 = decltype(p32_tag)::value;
                        constexpr bool kVx = decltype(vx_tag)::value;
                        if (comb_wps > 0u && comb_wps * 512u <= kLocalMultiCombPoolWords) {
                            LocalInsertInline64MultiAggKernel<kP32, kVx, 512u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null,
                                    num_rows, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe,
                                    d_rs_ptr, &flags[0]);
                        } else if (comb_wps > 0u && comb_wps * 256u <= kLocalMultiCombPoolWords) {
                            LocalInsertInline64MultiAggKernel<kP32, kVx, 256u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null,
                                    num_rows, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe,
                                    d_rs_ptr, &flags[0]);
                        } else {
                            LocalInsertInline64MultiAggKernel<kP32, kVx, 128u>
                                <<<igrid, kBlockThreads, 0, stream>>>(
                                    ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null,
                                    num_rows, d_inline_keys.As<uint64_t>(),
                                    d_inline_rep.As<uint32_t>(), slot_soa, ht_cap, max_probe,
                                    d_rs_ptr, &flags[0]);
                        }
                    };
                    if (inline_pair32) {
                        if (has_vx) launch_local_ma(std::true_type{}, std::true_type{});
                        else launch_local_ma(std::true_type{}, std::false_type{});
                    } else {
                        if (has_vx) launch_local_ma(std::false_type{}, std::true_type{});
                        else launch_local_ma(std::false_type{}, std::false_type{});
                    }
                }
            } else if (use_fused_cstar) {
                if (inline_pair32) {
                    LocalInsertInline64Kernel<true, true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                        d_slot_cnt.As<uint64_t>(), ht_cap, max_probe, nullptr, &flags[0]);
                } else {
                    LocalInsertInline64Kernel<false, true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                        d_slot_cnt.As<uint64_t>(), ht_cap, max_probe, nullptr, &flags[0]);
                }
            } else if (inline_pair32) {
                LocalInsertInline64Kernel<true, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), nullptr, ht_cap,
                    max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
            } else {
                LocalInsertInline64Kernel<false, false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), nullptr, ht_cap,
                    max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
            }
            LocalCountOccupiedInline64Kernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                               kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap, &flags[1]);
        } else if (use_inline128) {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                if (HasAnyValTransform(ctx.aggs)) {
                    LocalInsertInline128MultiAggKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        slot_soa, ht_cap - 1ULL, max_probe,
                        ma_write_slots ? d_row_slots.As<uint32_t>() : nullptr, &flags[0]);
                } else {
                    LocalInsertInline128MultiAggKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs, global_filter_or_null, d_row_ids_or_null, num_rows,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        slot_soa, ht_cap - 1ULL, max_probe,
                        ma_write_slots ? d_row_slots.As<uint32_t>() : nullptr, &flags[0]);
                }
            } else if (use_fused_cstar) {
                LocalInsertInline128Kernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                    d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL, max_probe, nullptr, &flags[0]);
            } else {
                LocalInsertInline128Kernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), nullptr,
                    ht_cap - 1ULL, max_probe, d_row_slots.As<uint32_t>(), &flags[0]);
            }
            LocalCountOccupiedKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                       0, stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        } else {
            if (HipFail(hipMemsetAsync(d_entries.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, sizeof(uint32_t) * 2u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_cstar) {
                LocalInsertRowsKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL, max_probe,
                    nullptr, &flags[0]);
            } else {
                LocalInsertRowsKernel<false><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, global_filter_or_null, d_row_ids_or_null, num_rows,
                    d_entries.As<uint64_t>(), nullptr, ht_cap - 1ULL, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0]);
            }
            LocalCountOccupiedKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads,
                                       0, stream>>>(d_entries.As<uint64_t>(), ht_cap, &flags[1]);
        }
        uint32_t h_f[2] = {0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_meta, flags, sizeof(uint32_t) * 2u, hipMemcpyDeviceToHost,
                                   stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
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
            const uint64_t grow_shift = (ht_cap * 4ULL <= max_ht && ht_cap < num_rows) ? 2u : 1u;
            ht_cap <<= grow_shift;
            if (ht_cap > max_ht) return TENZZA_AGG_ERR_OVERFLOW;
            continue;
        }
        ng = h_f[1];
        break;
    }

    out_groups = ng;
    if (ng == 0u) return TENZZA_AGG_OK;

    if (!d_rep_rows_out.Alloc(static_cast<size_t>(ng) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, ng, /*alloc_welford=*/false);
    if (!d_soa_buf_out.Alloc(soa_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf_out.As<uint8_t>(), d_soa_buf_out.bytes);
    if (!AllocAndInitAggSoa(ctx.aggs, ng, ba, stream, soa_out, /*alloc_welford=*/false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_slot_gid;
    StreamSyncGuard stream_guard;
    auto *flags = d_flags.As<uint32_t>();
    if (HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 2u, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    stream_guard.Arm(stream);
    const bool eager_free = (tracker.budget_bytes > 0ULL);
    auto finish_agg_return = [&]() -> int32_t {
        if (deferred_free_or_null != nullptr && !eager_free) {
            auto defer_buf = [&](DeviceBuf &b) {
                if (b.ptr != nullptr) deferred_free_or_null->push_back(std::move(b));
            };
            defer_buf(d_slot_gid);
            defer_buf(d_slot_soa_buf);
            defer_buf(d_slot_cnt);
            defer_buf(d_inline_rep);
            defer_buf(d_inline_keys);
            defer_buf(d_k1);
            defer_buf(d_k0);
            defer_buf(d_entries);
            defer_buf(d_flags);
            defer_buf(d_row_slots);
            stream_guard.Disarm();
            return TENZZA_AGG_OK;
        }
        if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        stream_guard.Disarm();
        return TENZZA_AGG_OK;
    };

    auto run_inline64_distinct_all = [&]() -> int32_t {
        InlineKeyGidLookup lk{};
        lk.keys = ctx.keys;
        lk.d_inline_keys = d_inline_keys.As<uint64_t>();
        lk.d_slot_gid = d_slot_gid.As<uint32_t>();
        lk.ht_cap = ht_cap;
        lk.pair32 = inline_pair32 ? 1u : 0u;
        bool gids_materialized = false;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            if (ng == 1u) {
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null,
                    nullptr, num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
                if (drc != TENZZA_AGG_OK) return drc;
                continue;
            }
            if (!gids_materialized) {
                const int32_t irc = TryComputeDistinctDirectFixed64InlineKey(
                    stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null, lk,
                    num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
                if (irc == TENZZA_AGG_OK) continue;
                if (irc != TENZZA_AGG_ERR_UNSUPPORTED) return irc;
                if (!d_row_slots.Alloc(static_cast<size_t>(num_rows) * sizeof(uint32_t),
                                       &tracker)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
                const uint32_t mgrid = std::min<uint32_t>(
                    kInsertMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
                if (!LaunchMaterializeInlineKeyGids(stream, mgrid, lk, global_filter_or_null,
                                                    d_row_ids_or_null, num_rows,
                                                    d_row_slots.As<uint32_t>())) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                stream_guard.Arm(stream);
                gids_materialized = true;
                if (eager_free) {
                    if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    stream_guard.Disarm();
                    d_inline_keys.Reset();
                    d_slot_gid.Reset();
                }
            }
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null,
                d_row_slots.As<uint32_t>(), num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
        }
        return TENZZA_AGG_OK;
    };

    if (use_fused_multi_agg) {
        if (ctx.has_any_var) {
            const int32_t vrc =
                use_inline64
                    ? LaunchInline64VarPass2(stream, ctx.keys, ctx.aggs, global_filter_or_null,
                                             d_row_ids_or_null, num_rows,
                                             d_inline_keys.As<uint64_t>(), ht_cap, slot_soa)
                    : LaunchInline128VarPass2(stream, ctx.keys, ctx.aggs, global_filter_or_null,
                                              d_row_ids_or_null, num_rows,
                                              d_entries.As<uint64_t>(), d_k0.As<uint64_t>(),
                                              d_k1.As<uint64_t>(), ht_cap, slot_soa);
            if (vrc != TENZZA_AGG_OK) return vrc;
        }
        if (ma_write_slots) {
            const size_t slot_gid_count =
                static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
            if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
            if (skip_row_slots_inline64_distinct &&
                HipFail(hipMemsetAsync(d_slot_gid.ptr, 0xFF, slot_gid_count * sizeof(uint32_t),
                                       stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
        uint32_t *d_sg_ptr = ma_write_slots ? d_slot_gid.As<uint32_t>() : nullptr;
        if (use_inline64) {
            LocalCompactInline64MultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                 kBlockThreads, 0, stream>>>(
                ctx.aggs, d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), slot_soa,
                ht_cap, d_sg_ptr, d_rep_rows_out.As<uint32_t>(), soa_out, &flags[1]);
        } else {
            LocalCompactSlotsMultiAggKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                              kBlockThreads, 0, stream>>>(
                ctx.aggs, d_entries.As<uint64_t>(), slot_soa, ht_cap, d_sg_ptr,
                d_rep_rows_out.As<uint32_t>(), soa_out, &flags[1]);
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (ma_write_slots) {
            if (skip_row_slots_inline64_distinct) {
                if (eager_free) {
                    if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    stream_guard.Disarm();
                    d_inline_rep.Reset();
                    d_slot_soa_buf.Reset();
                }
                const int32_t drc = run_inline64_distinct_all();
                if (drc != TENZZA_AGG_OK) return drc;
                return finish_agg_return();
            }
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
            const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(num_rows));
            LocalMapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), num_rows,
                d_row_slots.As<uint32_t>());
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
            if (eager_free) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_slot_gid.Reset();
            }
            if (ctx.has_any_distinct && !skip_distinct) {
                for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                    if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                    const int32_t drc = ComputeCountDistinctForGroups(
                        stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null,
                        d_row_slots.As<uint32_t>(), num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
                    if (drc != TENZZA_AGG_OK) return drc;
                }
            }
            if (d_row_gids_out != nullptr) {
                *d_row_gids_out = std::move(d_row_slots);
            }
        }
        return finish_agg_return();
    }

    if (use_fused_cstar) {
        if (use_inline64) {
            LocalCompactInline64WithCountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                                  kBlockThreads, 0, stream>>>(
                d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(),
                d_slot_cnt.As<uint64_t>(), ht_cap, d_rep_rows_out.As<uint32_t>(),
                soa_out.ptrs[0].u64_a, &flags[1]);
        } else {
            LocalCompactSlotsWithCountKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                               kBlockThreads, 0, stream>>>(
                d_entries.As<uint64_t>(), d_slot_cnt.As<uint64_t>(), ht_cap,
                d_rep_rows_out.As<uint32_t>(), soa_out.ptrs[0].u64_a, &flags[1]);
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        return finish_agg_return();
    }

    const size_t slot_gid_count = static_cast<size_t>(use_inline64 ? (ht_cap + 1ULL) : ht_cap);
    if (!d_slot_gid.Alloc(slot_gid_count * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (skip_row_slots_inline64_distinct &&
        HipFail(hipMemsetAsync(d_slot_gid.ptr, 0xFF, slot_gid_count * sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (use_inline64) {
        LocalCompactInline64SlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)),
                                          kBlockThreads, 0, stream>>>(
            d_inline_keys.As<uint64_t>(), d_inline_rep.As<uint32_t>(), ht_cap,
            d_slot_gid.As<uint32_t>(), d_rep_rows_out.As<uint32_t>(), &flags[1]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (skip_row_slots_inline64_distinct) {
            if (eager_free) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_inline_rep.Reset();
            }
            const int32_t drc = run_inline64_distinct_all();
            if (drc != TENZZA_AGG_OK) return drc;
            return finish_agg_return();
        }
        if (eager_free) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
        }
    } else {
        LocalCompactSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(ht_cap)), kBlockThreads, 0,
                                  stream>>>(d_entries.As<uint64_t>(), ht_cap,
                                            d_slot_gid.As<uint32_t>(),
                                            d_rep_rows_out.As<uint32_t>(), &flags[1]);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (eager_free) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
        }
    }

    const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(num_rows));
    const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
    if (HasAnyNonDistinctAgg(ctx.aggs)) {
        LocalAggregateRowsKernel<<<agrid, kBlockThreads, 0, stream>>>(
            ctx.aggs, d_row_ids_or_null, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(),
            num_rows, ng, soa_out);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        stream_guard.Arm(stream);
    }

    if (ctx.has_any_var || ctx.has_any_distinct || d_row_gids_out != nullptr) {
        LocalMapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
            d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), num_rows,
            d_row_slots.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        stream_guard.Arm(stream);
        if (eager_free) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Disarm();
            d_slot_gid.Reset();
        }
        if (ctx.has_any_var) {
            LocalVariancePass2Kernel<<<agrid, kBlockThreads, 0, stream>>>(
                ctx.aggs, d_row_ids_or_null, d_row_slots.As<uint32_t>(), num_rows, soa_out);
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            stream_guard.Arm(stream);
        }
        if (ctx.has_any_distinct && !skip_distinct) {
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, h_meta, ctx.aggs.aggs[a], global_filter_or_null, d_row_ids_or_null,
                    d_row_slots.As<uint32_t>(), num_rows, ng, soa_out.ptrs[a].u64_a, tracker);
                if (drc != TENZZA_AGG_OK) return drc;
            }
        }
        if (d_row_gids_out != nullptr) {
            *d_row_gids_out = std::move(d_row_slots);
        }
    }
    return finish_agg_return();
}


bool LaunchLocalCountOccupied(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                              uint64_t cap, uint32_t *d_cnt) {
    LocalCountOccupiedKernel<<<grid, kBlockThreads, 0, stream>>>(d_entries, cap, d_cnt);
    return !HipFail(hipGetLastError());
}

bool LaunchLocalCompactSlots(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                             uint64_t cap, uint32_t *d_slot_gid, uint32_t *d_rep_rows,
                             uint32_t *d_cursor) {
    LocalCompactSlotsKernel<<<grid, kBlockThreads, 0, stream>>>(d_entries, cap, d_slot_gid,
                                                                d_rep_rows, d_cursor);
    return !HipFail(hipGetLastError());
}

bool LaunchLocalCompactSlotsWithCount(hipStream_t stream, uint32_t grid, const uint64_t *d_entries,
                                      const uint64_t *d_slot_cnt, uint64_t cap,
                                      uint32_t *d_rep_rows, uint64_t *d_counts_out,
                                      uint32_t *d_cursor) {
    LocalCompactSlotsWithCountKernel<<<grid, kBlockThreads, 0, stream>>>(
        d_entries, d_slot_cnt, cap, d_rep_rows, d_counts_out, d_cursor);
    return !HipFail(hipGetLastError());
}

bool LaunchLocalVariancePass2(hipStream_t stream, uint32_t grid, const GaggAggSet &aggs,
                              const uint32_t *d_row_ids_or_null, const uint32_t *d_row_gids,
                              uint64_t num_rows, const AggSoaSet &soa) {
    LocalVariancePass2Kernel<<<grid, kBlockThreads, 0, stream>>>(aggs, d_row_ids_or_null,
                                                                 d_row_gids, num_rows, soa);
    return !HipFail(hipGetLastError());
}

} // namespace tenzza::agg
