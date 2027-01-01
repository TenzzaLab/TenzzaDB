// SPDX-License-Identifier: Apache-2.0
// Hardware-adaptive L2-resident batched GPU radix-partitioned GroupBy Pass-2
// build/var/finalize kernels, host orchestrator, and inline64/128 VarPass2 launchers.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe, zero spin-locks).
#pragma once

#include "ops/agg/grouped_agg_l2_part.hpp"

namespace tenzza::agg {
namespace {

// Pass 2: Unified Batched Multi-Partition L2-Resident Build + VarPass2 + Finalize

struct L2RadixOutDesc {
    uint64_t capacity_groups = 0ULL;
    uint32_t *d_rep_out = nullptr;
    uint8_t decode_inline_keys = 0u;
    uint8_t has_out_keys = 0u;
    uint8_t _pad[6]{};
    void *out_key_data[TENZZA_AGG_MAX_KEYS]{};
    uint64_t *out_key_valid[TENZZA_AGG_MAX_KEYS]{};
    void *out_agg_data[TENZZA_AGG_MAX_AGGS]{};
    uint64_t *out_agg_valid[TENZZA_AGG_MAX_AGGS]{};
    int32_t out_agg_dtype[TENZZA_AGG_MAX_AGGS]{};
    uint32_t *d_vbest_out[TENZZA_AGG_MAX_AGGS]{};
};

struct L2CompactArgs {
    GaggKeySet keys;
    GaggAggSet aggs;
    L2RadixOutDesc out;
    AggSoaSet batch_soa;
    InlineKeyPackPlan kp;
};

template <int kKeyMode, bool kFusedCount, bool kHasVarcharMm, bool kValXform>
__launch_bounds__(256, 2)
__global__ void L2RadixBatchBuildKernel(
    const L2CompactArgs *__restrict__ d_args,
    const uint64_t *d_part_k0_or_null, const uint64_t *d_part_k1_or_null,
    const uint32_t *d_part_k1_u32_or_null, const uint8_t *d_part_nm_or_null,
    const uint32_t *d_part_rows_or_null, const uint32_t *d_part_off, uint32_t part_start,
    uint64_t *d_batch_main, uint32_t *d_batch_rep_or_null, uint64_t *d_batch_k0_or_null,
    uint64_t *d_batch_k1_or_null, uint64_t part_ht_cap, uint64_t max_probe,
    uint32_t *d_batch_overflow) {
    const GaggKeySet &keys = d_args->keys;
    const GaggAggSet &aggs = d_args->aggs;
    const AggSoaSet &batch_soa = d_args->batch_soa;
    const InlineKeyPackPlan &kp = d_args->kp;
    (void)keys;
    (void)kp;
    (void)d_part_k1_or_null;
    (void)d_part_k1_u32_or_null;
    (void)d_part_nm_or_null;
    (void)d_batch_rep_or_null;
    (void)d_batch_k0_or_null;
    (void)d_batch_k1_or_null;

    const uint32_t b = blockIdx.y;
    const uint32_t p = part_start + b;
    const uint32_t p_begin = d_part_off[p];
    const uint32_t p_end = d_part_off[p + 1u];
    const uint64_t np = static_cast<uint64_t>(p_end - p_begin);
    if (np == 0ULL) return;

    const uint64_t slot_stride = (kKeyMode == 1) ? (part_ht_cap + 1ULL) : part_ht_cap;
    const uint64_t ht_base = static_cast<uint64_t>(b) * part_ht_cap;
    uint64_t *d_main = d_batch_main + ht_base;
    uint32_t *d_ht_rep =
        (kKeyMode == 1 && d_batch_rep_or_null != nullptr)
            ? (d_batch_rep_or_null + static_cast<uint64_t>(b) * slot_stride)
            : nullptr;
    uint64_t *d_ht_k0 = (kKeyMode == 2) ? (d_batch_k0_or_null + ht_base) : nullptr;
    uint64_t *d_ht_k1 = (kKeyMode == 2) ? (d_batch_k1_or_null + ht_base) : nullptr;
    const uint32_t soa_base = static_cast<uint32_t>(static_cast<uint64_t>(b) * slot_stride);

    __shared__ uint32_t s_c_slot[kFusedCount ? kFusedCountCombSlots : kFusedMultiCombSlots];
    __shared__ uint64_t s_c_cnt[kFusedCount ? kFusedCountCombSlots : 1u];
    __shared__ SmemWord64 s_m_pool[kFusedCount ? 1u : kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[kFusedCount ? 1u : TENZZA_AGG_MAX_AGGS];
    __shared__ RegCoalPlan s_rp;

    bool comb_on = false;
    if constexpr (kFusedCount) {
        FusedCountCombInit(s_c_slot, s_c_cnt);
    } else {
        if (threadIdx.x == 0u) s_rp = MakeRegCoalPlan(aggs, 1u);
        comb_on = (FusedMultiCombSetup(aggs, s_c_slot, s_m_pool, s_agg_off) != 0u);
    }
    const RegCoalPlan rp = kFusedCount ? RegCoalPlan{} : s_rp;
    VNativePrefCursor vn_pref_cur{};
    (void)vn_pref_cur;

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(np, row_begin, row_end);

    const uint64_t cap_mask = part_ht_cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(part_ht_cap);
    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint8_t prev_nm = 0u;
    uint32_t prev_row = kEmptyRowId;
    uint32_t prev_wslot = kEmptyRowId;
    uint64_t prev_cstar_run = 0ULL;
    RegCoalSlot s0{};
    uint32_t vlen_seg_hint = 0xFFFFFFFFu;
    uint32_t iter = 0u;
    bool aborted = false;

    for (uint64_t li = row_begin + threadIdx.x; li < row_end; li += kBlockThreads, ++iter) {
        if ((iter & 15u) == 0u &&
            *reinterpret_cast<const volatile uint32_t *>(d_batch_overflow) != 0u) {
            aborted = true;
            break;
        }
        const uint64_t gi = static_cast<uint64_t>(p_begin) + li;
        const uint32_t r = d_part_rows_or_null ? StreamLoadU32(&d_part_rows_or_null[gi]) : 0u;
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        const uint8_t nm = (kKeyMode == 2 && d_part_nm_or_null != nullptr)
                               ? d_part_nm_or_null[gi]
                               : 0u;
        if (d_part_k0_or_null != nullptr) {
            k0 = StreamLoadU64(&d_part_k0_or_null[gi]);
            if constexpr (kKeyMode == 2) {
                k1 = d_part_k1_u32_or_null
                         ? static_cast<uint64_t>(StreamLoadU32(&d_part_k1_u32_or_null[gi]))
                         : (d_part_k1_or_null ? StreamLoadU64(&d_part_k1_or_null[gi]) : 0ULL);
            }
        } else {
            if constexpr (kKeyMode == 1) {
                k0 = LoadInlineFixed64KeyWithPlan(keys, kp, r);
            } else if constexpr (kKeyMode == 2) {
                LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
            }
        }

        bool same_as_prev = false;
        if (has_prev) {
            if constexpr (kKeyMode == 1) {
                same_as_prev = (k0 == prev_k0);
            } else if constexpr (kKeyMode == 2) {
                same_as_prev = (k0 == prev_k0 && k1 == prev_k1 && nm == prev_nm);
            } else {
                same_as_prev = (k0 == prev_k0 && (r == prev_row || KeyTuplesEqual(keys, prev_row, r)));
            }
        }

        uint32_t wslot = kEmptyRowId;
        if (same_as_prev) {
            if constexpr (kFusedCount) {
                ++prev_cstar_run;
                continue;
            }
            wslot = prev_wslot;
        } else {
            if (has_prev) {
                if constexpr (kFusedCount) {
                    if (prev_cstar_run != 0ULL) {
                        FusedCountCombAdd(s_c_slot, s_c_cnt, batch_soa.ptrs[0].u64_a, prev_wslot,
                                          prev_cstar_run);
                        prev_cstar_run = 0ULL;
                    }
                } else {
                    FusedMultiCombFlushRegSingle(aggs, batch_soa, rp, s_c_slot, s_m_pool, s_agg_off,
                                                 comb_on, prev_wslot, prev_cstar_run, s0);
                }
            }
            uint32_t matched = kEmptyRowId;
            if constexpr (kKeyMode == 1) {
                if (k0 == kEmptyInlineKey) {
                    if (d_ht_rep != nullptr &&
                        *reinterpret_cast<const volatile uint32_t *>(&d_ht_rep[sentinel_slot]) ==
                            kEmptyRowId) {
                        (void)atomicCAS(&d_ht_rep[sentinel_slot], kEmptyRowId, r);
                    }
                    matched = sentinel_slot;
                } else {
                    uint64_t sl = SplitMix64(k0) & cap_mask;
                    for (uint64_t step = 0ULL; step < max_probe; ++step) {
                        const uint64_t cur = d_main[sl];
                        if (cur == k0) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (cur == kEmptyInlineKey) {
                            const uint64_t prev = AtomicCasU64(&d_main[sl], kEmptyInlineKey, k0);
                            if (prev == kEmptyInlineKey) {
                                if (d_ht_rep != nullptr) d_ht_rep[sl] = r;
                                matched = static_cast<uint32_t>(sl);
                                break;
                            }
                            if (prev == k0) {
                                matched = static_cast<uint32_t>(sl);
                                break;
                            }
                        }
                        sl = (sl + 1ULL) & cap_mask;
                    }
                }
            } else if constexpr (kKeyMode == 2) {
                uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
                h64 = CombineHash64(h64, SplitMix64(k1));
                if (d_part_nm_or_null != nullptr) {
                    h64 = CombineHash64(h64, static_cast<uint64_t>(nm) + 1ULL);
                }
                if (h64 == 0ULL) h64 = 1ULL;
                const uint32_t tag31 =
                    (d_part_nm_or_null != nullptr)
                        ? ((static_cast<uint32_t>(nm & 3u) << 29u) |
                           (static_cast<uint32_t>(h64 >> 35u) & 0x1FFFFFFEu))
                        : static_cast<uint32_t>(h64 >> 33u);
                const uint32_t pending_ref =
                    (d_part_k0_or_null != nullptr) ? static_cast<uint32_t>(gi) : r;
                const uint64_t desired_pending =
                    (static_cast<uint64_t>(tag31) << 33u) | static_cast<uint64_t>(pending_ref);
                const uint64_t desired_ready =
                    (static_cast<uint64_t>(tag31) << 33u) | (1ULL << 32u) | static_cast<uint64_t>(r);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    uint64_t cur = AtomicLoadAcquireU64(&d_main[sl]);
                    if (cur == kEmptyEntryU64) {
                        const uint64_t prev =
                            AtomicCasU64(&d_main[sl], kEmptyEntryU64, desired_pending);
                        if (prev == kEmptyEntryU64) {
                            d_ht_k0[sl] = k0;
                            d_ht_k1[sl] = k1;
                            AtomicStoreReleaseU64(&d_main[sl], desired_ready);
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        cur = (((prev >> 32u) & 1ULL) != 0ULL) ? AtomicLoadAcquireU64(&d_main[sl])
                                                               : prev;
                    }
                    if (static_cast<uint32_t>(cur >> 33u) == tag31) {
                        if (((cur >> 32u) & 1ULL) != 0ULL) {
                            if (*reinterpret_cast<const volatile uint64_t *>(&d_ht_k0[sl]) == k0 &&
                                *reinterpret_cast<const volatile uint64_t *>(&d_ht_k1[sl]) == k1) {
                                matched = static_cast<uint32_t>(sl);
                                break;
                            }
                        } else {
                            const uint32_t cref = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                            uint64_t ck0 = 0ULL;
                            uint64_t ck1 = 0ULL;
                            if (d_part_k0_or_null != nullptr) {
                                ck0 = d_part_k0_or_null[cref];
                                ck1 = d_part_k1_u32_or_null
                                          ? static_cast<uint64_t>(d_part_k1_u32_or_null[cref])
                                          : (d_part_k1_or_null ? d_part_k1_or_null[cref] : 0ULL);
                            } else {
                                LoadInlineFixed128KeyWithPlan(keys, kp, cref, ck0, ck1);
                            }
                            if (ck0 == k0 && ck1 == k1) {
                                matched = static_cast<uint32_t>(sl);
                                break;
                            }
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
            } else {
                const uint32_t tag = static_cast<uint32_t>(k0 >> 32u);
                const uint64_t desired =
                    (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
                uint64_t sl = k0 & cap_mask;
                for (uint64_t step = 0ULL; step < max_probe; ++step) {
                    uint64_t cur = AtomicLoadAcquireU64(&d_main[sl]);
                    if (cur == kEmptyEntryU64) {
                        const uint64_t prev = AtomicCasU64(&d_main[sl], kEmptyEntryU64, desired);
                        if (prev == kEmptyEntryU64) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        cur = prev;
                    }
                    if (static_cast<uint32_t>(cur >> 32u) == tag) {
                        const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                        if (crow == r || KeyTuplesEqual(keys, crow, r)) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
            }
            if (matched == kEmptyRowId) {
                atomicOr(d_batch_overflow, 1u);
                aborted = true;
                break;
            }
            wslot = soa_base + matched;
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_nm = nm;
            prev_row = r;
            prev_wslot = wslot;
            if constexpr (kFusedCount) {
                prev_cstar_run = 1ULL;
                continue;
            }
        }
        if constexpr (!kFusedCount) {
            if constexpr (kHasVarcharMm) {
                if (rp.has_varchar_mm != 0u) {
                    AccumulateVarcharMmWithCursor(aggs, batch_soa, rp.first_vn_mm_agg, wslot, r,
                                                  vn_pref_cur);
                }
            }
            if (rp.cstar_mask != 0u) ++prev_cstar_run;
            if (rp.num_coal >= 1u) {
                RegCoalAccumSlot<kValXform ? 1 : 0>(aggs.aggs[rp.coal_idx[0]], s0, r,
                                                    &vlen_seg_hint);
            }
            if (rp.direct_mask != 0u) {
                FusedMultiCombAccumDirectMask<kValXform ? 1 : 0>(
                    aggs, batch_soa, rp.direct_mask, s_c_slot, s_m_pool, s_agg_off, comb_on, wslot,
                    r, &vlen_seg_hint);
            }
        }
    }

    if constexpr (kFusedCount) {
        if (!aborted && prev_cstar_run != 0ULL) {
            FusedCountCombAdd(s_c_slot, s_c_cnt, batch_soa.ptrs[0].u64_a, prev_wslot,
                              prev_cstar_run);
        }
        FusedCountCombFlush(s_c_slot, s_c_cnt, batch_soa.ptrs[0].u64_a, d_batch_overflow);
    } else {
        if (!aborted && has_prev) {
            FusedMultiCombFlushRegSingle(aggs, batch_soa, rp, s_c_slot, s_m_pool, s_agg_off,
                                         comb_on, prev_wslot, prev_cstar_run, s0);
        }
        FusedMultiCombFlushToSoa(aggs, batch_soa, s_c_slot, s_m_pool, s_agg_off, comb_on,
                                 d_batch_overflow);
    }
}

template <int kKeyMode>
__global__ void L2RadixBatchVarPass2Kernel(
    const L2CompactArgs *__restrict__ d_args,
    const uint64_t *d_part_k0_or_null, const uint64_t *d_part_k1,
    const uint32_t *d_part_k1_u32, const uint8_t *d_part_nm, const uint32_t *d_part_rows,
    const uint32_t *d_part_off, uint32_t part_start, const uint64_t *d_batch_ht_main,
    const uint64_t *d_batch_k0, const uint64_t *d_batch_k1, uint64_t part_ht_cap,
    const uint32_t *d_batch_overflow) {
    const GaggKeySet &keys = d_args->keys;
    const GaggAggSet &aggs = d_args->aggs;
    const AggSoaSet &batch_soa = d_args->batch_soa;
    const InlineKeyPackPlan &kp = d_args->kp;
    (void)keys;
    (void)kp;
    (void)d_part_k1;
    (void)d_part_k1_u32;
    (void)d_part_nm;
    (void)d_batch_k0;
    (void)d_batch_k1;
    if (*reinterpret_cast<const volatile uint32_t *>(d_batch_overflow) != 0u) return;
    const uint32_t b = blockIdx.y;
    const uint32_t p = part_start + b;
    const uint32_t p_begin = d_part_off[p];
    const uint32_t p_end = d_part_off[p + 1u];
    const uint64_t np = static_cast<uint64_t>(p_end - p_begin);
    if (np == 0ULL) return;

    const uint64_t slot_stride = (kKeyMode == 1) ? (part_ht_cap + 1ULL) : part_ht_cap;
    const uint64_t ht_base = static_cast<uint64_t>(b) * part_ht_cap;
    const uint32_t soa_base = static_cast<uint32_t>(static_cast<uint64_t>(b) * slot_stride);
    const uint64_t *d_main = d_batch_ht_main + ht_base;
    const uint64_t *d_k0 = (kKeyMode == 2) ? (d_batch_k0 + ht_base) : nullptr;
    const uint64_t *d_k1 = (kKeyMode == 2) ? (d_batch_k1 + ht_base) : nullptr;
    const uint64_t cap_mask = part_ht_cap - 1ULL;
    const uint32_t sentinel_slot = static_cast<uint32_t>(part_ht_cap);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(np, row_begin, row_end);

    bool has_prev = false;
    uint64_t prev_k0 = 0ULL;
    uint64_t prev_k1 = 0ULL;
    uint8_t prev_nm = 0u;
    uint32_t prev_row = kEmptyRowId;
    uint32_t prev_wslot = kEmptyRowId;

    for (uint64_t li = row_begin + threadIdx.x; li < row_end; li += kBlockThreads) {
        const uint64_t gi = static_cast<uint64_t>(p_begin) + li;
        const uint32_t r = StreamLoadU32(&d_part_rows[gi]);
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        const uint8_t nm = (kKeyMode == 2 && d_part_nm != nullptr) ? d_part_nm[gi] : 0u;
        if (d_part_k0_or_null != nullptr) {
            k0 = StreamLoadU64(&d_part_k0_or_null[gi]);
            if constexpr (kKeyMode == 2) {
                k1 = d_part_k1_u32
                         ? static_cast<uint64_t>(StreamLoadU32(&d_part_k1_u32[gi]))
                         : (d_part_k1 ? StreamLoadU64(&d_part_k1[gi]) : 0ULL);
            }
        } else {
            if constexpr (kKeyMode == 1) k0 = LoadInlineFixed64KeyWithPlan(keys, kp, r);
            else if constexpr (kKeyMode == 2) LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
        }
        bool same_prev = false;
        if (has_prev) {
            if constexpr (kKeyMode == 1) same_prev = (k0 == prev_k0);
            else if constexpr (kKeyMode == 2) same_prev = (k0 == prev_k0 && k1 == prev_k1 && nm == prev_nm);
            else same_prev = (k0 == prev_k0 && (r == prev_row || KeyTuplesEqual(keys, prev_row, r)));
        }
        uint32_t wslot = kEmptyRowId;
        if (same_prev) {
            wslot = prev_wslot;
        } else {
            uint32_t matched = kEmptyRowId;
            if constexpr (kKeyMode == 1) {
                if (k0 == kEmptyInlineKey) {
                    matched = sentinel_slot;
                } else {
                    uint64_t sl = SplitMix64(k0) & cap_mask;
                    for (uint64_t step = 0ULL; step < part_ht_cap; ++step) {
                        const uint64_t cur = ReadOnlyLoadU64(&d_main[sl]);
                        if (cur == k0) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                        if (cur == kEmptyInlineKey) break;
                        sl = (sl + 1ULL) & cap_mask;
                    }
                }
            } else if constexpr (kKeyMode == 2) {
                uint64_t h64 = CombineHash64(0x243F6A8885A308D3ULL, SplitMix64(k0));
                h64 = CombineHash64(h64, SplitMix64(k1));
                if (d_part_nm != nullptr) {
                    h64 = CombineHash64(h64, static_cast<uint64_t>(nm) + 1ULL);
                }
                if (h64 == 0ULL) h64 = 1ULL;
                const uint32_t tag31 =
                    (d_part_nm != nullptr)
                        ? ((static_cast<uint32_t>(nm & 3u) << 29u) |
                           (static_cast<uint32_t>(h64 >> 35u) & 0x1FFFFFFEu))
                        : static_cast<uint32_t>(h64 >> 33u);
                uint64_t sl = h64 & cap_mask;
                for (uint64_t step = 0ULL; step < part_ht_cap; ++step) {
                    const uint64_t ent = ReadOnlyLoadU64(&d_main[sl]);
                    if (ent == kEmptyEntryU64) break;
                    if (static_cast<uint32_t>(ent >> 33u) == tag31 &&
                        ReadOnlyLoadU64(&d_k0[sl]) == k0 && ReadOnlyLoadU64(&d_k1[sl]) == k1) {
                        matched = static_cast<uint32_t>(sl);
                        break;
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
            } else {
                const uint32_t tag = static_cast<uint32_t>(k0 >> 32u);
                uint64_t sl = k0 & cap_mask;
                for (uint64_t step = 0ULL; step < part_ht_cap; ++step) {
                    const uint64_t ent = ReadOnlyLoadU64(&d_main[sl]);
                    if (ent == kEmptyEntryU64) break;
                    if (static_cast<uint32_t>(ent >> 32u) == tag) {
                        const uint32_t crow = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
                        if (crow == r || KeyTuplesEqual(keys, crow, r)) {
                            matched = static_cast<uint32_t>(sl);
                            break;
                        }
                    }
                    sl = (sl + 1ULL) & cap_mask;
                }
            }
            if (matched == kEmptyRowId) continue;
            wslot = soa_base + matched;
            has_prev = true;
            prev_k0 = k0;
            prev_k1 = k1;
            prev_nm = nm;
            prev_row = r;
            prev_wslot = wslot;
        }
        AccumVarPass2DirectRow(aggs, batch_soa, wslot, r);
    }
}

// Direct L2-batch compaction + inline fixed-key decoding + aggregate finalization (1 pass).
// Meta layout in d_meta:
//   [0] = batch_overflow, [1] = global_group_cursor, [2] = agg_overflow,
//   [3 .. 3 + K - 1] = key_any_null[k], [3 + K .. 3 + K + A - 1] = agg_any_null[a].
template <int kKeyMode>
__global__ void L2RadixBatchCompactFinalizeKernel(
    const L2CompactArgs *__restrict__ d_args,
    const uint64_t *__restrict__ d_batch_ht_main, const uint32_t *__restrict__ d_batch_rep_or_null,
    const uint64_t *__restrict__ d_batch_k0, const uint64_t *__restrict__ d_batch_k1,
    uint64_t part_ht_cap, uint32_t *__restrict__ d_meta) {
    (void)d_batch_rep_or_null;
    (void)d_batch_k0;
    (void)d_batch_k1;
    if (*reinterpret_cast<const volatile uint32_t *>(&d_meta[0]) != 0u) return;

    const GaggKeySet &keys = d_args->keys;
    const GaggAggSet &aggs = d_args->aggs;
    const L2RadixOutDesc &out = d_args->out;
    const AggSoaSet &batch_soa = d_args->batch_soa;
    const InlineKeyPackPlan &kp = d_args->kp;
    (void)kp;

    __shared__ uint32_t s_scan[kBlockThreads];
    __shared__ uint32_t s_chunk[17];
    __shared__ uint32_t s_base;
    __shared__ uint64_t s_vmask[5];

    const uint32_t tid = threadIdx.x;
    const uint32_t b = blockIdx.y;
    const uint64_t slot_stride = (kKeyMode == 1) ? (part_ht_cap + 1ULL) : part_ht_cap;
    const uint64_t ht_base = static_cast<uint64_t>(b) * part_ht_cap;
    const uint32_t soa_base = static_cast<uint32_t>(static_cast<uint64_t>(b) * slot_stride);

    const uint64_t *d_main = d_batch_ht_main + ht_base;
    const uint32_t *d_rep =
        (kKeyMode == 1 && d_batch_rep_or_null != nullptr)
            ? (d_batch_rep_or_null + static_cast<uint64_t>(b) * slot_stride)
            : nullptr;
    const uint64_t *d_k0 = (kKeyMode == 2) ? (d_batch_k0 + ht_base) : nullptr;
    const uint64_t *d_k1 = (kKeyMode == 2) ? (d_batch_k1 + ht_base) : nullptr;

    uint32_t *d_cursor = &d_meta[1];
    uint32_t *d_agg_ovf = &d_meta[2];
    uint32_t *d_key_null = &d_meta[3];
    uint32_t *d_agg_null = &d_meta[3u + keys.num_keys];

    const uint64_t block_stride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * kBlockThreads; base < part_ht_cap;
         base += block_stride) {
        const uint64_t sl = base + tid;
        uint64_t ent = kEmptyEntryU64;
        bool active = false;
        if (sl < part_ht_cap) {
            ent = d_main[sl];
            active = (kKeyMode == 1) ? (ent != kEmptyInlineKey) : (ent != kEmptyEntryU64);
        }
        uint32_t block_total = 0u;
        const uint32_t g =
            BlockCompactAlloc256(active ? 1u : 0u, d_cursor, s_scan, s_chunk, s_base, block_total);
        if (block_total == 0u) continue;

        const bool in_cap = active && (static_cast<uint64_t>(g) < out.capacity_groups);
        const uint32_t wslot = soa_base + static_cast<uint32_t>(sl);
        uint64_t key0 = 0ULL;
        uint64_t key1 = 0ULL;
        if (in_cap) {
            if (out.d_rep_out != nullptr) {
                if constexpr (kKeyMode == 1) out.d_rep_out[g] = d_rep ? d_rep[sl] : 0u;
                else out.d_rep_out[g] = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
            }
            if constexpr (kKeyMode == 1) {
                key0 = ent;
            } else if constexpr (kKeyMode == 2) {
                key0 = d_k0[sl];
                key1 = d_k1[sl];
            }
        }

        if (out.has_out_keys != 0u && out.decode_inline_keys != 0u) {
            for (uint32_t k = 0u; k < keys.num_keys; ++k) {
                if (keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR || out.out_key_data[k] == nullptr) {
                    continue;
                }
                uint8_t vf = 0u;
                if (in_cap) {
                    if (out.decode_inline_keys == 1u) {
                        vf = DecodeInlineKeyColValue(keys.cols[k], kp, k, key0, key1,
                                                     out.out_key_data[k], g);
                    } else {
                        const uint32_t nm = (out.decode_inline_keys == 3u)
                                                ? static_cast<uint32_t>((ent >> 62u) & 3ULL)
                                                : 0u;
                        if ((nm & (1u << k)) != 0u) {
                            WriteZeroFixedKeyValue(keys.cols[k].dtype, out.out_key_data[k], g);
                            vf = 0u;
                        } else {
                            DecodeTotalOrderKey64(out.out_key_data[k], keys.cols[k].dtype, g,
                                                  (k == 0u) ? key0 : key1);
                            vf = 1u;
                        }
                    }
                }
                BlockOrValidBits(vf, active, g, s_base, block_total, out.capacity_groups,
                                 out.out_key_valid[k], &d_key_null[k], s_vmask);
            }
        }

        for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = aggs.aggs[a];
            if (IsVarcharMinMaxAgg(ad)) {
                if (in_cap && out.d_vbest_out[a] != nullptr) {
                    out.d_vbest_out[a][g] = batch_soa.ptrs[a].row_id[wslot];
                }
                continue;
            }
            uint8_t vf = 0u;
            if (in_cap) {
                vf = FinalizeSingleAggToDst(ad, batch_soa.ptrs[a], wslot, g, 0u,
                                            out.out_agg_data[a], out.out_agg_dtype[a], d_agg_ovf);
            }
            BlockOrValidBits(vf, active, g, s_base, block_total, out.capacity_groups,
                             out.out_agg_valid[a], &d_agg_null[a], s_vmask);
        }
    }

    if constexpr (kKeyMode == 1) {
        if (blockIdx.x == 0u && tid == 0u) {
            const uint32_t wslot = soa_base + static_cast<uint32_t>(part_ht_cap);
            const uint32_t srep = d_rep ? d_rep[part_ht_cap] : 0u;
            const bool has_sent = d_rep ? (srep != kEmptyRowId)
                                        : (batch_soa.ptrs[0].u64_a[wslot] != 0ULL);
            if (has_sent) {
                const uint32_t g = atomicAdd(d_cursor, 1u);
                if (static_cast<uint64_t>(g) < out.capacity_groups) {
                    if (out.d_rep_out != nullptr) out.d_rep_out[g] = srep;
                    if (out.has_out_keys != 0u && out.decode_inline_keys != 0u) {
                        for (uint32_t k = 0u; k < keys.num_keys; ++k) {
                            if (keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR || !out.out_key_data[k]) {
                                continue;
                            }
                            uint8_t vf = 1u;
                            if (out.decode_inline_keys == 1u) {
                                vf = DecodeInlineKeyColValue(keys.cols[k], kp, k, kEmptyInlineKey,
                                                             0ULL, out.out_key_data[k], g);
                            } else {
                                DecodeTotalOrderKey64(out.out_key_data[k], keys.cols[k].dtype, g,
                                                      kEmptyInlineKey);
                            }
                            if (vf != 0u) {
                                if (out.out_key_valid[k]) {
                                    AtomicOrU64(&out.out_key_valid[k][g >> 6u], 1ULL << (g & 63u));
                                }
                            } else {
                                atomicOr(&d_key_null[k], 1u);
                            }
                        }
                    }
                    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
                        const GaggAggDesc &ad = aggs.aggs[a];
                        if (IsVarcharMinMaxAgg(ad)) {
                            if (out.d_vbest_out[a]) out.d_vbest_out[a][g] = batch_soa.ptrs[a].row_id[wslot];
                            continue;
                        }
                        const uint8_t vf = FinalizeSingleAggToDst(
                            ad, batch_soa.ptrs[a], wslot, g, 0u, out.out_agg_data[a],
                            out.out_agg_dtype[a], d_agg_ovf);
                        if (vf != 0u) {
                            if (out.out_agg_valid[a]) {
                                AtomicOrU64(&out.out_agg_valid[a][g >> 6u], 1ULL << (g & 63u));
                            }
                        } else {
                            atomicOr(&d_agg_null[a], 1u);
                        }
                    }
                }
            }
        }
    }
}

template <int kKeyMode>
inline void LaunchL2RadixBatchBuild(dim3 bgrid, hipStream_t stream,
                                    const L2CompactArgs *d_args,
                                    bool use_fused_cstar, bool has_vmm, bool has_vx,
                                    const uint64_t *d_pk0, const uint64_t *d_pk1,
                                    const uint32_t *d_pk1_u32, const uint8_t *d_pnm,
                                    const uint32_t *d_prows, const uint32_t *d_poff,
                                    uint32_t p_start, uint64_t *d_main, uint32_t *d_rep,
                                    uint64_t *d_k0, uint64_t *d_k1, uint64_t part_ht_cap,
                                    uint64_t max_probe, uint32_t *d_ovf) {
    auto run = [&](auto fc_tag, auto vmm_tag, auto vx_tag) {
        L2RadixBatchBuildKernel<kKeyMode, decltype(fc_tag)::value, decltype(vmm_tag)::value,
                                decltype(vx_tag)::value><<<bgrid, kBlockThreads, 0, stream>>>(
            d_args, d_pk0, d_pk1, d_pk1_u32, d_pnm, d_prows, d_poff, p_start, d_main, d_rep,
            d_k0, d_k1, part_ht_cap, max_probe, d_ovf);
    };
    if (use_fused_cstar) {
        run(std::true_type{}, std::false_type{}, std::false_type{});
    } else if constexpr (kKeyMode != 2) {
        if (has_vmm && has_vx) run(std::false_type{}, std::true_type{}, std::true_type{});
        else if (has_vmm) run(std::false_type{}, std::true_type{}, std::false_type{});
        else if (has_vx) run(std::false_type{}, std::false_type{}, std::true_type{});
        else run(std::false_type{}, std::false_type{}, std::false_type{});
    } else {
        (void)has_vmm;
        if (has_vx) run(std::false_type{}, std::false_type{}, std::true_type{});
        else run(std::false_type{}, std::false_type{}, std::false_type{});
    }
}


inline int32_t TryRunL2RadixGroupBy(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                                    TenzzaAggResultDesc *result, int32_t device_id,
                                    ScratchBudgetTracker &tracker, uint64_t est_ndv_hint,
                                    bool &handled_out) {
    handled_out = false;
    if (ctx.active_row_count == 0ULL) return TENZZA_AGG_OK;
    if (ctx.has_inline_agg_expr || ctx.has_any_distinct) return TENZZA_AGG_OK;
    const bool use_inline_key_expr = CanUseL2InlineKeyExpr(ctx);
    if (ctx.has_inline_key_expr && !use_inline_key_expr) return TENZZA_AGG_OK;

    const int32_t out_variant = (plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                                    ? TENZZA_AGG_VARIANT_L2_RADIX
                                    : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;

    const InlineKeyPackPlan kp =
        use_inline_key_expr ? InlineKeyPackPlan{} : BuildInlineKeyPackPlan(ctx.keys);
    const bool use_fused_cstar = IsPureFusedCountStar(ctx.aggs);
    bool fused_ma_has_vmm = false;
    const bool use_fused_multi_agg =
        !use_fused_cstar && CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm);

    int key_mode = 0;
    bool use_short_str128 = false;
    if (use_inline_key_expr) {
        if (!use_fused_cstar && (!use_fused_multi_agg || fused_ma_has_vmm)) return TENZZA_AGG_OK;
        key_mode = (ctx.keys.num_keys == 1u) ? 1 : 2;
    } else if (kp.mode == 1u && (use_fused_cstar || use_fused_multi_agg)) {
        key_mode = 1;
    } else if (kp.mode == 2u && (use_fused_cstar || (use_fused_multi_agg && !fused_ma_has_vmm))) {
        key_mode = 2;
    } else if (kp.mode == 0u && ctx.keys.num_keys == 1u &&
               ctx.keys.cols[0].dtype == TENZZA_DTYPE_VARCHAR &&
               (use_fused_cstar || (use_fused_multi_agg && !fused_ma_has_vmm))) {
        // Pack <=15-byte VARCHAR group keys as order-preserving ShortStrKey128 (hi, lo)
        // so Pass-2 L2 hash probes avoid random HBM variable-length memcmp.
        key_mode = 2;
        use_short_str128 = true;
    } else if (use_fused_cstar || use_fused_multi_agg) {
        key_mode = 0;
    } else {
        return TENZZA_AGG_OK;
    }

    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    const uint64_t l2_bytes = (prof.l2_cache_bytes > 0ULL) ? prof.l2_cache_bytes : (32ULL << 20);
    const uint64_t l2_target = prof.L2PartitionTargetBytes();

    uint64_t eff_free = 0ULL;
    uint64_t scratch_cap = ComputeAggEffectiveFreeVram(device_id, prof, eff_free);
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        scratch_cap = std::min<uint64_t>(scratch_cap, rem);
    }

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 8192u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    uint8_t *h_meta = sc.h_meta();

    DeviceBuf d_inline_filtered;
    uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    const uint64_t *eff_gfilter = ctx.aggs.global_filter;
    if (ctx.has_inline_filter) {
        uint64_t fcnt = 0ULL;
        const int32_t frc = CompactL2InlineFilteredRows(stream, ctx, tracker, d_inline_filtered, fcnt);
        if (frc != TENZZA_AGG_OK) return frc;
        if (fcnt == 0ULL) {
            handled_out = true;
            return FinalizeEmptyResult(stream, ctx, out_variant, result);
        }
        n = fcnt;
        d_act_rows = d_inline_filtered.As<uint32_t>();
        eff_gfilter = nullptr;
    }

    // Always sample NDV for n >= 262144 (never bypass on ndv_hint!) and guard low-NDV skew.
    uint64_t est_ndv = std::min<uint64_t>(
        n, est_ndv_hint > 0ULL ? est_ndv_hint : (plan->ndv_hint > 0ULL ? plan->ndv_hint : 4194304ULL));
    if (n >= 262144ULL && plan->partition_bits == 0u) {
        const uint64_t sampled = SampleEstimateGroupNdvInternal(
            stream, h_meta, ctx, eff_gfilter, d_act_rows, n, use_inline_key_expr, tracker);
        if (sampled > 0ULL) {
            est_ndv = std::min<uint64_t>(n, sampled);
            if (est_ndv <= 4096ULL && plan->variant_hint != TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED) {
                return TENZZA_AGG_OK;
            }
            if (plan->variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED &&
                plan->ndv_hint > est_ndv) {
                est_ndv = std::min<uint64_t>(n, plan->ndv_hint);
            }
        }
    }
    if (use_inline_key_expr && plan->variant_hint != TENZZA_AGG_VARIANT_L2_RADIX) {
        const uint64_t est_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
        const uint64_t l2_trig = std::max<uint64_t>(l2_bytes, l2_target * 2ULL);
        if (n < 1048576ULL || EstimateSingleTableGroupByBytes(ctx, est_cap) <= l2_trig) {
            return TENZZA_AGG_OK;
        }
    }

    bool any_varchar_key = false;
    for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
        if (ctx.keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR) any_varchar_key = true;
    }
    bool compact_k1_u32 = (key_mode == 2) &&
                          CanCompactL2Key1U32(ctx.keys, kp, use_short_str128, use_inline_key_expr,
                                              ctx.inline_exprs);
    bool need_rep_rows =
        (key_mode == 0) || any_varchar_key || (result->d_rep_row_ids_out != nullptr);
    bool need_ht_rep = (key_mode == 1) && (need_rep_rows || !use_fused_cstar);
    bool need_part_rows = !use_fused_cstar || need_rep_rows;
    const uint64_t key_scatter_b =
        (key_mode == 2) ? (compact_k1_u32 ? 12ULL : 16ULL) : 8ULL;
    uint64_t scatter_est =
        n * (key_scatter_b + (need_part_rows ? 4ULL : 0ULL) + (use_inline_key_expr ? 1ULL : 0ULL));
    const uint64_t row_only_est = n * sizeof(uint32_t);
    const uint64_t min_reserve = std::min<uint64_t>(prof.ScratchReserveBytes(), 512ULL << 20);
    uint64_t row_only_cap =
        (eff_free > 0ULL) ? ((eff_free > min_reserve) ? (eff_free - min_reserve) : 0ULL)
                          : scratch_cap;
    if (tracker.budget_bytes > 0ULL) {
        const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                 ? (tracker.budget_bytes - tracker.current_bytes)
                                 : 0ULL;
        row_only_cap = std::min<uint64_t>(row_only_cap, rem);
    }
    bool row_id_only = false;
    bool mat_keys_ok =
        (scatter_est + (16ULL << 20) <= scratch_cap) &&
        (tracker.budget_bytes == 0ULL || tracker.CanReserve(scatter_est + (16ULL << 20)));
    if (!mat_keys_ok && use_short_str128) {
        use_short_str128 = false;
        key_mode = 0;
        compact_k1_u32 = false;
        need_rep_rows = true;
        need_part_rows = true;
        scatter_est = n * (8ULL + 4ULL);
        mat_keys_ok =
            (scatter_est + (16ULL << 20) <= scratch_cap) &&
            (tracker.budget_bytes == 0ULL || tracker.CanReserve(scatter_est + (16ULL << 20)));
    }
    if (!mat_keys_ok) {
        const bool row_only_ok =
            !use_short_str128 && !use_inline_key_expr && (key_mode == 1 || key_mode == 2) &&
            (row_only_est + (16ULL << 20) <= row_only_cap) &&
            (tracker.budget_bytes == 0ULL || tracker.CanReserve(row_only_est + (16ULL << 20)));
        if (!row_only_ok) return TENZZA_AGG_OK;
        row_id_only = true;
    }

    const uint64_t per_slot_ht =
        (key_mode == 1) ? (sizeof(uint64_t) + (need_ht_rep ? sizeof(uint32_t) : 0ULL))
                        : ((key_mode == 2) ? (3ULL * sizeof(uint64_t)) : sizeof(uint64_t));
    const uint64_t per_slot_total = std::max<uint64_t>(
        16ULL, per_slot_ht +
                   static_cast<uint64_t>(EstimateAggSoaBytes(ctx.aggs, 1024ULL, false, true)) / 1024ULL);

    // Dynamically parameterize partition count P (16..512) strictly from DeviceContext L2 bytes.
    const uint64_t l2_part_budget = std::max<uint64_t>(l2_target / 4ULL, 1ULL << 20);
    const uint32_t max_parts_for_n =
        (est_ndv > 33554432ULL) ? kL2RadixMaxParts
                                : ((est_ndv >= 262144ULL || n >= 2000000ULL) ? 256u : 128u);
    uint32_t num_parts = (est_ndv >= 2097152ULL) ? 64u : kL2RadixMinParts;
    if (plan->partition_bits >= 4u && plan->partition_bits <= 9u) {
        num_parts = 1u << plan->partition_bits;
    } else {
        if (n >= 1000000ULL && plan->variant_hint == TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED &&
            num_parts < 64u) {
            num_parts = 64u;
        }
        while (num_parts < max_parts_for_n) {
            const uint64_t est_p_ndv =
                std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts);
            const uint64_t est_p_cap = NextPow2((est_p_ndv * 7ULL + 3ULL) / 4ULL);
            if (est_p_cap * per_slot_total <= l2_part_budget) break;
            num_parts <<= 1u;
        }
    }

    const auto *d_p1_args = reinterpret_cast<const L2Pass1Args *>(sc.d_base());
    {
        static_assert(sizeof(L2Pass1Args) <= 4096u, "L2Pass1Args fits in 4 KiB arena meta buf");
        const L2Pass1Args h_p1{ctx.keys, kp};
        if (!StageH2DAsync(sc.d_base(), &h_p1, sizeof(L2Pass1Args), stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }

    const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);
    const uint32_t max_grid = std::max<uint32_t>(256u, sm_cnt * 8u);
    const uint32_t hist_blocks = std::min<uint32_t>(max_grid, std::max<uint32_t>(1u, GridBlocksFor(n)));
    const size_t hist_len = static_cast<size_t>(num_parts) * static_cast<size_t>(hist_blocks);

    std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
    DeviceBuf d_part_off, d_part_k0, d_part_k1, d_part_nm, d_part_rows;
    uint32_t total_passing = 0u;
    bool expr_has_nulls = false;
    {
        size_t scan_tmp = 0u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(nullptr, scan_tmp,
                                                static_cast<const uint32_t *>(nullptr),
                                                static_cast<uint32_t *>(nullptr), hist_len + 1u,
                                                nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_hist, d_boff, d_scan_tmp, d_str_ovf, d_expr_flags;
        if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
            !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
            !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker) ||
            !d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker) ||
            (use_short_str128 && !d_str_ovf.Alloc(sizeof(uint32_t), &tracker)) ||
            (use_inline_key_expr && !d_expr_flags.Alloc(2u * sizeof(uint32_t), &tracker))) {
            return TENZZA_AGG_OK;
        }
        for (int htry = 0; htry < 2; ++htry) {
            if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t), stream)) ||
                (use_short_str128 && HipFail(hipMemsetAsync(d_str_ovf.ptr, 0, sizeof(uint32_t), stream))) ||
                (use_inline_key_expr &&
                 HipFail(hipMemsetAsync(d_expr_flags.ptr, 0, 2u * sizeof(uint32_t), stream)))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_inline_key_expr) {
                L2RadixInlineExprHistogramKernel<<<hist_blocks, kBlockThreads, 0, stream>>>(
                    d_p1_args, ctx.d_inline_exprs, ctx.inline_exprs.inline_key_mask, eff_gfilter,
                    d_act_rows, n, num_parts, d_hist.As<uint32_t>(), d_expr_flags.As<uint32_t>());
            } else if (use_short_str128) {
                if (!LaunchL2ShortStrHist(stream, hist_blocks, ctx.keys, eff_gfilter, d_act_rows, n,
                                          num_parts, d_hist.As<uint32_t>(), d_str_ovf.As<uint32_t>())) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            } else {
                DispatchL2KeyMode(key_mode, [&](auto tag) {
                    L2RadixHistogramKernel<decltype(tag)::value><<<hist_blocks, kBlockThreads, 0, stream>>>(
                        d_p1_args, eff_gfilter, d_act_rows, n, num_parts,
                        d_hist.As<uint32_t>());
                });
            }
            size_t st = d_scan_tmp.bytes;
            if (HipFail(hipGetLastError()) ||
                HipFail(tenzza::runtime::prim::ExclusiveSum(d_scan_tmp.ptr, st, d_hist.As<uint32_t>(),
                                                    d_boff.As<uint32_t>(), hist_len + 1u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t ext_blocks = (num_parts + 256u) / 256u;
            L2RadixExtractPartOffsetsKernel<<<ext_blocks, 256u, 0, stream>>>(
                d_boff.As<uint32_t>(), num_parts, hist_blocks, d_part_off.As<uint32_t>());
            const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
            uint32_t h_str_ovf = 0u;
            uint32_t h_eflags[2] = {0u, 0u};
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost,
                                       stream)) ||
                (use_short_str128 &&
                 HipFail(hipMemcpyAsync(&h_str_ovf, d_str_ovf.ptr, sizeof(uint32_t),
                                        hipMemcpyDeviceToHost, stream))) ||
                (use_inline_key_expr &&
                 HipFail(hipMemcpyAsync(h_eflags, d_expr_flags.ptr, sizeof(h_eflags),
                                        hipMemcpyDeviceToHost, stream))) ||
                !L2SyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            ctx.pending_default_stream_work = false;
            if (use_inline_key_expr && h_eflags[0] != 0u) {
                PropagateExternalOverflow(stream, ctx);
                return TENZZA_AGG_ERR_OVERFLOW;
            }
            if (use_inline_key_expr) {
                expr_has_nulls = (h_eflags[1] != 0u);
                if (expr_has_nulls && key_mode == 1) {
                    key_mode = 2;
                    need_ht_rep = false;
                    compact_k1_u32 = false;
                }
            }
            if (use_short_str128 && h_str_ovf != 0u) {
                use_short_str128 = false;
                key_mode = 0;
                compact_k1_u32 = false;
                continue;
            }
            std::memcpy(h_part_off.data(), h_meta, poff_bytes);
            total_passing = h_part_off[num_parts];
            break;
        }
        if (total_passing == 0u) {
            handled_out = true;
            return FinalizeEmptyResult(stream, ctx, out_variant, result);
        }

        d_hist.Reset();
        d_scan_tmp.Reset();

        const size_t tp = static_cast<size_t>(total_passing);
        const bool has_part_k1 =
            (key_mode == 2) && (!use_inline_key_expr || ctx.keys.num_keys == 2u);
        const bool use_part_nm = use_inline_key_expr && expr_has_nulls;
        if (!row_id_only) {
            const size_t k1_bytes = tp * (compact_k1_u32 ? sizeof(uint32_t) : sizeof(uint64_t));
            if (!d_part_k0.Alloc(tp * sizeof(uint64_t), &tracker) ||
                (has_part_k1 && !d_part_k1.Alloc(k1_bytes, &tracker)) ||
                (use_part_nm && !d_part_nm.Alloc(tp * sizeof(uint8_t), &tracker)) ||
                (need_part_rows && !d_part_rows.Alloc(tp * sizeof(uint32_t), &tracker))) {
                d_part_k0.Reset();
                d_part_k1.Reset();
                d_part_nm.Reset();
                d_part_rows.Reset();
                if (!use_short_str128 && !use_inline_key_expr && (key_mode == 1 || key_mode == 2)) {
                    row_id_only = true;
                } else {
                    return TENZZA_AGG_OK;
                }
            }
        }
        if (row_id_only) {
            if (!d_part_rows.Alloc(tp * sizeof(uint32_t), &tracker)) {
                return TENZZA_AGG_OK;
            }
            if (key_mode == 1) {
                L2RadixScatterRowOnlyKernel<1><<<hist_blocks, kBlockThreads, 0, stream>>>(
                    d_p1_args, eff_gfilter, d_act_rows, n, num_parts,
                    d_boff.As<uint32_t>(), d_part_rows.As<uint32_t>());
            } else {
                L2RadixScatterRowOnlyKernel<2><<<hist_blocks, kBlockThreads, 0, stream>>>(
                    d_p1_args, eff_gfilter, d_act_rows, n, num_parts,
                    d_boff.As<uint32_t>(), d_part_rows.As<uint32_t>());
            }
        } else if (use_inline_key_expr) {
            uint64_t *d_pk1_u64 = (has_part_k1 && !compact_k1_u32) ? d_part_k1.As<uint64_t>() : nullptr;
            uint32_t *d_pk1_u32 = (has_part_k1 && compact_k1_u32) ? d_part_k1.As<uint32_t>() : nullptr;
            uint8_t *d_pnm = use_part_nm ? d_part_nm.As<uint8_t>() : nullptr;
            uint32_t *d_pr = need_part_rows ? d_part_rows.As<uint32_t>() : nullptr;
            L2RadixInlineExprScatterKernel<<<hist_blocks, kBlockThreads, 0, stream>>>(
                d_p1_args, ctx.d_inline_exprs, ctx.inline_exprs.inline_key_mask, eff_gfilter,
                d_act_rows, n, num_parts, d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(),
                d_pk1_u64, d_pk1_u32, d_pnm, d_pr);
        } else if (use_short_str128) {
            if (!LaunchL2ShortStrScatter(stream, hist_blocks, ctx.keys, eff_gfilter, d_act_rows, n,
                                         num_parts, d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(),
                                         d_part_k1.As<uint64_t>(), d_part_rows.As<uint32_t>(),
                                         d_str_ovf.As<uint32_t>())) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        } else {
            uint64_t *d_pk1_u64 = (has_part_k1 && !compact_k1_u32) ? d_part_k1.As<uint64_t>() : nullptr;
            uint32_t *d_pk1_u32 = (has_part_k1 && compact_k1_u32) ? d_part_k1.As<uint32_t>() : nullptr;
            uint32_t *d_pr_ptr = need_part_rows ? d_part_rows.As<uint32_t>() : nullptr;
            DispatchL2KeyMode(key_mode, [&](auto tag) {
                constexpr int kM = decltype(tag)::value;
                auto run_sc = [&](auto wr_tag, auto c32_tag) {
                    L2RadixScatterKernel<kM, decltype(wr_tag)::value, decltype(c32_tag)::value>
                        <<<hist_blocks, kBlockThreads, 0, stream>>>(
                            d_p1_args, eff_gfilter, d_act_rows, n, num_parts,
                            d_boff.As<uint32_t>(), d_part_k0.As<uint64_t>(), d_pk1_u64, d_pk1_u32,
                            decltype(wr_tag)::value ? d_pr_ptr : nullptr);
                };
                if (need_part_rows || kM == 0) {
                    if (kM == 2 && compact_k1_u32) run_sc(std::true_type{}, std::true_type{});
                    else run_sc(std::true_type{}, std::false_type{});
                } else {
                    if (kM == 2 && compact_k1_u32) run_sc(std::false_type{}, std::true_type{});
                    else run_sc(std::false_type{}, std::false_type{});
                }
            });
        }
        if (HipFail(hipGetLastError()) || !L2SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        d_inline_filtered.Reset();
    }

    uint32_t max_np = 0u;
    for (uint32_t p = 0u; p < num_parts; ++p) {
        const uint32_t np = h_part_off[p + 1u] - h_part_off[p];
        if (np > max_np) max_np = np;
    }

    const uint64_t out_bound =
        std::min<uint64_t>(static_cast<uint64_t>(total_passing), result->capacity_groups);
    DeviceBuf d_owned_rep;
    uint32_t *d_rep_out = result->d_rep_row_ids_out;
    if (d_rep_out == nullptr && (key_mode == 0 || any_varchar_key) && out_bound > 0ULL) {
        if (!d_owned_rep.Alloc(static_cast<size_t>(out_bound) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_OK;
        }
        d_rep_out = d_owned_rep.As<uint32_t>();
    }
    std::vector<DeviceBuf> d_owned_vbest(ctx.aggs.num_aggs);
    L2RadixOutDesc out_desc{};
    out_desc.capacity_groups = result->capacity_groups;
    out_desc.d_rep_out = d_rep_out;
    out_desc.decode_inline_keys =
        use_inline_key_expr
            ? (expr_has_nulls ? 3u : 2u)
            : ((!use_short_str128 && (key_mode == 1 || key_mode == 2)) ? 1u : 0u);
    out_desc.has_out_keys = (result->out_key_cols != nullptr && ctx.keys.num_keys > 0u) ? 1u : 0u;
    if (out_desc.has_out_keys != 0u) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (ctx.keys.cols[k].dtype == TENZZA_DTYPE_VARCHAR) continue;
            if (!result->out_key_cols[k].d_data) {
                if (result->capacity_groups == 0ULL) continue;
                return TENZZA_AGG_OK;
            }
            out_desc.out_key_data[k] = result->out_key_cols[k].d_data;
            out_desc.out_key_valid[k] = result->out_key_cols[k].d_valid_bits;
        }
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = ctx.aggs.aggs[a];
        if (IsVarcharMinMaxAgg(ad)) {
            if (out_bound > 0ULL) {
                if (!d_owned_vbest[a].Alloc(static_cast<size_t>(out_bound) * sizeof(uint32_t),
                                            &tracker)) {
                    return TENZZA_AGG_OK;
                }
                out_desc.d_vbest_out[a] = d_owned_vbest[a].As<uint32_t>();
            }
            continue;
        }
        if (!result->out_agg_cols[a].d_data) {
            if (result->capacity_groups == 0ULL) continue;
            return TENZZA_AGG_OK;
        }
        out_desc.out_agg_data[a] = result->out_agg_cols[a].d_data;
        out_desc.out_agg_valid[a] = result->out_agg_cols[a].d_valid_bits;
        out_desc.out_agg_dtype[a] = result->out_agg_cols[a].dtype;
    }

    const size_t meta_count = 3u + ctx.keys.num_keys + ctx.aggs.num_aggs;
    DeviceBuf d_meta;
    if (!d_meta.Alloc(meta_count * sizeof(uint32_t), &tracker)) return TENZZA_AGG_OK;

    const uint32_t avg_part_rows = std::max<uint32_t>(1u, total_passing / num_parts);
    const bool has_heavy_skew = (max_np >= 65536u && max_np > avg_part_rows * 2u);
    uint64_t est_p_ndv =
        std::min<uint64_t>(static_cast<uint64_t>(max_np),
                           std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts));
    if (has_heavy_skew) {
        // Under heavy single-key skew, uniform NDV sampling underestimates the tail's cardinality.
        // Bound per-partition NDV from live non-heavy partition density to avoid 4x HT retries.
        uint64_t tail_rows = 0ULL;
        uint32_t tail_parts = 0u;
        for (uint32_t p = 0u; p < num_parts; ++p) {
            const uint32_t np = h_part_off[p + 1u] - h_part_off[p];
            if (!(np >= 65536u && np > avg_part_rows * 2u)) {
                tail_rows += static_cast<uint64_t>(np);
                ++tail_parts;
            }
        }
        const uint64_t tail_avg = (tail_parts > 0u) ? (tail_rows / static_cast<uint64_t>(tail_parts)) : 0ULL;
        if (tail_avg > est_p_ndv) {
            est_p_ndv = std::min<uint64_t>(tail_avg, 4096ULL);
        }
    }
    const uint64_t max_part_ht_cap =
        NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(max_np) * 2ULL));
    // Size initial per-partition HT directly from estimated per-partition NDV (~57% target load)
    // without down-clamping below actual per-partition NDV (avoids wasted attempt-0 retries).
    uint64_t part_ht_cap = NextPow2(std::max<uint64_t>(256ULL, (est_p_ndv * 7ULL + 3ULL) / 4ULL));
    if (part_ht_cap > max_part_ht_cap) part_ht_cap = max_part_ht_cap;

    GaggAggSet part_aggs = ctx.aggs;
    part_aggs.global_filter = nullptr;
    const bool has_vx = HasAnyValTransform(part_aggs);
    const uint64_t valid_words = NumBitmaskWords(out_bound);

    uint32_t final_groups = 0u;
    std::vector<uint32_t> h_meta_vals(meta_count, 0u);
    bool pass2_ok = false;
    const uint32_t max_attempts = has_heavy_skew ? 6u : 4u;
    for (uint32_t attempt = 0u; attempt < max_attempts; ++attempt) {
        if (part_ht_cap >= 0x7FFFFFFFULL) break;
        const uint64_t slot_stride = (key_mode == 1) ? (part_ht_cap + 1ULL) : part_ht_cap;
        const uint64_t ht_bytes_1 =
            (key_mode == 1)
                ? (part_ht_cap * sizeof(uint64_t) +
                   (need_ht_rep ? slot_stride * sizeof(uint32_t) : 0ULL))
                : ((key_mode == 2) ? (3ULL * part_ht_cap * sizeof(uint64_t))
                                   : (part_ht_cap * sizeof(uint64_t)));
        const uint64_t soa_bytes_1 =
            static_cast<uint64_t>(EstimateAggSoaBytes(part_aggs, slot_stride, false, true));
        const uint64_t per_part_ws = std::max<uint64_t>(4096ULL, ht_bytes_1 + soa_bytes_1);

        // Size Pass-2 batches to keep total launches <= 8-16 while pacing SM concurrency in L2.
        const uint64_t eff_cap_now = row_id_only ? row_only_cap : scratch_cap;
        const uint64_t used_scatter = row_id_only ? row_only_est : scatter_est;
        const uint64_t batch_headroom = std::min<uint64_t>(l2_bytes, 32ULL << 20);
        const uint64_t avail_batch_vram = (eff_cap_now > used_scatter + batch_headroom)
                                              ? (eff_cap_now - used_scatter - batch_headroom)
                                              : (l2_target * 2ULL);
        const uint64_t batch_vram_target =
            std::min<uint64_t>(avail_batch_vram, std::max<uint64_t>(l2_bytes * 4ULL, l2_target * 4ULL));
        const uint32_t max_batch_cap = std::min<uint32_t>(num_parts, 64u);
        uint32_t batch_cnt = 1u;
        while ((batch_cnt << 1u) <= max_batch_cap &&
               static_cast<uint64_t>(batch_cnt << 1u) * per_part_ws <= batch_vram_target) {
            batch_cnt <<= 1u;
        }
        while (batch_cnt > 1u && tracker.budget_bytes > 0ULL &&
               !tracker.CanReserve(static_cast<uint64_t>(batch_cnt) * per_part_ws + 65536ULL)) {
            batch_cnt >>= 1u;
        }

        DeviceBuf d_batch_main, d_batch_rep, d_batch_k0, d_batch_k1, d_batch_soa;
        bool batch_alloc_ok = false;
        while (batch_cnt >= 1u) {
            const uint64_t total_ht_slots = static_cast<uint64_t>(batch_cnt) * part_ht_cap;
            const uint64_t total_soa_slots = static_cast<uint64_t>(batch_cnt) * slot_stride;
            const size_t total_soa_bytes =
                EstimateAggSoaBytes(part_aggs, total_soa_slots, false, true);
            if (d_batch_main.Alloc(static_cast<size_t>(total_ht_slots) * sizeof(uint64_t),
                                   &tracker) &&
                (!need_ht_rep ||
                 d_batch_rep.Alloc(static_cast<size_t>(total_soa_slots) * sizeof(uint32_t),
                                   &tracker)) &&
                (key_mode != 2 ||
                 (d_batch_k0.Alloc(static_cast<size_t>(total_ht_slots) * sizeof(uint64_t),
                                   &tracker) &&
                  d_batch_k1.Alloc(static_cast<size_t>(total_ht_slots) * sizeof(uint64_t),
                                   &tracker))) &&
                d_batch_soa.Alloc(total_soa_bytes, &tracker)) {
                batch_alloc_ok = true;
                break;
            }
            d_batch_main.Reset();
            d_batch_rep.Reset();
            d_batch_k0.Reset();
            d_batch_k1.Reset();
            d_batch_soa.Reset();
            if (batch_cnt == 1u) break;
            batch_cnt >>= 1u;
        }
        if (!batch_alloc_ok) break;

        // Allocate d_compact_args and arm StreamSyncGuard BEFORE launching any async memsets/copies
        // so early returns cannot free d_batch_*/d_meta/d_compact_args while stream work is in flight.
        DeviceBuf d_compact_args;
        if (!d_compact_args.Alloc(sizeof(L2CompactArgs), &tracker)) {
            return TENZZA_AGG_OK;
        }
        StreamSyncGuard batch_guard;
        batch_guard.Arm(stream);

        if (HipFail(hipMemsetAsync(d_meta.ptr, 0, meta_count * sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (valid_words > 0ULL) {
            const size_t vbytes = static_cast<size_t>(valid_words) * sizeof(uint64_t);
            if (out_desc.has_out_keys != 0u && out_desc.decode_inline_keys != 0u) {
                for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
                    if (out_desc.out_key_valid[k] != nullptr &&
                        HipFail(hipMemsetAsync(out_desc.out_key_valid[k], 0, vbytes, stream))) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                }
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (out_desc.out_agg_valid[a] != nullptr &&
                    HipFail(hipMemsetAsync(out_desc.out_agg_valid[a], 0, vbytes, stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }

        const uint64_t max_probe =
            (part_ht_cap >= max_part_ht_cap) ? part_ht_cap : std::min<uint64_t>(part_ht_cap, 256ULL);
        const uint32_t l2_concurrent_parts =
            std::max<uint32_t>(1u, static_cast<uint32_t>(l2_target / per_part_ws));
        const uint32_t active_parts = std::max<uint32_t>(
            1u, std::min<uint32_t>(batch_cnt, l2_concurrent_parts));
        const uint32_t blocks_per_part = std::max<uint32_t>(
            1u, std::min<uint32_t>(
                    (sm_cnt * 2u + active_parts - 1u) / active_parts,
                    std::max<uint32_t>(1u, GridBlocksFor(std::max<uint32_t>(1u, max_np)))));
        const uint32_t max_compact_blocks = std::max<uint32_t>(1u, GridBlocksFor(part_ht_cap));
        const uint32_t compact_blocks = std::max<uint32_t>(
            1u, std::min<uint32_t>((sm_cnt * 4u + active_parts - 1u) / active_parts,
                                   max_compact_blocks));

        // Stage L2CompactArgs once per attempt using fixed batch_cnt * slot_stride SoA layout
        // so L2RadixBatchCompactFinalizeKernel uses 0 stack spill and tiny constant param space.
        const uint64_t total_soa_slots_all = static_cast<uint64_t>(batch_cnt) * slot_stride;
        L2CompactArgs h_compact_args{};
        h_compact_args.keys = ctx.keys;
        h_compact_args.aggs = part_aggs;
        h_compact_args.out = out_desc;
        h_compact_args.kp = kp;
        {
            BumpAlloc init_ba(d_batch_soa.As<uint8_t>(), d_batch_soa.bytes);
            if (!AllocAndInitAggSoa(part_aggs, total_soa_slots_all, init_ba, stream,
                                    h_compact_args.batch_soa, false, true) ||
                HipFail(hipMemcpyAsync(d_compact_args.ptr, &h_compact_args, sizeof(L2CompactArgs),
                                       hipMemcpyHostToDevice, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }

        // Launch partition batches asynchronously on stream; isolate heavily skewed partitions
        // onto full-GPU multi-CTA launches instead of throttling them to 2-4 CTAs inside a 64-part batch.
        auto is_heavy_part = [&](uint32_t pidx) -> bool {
            const uint32_t p_np = h_part_off[pidx + 1u] - h_part_off[pidx];
            return p_np >= 65536u && p_np > avg_part_rows * 2u;
        };
        uint32_t p_start = 0u;
        bool first_batch = true;
        while (p_start < num_parts) {
            const bool heavy_solo = is_heavy_part(p_start);
            uint32_t cur_b = 1u;
            if (!heavy_solo) {
                while (cur_b < batch_cnt && p_start + cur_b < num_parts &&
                       !is_heavy_part(p_start + cur_b)) {
                    ++cur_b;
                }
            }
            const uint64_t cur_ht_slots = static_cast<uint64_t>(cur_b) * part_ht_cap;
            const uint64_t cur_soa_slots = static_cast<uint64_t>(cur_b) * slot_stride;
            if (HipFail(hipMemsetAsync(d_batch_main.ptr, 0xFF,
                                       static_cast<size_t>(cur_ht_slots) * sizeof(uint64_t),
                                       stream)) ||
                (need_ht_rep &&
                 HipFail(hipMemsetAsync(d_batch_rep.ptr, 0xFF,
                                        static_cast<size_t>(cur_soa_slots) * sizeof(uint32_t),
                                        stream)))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (!first_batch) {
                AggSoaSet batch_soa{};
                BumpAlloc sba(d_batch_soa.As<uint8_t>(), d_batch_soa.bytes);
                if (!AllocAndInitAggSoa(part_aggs, total_soa_slots_all, sba, stream, batch_soa,
                                        false, true)) {
                    return TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }
            first_batch = false;

            const uint32_t cur_blocks = heavy_solo
                ? std::min<uint32_t>(kAggCombMaxBlocks,
                                     std::max<uint32_t>(sm_cnt * 4u,
                                                        GridBlocksFor(h_part_off[p_start + 1u] - h_part_off[p_start])))
                : blocks_per_part;
            const uint32_t cur_compact_blocks = std::min<uint32_t>(
                max_compact_blocks,
                std::max<uint32_t>(compact_blocks, (sm_cnt * 2u + cur_b - 1u) / cur_b));
            const dim3 bgrid(cur_blocks, cur_b, 1u);
            const dim3 cgrid(cur_compact_blocks, cur_b, 1u);
            const uint64_t *pk0 = d_part_k0.ptr ? d_part_k0.As<uint64_t>() : nullptr;
            const uint64_t *pk1 =
                (d_part_k1.ptr && !compact_k1_u32) ? d_part_k1.As<uint64_t>() : nullptr;
            const uint32_t *pk1_u32 =
                (d_part_k1.ptr && compact_k1_u32) ? d_part_k1.As<uint32_t>() : nullptr;
            const uint8_t *pnm = d_part_nm.ptr ? d_part_nm.As<uint8_t>() : nullptr;
            const uint32_t *prows = d_part_rows.ptr ? d_part_rows.As<uint32_t>() : nullptr;
            const uint32_t *poff = d_part_off.As<uint32_t>();
            uint64_t *bmain = d_batch_main.As<uint64_t>();
            uint32_t *brep = d_batch_rep.ptr ? d_batch_rep.As<uint32_t>() : nullptr;
            uint64_t *bk0 = d_batch_k0.ptr ? d_batch_k0.As<uint64_t>() : nullptr;
            uint64_t *bk1 = d_batch_k1.ptr ? d_batch_k1.As<uint64_t>() : nullptr;
            uint32_t *meta_p = d_meta.As<uint32_t>();
            const auto *d_cargs = d_compact_args.As<L2CompactArgs>();

            DispatchL2KeyMode(key_mode, [&](auto tag) {
                constexpr int kM = decltype(tag)::value;
                LaunchL2RadixBatchBuild<kM>(bgrid, stream, d_cargs, use_fused_cstar,
                                            (kM != 2) && fused_ma_has_vmm, has_vx, pk0, pk1,
                                            pk1_u32, pnm, prows, poff, p_start, bmain, brep, bk0,
                                            bk1, part_ht_cap, max_probe, meta_p);
                if (ctx.has_any_var) {
                    L2RadixBatchVarPass2Kernel<kM><<<bgrid, kBlockThreads, 0, stream>>>(
                        d_cargs, pk0, pk1, pk1_u32, pnm, prows, poff, p_start, bmain, bk0, bk1,
                        part_ht_cap, meta_p);
                }
                L2RadixBatchCompactFinalizeKernel<kM><<<cgrid, kBlockThreads, 0, stream>>>(
                    d_cargs, bmain, brep, bk0, bk1, part_ht_cap, meta_p);
            });
            if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            p_start += cur_b;
        }

        if (HipFail(hipMemcpyAsync(h_meta, d_meta.ptr, meta_count * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !L2SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        batch_guard.Disarm();
        std::memcpy(h_meta_vals.data(), h_meta, meta_count * sizeof(uint32_t));
        if (h_meta_vals[0] == 0u) {
            final_groups = h_meta_vals[1];
            pass2_ok = true;
            break;
        }
        if (part_ht_cap >= max_part_ht_cap) break;
        part_ht_cap = (!has_heavy_skew && attempt >= 2u)
                          ? max_part_ht_cap
                          : std::min<uint64_t>(max_part_ht_cap,
                                               part_ht_cap << (has_heavy_skew ? 2u : 1u));
    }

    if (!pass2_ok) return TENZZA_AGG_OK;

    d_part_k0.Reset();
    d_part_k1.Reset();
    d_part_nm.Reset();
    d_part_rows.Reset();
    d_part_off.Reset();
    d_meta.Reset();

    if (h_meta_vals[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
    if (final_groups == 0u) {
        handled_out = true;
        return FinalizeEmptyResult(stream, ctx, out_variant, result);
    }
    if (static_cast<uint64_t>(final_groups) > result->capacity_groups) {
        handled_out = true;
        result->out_num_groups = final_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    if (out_desc.has_out_keys != 0u) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (out_desc.decode_inline_keys != 0u && ctx.keys.cols[k].dtype != TENZZA_DTYPE_VARCHAR) {
                result->out_key_cols[k].row_count = final_groups;
                result->out_key_cols[k].has_nulls = (h_meta_vals[3u + k] != 0u) ? 1u : 0u;
            } else {
                const int32_t krc = GatherSingleColumnByRowIds(
                    stream, h_meta, ctx.keys.cols[k], d_rep_out, final_groups,
                    &result->out_key_cols[k], tracker);
                if (krc != TENZZA_AGG_OK) return krc;
            }
        }
    }
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (IsVarcharMinMaxAgg(ctx.aggs.aggs[a])) {
            const int32_t vrc = GatherSingleColumnByRowIds(
                stream, h_meta, ctx.aggs.aggs[a].val_col, out_desc.d_vbest_out[a], final_groups,
                &result->out_agg_cols[a], tracker);
            if (vrc != TENZZA_AGG_OK) return vrc;
        } else {
            result->out_agg_cols[a].row_count = final_groups;
            result->out_agg_cols[a].has_nulls =
                (h_meta_vals[3u + ctx.keys.num_keys + a] != 0u) ? 1u : 0u;
        }
    }

    result->out_num_groups = final_groups;
    result->executed_variant = out_variant;
    result->spill_triggered = 0u;
    result->partitions_processed = num_parts;
    handled_out = true;
    return TENZZA_AGG_OK;
}

template <int kKeyMode>
inline int32_t LaunchInlineVarPass2Impl(hipStream_t stream, const GaggKeySet &keys,
                                        const GaggAggSet &aggs,
                                        const uint64_t *global_filter_or_null,
                                        const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                        const uint64_t *d_main, const uint64_t *d_k0,
                                        const uint64_t *d_k1, uint64_t ht_cap,
                                        const AggSoaSet &slot_soa) {
    if (num_rows == 0ULL) return TENZZA_AGG_OK;
    const uint32_t max_grid =
        std::max<uint32_t>(256u, tenzza::runtime::hw::GetGpuDeviceProfile(-1).multiprocessor_count * 8u);
    const uint32_t grid = std::min<uint32_t>(max_grid, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    InlineVarPass2Kernel<kKeyMode><<<grid, kBlockThreads, 0, stream>>>(
        keys, aggs, global_filter_or_null, d_row_ids_or_null, num_rows, d_main, d_k0, d_k1, ht_cap,
        slot_soa);
    return HipFail(hipGetLastError()) ? TENZZA_AGG_ERR_KERNEL_LAUNCH : TENZZA_AGG_OK;
}

} // namespace

int32_t LaunchInline64VarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                               const uint64_t *global_filter_or_null,
                               const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                               const uint64_t *d_inline_keys, uint64_t ht_cap,
                               const AggSoaSet &slot_soa) {
    return LaunchInlineVarPass2Impl<1>(stream, keys, aggs, global_filter_or_null, d_row_ids_or_null,
                                       num_rows, d_inline_keys, nullptr, nullptr, ht_cap, slot_soa);
}

int32_t LaunchInline128VarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                                const uint64_t *global_filter_or_null,
                                const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                const uint64_t *d_entries, const uint64_t *d_k0,
                                const uint64_t *d_k1, uint64_t ht_cap, const AggSoaSet &slot_soa) {
    return LaunchInlineVarPass2Impl<2>(stream, keys, aggs, global_filter_or_null, d_row_ids_or_null,
                                       num_rows, d_entries, d_k0, d_k1, ht_cap, slot_soa);
}

} // namespace tenzza::agg
