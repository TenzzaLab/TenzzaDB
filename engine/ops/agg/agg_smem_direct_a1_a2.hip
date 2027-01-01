// SPDX-License-Identifier: Apache-2.0
// Variant A1 dense direct-slot SMEM, Variant A2 SMEM heavy-hitter spill, plan resolution, and auto variant dispatch.

#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Variant A1 & A3-LocalDict: Domain Scan + Dense Direct-Slot SMEM Kernels
// ---------------------------------------------------------------------------

__global__ void FindIntKeyDomainKernel(GaggDeviceCol col, const uint64_t *global_filter,
                                       const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                       uint64_t *d_min_ord, uint64_t *d_max_ord,
                                       uint32_t *d_has_valid, uint32_t *d_has_null_key) {
    __shared__ uint64_t s_min[kBlockThreads];
    __shared__ uint64_t s_max[kBlockThreads];
    __shared__ uint32_t s_any[kBlockThreads];
    __shared__ uint32_t s_null[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint64_t lmin = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t lmax = 0ULL;
    uint32_t lany = 0u;
    uint32_t lnull = 0u;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        if (!ColRowValid(col, r)) {
            lnull = 1u;
            continue;
        }
        const uint64_t ok = EncodeTotalOrderKey64Fixed(col, r);
        if (ok < lmin) lmin = ok;
        if (ok > lmax) lmax = ok;
        lany = 1u;
    }

    s_min[tid] = lmin;
    s_max[tid] = lmax;
    s_any[tid] = lany;
    s_null[tid] = lnull;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
            if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            s_any[tid] |= s_any[tid + s];
            s_null[tid] |= s_null[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_any[0] != 0u) {
            AtomicMinU64(d_min_ord, s_min[0]);
            AtomicMaxU64(d_max_ord, s_max[0]);
            atomicOr(d_has_valid, 1u);
        }
        if (s_null[0] != 0u) atomicOr(d_has_null_key, 1u);
    }
}

// Warp-replicated (sub-block 32-lane slices, wave32/wave64 safe) dense SMEM slot aggregation.
__device__ __forceinline__ uint32_t DenseDirectKeySlot(const GaggDeviceCol &key_col, uint64_t r,
                                                       uint64_t min_ord, uint32_t domain_size) {
    if (key_col.is_flex_varchar == 2u) {
        const uint32_t code = NormGaggDictCode(*key_col.d_flex, r);
        return (code != 0xFFFFFFFFu && code < domain_size) ? code : domain_size;
    }
    return ColRowValidFixed(key_col, r)
               ? static_cast<uint32_t>(EncodeTotalOrderKey64Fixed(key_col, r) - min_ord)
               : domain_size;
}

__global__ void A1DenseSmemCountAndSlotKernel(GaggDeviceCol key_col, GaggAggSet aggs,
                                              const uint32_t *d_active_rows_or_null,
                                              uint64_t num_rows, uint64_t min_ord,
                                              uint32_t domain_size, uint32_t *d_slot_rep,
                                              AggSoaSet soa) {
    // 8 replicas of 65 dense slots for primary presence + COUNT_STAR / fast path in SMEM.
    constexpr uint32_t kMaxSlots = kA1MaxDomain + 1u;
    constexpr uint32_t kReplicas = 8u;
    __shared__ uint32_t s_rep[kMaxSlots];
    __shared__ uint64_t s_cnt0[kReplicas][kMaxSlots];

    const uint32_t tid = threadIdx.x;
    const uint32_t rep_id = (tid >> 5u) & (kReplicas - 1u);
    const uint32_t num_slots = domain_size + 1u;
    const bool agg0_is_cstar = (aggs.num_aggs > 0u && aggs.aggs[0].agg_op == TENZZA_AGG_OP_COUNT_STAR &&
                                aggs.aggs[0].has_filter == 0u);

    for (uint32_t i = tid; i < num_slots; i += kBlockThreads) s_rep[i] = kEmptyRowId;
    for (uint32_t i = tid; i < kReplicas * num_slots; i += kBlockThreads) {
        s_cnt0[i / num_slots][i % num_slots] = 0ULL;
    }
    __syncthreads();

    uint64_t row_begin = 0ULL, row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    uint32_t prev_slot = kEmptyRowId;
    uint64_t prev_run = 0ULL;
    auto flush_a1_cstar = [&]() {
        if (prev_run == 0ULL) return;
        const AggWarpMask am = AggWarpActiveMask();
        const AggWarpMask peer = AggWarpMatchAnyU32(am, prev_slot);
        const uint64_t sum_r = AggWarpPeerReduceSumU64(peer, prev_run);
        prev_run = 0ULL;
        if (AggWarpPeerIsLeader(peer) && sum_r != 0ULL) {
            AtomicAddU64(&s_cnt0[rep_id][prev_slot], sum_r);
        }
    };
    for (uint64_t i = row_begin + tid; i < row_end; i += kBlockThreads) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint32_t slot = DenseDirectKeySlot(key_col, r, min_ord, domain_size);
        const uint32_t r32 = static_cast<uint32_t>(r);
        if (r32 < *reinterpret_cast<const volatile uint32_t *>(&s_rep[slot])) {
            atomicMin(&s_rep[slot], r32);
        }
        if (agg0_is_cstar) {
            if (slot == prev_slot) {
                ++prev_run;
            } else {
                if (prev_slot != kEmptyRowId) flush_a1_cstar();
                prev_slot = slot;
                prev_run = 1ULL;
            }
        }
        for (uint32_t a = agg0_is_cstar ? 1u : 0u; a < aggs.num_aggs; ++a) {
            AtomicAccumulateSingleAggToSoa(aggs.aggs[a], soa.ptrs[a], slot, r32);
        }
    }
    if (agg0_is_cstar && prev_slot != kEmptyRowId) flush_a1_cstar();
    __syncthreads();

    for (uint32_t s = tid; s < num_slots; s += kBlockThreads) {
        if (s_rep[s] != kEmptyRowId) atomicMin(&d_slot_rep[s], s_rep[s]);
        if (agg0_is_cstar) {
            uint64_t total = 0ULL;
            for (uint32_t k = 0u; k < kReplicas; ++k) total += s_cnt0[k][s];
            if (total != 0ULL) AtomicAddU64(&soa.ptrs[0].u64_a[s], total);
        }
    }
}

__global__ void DenseDirectSlotAggKernel(GaggDeviceCol key_col, GaggAggSet aggs,
                                         const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                         uint64_t min_ord, uint32_t domain_size,
                                         uint32_t *d_slot_rep, AggSoaSet soa,
                                         uint32_t dyn_pool_words = kAggCombPoolWords) {
    extern __shared__ SmemWord64 s_pool[];
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    __shared__ uint32_t s_rep[kA1MaxDomain + 1u];
    const bool use_smem_rep = (domain_size <= kA1MaxDomain);
    if (use_smem_rep && threadIdx.x <= domain_size) s_rep[threadIdx.x] = kEmptyRowId;
    const uint32_t comb_slots = SmemCombSetupDyn(
        aggs, s_gid, s_pool, dyn_pool_words, s_agg_off, false,
        static_cast<uint64_t>(domain_size) + 1ULL);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    const volatile uint32_t *v_slot_rep = d_slot_rep;

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint32_t slot = DenseDirectKeySlot(key_col, r, min_ord, domain_size);
        const uint32_t r32 = static_cast<uint32_t>(r);
        if (use_smem_rep) {
            if (r32 < *reinterpret_cast<const volatile uint32_t *>(&s_rep[slot])) {
                atomicMin(&s_rep[slot], r32);
            }
        } else if (r32 < v_slot_rep[slot]) {
            atomicMin(&d_slot_rep[slot], r32);
        }
        (void)SmemCombAccumulateRow(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots, slot, r32);
    }
    SmemCombFlushToSoa(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots);
    if (use_smem_rep) {
        __syncthreads();
        if (threadIdx.x <= domain_size && s_rep[threadIdx.x] != kEmptyRowId) {
            atomicMin(&d_slot_rep[threadIdx.x], s_rep[threadIdx.x]);
        }
    }
}

__global__ void DenseVariancePass2Kernel(GaggDeviceCol key_col, GaggAggSet aggs,
                                         const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                         uint64_t min_ord, uint32_t domain_size, AggSoaSet soa) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_var_off[TENZZA_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemVar2Setup(aggs, s_gid, s_pool, s_var_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) continue;
        const uint32_t slot = DenseDirectKeySlot(key_col, r, min_ord, domain_size);
        SmemVar2AccumulateRow(aggs, soa, s_gid, s_pool, s_var_off, comb_slots, slot,
                              static_cast<uint32_t>(r));
    }
    SmemVar2FlushToSoa(aggs, soa, s_gid, s_pool, s_var_off, comb_slots);
}

__global__ void MapDenseSlotToGidKernel(GaggDeviceCol key_col, const uint64_t *global_filter,
                                        const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                        uint64_t min_ord, uint32_t domain_size,
                                        const uint32_t *d_slot_to_gid, uint32_t *d_row_gids) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_rows;
         i += stride) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) {
            d_row_gids[i] = kInvalidGroupId;
            continue;
        }
        const uint32_t slot = DenseDirectKeySlot(key_col, r, min_ord, domain_size);
        d_row_gids[i] = d_slot_to_gid[slot];
    }
}

// ---------------------------------------------------------------------------
// Variant A2: SMEM Heavy-Hitter + Coalescing + Zero-Rescan Mid-Scan Spill
// ---------------------------------------------------------------------------

__device__ inline void InitPartialBlockSlot(const GaggAggSet &aggs, GaggPartialAggState *slot_aggs,
                                            uint32_t *slot_var_anchor) {
    for (uint32_t a = 0u; a < aggs.num_aggs; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        slot_aggs[a] = IdentityPartial(ad);
        slot_var_anchor[a] = kEmptyRowId;
    }
}

__device__ inline void AccumulateWarpPeersToBlockPartial(
    const GaggAggSet &aggs, GaggPartialAggState *my_partials, uint32_t *my_anchors,
    uint32_t sl, uint32_t row, AggWarpMask peer, bool is_leader) {
    const uint32_t na = aggs.num_aggs;
    GaggPartialAggState *slot_aggs = my_partials + static_cast<size_t>(sl) * na;
    uint32_t *slot_var_anchor = my_anchors + static_cast<size_t>(sl) * na;
    for (uint32_t a = 0u; a < na; ++a) {
        const GaggAggDesc &ad = aggs.aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) continue;
        const bool pass_filt = (ad.has_filter == 0u || RowIsValid(ad.filter_bits, row));
        GaggPartialAggState &st = slot_aggs[a];
        if (ad.agg_op == TENZZA_AGG_OP_COUNT_STAR) {
            const uint64_t cnt = AggWarpPeerReduceSumU64(peer, pass_filt ? 1ULL : 0ULL);
            if (is_leader && cnt != 0ULL) AtomicAddU64(&st.u0, cnt);
            continue;
        }
        if (IsVarOrStdOp(ad.agg_op) || (IsMinMaxOp(ad.agg_op) && IsRowIdMinMaxCol(ad.val_col))) {
            if (!pass_filt) continue;
            bool has_vlen = false;
            int64_t vlen = 0LL;
            if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                uint32_t sh = 0xFFFFFFFFu;
                vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, sh);
                if (vlen < 0LL) continue;
                has_vlen = true;
            } else if (!ColRowValid(ad.val_col, row)) {
                continue;
            }
            if (IsMinMaxOp(ad.agg_op)) {
                auto *brow = reinterpret_cast<uint32_t *>(&st.u0);
                AtomicMinMaxRowId(brow, row, ad.val_col, ad.agg_op == TENZZA_AGG_OP_MIN);
            } else {
                uint32_t arow = atomicCAS(&slot_var_anchor[a], kEmptyRowId, row);
                if (arow == kEmptyRowId) arow = row;
                const double x = has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, row);
                const double anchor = (arow == row) ? x : LoadNumericAsDouble(ad.val_col, arow);
                const double d = IsFiniteF64(anchor) ? (x - anchor) : (x - x);
                AtomicAddF64(&st.d0, d);
                AtomicAddF64(&st.d1, d * d);
                AtomicAddU64(&st.u3, 1ULL);
            }
            continue;
        }
        bool has_val = pass_filt;
        bool has_vlen = false;
        int64_t vlen = 0LL;
        if (has_val) {
            if (ad.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                uint32_t sh = 0xFFFFFFFFu;
                vlen = LoadVarcharTransformedLenDevWithHint(ad.val_col, row, sh);
                if (vlen < 0LL) has_val = false;
                else has_vlen = true;
            } else if (!ColRowValid(ad.val_col, row)) {
                has_val = false;
            }
        }
        if (ad.agg_op == TENZZA_AGG_OP_COUNT) {
            const uint64_t cnt = AggWarpPeerReduceSumU64(peer, has_val ? 1ULL : 0ULL);
            if (is_leader && cnt != 0ULL) AtomicAddU64(&st.u0, cnt);
        } else if (ad.agg_op == TENZZA_AGG_OP_SUM_I128 ||
                   (ad.agg_op == TENZZA_AGG_OP_AVG && ad.is_int_avg != 0u)) {
            uint64_t lo = 0ULL, ext = 0ULL, cnt = 0ULL;
            int64_t hi = 0LL;
            if (has_val) {
                const auto v = has_vlen ? tenzza::runtime::semantics::MakeI128FromI64(vlen)
                                        : LoadNumericAsI128(ad.val_col, row);
                lo = v.lo; hi = v.hi; ext = (hi < 0) ? ~0ULL : 0ULL; cnt = 1ULL;
            }
            AggWarpPeerReduceSumI192(peer, lo, hi, ext, cnt);
            if (is_leader && cnt != 0ULL) {
                AtomicAddI128Checked(&st.u0, &st.u1, &st.u2,
                                     tenzza::runtime::semantics::SignedI128{lo, hi});
                const uint64_t sgn = (hi < 0) ? ~0ULL : 0ULL;
                if (ext != sgn) AtomicAddU64(&st.u2, ext - sgn);
                AtomicAddU64(&st.u3, cnt);
            }
        } else if (ad.agg_op == TENZZA_AGG_OP_SUM_F64 || ad.agg_op == TENZZA_AGG_OP_AVG) {
            double dv = 0.0;
            uint64_t cnt = 0ULL;
            if (has_val) {
                dv = has_vlen ? static_cast<double>(vlen) : LoadNumericAsDouble(ad.val_col, row);
                cnt = 1ULL;
            }
            AggWarpPeerReduceSumF64(peer, dv, cnt);
            if (is_leader && cnt != 0ULL) {
                AtomicAddF64(&st.d0, dv);
                AtomicAddU64(&st.u3, cnt);
            }
        } else if (ad.agg_op == TENZZA_AGG_OP_MIN || ad.agg_op == TENZZA_AGG_OP_MAX) {
            const bool is_min = (ad.agg_op == TENZZA_AGG_OP_MIN);
            uint64_t ok = is_min ? 0xFFFFFFFFFFFFFFFFULL : 0ULL;
            uint64_t mm_tag = 0ULL;
            if (has_val) {
                ok = has_vlen ? (static_cast<uint64_t>(vlen) ^ 0x8000000000000000ULL)
                              : EncodeTotalOrderKey64Fixed(ad.val_col, row);
                mm_tag = has_vlen ? 1ULL : EncodeMinMaxRowTagFixed(ad.val_col, row);
            }
            AggWarpPeerReduceMinMaxU64(peer, ok, mm_tag, is_min);
            if (is_leader && mm_tag != 0ULL) {
                const uint64_t cur = *reinterpret_cast<const volatile uint64_t *>(&st.u0);
                if (is_min) { if (ok < cur) AtomicMinU64(&st.u0, ok); }
                else { if (ok > cur) AtomicMaxU64(&st.u0, ok); }
                AtomicUpdateMinMaxTag(&st.u3, mm_tag);
            }
        }
    }
}

__global__ void A2SmemHeavyHitterKernel(
    GaggKeySet keys, GaggAggSet aggs, const uint32_t *d_active_rows_or_null, uint64_t num_rows,
    uint64_t num_tiles, uint32_t tile_rows, uint32_t *d_tile_cursor, uint32_t *d_spill_flag,
    uint8_t *d_tile_done, uint32_t *d_overflow_rows, uint32_t *d_overflow_cnt,
    GaggPartialAggState *d_block_partials, uint32_t *d_block_var_anchors,
    FlushedSmemKey *d_flushed_keys, GaggPartialAggState *d_flushed_aggs, uint32_t *d_flushed_cnt) {
    constexpr uint32_t kMaxLoad = 192u;
    constexpr uint32_t kMask = kA2SmemCap - 1u;
    constexpr uint32_t kA2Reps = 4u;

    __shared__ uint64_t s_entries[kA2SmemCap];
    __shared__ uint64_t s_hashes[kA2SmemCap];
    __shared__ uint64_t s_cstar[kA2Reps][kA2SmemCap];
    __shared__ uint32_t s_distinct_cnt;
    __shared__ uint32_t s_tile_id;
    __shared__ uint32_t s_stop;
    __shared__ uint64_t s_lane_hash[kBlockThreads];
    __shared__ uint32_t s_lane_row[kBlockThreads];
    __shared__ uint32_t s_lane_slot[kBlockThreads];
    __shared__ uint8_t s_lane_active[kBlockThreads];
    __shared__ uint8_t s_lane_eq_prev[kBlockThreads];

    const uint32_t tid = threadIdx.x;
    const uint32_t na = aggs.num_aggs;
    const bool track_min_rep = KeysHaveFloatDType(keys);
    const bool pure_cstar = (na == 1u && aggs.aggs[0].agg_op == TENZZA_AGG_OP_COUNT_STAR &&
                             aggs.aggs[0].has_filter == 0u);
    GaggPartialAggState *my_partials = d_block_partials +
                                       static_cast<size_t>(blockIdx.x) * kA2SmemCap * na;
    uint32_t *my_anchors = d_block_var_anchors + static_cast<size_t>(blockIdx.x) * kA2SmemCap * na;

    for (uint32_t s = tid; s < kA2SmemCap; s += kBlockThreads) {
        s_entries[s] = kEmptyEntryU64;
        s_hashes[s] = 0ULL;
        for (uint32_t rp = 0u; rp < kA2Reps; ++rp) s_cstar[rp][s] = 0ULL;
        if (!pure_cstar) {
            InitPartialBlockSlot(aggs, my_partials + static_cast<size_t>(s) * na,
                                 my_anchors + static_cast<size_t>(s) * na);
        }
    }
    if (tid == 0u) {
        s_distinct_cnt = 0u;
        s_stop = 0u;
    }
    __syncthreads();

    VNativeSegCursor seg_cur{};

    for (;;) {
        if (tid == 0u) {
            if (AtomicLoadU32(d_spill_flag) != 0u) {
                s_stop = 1u;
            } else {
                const uint32_t t = atomicAdd(d_tile_cursor, 1u);
                if (static_cast<uint64_t>(t) >= num_tiles) {
                    s_stop = 1u;
                } else {
                    s_tile_id = t;
                }
            }
        }
        __syncthreads();
        if (s_stop != 0u) break;

        const uint64_t t_start = static_cast<uint64_t>(s_tile_id) * tile_rows;
        const uint64_t t_end = (t_start + tile_rows < num_rows) ? (t_start + tile_rows) : num_rows;

        for (uint64_t base = t_start; base < t_end; base += kBlockThreads) {
            const uint64_t idx = base + tid;
            const bool in_range = (idx < t_end);
            const uint64_t r =
                in_range ? (d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[idx]) : idx)
                         : 0ULL;
            const bool active =
                in_range && (aggs.global_filter == nullptr || RowIsValid(aggs.global_filter, r));
            uint64_t h64 = 0ULL;
            if (active) h64 = FastHashKeyWithCursor(keys, r, seg_cur);

            s_lane_active[tid] = active ? 1u : 0u;
            s_lane_hash[tid] = h64;
            s_lane_row[tid] = static_cast<uint32_t>(r);
            s_lane_slot[tid] = kEmptyRowId;
            __syncthreads();

            // Wave32/wave64-safe adjacent-lane coalescing inside each 32-lane sub-block.
            bool coalesced_follower = false;
            if (active && (tid & 31u) != 0u && s_lane_active[tid - 1u] != 0u &&
                s_lane_hash[tid - 1u] == h64 &&
                FastKeyTuplesEqualWithCursor(keys, r, s_lane_row[tid - 1u], seg_cur)) {
                coalesced_follower = true;
            }
            s_lane_eq_prev[tid] = coalesced_follower ? 1u : 0u;

            uint32_t found_slot = kEmptyRowId;
            if (active && !coalesced_follower) {
                const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
                const uint64_t desired =
                    (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
                const volatile uint64_t *v_entries =
                    reinterpret_cast<const volatile uint64_t *>(s_entries);
                const volatile uint32_t *v_distinct =
                    reinterpret_cast<const volatile uint32_t *>(&s_distinct_cnt);
                for (uint32_t step = 0u; step < kA2SmemCap; ++step) {
                    const uint32_t sl = (static_cast<uint32_t>(h64) + step) & kMask;
                    uint64_t cur = v_entries[sl];
                    if (cur == kEmptyEntryU64) {
                        if (*v_distinct >= kMaxLoad) break;
                        const uint64_t prev = AtomicCasU64(&s_entries[sl], kEmptyEntryU64, desired);
                        if (prev == kEmptyEntryU64) {
                            s_hashes[sl] = h64;
                            atomicAdd(&s_distinct_cnt, 1u);
                            found_slot = sl;
                            break;
                        }
                        cur = prev;
                    }
                    const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
                    const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                    if (ctag == tag && FastKeyTuplesEqualWithCursor(keys, crow, r, seg_cur)) {
                        if (track_min_rep && static_cast<uint32_t>(r) < crow) {
                            AtomicMinEntryRowU64(&s_entries[sl], static_cast<uint32_t>(r));
                        }
                        found_slot = sl;
                        break;
                    }
                }
                s_lane_slot[tid] = found_slot;
            }
            __syncthreads();

            // Resolve coalesced followers to their run leader's slot & coalesce pure COUNT(*).
            if (active) {
                uint32_t sl = s_lane_slot[tid];
                if (coalesced_follower) {
                    uint32_t leader = tid;
                    while ((leader & 31u) != 0u && s_lane_eq_prev[leader] != 0u) {
                        --leader;
                    }
                    sl = s_lane_slot[leader];
                }
                if (sl != kEmptyRowId) {
                    if (track_min_rep && coalesced_follower) {
                        AtomicMinEntryRowU64(&s_entries[sl], static_cast<uint32_t>(r));
                    }
                    const AggWarpMask am = AggWarpActiveMask();
                    const AggWarpMask peer = AggWarpMatchAnyU32(am, sl);
                    const bool is_leader = AggWarpPeerIsLeader(peer);
                    if (pure_cstar) {
                        const uint64_t wcnt = AggWarpPeerReduceSumU64(peer, 1ULL);
                        if (is_leader && wcnt != 0ULL) {
                            AtomicAddU64(&s_cstar[tid >> 6u][sl], wcnt);
                        }
                    } else {
                        AccumulateWarpPeersToBlockPartial(aggs, my_partials, my_anchors, sl,
                                                          static_cast<uint32_t>(r), peer, is_leader);
                    }
                } else {
                    // SMEM full: append ONLY this unaggregated row to overflow buffer & flag spill.
                    const uint32_t pos = atomicAdd(d_overflow_cnt, 1u);
                    d_overflow_rows[pos] = static_cast<uint32_t>(r);
                    atomicExch(d_spill_flag, 1u);
                }
            }
            __syncthreads();
        }

        if (tid == 0u) d_tile_done[s_tile_id] = 1u;
        __syncthreads();
    }

    // Flush occupied SMEM slots once per block (converting shifted variance to exact WelfordState).
    for (uint32_t sl = tid; sl < kA2SmemCap; sl += kBlockThreads) {
        const uint64_t ent = s_entries[sl];
        if (ent == kEmptyEntryU64) continue;
        const uint32_t owner_row = static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
        const uint32_t out_idx = atomicAdd(d_flushed_cnt, 1u);
        d_flushed_keys[out_idx] = FlushedSmemKey{owner_row, 0u, s_hashes[sl]};
        GaggPartialAggState *src_p = my_partials + static_cast<size_t>(sl) * na;
        uint32_t *src_a = my_anchors + static_cast<size_t>(sl) * na;
        GaggPartialAggState *dst_p = d_flushed_aggs + static_cast<size_t>(out_idx) * na;
        if (pure_cstar) {
            GaggPartialAggState st{};
            uint64_t tot = 0ULL;
            for (uint32_t rp = 0u; rp < kA2Reps; ++rp) tot += s_cstar[rp][sl];
            st.u0 = tot;
            dst_p[0] = st;
            continue;
        }
        for (uint32_t a = 0u; a < na; ++a) {
            GaggPartialAggState st = src_p[a];
            if (IsVarOrStdOp(aggs.aggs[a].agg_op) && st.u3 > 0ULL) {
                const uint32_t arow = src_a[a];
                const double anchor = LoadNumericAsDouble(aggs.aggs[a].val_col, arow);
                const double n = static_cast<double>(st.u3);
                if (st.u3 == 1ULL) {
                    st.d0 = anchor;
                    st.d1 = 0.0;
                } else if (IsFiniteF64(anchor) && IsFiniteF64(st.d0) && IsFiniteF64(st.d1)) {
                    const double s1 = st.d0;
                    const double s2 = st.d1;
                    st.d0 = anchor + s1 / n;
                    double m2 = s2 - (s1 * s1) / n;
                    if (IsFiniteF64(m2) && m2 < 0.0) m2 = 0.0;
                    st.d1 = m2;
                } else {
                    st.d0 = anchor;
                    st.d1 = tenzza::runtime::semantics::BitsToDouble(0x7FF8000000000000ULL);
                }
            }
            dst_p[a] = st;
        }
    }
}


__global__ void SampleInlineKeyNdv64KKernel(GaggKeySet keys, InlineKeyPackPlan kp,
                                            const uint64_t *global_filter,
                                            const uint32_t *d_act_rows, uint64_t active_rows,
                                            uint64_t sample_cnt, uint64_t stride,
                                            uint64_t *d_ht_fp, uint64_t ht_mask,
                                            uint32_t *d_unique_cnt) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t local_u = 0u;
    const uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * kBlockThreads + tid;
    const uint64_t gstride = static_cast<uint64_t>(gridDim.x) * kBlockThreads;
    for (uint64_t s = gtid; s < sample_cnt; s += gstride) {
        const uint64_t idx = s * stride;
        if (idx >= active_rows) break;
        const uint64_t r = d_act_rows ? static_cast<uint64_t>(d_act_rows[idx]) : idx;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        uint64_t fp = 0ULL;
        uint64_t h = 0ULL;
        if (kp.mode == 1u) {
            fp = LoadInlineFixed64KeyWithPlan(keys, kp, r);
            h = SplitMix64(fp);
        } else {
            uint64_t k0 = 0ULL;
            uint64_t k1 = 0ULL;
            LoadInlineFixed128KeyWithPlan(keys, kp, r, k0, k1);
            h = CombineHash64(SplitMix64(k0), SplitMix64(k1));
            fp = h;
        }
        if (fp == kEmptyInlineKey) fp ^= 0x1ULL;
        uint64_t sl = h & ht_mask;
        for (uint32_t step = 0u; step < 64u; ++step) {
            uint64_t cur = AtomicLoadAcquireU64(&d_ht_fp[sl]);
            if (cur == kEmptyInlineKey) {
                const uint64_t prev = AtomicCasU64(&d_ht_fp[sl], kEmptyInlineKey, fp);
                if (prev == kEmptyInlineKey) {
                    ++local_u;
                    break;
                }
                cur = prev;
            }
            if (cur == fp) break;
            sl = (sl + 1ULL) & ht_mask;
        }
    }
    s_cnt[tid] = local_u;
    __syncthreads();
    for (uint32_t off = kBlockThreads >> 1u; off > 0u; off >>= 1u) {
        if (tid < off) s_cnt[tid] += s_cnt[tid + off];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_unique_cnt, s_cnt[0]);
}

bool ConfirmHighNdvViaSample64K(const GaggResolvedContext &ctx, int32_t device_id) {
    const InlineKeyPackPlan kp = BuildInlineKeyPackPlan(ctx.keys);
    if (kp.mode != 1u && kp.mode != 2u) return false;
    constexpr uint64_t kSampleRows = 65536ULL;
    constexpr uint64_t kHtCap = 131072ULL;
    const size_t fp_bytes = static_cast<size_t>(kHtCap) * sizeof(uint64_t);
    const size_t need = fp_bytes + 256u;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, need, device_id);
    if (!sc || !sc.Ensure(need, 256u, device_id)) return false;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return false;
    auto *d_fp = reinterpret_cast<uint64_t *>(sc.d_base());
    auto *d_cnt = reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(sc.d_base()) + fp_bytes);
    if (HipFail(hipMemsetAsync(d_fp, 0xFF, fp_bytes, stream)) ||
        HipFail(hipMemsetAsync(d_cnt, 0, sizeof(uint32_t), stream))) {
        return false;
    }
    const uint64_t stride = std::max<uint64_t>(1ULL, ctx.active_row_count / kSampleRows);
    const uint64_t scnt = std::min<uint64_t>(kSampleRows, (ctx.active_row_count + stride - 1ULL) / stride);
    const uint32_t blocks = std::min<uint32_t>(256u, std::max<uint32_t>(1u, GridBlocksFor(scnt)));
    SampleInlineKeyNdv64KKernel<<<blocks, kBlockThreads, 0, stream>>>(
        ctx.keys, kp, ctx.aggs.global_filter, ctx.d_active_rows, ctx.active_row_count, scnt, stride,
        d_fp, kHtCap - 1ULL, d_cnt);
    uint32_t h_unique = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(hipMemcpyAsync(sc.h_meta(), d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return false;
    }
    std::memcpy(&h_unique, sc.h_meta(), sizeof(uint32_t));
    // Coupon-collector gate: at 65536 samples, G <= 250K yields <= 57K uniques;
    // true high-NDV (>= 4M) yields ~65K uniques (> 88%). Require >= 56K uniques to enter A5.
    return (scnt >= 32768ULL) && (static_cast<uint64_t>(h_unique) * 100ULL >= scnt * 85ULL);
}

int32_t SelectAutoVariant(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                          int32_t device_id) {
    if (plan->num_keys == 0u) return TENZZA_AGG_VARIANT_A0_TREE_RLE;
    if (plan->has_limit != 0u) {
        if (plan->order_by_agg_idx != UINT32_MAX) return TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
        return TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT;
    }
    if (plan->vram_budget_bytes > 0ULL) {
        const uint64_t eff_rows = ctx.active_row_count;
        const uint64_t est_ndv = (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, eff_rows) : eff_rows;
        const uint64_t est_a4 =
            NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL)) * 12ULL +
            eff_rows * 4ULL +
            EstimateAggSoaBytes(ctx.aggs, std::min(est_ndv, eff_rows), false);
        if (est_a4 > plan->vram_budget_bytes) return TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
    }
    bool any_seg_null = false;
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].seg_has_null != 0u) any_seg_null = true;
    }
    bool any_agg_filter = false;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (ctx.aggs.aggs[a].has_filter != 0u) any_agg_filter = true;
    }
    if (!any_seg_null && !any_agg_filter && plan->keys[0].d_rle_run_lengths_or_null != nullptr &&
        plan->keys[0].rle_num_runs > 0ULL && plan->d_global_filter_bitmask_or_null == nullptr &&
        !ctx.has_any_distinct) {
        return TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG;
    }
    if (plan->num_keys == 1u && ctx.keys.cols[0].is_flex_varchar == 2u &&
        ctx.key_views[0].storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT &&
        ctx.keys.cols[0].byte_count <= 65536ULL) {
        return TENZZA_AGG_VARIANT_A1_SMEM_DIRECT;
    }
    if (plan->num_keys == 1u && plan->ndv_hint > 0ULL && plan->ndv_hint <= 32ULL &&
        (IsIntegerDType(ctx.keys.cols[0].dtype) || ctx.keys.cols[0].dtype == TENZZA_DTYPE_BOOL)) {
        return TENZZA_AGG_VARIANT_A1_SMEM_DIRECT;
    }
    // Restrict A2_SMEM_SPILL strictly to pure COUNT(*) because A2SmemHeavyHitterKernel places
    // my_partials in global memory doing multiple 64-bit global atomics per row; let A4 fused
    // inline64/128 multi-agg handle low-G non-COUNT(*) aggregates.
    bool pure_count_star = true;
    for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
        if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            pure_count_star = false;
            break;
        }
    }
    const bool prefer_a4_fast_key =
        (BuildInlineKeyPackPlan(ctx.keys).mode == 1u) ||
        (ctx.keys.num_keys == 1u && ctx.keys.cols[0].is_flex_varchar == 1u) ||
        (ctx.keys.num_keys == 1u && ctx.keys.cols[0].is_flex_varchar == 0u &&
         ctx.keys.cols[0].data != nullptr && IsFixed64EncodableDType(ctx.keys.cols[0].dtype));
    if (plan->ndv_hint > 0ULL && plan->ndv_hint <= 192ULL && !ctx.has_any_distinct &&
        pure_count_star && !prefer_a4_fast_key) {
        return TENZZA_AGG_VARIANT_A2_SMEM_SPILL;
    }
    if (!ctx.has_any_distinct && ctx.active_row_count >= 16000000ULL &&
        (plan->ndv_hint >= 4000000ULL || plan->ndv_hint == 0ULL) &&
        (BuildInlineKeyPackPlan(ctx.keys).mode != 0u)) {
        const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        const uint64_t est_ndv = (plan->ndv_hint > 0ULL)
                                     ? std::min<uint64_t>(plan->ndv_hint, ctx.active_row_count)
                                     : std::min<uint64_t>(ctx.active_row_count, 16777216ULL);
        const uint64_t est_ht_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
        if (EstimateSingleTableGroupByBytes(ctx, est_ht_cap) > prof.L2PartitionTargetBytes() * 4ULL &&
            ConfirmHighNdvViaSample64K(ctx, device_id)) {
            return TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        }
    }
    return TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
}


} // namespace

int32_t ResolveInputColumn(
    const TenzzaColumnView &cv, uint64_t table_rows, int32_t device_id, GaggResolvedContext &ctx,
    std::vector<GaggFlexVarcharRef> &h_flex,
    std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> &h_vnative_ptrs,
    std::vector<uint8_t> &h_need_ephemeral_hash, bool need_ephemeral_hash, int32_t &flex_idx_out,
    GaggDeviceCol &col_out, bool *is_known_const_out) {
    flex_idx_out = -1;
    if (is_known_const_out != nullptr) *is_known_const_out = false;
    if (cv.dtype < TENZZA_DTYPE_I8 || cv.dtype > TENZZA_DTYPE_I128) return TENZZA_AGG_ERR_UNSUPPORTED;

    if (cv.storage_kind == TENZZA_STORAGE_FLAT) {
        if (cv.d_indexed_row_ids != nullptr) return TENZZA_AGG_ERR_UNSUPPORTED;
        col_out = MakeDeviceCol(cv);
        return TENZZA_AGG_OK;
    }

    if (cv.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF) {
        if (cv.d_indexed_row_ids != nullptr) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (cv.dtype == TENZZA_DTYPE_VARCHAR || cv.dtype == TENZZA_DTYPE_I128) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (table_rows == 0ULL) {
            col_out = GaggDeviceCol{};
            col_out.dtype = cv.dtype;
            col_out.row_count = 0ULL;
            return TENZZA_AGG_OK;
        }
        if (device_id != 0) return TENZZA_AGG_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (cv.store_table_rows != 0ULL) ? cv.store_table_rows : table_rows;
        TenzzaColKey ck{cv.store_table_hash, ref_rows, cv.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_AGG_ERR_INVALID_ARG;
        auto ff = tenzza::storage::internal::ResolveFixedColView(ck, entry, nullptr);
        if (!ff || !ff->d_data || ff->rows < table_rows) return TENZZA_AGG_ERR_INVALID_ARG;
        if (ff->width != 1u && ff->width != 2u && ff->width != 4u && ff->width != 8u) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if ((cv.dtype == TENZZA_DTYPE_F32 && ff->width != 4u) ||
            (cv.dtype == TENZZA_DTYPE_F64 && ff->width != 8u)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        if (is_known_const_out != nullptr && entry->fixed_comp != nullptr &&
            entry->fixed_comp->total_rows >= table_rows) {
            const auto &fc = *entry->fixed_comp;
            if (!fc.has_null && fc.has_minmax && fc.min_val == fc.max_val &&
                cv.dtype != TENZZA_DTYPE_F32 && cv.dtype != TENZZA_DTYPE_F64) {
                *is_known_const_out = true;
            } else if (fc.num_segs > 0u && fc.h_segs.size() == fc.num_segs) {
                bool all_const_val = true;
                bool all_const_null = true;
                const int64_t cv0 = fc.h_segs[0].const_val;
                for (const auto &seg : fc.h_segs) {
                    if (seg.encoding != TENZZA_FIXED_SEG_CONST_VAL ||
                        seg.const_val != cv0 || seg.seg_has_null != 0u) {
                        all_const_val = false;
                    }
                    if (seg.encoding != TENZZA_FIXED_SEG_CONST_ALL_NULL) {
                        all_const_null = false;
                    }
                }
                if (all_const_val || all_const_null) *is_known_const_out = true;
            }
        }
        ctx.pinned_store_refs.push_back(std::move(entry));
        ctx.pinned_store_refs.push_back(ff);

        col_out = GaggDeviceCol{};
        col_out.data = ff->d_data;
        col_out.valid_u8 = (ff->has_null && ff->d_valid != nullptr) ? ff->d_valid : nullptr;
        col_out.row_count = table_rows;
        col_out.dtype = cv.dtype;
        col_out.has_nulls = (col_out.valid_u8 != nullptr) ? 1u : 0u;
        col_out.valid_is_u8 = (col_out.valid_u8 != nullptr) ? 1u : 0u;
        col_out.fixed_width = ff->width;
        return TENZZA_AGG_OK;
    }

    if (cv.storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_REF) {
        if (cv.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (table_rows == 0ULL) {
            col_out = GaggDeviceCol{};
            col_out.dtype = TENZZA_DTYPE_VARCHAR;
            col_out.row_count = 0ULL;
            return TENZZA_AGG_OK;
        }
        if (device_id != 0) return TENZZA_AGG_ERR_UNSUPPORTED;
        const uint64_t ref_rows = (cv.store_table_rows != 0ULL) ? cv.store_table_rows : table_rows;
        TenzzaColKey ck{cv.store_table_hash, ref_rows, cv.store_col_idx, 0u};
        auto entry = tenzza::storage::internal::Store().Find(ck);
        if (!entry) return TENZZA_AGG_ERR_INVALID_ARG;
        const bool is_indexed = (cv.d_indexed_row_ids != nullptr);
        const auto flex = tenzza::storage::internal::MakeFlexStrColDev(entry.get(), &cv);
        if (flex.kind != 1 && flex.kind != 2) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (is_indexed && flex.kind != 1) return TENZZA_AGG_ERR_UNSUPPORTED;

        bool has_nulls = false;
        uint64_t aux_meta = 0ULL;
        const tenzza::storage::internal::GpuVarcharNativeCompCol *vnative_ptr = nullptr;
        if (flex.kind == 1) {
            if (!entry->vnative ||
                (!is_indexed && entry->vnative->total_rows < table_rows) ||
                (is_indexed && table_rows > 0ULL && entry->vnative->total_rows == 0ULL)) {
                return TENZZA_AGG_ERR_INVALID_ARG;
            }
            // Do not expose raw segment-table host_vnative on IndexedStoreRef (row IDs are
            // remapped through indexed_row_ids, so dict-only/LocalDict fast paths must skip it).
            vnative_ptr = is_indexed ? nullptr : entry->vnative.get();
            has_nulls = entry->vnative->has_null || (entry->vnative->null_rows > 0ULL) ||
                        (is_indexed && (cv.indexed_allow_null_sentinel != 0u || cv.has_nulls != 0u));
            if (!has_nulls) {
                for (const auto &seg : entry->vnative->h_segs) {
                    if (seg.seg_has_null != 0u ||
                        seg.valid_kind != TENZZA_VALID_ALL_VALID) {
                        has_nulls = true;
                        break;
                    }
                }
            }
        } else {
            if (!entry->vdict || entry->vdict->total_rows < table_rows) {
                return TENZZA_AGG_ERR_INVALID_ARG;
            }
            has_nulls = (entry->vdict->null_rows > 0ULL) || (cv.has_nulls != 0u);
            aux_meta = static_cast<uint64_t>(flex.dict_num_unique);
        }
        ctx.pinned_store_refs.push_back(std::move(entry));
        flex_idx_out = static_cast<int32_t>(h_flex.size());
        GaggFlexVarcharRef fref{};
        fref.flex = flex;
        h_flex.push_back(fref);
        h_vnative_ptrs.push_back(vnative_ptr);
        h_need_ephemeral_hash.push_back(need_ephemeral_hash ? 1u : 0u);

        col_out = GaggDeviceCol{};
        col_out.row_count = table_rows;
        col_out.byte_count = aux_meta;
        col_out.dtype = TENZZA_DTYPE_VARCHAR;
        col_out.has_nulls = has_nulls ? 1u : 0u;
        col_out.is_flex_varchar = static_cast<uint8_t>(flex.kind);
        return TENZZA_AGG_OK;
    }

    if (cv.storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT) {
        if (cv.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (table_rows == 0ULL) {
            col_out = GaggDeviceCol{};
            col_out.dtype = TENZZA_DTYPE_VARCHAR;
            col_out.row_count = 0ULL;
            return TENZZA_AGG_OK;
        }
        if (!cv.d_dict_codes) return TENZZA_AGG_ERR_INVALID_ARG;
        if (cv.dict_cardinality > 0u && (!cv.d_offs || (cv.byte_count > 0ULL && !cv.d_data))) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        TenzzaColumnView eff = cv;
        if (cv.dict_is_canonical == 0u && cv.dict_cardinality > 0u) {
            TenzzaColumnView canon{};
            const int32_t crc = tenzza_dict_canonicalize(&cv, &canon, device_id);
            if (crc != TENZZA_EXPR_OK) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            auto adopt = [&](void *p) {
                if (p != nullptr) {
                    DeviceBuf b;
                    b.ptr = p;
                    b.bytes = 0u;
                    b.device_id = device_id;
                    b.tracker = nullptr;
                    ctx.owned_expr_bufs.push_back(std::move(b));
                }
            };
            adopt(canon.d_data);
            adopt(canon.d_offs);
            adopt(canon.d_lens);
            adopt(canon.d_valid_bits);
            adopt(const_cast<uint32_t *>(canon.d_dict_codes));
            adopt(const_cast<uint64_t *>(canon.d_dict_valid_bits));
            eff = canon;
        }
        flex_idx_out = static_cast<int32_t>(h_flex.size());
        GaggFlexVarcharRef fref{};
        fref.flex.kind = 2;
        fref.flex.dict_num_unique = eff.dict_cardinality;
        fref.flex.d_dict_codes = eff.d_dict_codes;
        fref.flex.d_dict_bytes = static_cast<const uint8_t *>(eff.d_data);
        fref.flex.d_dict_off = eff.d_offs;
        fref.flex.d_dict_len = eff.d_lens;
        fref.flex.d_row_ids = eff.d_indexed_row_ids;
        fref.flex.allow_null_sentinel = eff.indexed_allow_null_sentinel;
        fref.is_transient_dict = 1u;
        fref.dict_is_canonical = 1u;
        fref.d_dict_valid_bits = eff.d_dict_valid_bits;
        fref.d_row_valid_bits = eff.d_valid_bits;
        h_flex.push_back(fref);
        h_vnative_ptrs.push_back(nullptr);
        h_need_ephemeral_hash.push_back(0u);

        col_out = GaggDeviceCol{};
        col_out.row_count = table_rows;
        col_out.byte_count = static_cast<uint64_t>(eff.dict_cardinality);
        col_out.dtype = TENZZA_DTYPE_VARCHAR;
        col_out.has_nulls =
            (eff.has_nulls != 0u || eff.d_valid_bits != nullptr ||
             eff.d_dict_valid_bits != nullptr || eff.dict_cardinality == 0u ||
             eff.indexed_allow_null_sentinel != 0u)
                ? 1u
                : 0u;
        col_out.is_flex_varchar = 2u;
        return TENZZA_AGG_OK;
    }

    return TENZZA_AGG_ERR_UNSUPPORTED;
}


int32_t ValidateAndResolvePlan(const TenzzaTableDesc *table, const TenzzaAggPlanDesc *plan,
                               const TenzzaAggResultDesc *result, int32_t device_id,
                               GaggResolvedContext &ctx, ScratchBudgetTracker &tracker) {
    if (!table || !plan || !result) return TENZZA_AGG_ERR_INVALID_ARG;
    if (plan->num_keys > TENZZA_AGG_MAX_KEYS || plan->num_aggs == 0u ||
        plan->num_aggs > TENZZA_AGG_MAX_AGGS) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (plan->num_keys > 0u && !plan->keys) return TENZZA_AGG_ERR_INVALID_ARG;
    if (!plan->aggs || !result->out_agg_cols) return TENZZA_AGG_ERR_INVALID_ARG;
    if (table->num_cols > 0u && !table->cols) return TENZZA_AGG_ERR_INVALID_ARG;
    if (table->row_count >= static_cast<uint64_t>(kEmptyRowId)) return TENZZA_AGG_ERR_OVERFLOW;
    if (plan->variant_hint < TENZZA_AGG_VARIANT_AUTO ||
        plan->variant_hint > TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }

    // Mandatory fail-closed non-binary collation guard (checked before any GPU work).
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        if (plan->keys[k].collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (plan->keys[k].is_expr != 0u && plan->keys[k].expr_program_or_null != nullptr &&
            plan->keys[k].expr_program_or_null->collation_is_non_binary != 0u) {
            return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (plan->aggs[a].collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (plan->aggs[a].has_expr_input != 0u && plan->aggs[a].expr_input_or_null != nullptr &&
            plan->aggs[a].expr_input_or_null->collation_is_non_binary != 0u) {
            return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        }
    }

    if (const int32_t drc = ValidateDevice(device_id); drc != TENZZA_AGG_OK) return drc;

    ctx.row_count = table->row_count;
    if (ctx.d_active_rows == nullptr) {
        if (ctx.has_precomputed_filter_popcnt && ctx.precomputed_filter_popcnt == 0ULL) {
            ctx.active_row_count = 0ULL;
            ctx.global_filter_all_false = true;
        } else {
            ctx.active_row_count = table->row_count;
            ctx.global_filter_all_false = false;
        }
    } else {
        ctx.global_filter_all_false = (ctx.active_row_count == 0ULL);
    }
    ctx.keys.num_keys = plan->num_keys;
    ctx.aggs.num_aggs = plan->num_aggs;
    ctx.aggs.global_filter =
        (ctx.d_active_rows != nullptr) ? nullptr : plan->d_global_filter_bitmask_or_null;

    std::vector<GaggFlexVarcharRef> h_flex;
    std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> h_vnative_ptrs;
    std::vector<uint8_t> h_need_ephemeral_hash;
    int32_t key_flex_idx[TENZZA_AGG_MAX_KEYS];
    int32_t agg_flex_idx[TENZZA_AGG_MAX_AGGS];
    for (uint32_t i = 0u; i < TENZZA_AGG_MAX_KEYS; ++i) key_flex_idx[i] = -1;
    for (uint32_t i = 0u; i < TENZZA_AGG_MAX_AGGS; ++i) agg_flex_idx[i] = -1;

    // Resolve keys (evaluating ExprPrograms & Store() lookups strictly BEFORE acquiring ExecSlotLease).
    for (uint32_t k = 0u; k < plan->num_keys; ++k) {
        const TenzzaAggKeySpec &ks = plan->keys[k];
        if (ks.is_expr != 0u) {
            const int32_t rc = EvalExprToTempView(ks.expr_program_or_null, table, device_id, ctx,
                                                  tracker, ctx.key_views[k]);
            if (rc != TENZZA_AGG_OK) return rc;
            ctx.keys.cols[k] = MakeDeviceCol(ctx.key_views[k]);
        } else {
            if (ks.col_idx >= table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
            const TenzzaColumnView &cv = table->cols[ks.col_idx];
            ctx.key_views[k] = cv;
            const int32_t rc = ResolveInputColumn(
                cv, ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs, h_need_ephemeral_hash,
                /*need_ephemeral_hash=*/true, key_flex_idx[k], ctx.keys.cols[k],
                &ctx.key_is_known_const[k]);
            if (rc != TENZZA_AGG_OK) return rc;
            if (key_flex_idx[k] >= 0) {
                ctx.key_host_vnative[k] = h_vnative_ptrs[static_cast<size_t>(key_flex_idx[k])];
            }
        }
    }

    // Resolve aggregates & optional ExprProgram inputs.
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.agg_op < TENZZA_AGG_OP_COUNT_STAR || as.agg_op > TENZZA_AGG_OP_STDDEV_POP) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (as.val_transform > TENZZA_AGG_VAL_VARCHAR_OCTET_LEN) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR && as.val_transform != TENZZA_AGG_VAL_IDENTITY) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        GaggAggDesc &ad = ctx.aggs.aggs[a];
        ad = GaggAggDesc{};
        ad.agg_op = as.agg_op;
        ad.val_transform = as.val_transform;
        ad.distinct_tier_hint = as.distinct_tier_hint;
        if (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null == nullptr &&
            table->row_count > 0ULL) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        ad.has_filter = (as.has_filter_mask != 0u && as.d_filter_bitmask_or_null != nullptr) ? 1u : 0u;
        ad.filter_bits = ad.has_filter ? as.d_filter_bitmask_or_null : nullptr;

        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            if (as.has_expr_input != 0u) {
                const int32_t rc = EvalExprToTempView(as.expr_input_or_null, table, device_id, ctx,
                                                      tracker, ctx.agg_views[a]);
                if (rc != TENZZA_AGG_OK) return rc;
                ad.val_col = MakeDeviceCol(ctx.agg_views[a]);
            } else {
                if (as.value_col_idx >= table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
                const TenzzaColumnView &cv = table->cols[as.value_col_idx];
                ctx.agg_views[a] = cv;
                const bool need_hash = (as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT &&
                                        as.val_transform == TENZZA_AGG_VAL_IDENTITY);
                const int32_t rc = ResolveInputColumn(
                    cv, ctx.row_count, device_id, ctx, h_flex, h_vnative_ptrs,
                    h_need_ephemeral_hash, need_hash, agg_flex_idx[a], ad.val_col);
                if (rc != TENZZA_AGG_OK) return rc;
                if (agg_flex_idx[a] >= 0) {
                    ad.host_vnative = h_vnative_ptrs[static_cast<size_t>(agg_flex_idx[a])];
                }
            }
            if (as.val_transform != TENZZA_AGG_VAL_IDENTITY) {
                if (ad.val_col.dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_INVALID_ARG;
                ad.val_col.val_transform = as.val_transform;
                if (ad.val_col.is_flex_varchar == 0u) ad.val_xform_leaf_ok = 1u;
            }
            if (as.agg_op == TENZZA_AGG_OP_SUM_I128 || as.agg_op == TENZZA_AGG_OP_SUM_F64 ||
                as.agg_op == TENZZA_AGG_OP_AVG || IsVarOrStdOp(as.agg_op)) {
                if (ad.val_col.dtype == TENZZA_DTYPE_VARCHAR &&
                    ad.val_transform == TENZZA_AGG_VAL_IDENTITY) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
            }
            if (as.agg_op == TENZZA_AGG_OP_AVG &&
                (IsIntegerDType(ad.val_col.dtype) || ad.val_col.dtype == TENZZA_DTYPE_I128 ||
                 ad.val_col.dtype == TENZZA_DTYPE_BOOL ||
                 ad.val_transform != TENZZA_AGG_VAL_IDENTITY)) {
                ad.is_int_avg = 1u;
            }
        }
        if (IsVarOrStdOp(as.agg_op)) ctx.has_any_var = true;
        if (as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) ctx.has_any_distinct = true;
    }

    // Internal active-row compaction for selective global filters (< 25% selectivity):
    // counts passing rows in ~0.05 ms and compacts row IDs so all downstream variants run on
    // active_count threads and skip full-dictionary hashing when active_count is small.
    // Reuses pre-computed filter popcount/active rows from fused evaluation when available.
    uint64_t effective_active_rows =
        (ctx.d_active_rows != nullptr)
            ? ctx.active_row_count
            : (ctx.has_precomputed_filter_popcnt ? ctx.precomputed_filter_popcnt : ctx.row_count);
    if (plan->d_global_filter_bitmask_or_null != nullptr && ctx.d_active_rows == nullptr &&
        !ctx.global_filter_all_false && ctx.row_count >= 262144ULL) {
        const uint64_t num_words = NumBitmaskWords(ctx.row_count);
        uint64_t h_pop = 0ULL;
        bool have_pop = false;
        if (ctx.has_precomputed_filter_popcnt) {
            h_pop = ctx.precomputed_filter_popcnt;
            have_pop = true;
        } else {
            DeviceBuf d_pop_cnt;
            if (d_pop_cnt.Alloc(sizeof(uint64_t), &tracker) &&
                !HipFail(hipMemsetAsync(d_pop_cnt.ptr, 0, sizeof(uint64_t), nullptr))) {
                const uint32_t pgrid =
                    std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(num_words)));
                if (LaunchCountBitmaskPopcnt(nullptr, pgrid,
                                             plan->d_global_filter_bitmask_or_null, num_words,
                                             ctx.row_count, d_pop_cnt.As<uint64_t>()) &&
                    StageD2HSync(&h_pop, d_pop_cnt.ptr, sizeof(uint64_t), nullptr)) {
                    have_pop = true;
                }
            }
        }
        if (have_pop) {
            effective_active_rows = h_pop;
            if (h_pop == 0ULL) {
                ctx.global_filter_all_false = true;
                ctx.active_row_count = 0ULL;
            } else if (h_pop * 4ULL < ctx.row_count) {
                const size_t act_bytes = static_cast<size_t>(h_pop) * sizeof(uint32_t);
                if (tracker.CanReserve(static_cast<uint64_t>(AlignUp(act_bytes)) + 4096ULL)) {
                    DeviceBuf d_act;
                    DeviceBuf d_cur;
                    if (d_act.Alloc(act_bytes, &tracker) &&
                        d_cur.Alloc(sizeof(uint32_t), &tracker) &&
                        !HipFail(hipMemsetAsync(d_cur.ptr, 0, sizeof(uint32_t), nullptr))) {
                        const uint32_t cgrid = std::min<uint32_t>(
                            1024u, std::max<uint32_t>(1u, GridBlocksFor(num_words)));
                        if (LaunchCompactBitmaskRows(nullptr, cgrid,
                                                     plan->d_global_filter_bitmask_or_null,
                                                     num_words, ctx.row_count,
                                                     d_act.As<uint32_t>(), d_cur.As<uint32_t>())) {
                            ctx.d_active_rows = d_act.As<uint32_t>();
                            ctx.active_row_count = h_pop;
                            ctx.aggs.global_filter = nullptr;
                            ctx.pending_default_stream_work = true;
                            ctx.owned_expr_bufs.push_back(std::move(d_act));
                            ctx.owned_expr_bufs.push_back(std::move(d_cur));
                        }
                    }
                }
            }
        }
    }

    if (!h_flex.empty()) {
        // Build strictly per-query ephemeral LocalDict entry hashes for hashed native VARCHAR
        // columns (owned by ctx.owned_expr_bufs, destroyed automatically at query exit).
        uint64_t max_eph_bytes = 256ULL << 20;
        if (tracker.budget_bytes > 0ULL) {
            max_eph_bytes = tracker.budget_bytes / 8ULL;
        } else {
            const uint64_t total_b = CachedDeviceTotalVramBytes(device_id);
            if (total_b > 0ULL) {
                max_eph_bytes = std::min<uint64_t>(512ULL << 20, total_b / 16ULL);
            }
        }
        std::vector<const uint32_t *> h_eph_ld_prefix(h_flex.size(), nullptr);
        std::vector<const uint32_t *> h_eph_ld_seg_ids(h_flex.size(), nullptr);
        std::vector<uint64_t *> h_eph_dict_h64_mut(h_flex.size(), nullptr);
        std::vector<uint32_t> h_eph_num_ld_segs(h_flex.size(), 0u);
        std::vector<uint32_t> h_eph_total_entries(h_flex.size(), 0u);
        std::vector<uint8_t> h_eph_deferred(h_flex.size(), 0u);
        std::vector<uint8_t> h_eph_all_ld(h_flex.size(), 0u);
        std::vector<uint8_t> h_ephemeral_len_kind(h_flex.size(), TENZZA_AGG_VAL_IDENTITY);
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (agg_flex_idx[a] >= 0 &&
                plan->aggs[a].val_transform != TENZZA_AGG_VAL_IDENTITY) {
                h_ephemeral_len_kind[static_cast<size_t>(agg_flex_idx[a])] =
                    plan->aggs[a].val_transform;
            }
        }

        // Detect when A7 Stage -1 (weighted LocalDict-entry Top-K) is eligible so we can fuse
        // SMEM-tiled dictionary hashing directly into Pass 1 and skip the standalone hash kernel.
        int32_t defer_ld_fi = -1;
        {
            const bool will_run_a7 =
                (plan->variant_hint == TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) ||
                (plan->variant_hint == TENZZA_AGG_VARIANT_AUTO && plan->num_keys > 0u &&
                 plan->has_limit != 0u && plan->order_by_agg_idx != UINT32_MAX);
            bool all_unfiltered_cstar = (plan->num_aggs > 0u);
            for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
                if (plan->aggs[a].agg_op != TENZZA_AGG_OP_COUNT_STAR ||
                    plan->aggs[a].has_filter_mask != 0u) {
                    all_unfiltered_cstar = false;
                    break;
                }
            }
            const bool limit_sum_safe =
                (plan->has_limit != 0u) &&
                (plan->limit_k <= std::numeric_limits<uint64_t>::max() - plan->offset_m);
            const uint64_t needed_window = limit_sum_safe ? (plan->limit_k + plan->offset_m) : 0ULL;
            if (will_run_a7 && all_unfiltered_cstar &&
                plan->d_global_filter_bitmask_or_null == nullptr &&
                ctx.aggs.global_filter == nullptr && ctx.d_active_rows == nullptr &&
                ctx.active_row_count == ctx.row_count && limit_sum_safe &&
                needed_window >= 1ULL && needed_window <= 2048ULL &&
                ((plan->order_desc & 0x01u) != 0u) &&
                ctx.row_count >= 262144ULL &&
                (plan->vram_budget_bytes == 0ULL || plan->vram_budget_bytes >= (64ULL << 20))) {
                int32_t k_ld_cand = -1;
                bool ok = (plan->num_keys >= 1u);
                for (uint32_t k = 0u; k < plan->num_keys && ok; ++k) {
                    if (key_flex_idx[k] >= 0 &&
                        h_flex[static_cast<size_t>(key_flex_idx[k])].flex.kind == 1) {
                        if (k_ld_cand >= 0) {
                            ok = false;
                        } else {
                            k_ld_cand = static_cast<int32_t>(k);
                        }
                    } else {
                        const GaggDeviceCol &col = ctx.keys.cols[k];
                        const bool can_check_const =
                            ctx.key_is_known_const[k] ||
                            (col.is_flex_varchar == 0u &&
                             ((col.data != nullptr && IsFixed64EncodableDType(col.dtype)) ||
                              col.dtype == TENZZA_DTYPE_VARCHAR));
                        if (!can_check_const) ok = false;
                    }
                }
                if (ok && k_ld_cand >= 0) {
                    defer_ld_fi = key_flex_idx[static_cast<size_t>(k_ld_cand)];
                }
            }
        }

        for (size_t fi = 0u; fi < h_flex.size(); ++fi) {
            if (ctx.global_filter_all_false) break;
            bool want_hash = (h_need_ephemeral_hash[fi] != 0u);
            const uint8_t len_kind = h_ephemeral_len_kind[fi];
            const bool want_len = (len_kind != TENZZA_AGG_VAL_IDENTITY);
            if (h_flex[fi].flex.kind != 1 || (!want_hash && !want_len)) continue;
            const auto *vn = h_vnative_ptrs[fi];
            if (!vn || vn->num_segs == 0u || vn->h_segs.size() != vn->num_segs ||
                ctx.row_count == 0ULL) {
                continue;
            }
            if (tenzza::storage::IsSingleSegDictFsst(*vn)) {
                want_hash = false;
                if (!want_len) continue;
            }
            // Skip ephemeral LocalDict hashing if this column is ONLY used by COUNT(DISTINCT)
            // paths (Tier 0 weighted dict-entry or Tier 0b active-entry bitset) that hash active
            // dictionary entries directly and never read d_ephemeral_dict_h64.
            if (want_hash && !want_len) {
                bool used_as_key = false;
                for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                    if (key_flex_idx[k] == static_cast<int32_t>(fi)) {
                        used_as_key = true;
                        break;
                    }
                }
                if (!used_as_key) {
                    bool only_ld_distinct = true;
                    bool any_agg_filter_here = false;
                    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
                        if (agg_flex_idx[a] == static_cast<int32_t>(fi)) {
                            const TenzzaAggSpec &as = plan->aggs[a];
                            if (as.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT ||
                                as.val_transform != TENZZA_AGG_VAL_IDENTITY ||
                                as.distinct_tier_hint == TENZZA_AGG_DISTINCT_SORT_DEDUP) {
                                only_ld_distinct = false;
                                break;
                            }
                            if (as.has_filter_mask != 0u) any_agg_filter_here = true;
                        }
                    }
                    if (only_ld_distinct) {
                        const auto elig =
                            tenzza::storage::CheckVNativeDictEligibility(*vn, true);
                        const bool all_ld = elig.all_segs_dict;
                        const uint64_t ld_entries_sum = elig.total_dict_entries;
                        const uint64_t non_ld_rows_sum = elig.non_dict_rows;
                        const bool tier0_direct =
                            all_ld && plan->num_keys == 0u &&
                            plan->d_global_filter_bitmask_or_null == nullptr &&
                            !any_agg_filter_here && vn->d_local_weights != nullptr &&
                            vn->total_rows == ctx.row_count && ld_entries_sum <= 67108864ULL;
                        const bool small_g_hint =
                            (plan->num_keys == 0u) ||
                            (plan->ndv_hint > 0ULL && plan->ndv_hint <= 64ULL);
                        const bool tier0b_direct =
                            small_g_hint && ld_entries_sum > 0ULL &&
                            ld_entries_sum <= 67108864ULL &&
                            (non_ld_rows_sum * 2ULL < ctx.row_count) &&
                            ((ld_entries_sum + non_ld_rows_sum) * 2ULL < ctx.row_count ||
                             ctx.row_count < 262144ULL);
                        if (tier0_direct || tier0b_direct) continue;
                    }
                }
            }
            bool reused = false;
            for (size_t prev = 0u; prev < fi; ++prev) {
                if (h_vnative_ptrs[prev] != vn) continue;
                if (want_hash && !want_len && h_flex[prev].d_ephemeral_dict_h64 != nullptr) {
                    h_flex[fi].d_ephemeral_dict_h64 = h_flex[prev].d_ephemeral_dict_h64;
                    h_flex[fi].d_ephemeral_seg_dict_base = h_flex[prev].d_ephemeral_seg_dict_base;
                    h_flex[fi].ephemeral_num_segs = h_flex[prev].ephemeral_num_segs;
                    h_eph_ld_prefix[fi] = h_eph_ld_prefix[prev];
                    h_eph_ld_seg_ids[fi] = h_eph_ld_seg_ids[prev];
                    h_eph_dict_h64_mut[fi] = h_eph_dict_h64_mut[prev];
                    h_eph_num_ld_segs[fi] = h_eph_num_ld_segs[prev];
                    h_eph_total_entries[fi] = h_eph_total_entries[prev];
                    h_eph_deferred[fi] = h_eph_deferred[prev];
                    reused = true;
                    break;
                }
                if (want_len && !want_hash && h_ephemeral_len_kind[prev] == len_kind &&
                    h_flex[prev].d_ephemeral_dict_len != nullptr) {
                    h_flex[fi].d_ephemeral_dict_len = h_flex[prev].d_ephemeral_dict_len;
                    h_flex[fi].d_ephemeral_seg_dict_base = h_flex[prev].d_ephemeral_seg_dict_base;
                    h_flex[fi].ephemeral_num_segs = h_flex[prev].ephemeral_num_segs;
                    h_eph_ld_prefix[fi] = h_eph_ld_prefix[prev];
                    h_eph_ld_seg_ids[fi] = h_eph_ld_seg_ids[prev];
                    h_eph_num_ld_segs[fi] = h_eph_num_ld_segs[prev];
                    h_eph_total_entries[fi] = h_eph_total_entries[prev];
                    h_eph_all_ld[fi] = h_eph_all_ld[prev];
                    reused = true;
                    break;
                }
            }
            if (reused) continue;

            const uint32_t *d_seg_base_ptr = nullptr;
            const uint32_t *d_ld_seg_ids = nullptr;
            const uint32_t *d_ld_prefix = nullptr;
            uint32_t local_dict_segs = 0u;
            uint64_t total_entries = 0ULL;
            uint64_t sum_ld_rows = 0ULL;
            DeviceBuf d_seg_base_buf;
            bool reused_seg_meta = false;
            for (size_t prev = 0u; prev < fi; ++prev) {
                if (h_vnative_ptrs[prev] == vn && h_flex[prev].d_ephemeral_seg_dict_base != nullptr &&
                    h_eph_total_entries[prev] > 0u) {
                    d_seg_base_ptr = h_flex[prev].d_ephemeral_seg_dict_base;
                    d_ld_seg_ids = h_eph_ld_seg_ids[prev];
                    d_ld_prefix = h_eph_ld_prefix[prev];
                    local_dict_segs = h_eph_num_ld_segs[prev];
                    total_entries = static_cast<uint64_t>(h_eph_total_entries[prev]);
                    reused_seg_meta = true;
                    break;
                }
            }

            std::vector<uint32_t> h_seg_meta;
            size_t seg_meta_bytes = 0u;
            if (!reused_seg_meta) {
                h_seg_meta.assign(vn->num_segs, 0xFFFFFFFFu);
                std::vector<uint32_t> h_ld_seg_ids;
                std::vector<uint32_t> h_ld_prefix;
                h_ld_seg_ids.reserve(vn->num_segs);
                h_ld_prefix.reserve(static_cast<size_t>(vn->num_segs) + 1u);
                h_ld_prefix.push_back(0u);
                for (uint32_t s = 0u; s < vn->num_segs; ++s) {
                    const auto &seg = vn->h_segs[s];
                    if (tenzza::storage::IsStrictDictSeg(seg, vn->d_fsst_syms, vn->d_fsst_slens) &&
                        seg.num_entries > 0u) {
                        if (total_entries > 0x7FFFFFFFULL - static_cast<uint64_t>(seg.num_entries)) {
                            total_entries = 0ULL;
                            local_dict_segs = 0u;
                            break;
                        }
                        h_seg_meta[s] = static_cast<uint32_t>(total_entries);
                        h_ld_seg_ids.push_back(s);
                        total_entries += static_cast<uint64_t>(seg.num_entries);
                        sum_ld_rows += static_cast<uint64_t>(seg.row_count);
                        h_ld_prefix.push_back(static_cast<uint32_t>(total_entries));
                        ++local_dict_segs;
                    }
                }
                const uint64_t active_mult = want_hash ? 2ULL : 4ULL;
                if (local_dict_segs == 0u || total_entries == 0ULL ||
                    total_entries > 67108864ULL || total_entries > ctx.row_count ||
                    effective_active_rows * active_mult < total_entries) {
                    continue;
                }
                h_seg_meta.insert(h_seg_meta.end(), h_ld_seg_ids.begin(), h_ld_seg_ids.end());
                h_seg_meta.insert(h_seg_meta.end(), h_ld_prefix.begin(), h_ld_prefix.end());
                seg_meta_bytes = h_seg_meta.size() * sizeof(uint32_t);
            } else {
                for (uint32_t s = 0u; s < vn->num_segs; ++s) {
                    const auto &seg = vn->h_segs[s];
                    if (tenzza::storage::IsStrictDictSeg(seg, vn->d_fsst_syms, vn->d_fsst_slens) &&
                        seg.num_entries > 0u) {
                        sum_ld_rows += static_cast<uint64_t>(seg.row_count);
                    }
                }
            }

            const size_t hash_bytes =
                want_hash ? (static_cast<size_t>(total_entries) * sizeof(uint64_t)) : 0u;
            const size_t len_bytes =
                want_len ? (static_cast<size_t>(total_entries) * sizeof(uint32_t)) : 0u;
            const uint64_t need_bytes = static_cast<uint64_t>(
                (reused_seg_meta ? 0u : AlignUp(seg_meta_bytes)) +
                (want_hash ? AlignUp(hash_bytes) : 0u) + (want_len ? AlignUp(len_bytes) : 0u));
            if (need_bytes > max_eph_bytes || !tracker.CanReserve(need_bytes)) continue;

            if (!reused_seg_meta) {
                if (!d_seg_base_buf.Alloc(seg_meta_bytes, &tracker)) continue;
                if (!StageH2DAsync(d_seg_base_buf.ptr, h_seg_meta.data(), seg_meta_bytes,
                                   nullptr)) {
                    continue;
                }
                ctx.pending_default_stream_work = true;
                d_seg_base_ptr = d_seg_base_buf.As<uint32_t>();
                d_ld_seg_ids = d_seg_base_ptr + vn->num_segs;
                d_ld_prefix = d_ld_seg_ids + local_dict_segs;
            }

            DeviceBuf d_dict_h64_buf;
            DeviceBuf d_dict_len_buf;
            if (want_hash && !d_dict_h64_buf.Alloc(hash_bytes, &tracker)) continue;
            if (want_len && !d_dict_len_buf.Alloc(len_bytes, &tracker)) continue;

            bool defer_hash = false;
            if (want_hash) {
                defer_hash =
                    (defer_ld_fi >= 0 && static_cast<int32_t>(fi) == defer_ld_fi &&
                     vn->d_local_weights != nullptr && vn->total_rows == ctx.row_count &&
                     local_dict_segs == vn->num_segs && sum_ld_rows == vn->total_rows &&
                     total_entries < ctx.row_count);
                if (!defer_hash) {
                    if (!LaunchComputeEphemeralLocalDictHashes(
                            nullptr, h_flex[fi].flex.vn, d_ld_seg_ids, d_ld_prefix, local_dict_segs,
                            static_cast<uint32_t>(total_entries), d_dict_h64_buf.As<uint64_t>())) {
                        continue;
                    }
                    ctx.pending_default_stream_work = true;
                }
            }
            if (want_len) {
                if (!LaunchComputeEphemeralLocalDictLens(
                        nullptr, h_flex[fi].flex.vn, d_ld_seg_ids, d_ld_prefix, local_dict_segs,
                        static_cast<uint32_t>(total_entries),
                        len_kind == TENZZA_AGG_VAL_VARCHAR_CHAR_LEN, d_dict_len_buf.As<uint32_t>())) {
                    continue;
                }
                ctx.pending_default_stream_work = true;
            }

            if (want_hash) {
                h_flex[fi].d_ephemeral_dict_h64 = d_dict_h64_buf.As<uint64_t>();
                h_eph_dict_h64_mut[fi] = d_dict_h64_buf.As<uint64_t>();
                h_eph_deferred[fi] = defer_hash ? 1u : 0u;
            }
            if (want_len) {
                h_flex[fi].d_ephemeral_dict_len = d_dict_len_buf.As<uint32_t>();
            }
            h_flex[fi].d_ephemeral_seg_dict_base = d_seg_base_ptr;
            h_flex[fi].ephemeral_num_segs = vn->num_segs;
            h_eph_ld_prefix[fi] = d_ld_prefix;
            h_eph_ld_seg_ids[fi] = d_ld_seg_ids;
            h_eph_num_ld_segs[fi] = local_dict_segs;
            h_eph_total_entries[fi] = static_cast<uint32_t>(total_entries);
            h_eph_all_ld[fi] = (local_dict_segs == vn->num_segs) ? 1u : 0u;
            if (!reused_seg_meta) ctx.owned_expr_bufs.push_back(std::move(d_seg_base_buf));
            if (want_hash) ctx.owned_expr_bufs.push_back(std::move(d_dict_h64_buf));
            if (want_len) ctx.owned_expr_bufs.push_back(std::move(d_dict_len_buf));
        }

        DeviceBuf flex_buf;
        const size_t nbytes = h_flex.size() * sizeof(GaggFlexVarcharRef);
        if (!flex_buf.Alloc(nbytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (!StageH2DAsync(flex_buf.ptr, h_flex.data(), nbytes, nullptr)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        ctx.pending_default_stream_work = true;
        const auto *d_base = flex_buf.As<GaggFlexVarcharRef>();
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (key_flex_idx[k] >= 0) {
                const size_t fi = static_cast<size_t>(key_flex_idx[k]);
                ctx.keys.cols[k].d_flex = d_base + fi;
                ctx.key_ephemeral_dict_h64[k] = h_flex[fi].d_ephemeral_dict_h64;
                ctx.key_ephemeral_dict_h64_mut[k] = h_eph_dict_h64_mut[fi];
                ctx.key_ephemeral_ld_seg_ids[k] = h_eph_ld_seg_ids[fi];
                ctx.key_ephemeral_ld_prefix[k] = h_eph_ld_prefix[fi];
                ctx.key_ephemeral_num_ld_segs[k] = h_eph_num_ld_segs[fi];
                ctx.key_ephemeral_total_entries[k] = h_eph_total_entries[fi];
                ctx.key_ephemeral_hashes_deferred[k] = (h_eph_deferred[fi] != 0u);
            }
        }
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (agg_flex_idx[a] >= 0) {
                const size_t fi = static_cast<size_t>(agg_flex_idx[a]);
                ctx.aggs.aggs[a].val_col.d_flex = d_base + fi;
                if (ctx.aggs.aggs[a].val_transform != TENZZA_AGG_VAL_IDENTITY &&
                    h_flex[fi].d_ephemeral_dict_len != nullptr && h_eph_all_ld[fi] != 0u) {
                    ctx.aggs.aggs[a].val_xform_leaf_ok = 1u;
                }
            }
        }
        ctx.owned_expr_bufs.push_back(std::move(flex_buf));
    }

    return TENZZA_AGG_OK;
}


int32_t ResolveExtColumnView(
    const TenzzaColumnView &cv, uint64_t table_rows, int32_t device_id, GaggResolvedContext &ctx,
    std::vector<GaggFlexVarcharRef> &h_flex,
    std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> &h_vnative_ptrs,
    std::vector<uint8_t> &h_need_ephemeral_hash, bool need_ephemeral_hash, int32_t &flex_idx_out,
    GaggDeviceCol &col_out) {
    return ResolveInputColumn(cv, table_rows, device_id, ctx, h_flex, h_vnative_ptrs,
                              h_need_ephemeral_hash, need_ephemeral_hash, flex_idx_out, col_out);
}

int32_t RunDenseDirectSlotPath(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                               TenzzaAggResultDesc *result, int32_t device_id,
                               ScratchBudgetTracker &tracker, uint32_t max_domain,
                               int32_t variant_tag, bool use_smem_replicated) {
    const uint64_t eff_rows = ctx.active_row_count;
    if (eff_rows == 0ULL) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                       device_id);
        if (!sc) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        return FinalizeEmptyResult(sc.stream(), ctx, variant_tag, result);
    }

    const bool is_tdict_key =
        (ctx.keys.num_keys == 1u && ctx.keys.cols[0].is_flex_varchar == 2u &&
         ctx.key_views[0].storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT);
    if (ctx.keys.num_keys != 1u ||
        (!is_tdict_key && !IsIntegerDType(ctx.keys.cols[0].dtype) &&
         ctx.keys.cols[0].dtype != TENZZA_DTYPE_BOOL)) {
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }
    if (is_tdict_key && ctx.keys.cols[0].byte_count > static_cast<uint64_t>(max_domain)) {
        return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
    }

    // For AUTO-selected low-NDV integer/bool keys, use A4's single-pass Tier-1 4x-replicated SMEM
    // pre-aggregator (eliminates the separate FindIntKeyDomainKernel full-table scan and 256-thread
    // SMEM atomic contention on 2..32 groups) while preserving the reported variant tag.
    if (!is_tdict_key && use_smem_replicated && plan->variant_hint == TENZZA_AGG_VARIANT_AUTO &&
        !ctx.has_any_distinct && !ctx.has_any_var && ctx.aggs.num_aggs >= 1u &&
        ctx.aggs.num_aggs <= 8u && plan->ndv_hint > 0ULL && plan->ndv_hint <= 1024ULL) {
        bool preagg_ok = true;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (IsMinMaxOp(ad.agg_op) &&
                (IsVarcharMinMaxAgg(ad) || IsRowIdMinMaxCol(ad.val_col))) {
                preagg_ok = false;
                break;
            }
        }
        if (preagg_ok) {
            const int32_t rc = RunA4GlobalHash(ctx, plan, result, device_id, tracker);
            if (rc == TENZZA_AGG_OK) {
                result->executed_variant = variant_tag;
            }
            return rc;
        }
    }

    DefaultStreamFence fence;
    const size_t est_slots =
        is_tdict_key ? (static_cast<size_t>(ctx.keys.cols[0].byte_count) + 1u)
                     : (static_cast<size_t>(max_domain) + 1u);
    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, est_slots, /*alloc_welford=*/false);
    const size_t need_dev = soa_bytes + AlignUp(est_slots * sizeof(uint32_t) * 4u) + 4096u;
    const size_t need_hmeta = AlignUp(est_slots * sizeof(uint64_t) * 2u +
                                      est_slots * sizeof(uint32_t) * 4u + 1024u,
                                      64u);
    const auto lane = (need_dev > tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
                          ? tenzza::runtime::arena_pool::ExecLane::HEAVY
                          : tenzza::runtime::arena_pool::ExecLane::FAST;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(lane, need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, need_hmeta, device_id)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    struct DomainDev {
        uint64_t min_ord;
        uint64_t max_ord;
        uint32_t has_valid;
        uint32_t has_null;
    };
    static_assert(sizeof(DomainDev) == 24u, "DomainDev layout");

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    const uint32_t grid = std::min<uint32_t>(256u, std::max<uint32_t>(1u, GridBlocksFor(eff_rows)));
    uint64_t dom_min_ord = 0ULL;
    uint32_t domain_size = 0u;

    if (is_tdict_key) {
        domain_size = static_cast<uint32_t>(ctx.keys.cols[0].byte_count);
    } else {
        auto *d_dom = ba.Alloc<DomainDev>(1u);
        if (!d_dom) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(&d_dom->min_ord, 0xFF, sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(&d_dom->max_ord, 0x00, sizeof(uint64_t) + sizeof(uint32_t) * 2u,
                                   stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }

        FindIntKeyDomainKernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs.global_filter, ctx.d_active_rows, eff_rows, &d_dom->min_ord,
            &d_dom->max_ord, &d_dom->has_valid, &d_dom->has_null);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

        auto *h_dom = reinterpret_cast<DomainDev *>(sc.h_meta());
        if (HipFail(hipMemcpyAsync(h_dom, d_dom, sizeof(DomainDev), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        dom_min_ord = h_dom->min_ord;
        const uint64_t dom_max_ord = h_dom->max_ord;
        const uint32_t dom_has_valid = h_dom->has_valid;
        const uint32_t dom_has_null = h_dom->has_null;

        if (dom_has_valid == 0u && dom_has_null == 0u) {
            return FinalizeEmptyResult(stream, ctx, variant_tag, result);
        }
        const uint64_t diff = (dom_has_valid != 0u) ? (dom_max_ord - dom_min_ord) : 0ULL;
        if (dom_has_valid != 0u && diff >= static_cast<uint64_t>(max_domain)) {
            sc.Release();
            return RunA4GlobalHash(ctx, plan, result, device_id, tracker);
        }
        const uint64_t span = (dom_has_valid != 0u) ? (diff + 1ULL) : 0ULL;
        domain_size = static_cast<uint32_t>(span);
    }

    const uint32_t num_slots = domain_size + 1u;
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, num_slots, ba, stream, soa, /*alloc_welford=*/false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    auto *d_slot_rep = ba.Alloc<uint32_t>(num_slots);
    auto *d_slot_to_gid = ba.Alloc<uint32_t>(num_slots);
    auto *d_selected_slots = ba.Alloc<uint32_t>(num_slots);
    auto *d_rep_compact = ba.Alloc<uint32_t>(num_slots);
    if (!d_slot_rep || !d_slot_to_gid || !d_selected_slots || !d_rep_compact) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_slot_rep, 0xFF, num_slots * sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    const bool pure_a1_cstar =
        use_smem_replicated && domain_size <= kA1MaxDomain && ctx.aggs.num_aggs == 1u &&
        ctx.aggs.aggs[0].agg_op == TENZZA_AGG_OP_COUNT_STAR && ctx.aggs.aggs[0].has_filter == 0u;
    if (pure_a1_cstar) {
        A1DenseSmemCountAndSlotKernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs, ctx.d_active_rows, eff_rows, dom_min_ord, domain_size,
            d_slot_rep, soa);
    } else {
        const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
        const uint32_t smem_lim = std::min<uint32_t>(
            45056u, (prof.max_shared_mem_per_block > 4096u) ? (prof.max_shared_mem_per_block - 4096u)
                                                            : 32768u);
        constexpr uint32_t kStaticBytes = 2048u;
        const uint32_t max_dyn_words =
            (smem_lim > kStaticBytes)
                ? std::min<uint32_t>(5120u, (smem_lim - kStaticBytes) /
                                                static_cast<uint32_t>(sizeof(SmemWord64)))
                : kAggCombPoolWords;
        uint32_t wps = 0u;
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) wps += AggCombWordsPerSlot(ctx.aggs.aggs[a]);
        uint32_t dyn_words = kAggCombPoolWords;
        if (wps > 0u && num_slots <= kSmemCombMaxRepGroups) {
            if (8u * num_slots * wps <= max_dyn_words) dyn_words = 8u * num_slots * wps;
            else if (4u * num_slots * wps <= max_dyn_words) dyn_words = 4u * num_slots * wps;
            else if (2u * num_slots * wps <= max_dyn_words) dyn_words = 2u * num_slots * wps;
            else if (num_slots * wps <= max_dyn_words) dyn_words = num_slots * wps;
        }
        dyn_words = std::max<uint32_t>(dyn_words, std::min<uint32_t>(max_dyn_words, kAggCombPoolWords));
        const size_t dyn_bytes = static_cast<size_t>(dyn_words) * sizeof(SmemWord64);
        DenseDirectSlotAggKernel<<<grid, kBlockThreads, dyn_bytes, stream>>>(
            ctx.keys.cols[0], ctx.aggs, ctx.d_active_rows, eff_rows, dom_min_ord, domain_size,
            d_slot_rep, soa, dyn_words);
    }
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_var) {
        DenseVariancePass2Kernel<<<grid, kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs, ctx.d_active_rows, eff_rows, dom_min_ord, domain_size,
            soa);
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    // Download tiny d_slot_rep (<= 4097 uint32s) into pinned sc.h_meta() to compact occupied slots.
    const size_t pin_slot_bytes = AlignUp(static_cast<size_t>(num_slots) * sizeof(uint32_t), 64u);
    auto *h_rep_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u);
    auto *h_s2g_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u + pin_slot_bytes);
    auto *h_sel_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u + pin_slot_bytes * 2u);
    auto *h_rep_c_pin = reinterpret_cast<uint32_t *>(sc.h_meta() + 256u + pin_slot_bytes * 3u);
    if (HipFail(hipMemcpyAsync(h_rep_pin, d_slot_rep, num_slots * sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    uint64_t out_groups = 0ULL;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        if (h_rep_pin[s] != kEmptyRowId) {
            h_s2g_pin[s] = static_cast<uint32_t>(out_groups);
            h_sel_pin[out_groups] = s;
            h_rep_c_pin[out_groups] = h_rep_pin[s];
            ++out_groups;
        } else {
            h_s2g_pin[s] = kInvalidGroupId;
        }
    }
    if (out_groups == 0ULL) return FinalizeEmptyResult(stream, ctx, variant_tag, result);
    if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    if (HipFail(hipMemcpyAsync(d_slot_to_gid, h_s2g_pin, num_slots * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_selected_slots, h_sel_pin, out_groups * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream)) ||
        HipFail(hipMemcpyAsync(d_rep_compact, h_rep_c_pin, out_groups * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (ctx.has_any_distinct) {
        DeviceBuf row_gids;
        DeviceBuf dist_compact;
        if (!row_gids.Alloc(static_cast<size_t>(eff_rows) * sizeof(uint32_t), &tracker) ||
            !dist_compact.Alloc(static_cast<size_t>(out_groups) * sizeof(uint64_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        MapDenseSlotToGidKernel<<<GridBlocksFor(eff_rows), kBlockThreads, 0, stream>>>(
            ctx.keys.cols[0], ctx.aggs.global_filter, ctx.d_active_rows, eff_rows, dom_min_ord,
            domain_size, d_slot_to_gid, row_gids.As<uint32_t>());
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        const size_t dc_off = 256u + pin_slot_bytes * 4u;
        const size_t dc_bytes = AlignUp(static_cast<size_t>(num_slots) * sizeof(uint64_t), 64u);
        auto *h_dc_pin = reinterpret_cast<uint64_t *>(sc.h_meta() + dc_off);
        auto *h_slot_dc_pin = reinterpret_cast<uint64_t *>(sc.h_meta() + dc_off + dc_bytes);
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, ctx.d_active_rows,
                row_gids.As<uint32_t>(), eff_rows, out_groups, dist_compact.As<uint64_t>(),
                tracker);
            if (drc != TENZZA_AGG_OK) return drc;
            // Scatter compact distinct counts into slot-indexed soa.ptrs[a].u64_a via pinned staging.
            if (HipFail(hipMemcpyAsync(h_dc_pin, dist_compact.ptr,
                                       out_groups * sizeof(uint64_t), hipMemcpyDeviceToHost,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memset(h_slot_dc_pin, 0, static_cast<size_t>(num_slots) * sizeof(uint64_t));
            for (uint64_t g = 0ULL; g < out_groups; ++g) h_slot_dc_pin[h_sel_pin[g]] = h_dc_pin[g];
            if (HipFail(hipMemcpyAsync(soa.ptrs[a].u64_a, h_slot_dc_pin,
                                       num_slots * sizeof(uint64_t), hipMemcpyHostToDevice,
                                       stream)) ||
                HipFail(hipStreamSynchronize(stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups, d_rep_compact,
                                                soa, d_selected_slots, /*use_welford_soa=*/false,
                                                result, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    result->executed_variant = variant_tag;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}

int32_t RunA2SmemSpill(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                       TenzzaAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker) {
    const uint64_t eff_rows = ctx.active_row_count;
    if (eff_rows == 0ULL) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                       device_id);
        if (!sc) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        return FinalizeEmptyResult(sc.stream(), ctx, TENZZA_AGG_VARIANT_A2_SMEM_SPILL, result);
    }

    const uint64_t num_tiles = (eff_rows + kA2TileRows - 1ULL) / kA2TileRows;
    const uint64_t max_a2_blocks = IsPureFusedCountStar(ctx.aggs) ? 512ULL : 128ULL;
    const uint32_t blocks = static_cast<uint32_t>(std::min<uint64_t>(max_a2_blocks, num_tiles));
    const size_t max_flushed = static_cast<size_t>(blocks) * kA2SmemCap;
    const size_t na = ctx.aggs.num_aggs;

    const size_t block_part_bytes = AlignUp(max_flushed * na * sizeof(GaggPartialAggState));
    const size_t block_anc_bytes = AlignUp(max_flushed * na * sizeof(uint32_t));
    const size_t flush_key_bytes = AlignUp(max_flushed * sizeof(FlushedSmemKey));
    const size_t flush_agg_bytes = AlignUp(max_flushed * na * sizeof(GaggPartialAggState));
    const size_t tile_done_bytes = AlignUp(static_cast<size_t>(num_tiles));
    const size_t ovf_rows_bytes = AlignUp(static_cast<size_t>(eff_rows) * sizeof(uint32_t));
    const size_t need_dev = block_part_bytes + block_anc_bytes + flush_key_bytes + flush_agg_bytes +
                            tile_done_bytes + ovf_rows_bytes + 4096u;

    const auto lane = (need_dev > tenzza::runtime::arena_pool::kFastSlotMaxResidentBytes)
                          ? tenzza::runtime::arena_pool::ExecLane::HEAVY
                          : tenzza::runtime::arena_pool::ExecLane::FAST;
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(lane, need_dev, device_id);
    if (!sc || !sc.Ensure(need_dev, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    tracker.RecordUsed(tracker.current_bytes + need_dev);

    BumpAlloc ba(sc.d_base(), sc.d_cap());
    auto *d_ctrl = ba.Alloc<uint32_t>(4u); // [0]=tile_cursor, [1]=spill_flag, [2]=ovf_cnt, [3]=flush_cnt
    auto *d_tile_done = ba.Alloc<uint8_t>(num_tiles);
    auto *d_ovf_rows = ba.Alloc<uint32_t>(eff_rows);
    auto *d_block_partials = ba.Alloc<GaggPartialAggState>(max_flushed * na);
    auto *d_block_anchors = ba.Alloc<uint32_t>(max_flushed * na);
    auto *d_flushed_keys = ba.Alloc<FlushedSmemKey>(max_flushed);
    auto *d_flushed_aggs = ba.Alloc<GaggPartialAggState>(max_flushed * na);
    if (!d_ctrl || !d_tile_done || !d_ovf_rows || !d_block_partials || !d_block_anchors ||
        !d_flushed_keys || !d_flushed_aggs) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_ctrl, 0, sizeof(uint32_t) * 4u, stream)) ||
        HipFail(hipMemsetAsync(d_tile_done, 0, static_cast<size_t>(num_tiles), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    A2SmemHeavyHitterKernel<<<blocks, kBlockThreads, 0, stream>>>(
        ctx.keys, ctx.aggs, ctx.d_active_rows, eff_rows, num_tiles, kA2TileRows, &d_ctrl[0],
        &d_ctrl[1], d_tile_done, d_ovf_rows, &d_ctrl[2], d_block_partials, d_block_anchors,
        d_flushed_keys, d_flushed_aggs, &d_ctrl[3]);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    uint32_t h_ctrl[4] = {0u, 0u, 0u, 0u};
    if (HipFail(hipMemcpyAsync(sc.h_meta(), d_ctrl, sizeof(uint32_t) * 4u, hipMemcpyDeviceToHost,
                               stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(h_ctrl, sc.h_meta(), sizeof(h_ctrl));

    const bool spilled = (h_ctrl[1] != 0u);
    SpillHandoff handoff{};
    handoff.d_flushed_keys = d_flushed_keys;
    handoff.d_flushed_aggs = d_flushed_aggs;
    handoff.num_flushed = h_ctrl[3];
    handoff.d_overflow_rows = d_ovf_rows;
    handoff.num_overflow_rows = h_ctrl[2];
    handoff.d_tile_done = d_tile_done;
    handoff.num_tiles = num_tiles;
    handoff.tile_rows = kA2TileRows;

    const int32_t rc = RunA4FromSpill(ctx, plan, result, device_id, tracker, handoff, stream,
                                      sc.h_meta());
    if (rc != TENZZA_AGG_OK) return rc;
    if (spilled) {
        result->spill_triggered = 1u;
        result->executed_variant = TENZZA_AGG_VARIANT_A4_GLOBAL_HASH;
    } else {
        result->spill_triggered = 0u;
        result->executed_variant = TENZZA_AGG_VARIANT_A2_SMEM_SPILL;
    }
    return TENZZA_AGG_OK;
}



// Provided by agg_local_hash_agg.hip:
int32_t TryAggregateLocalDictTwoLevelSmem(
    hipStream_t stream, uint8_t *h_meta, const GaggResolvedContext &ctx,
    const uint32_t *d_row_ids_or_null, uint64_t num_rows, const uint64_t *global_filter_or_null,
    uint64_t expected_ndv, uint64_t &out_groups, DeviceBuf &d_rep_rows_out,
    DeviceBuf &d_soa_buf_out, AggSoaSet &soa_out, ScratchBudgetTracker &tracker,
    DeviceBuf *d_row_gids_out, std::vector<DeviceBuf> *deferred_free_or_null, bool skip_distinct,
    bool &handled_out);

int32_t RunLocalDictTwoLevelSmemForVariant(
    const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan, TenzzaAggResultDesc *result,
    int32_t device_id, ScratchBudgetTracker &tracker, int32_t variant_tag, bool &handled_out) {
    handled_out = false;
    if (ctx.active_row_count == 0ULL || ctx.d_active_rows != nullptr ||
        ctx.keys.num_keys != 1u || ctx.keys.cols[0].is_flex_varchar != 1u ||
        ctx.key_host_vnative[0] == nullptr || ctx.has_any_var || ctx.has_any_distinct ||
        (plan != nullptr && plan->has_limit != 0u)) {
        return TENZZA_AGG_OK;
    }
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    uint64_t out_groups = 0ULL;
    DeviceBuf d_rep_rows;
    DeviceBuf d_soa_buf;
    AggSoaSet soa{};
    const uint64_t expected_ndv = (plan != nullptr) ? plan->ndv_hint : 0ULL;
    const int32_t rc = TryAggregateLocalDictTwoLevelSmem(
        stream, sc.h_meta(), ctx, nullptr, ctx.active_row_count, ctx.aggs.global_filter,
        expected_ndv, out_groups, d_rep_rows, d_soa_buf, soa, tracker, nullptr, nullptr, false,
        handled_out);
    if (rc != TENZZA_AGG_OK || !handled_out) return rc;
    if (out_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, variant_tag, result);
    }
    if (out_groups > result->capacity_groups) {
        result->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }
    const int32_t mrc = MaterializeFinalOutputs(
        stream, sc.h_meta(), ctx, out_groups, d_rep_rows.As<uint32_t>(), soa, nullptr, false,
        result, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    result->executed_variant = variant_tag;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}


int32_t DispatchResolvedVariant(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                                TenzzaAggResultDesc *result_inout, int32_t device_id,
                                ScratchBudgetTracker &tracker) {
    int32_t variant = plan->variant_hint;
    if (variant == TENZZA_AGG_VARIANT_AUTO) {
        variant = SelectAutoVariant(ctx, plan, device_id);
    }
    if (variant == TENZZA_AGG_VARIANT_A0_TREE_RLE && plan->num_keys != 0u) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (variant != TENZZA_AGG_VARIANT_A0_TREE_RLE && plan->num_keys == 0u) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }

    if (ctx.global_filter_all_false && plan->num_keys > 0u &&
        variant != TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG) {
        DefaultStreamFence fence;
        auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                       device_id);
        if (!sc) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (!fence.Wait(sc.stream(), ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        const int32_t erc = FinalizeEmptyResult(sc.stream(), ctx, variant, result_inout);
        result_inout->peak_scratch_bytes = tracker.peak_bytes;
        return erc;
    }

    int32_t rc = TENZZA_AGG_ERR_UNSUPPORTED;
    switch (variant) {
    case TENZZA_AGG_VARIANT_A0_TREE_RLE:          rc = RunA0Ungrouped(ctx, result_inout, device_id, tracker); break;
    case TENZZA_AGG_VARIANT_A1_SMEM_DIRECT: {
        const uint32_t a1_max_dom =
            (ctx.keys.num_keys == 1u && ctx.keys.cols[0].is_flex_varchar == 2u &&
             ctx.key_views[0].storage_kind == TENZZA_STORAGE_VARCHAR_DICT_TRANSIENT)
                ? 65536u
                : kA1MaxDomain;
        rc = RunDenseDirectSlotPath(ctx, plan, result_inout, device_id, tracker, a1_max_dom,
                                    TENZZA_AGG_VARIANT_A1_SMEM_DIRECT, true);
        break;
    }
    case TENZZA_AGG_VARIANT_A2_SMEM_SPILL:        rc = RunA2SmemSpill(ctx, plan, result_inout, device_id, tracker); break;
    case TENZZA_AGG_VARIANT_A3_COMPRESSED_PREAGG: rc = RunA3CompressedPreAgg(ctx, plan, result_inout, device_id, tracker); break;
    case TENZZA_AGG_VARIANT_A4_GLOBAL_HASH: {
        bool ld_handled = false;
        int32_t ld_rc = TryRunLocalDictPureCountStar(
            ctx, plan, result_inout, device_id, tracker, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH,
            ld_handled);
        if (ld_rc == TENZZA_AGG_OK && !ld_handled) {
            ld_rc = RunLocalDictTwoLevelSmemForVariant(
                ctx, plan, result_inout, device_id, tracker, TENZZA_AGG_VARIANT_A4_GLOBAL_HASH,
                ld_handled);
        }
        rc = (ld_rc != TENZZA_AGG_OK || ld_handled)
                 ? ld_rc
                 : RunA4GlobalHash(ctx, plan, result_inout, device_id, tracker);
        break;
    }
    case TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED: {
        bool ld_handled = false;
        const int32_t ld_rc = RunLocalDictTwoLevelSmemForVariant(
            ctx, plan, result_inout, device_id, tracker,
            TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED, ld_handled);
        rc = (ld_rc != TENZZA_AGG_OK || ld_handled)
                 ? ld_rc
                 : RunA5RadixPartitioned(ctx, plan, result_inout, device_id, tracker);
        break;
    }
    case TENZZA_AGG_VARIANT_A6_SORT_RADIX257:     rc = RunA6SortRadix257(ctx, plan, result_inout, device_id, tracker); break;
    case TENZZA_AGG_VARIANT_A7_BLOOM_TOPK:        rc = RunA7BloomTopK(ctx, plan, result_inout, device_id, tracker); break;
    case TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT:   rc = RunA8UnorderedLimit(ctx, plan, result_inout, device_id, tracker); break;
    case TENZZA_AGG_VARIANT_L2_RADIX:
    case TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT:
        rc = RunA4GlobalHash(ctx, plan, result_inout, device_id, tracker); break;
    default: return TENZZA_AGG_ERR_INVALID_ARG;
    }
    result_inout->peak_scratch_bytes = tracker.peak_bytes;
    return rc;
}


} // namespace tenzza::agg
