// SPDX-License-Identifier: Apache-2.0
// Variant A7 Top-K Radix Select, Ordering, and RunA7BloomTopK Orchestrator.

#include "ops/agg/agg_bloom_device_helpers.hpp"

namespace tenzza::agg {

// Multi-key A7 comparator supporting primary aggregate order (ASC/DESC, NULLS LAST/FIRST,
// NaN > +Inf) plus exact secondary group-key tie-breaker(s) (ASC/DESC, NULLS LAST/FIRST).
// Placed at namespace scope so CUB/rocPRIM MergeSortPairs emits zero internal-linkage warnings.
struct A7GroupOrderWithTieBreakLess {
    GaggAggDesc ad;
    AggSoaPtrs p;
    GaggKeySet keys;
    const uint32_t *d_rep_rows;
    uint8_t primary_desc;
    uint8_t primary_nulls_first;
    uint8_t has_sec_tiebreak;
    uint8_t sec_desc;
    uint8_t sec_nulls_first;
    uint8_t sec_cascade_keys;
    uint8_t sec_key_idx;
    uint8_t _pad;

    __host__ __device__ __noinline__ bool Compare(uint32_t ga, uint32_t gb) const {
        int cmp = 0;
        bool va = true;
        bool vb = true;

        switch (ad.agg_op) {
        case TENZZA_AGG_OP_COUNT_STAR:
        case TENZZA_AGG_OP_COUNT:
        case TENZZA_AGG_OP_COUNT_DISTINCT: {
            const uint64_t a = p.u64_a[ga];
            const uint64_t b = p.u64_a[gb];
            cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
            break;
        }
        case TENZZA_AGG_OP_SUM_I128: {
            va = (p.u64_d[ga] > 0ULL);
            vb = (p.u64_d[gb] > 0ULL);
            if (va && vb) {
                cmp = tenzza::runtime::semantics::CmpI128(
                    tenzza::runtime::semantics::SignedI128{p.u64_a[ga], static_cast<int64_t>(p.u64_b[ga])},
                    tenzza::runtime::semantics::SignedI128{p.u64_a[gb], static_cast<int64_t>(p.u64_b[gb])});
            }
            break;
        }
        case TENZZA_AGG_OP_MIN:
        case TENZZA_AGG_OP_MAX: {
            if (IsRowIdMinMaxCol(ad.val_col)) {
                const uint32_t ra = p.row_id[ga];
                const uint32_t rb = p.row_id[gb];
                va = (ra != kEmptyRowId);
                vb = (rb != kEmptyRowId);
                if (va && vb) cmp = CompareSingleValuesNonNull(ad.val_col, ra, rb);
            } else {
                va = (p.u64_b[ga] > 0ULL);
                vb = (p.u64_b[gb] > 0ULL);
                if (va && vb) {
                    const uint64_t ka = CanonicalizeMinMaxOrderKey64(ad.val_col.dtype, p.u64_a[ga]);
                    const uint64_t kb = CanonicalizeMinMaxOrderKey64(ad.val_col.dtype, p.u64_a[gb]);
                    cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
                }
            }
            break;
        }
        default: {
            A7GroupOrderLess eval{ad, p, primary_desc};
            double da = 0.0;
            double db = 0.0;
            va = eval.EvalGroupF64(ga, da);
            vb = eval.EvalGroupF64(gb, db);
            if (va && vb) {
                const uint64_t ka = tenzza::runtime::semantics::DoubleTotalOrderKey(da);
                const uint64_t kb = tenzza::runtime::semantics::DoubleTotalOrderKey(db);
                cmp = (ka < kb) ? -1 : ((ka > kb) ? 1 : 0);
            }
            break;
        }
        }

        if (va != vb) return (primary_nulls_first != 0u) ? !va : va;
        if (va && cmp != 0) return (primary_desc != 0u) ? (cmp > 0) : (cmp < 0);

        if (has_sec_tiebreak != 0u && d_rep_rows != nullptr && sec_key_idx < keys.num_keys) {
            const uint32_t ra = d_rep_rows[ga];
            const uint32_t rb = d_rep_rows[gb];
            const uint32_t k_end = (sec_cascade_keys != 0u) ? keys.num_keys : (sec_key_idx + 1u);
            for (uint32_t k = sec_key_idx; k < k_end; ++k) {
                const GaggDeviceCol &kc = keys.cols[k];
                const bool kva = ColRowValid(kc, ra);
                const bool kvb = ColRowValid(kc, rb);
                if (kva != kvb) return (sec_nulls_first != 0u) ? !kva : kva;
                if (kva && kvb) {
                    const int kcmp = CompareSingleValuesNonNull(kc, ra, rb);
                    if (kcmp != 0) return (sec_desc != 0u) ? (kcmp > 0) : (kcmp < 0);
                }
            }
        }
        return ga < gb;
    }

    __host__ __device__ inline bool operator()(uint32_t ga, uint32_t gb) const {
        return Compare(ga, gb);
    }
};

namespace {

__global__ void A7CountGeThreshGroupsKernel(const uint64_t *d_counts, uint64_t num_groups,
                                            uint64_t thresh, uint32_t *d_ge_cnt) {
    __shared__ uint32_t s_cnt[kBlockThreads];
    const uint32_t tid = threadIdx.x;
    uint32_t acc = 0u;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; g < num_groups;
         g += stride) {
        if (d_counts[g] >= thresh) ++acc;
    }
    s_cnt[tid] = acc;
    __syncthreads();
    for (uint32_t s = kBlockThreads >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) s_cnt[tid] += s_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_cnt[0] != 0u) atomicAdd(d_ge_cnt, s_cnt[0]);
}

// Builds a tiny read-only open-addressing probe table of the `ge2` multi-row group keys so
// singleton rows can be collected directly in O(need_singletons) without re-running aggregation.

__device__ inline bool EvalA7PrimaryOrderKey(const GaggAggDesc &ad, const AggSoaPtrs &p, uint32_t g,
                                             uint8_t order_desc, uint64_t &k0_out,
                                             uint64_t &k1_out) {
    k0_out = 0ULL;
    k1_out = 0ULL;
    switch (ad.agg_op) {
    case TENZZA_AGG_OP_COUNT_STAR:
    case TENZZA_AGG_OP_COUNT:
    case TENZZA_AGG_OP_COUNT_DISTINCT: {
        const uint64_t v = p.u64_a[g];
        k0_out = (order_desc != 0u) ? ~v : v;
        return true;
    }
    case TENZZA_AGG_OP_SUM_I128: {
        if (p.u64_d[g] == 0ULL) return false;
        const uint64_t hi_asc = p.u64_b[g] ^ 0x8000000000000000ULL;
        const uint64_t lo_asc = p.u64_a[g];
        k0_out = (order_desc != 0u) ? ~hi_asc : hi_asc;
        k1_out = (order_desc != 0u) ? ~lo_asc : lo_asc;
        return true;
    }
    case TENZZA_AGG_OP_MIN:
    case TENZZA_AGG_OP_MAX: {
        if (ad.val_col.dtype == TENZZA_DTYPE_I128) {
            const uint32_t r = p.row_id[g];
            if (r == kEmptyRowId) return false;
            const auto sv = LoadNumericAsI128(ad.val_col, r);
            const uint64_t hi_asc = static_cast<uint64_t>(sv.hi) ^ 0x8000000000000000ULL;
            const uint64_t lo_asc = sv.lo;
            k0_out = (order_desc != 0u) ? ~hi_asc : hi_asc;
            k1_out = (order_desc != 0u) ? ~lo_asc : lo_asc;
            return true;
        }
        if (p.u64_b[g] == 0ULL) return false;
        const uint64_t v = CanonicalizeMinMaxOrderKey64(ad.val_col.dtype, p.u64_a[g]);
        k0_out = (order_desc != 0u) ? ~v : v;
        return true;
    }
    default: {
        A7GroupOrderLess eval{ad, p, order_desc};
        double dv = 0.0;
        if (!eval.EvalGroupF64(g, dv)) return false;
        const uint64_t v = tenzza::runtime::semantics::DoubleTotalOrderKey(dv);
        k0_out = (order_desc != 0u) ? ~v : v;
        return true;
    }
    }
}

__global__ void A7RadixHistPassKernel(GaggAggDesc ad, AggSoaPtrs p, uint64_t total_groups,
                                      uint8_t order_desc, uint8_t use_lo_key, uint64_t fixed_k0,
                                      uint64_t prefix_mask, uint64_t prefix_val, uint32_t shift,
                                      uint32_t bin_mask, uint32_t num_bins, uint32_t *d_hist) {
    __shared__ uint32_t s_hist[2048u];
    const uint32_t tid = threadIdx.x;
    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) s_hist[b] = 0u;
    __syncthreads();

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid; g < total_groups;
         g += stride) {
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        if (!EvalA7PrimaryOrderKey(ad, p, static_cast<uint32_t>(g), order_desc, k0, k1)) continue;
        if (use_lo_key != 0u && k0 != fixed_k0) continue;
        const uint64_t key = (use_lo_key != 0u) ? k1 : k0;
        if (prefix_mask != 0ULL && (key & prefix_mask) != prefix_val) continue;
        const uint32_t bin = static_cast<uint32_t>((key >> shift) & bin_mask);
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (uint32_t b = tid; b < num_bins; b += kBlockThreads) {
        const uint32_t c = s_hist[b];
        if (c != 0u) atomicAdd(&d_hist[b], c);
    }
}

__global__ void A7CollectTopKCandsKernel(GaggAggDesc ad, AggSoaPtrs p, uint64_t total_groups,
                                         uint8_t order_desc, uint8_t mode, uint64_t thresh_k0,
                                         uint64_t thresh_k1, uint32_t tie_budget, uint32_t cand_cap,
                                         uint32_t *d_cands, uint32_t *d_ctrl) {
    // d_ctrl[0] = total collected candidates, d_ctrl[1] = tie/null slots consumed
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < total_groups;
         g += stride) {
        uint64_t k0 = 0ULL;
        uint64_t k1 = 0ULL;
        const bool valid =
            EvalA7PrimaryOrderKey(ad, p, static_cast<uint32_t>(g), order_desc, k0, k1);
        bool keep = false;
        if (mode == 0u) {
            if (valid) {
                keep = true;
            } else if (tie_budget > 0u && atomicAdd(&d_ctrl[1], 1u) < tie_budget) {
                keep = true;
            }
        } else if (valid) {
            if (mode == 1u) {
                keep = (k0 <= thresh_k0);
            } else if (mode == 2u) {
                if (k0 < thresh_k0) {
                    keep = true;
                } else if (k0 == thresh_k0 && tie_budget > 0u &&
                           atomicAdd(&d_ctrl[1], 1u) < tie_budget) {
                    keep = true;
                }
            } else if (mode == 3u) {
                keep = (k0 < thresh_k0) || (k0 == thresh_k0 && k1 <= thresh_k1);
            } else if (mode == 4u) {
                if ((k0 < thresh_k0) || (k0 == thresh_k0 && k1 < thresh_k1)) {
                    keep = true;
                } else if (k0 == thresh_k0 && k1 == thresh_k1 && tie_budget > 0u &&
                           atomicAdd(&d_ctrl[1], 1u) < tie_budget) {
                    keep = true;
                }
            }
        }
        if (keep) {
            const uint32_t pos = atomicAdd(&d_ctrl[0], 1u);
            if (pos < cand_cap) d_cands[pos] = static_cast<uint32_t>(g);
        }
    }
}


} // namespace


bool LaunchA7CountGeThreshGroups(hipStream_t stream, uint32_t grid, const uint64_t *d_counts,
                                 uint64_t num_groups, uint64_t thresh, uint32_t *d_ge_cnt) {
    A7CountGeThreshGroupsKernel<<<grid, kBlockThreads, 0, stream>>>(d_counts, num_groups, thresh,
                                                                    d_ge_cnt);
    return !HipFail(hipGetLastError());
}

// ---------------------------------------------------------------------------
// Variant A7: L2 Blocked Bloom Top-K Heavy-Hitter + Exact Verification + LIMIT/OFFSET
// ---------------------------------------------------------------------------

int32_t RunA7BloomTopK(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                       TenzzaAggResultDesc *result, int32_t device_id,
                       ScratchBudgetTracker &tracker) {
    const uint32_t order_idx =
        (plan->order_by_agg_idx == UINT32_MAX) ? 0u : plan->order_by_agg_idx;
    if (order_idx >= ctx.aggs.num_aggs) return TENZZA_AGG_ERR_INVALID_ARG;

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4ULL << 20, 65536u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint64_t active_rows = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    if (active_rows == 0ULL || (plan->has_limit != 0u && plan->limit_k == 0ULL)) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A7_BLOOM_TOPK, result);
    }

    uint64_t total_groups = 0ULL;
    DeviceBuf d_rep_rows;
    DeviceBuf d_soa_buf;
    std::vector<DeviceBuf> deferred_agg_bufs;
    DeviceBuf d_sorted_gids;
    DeviceBuf d_sort_dummy;
    DeviceBuf d_sort_tmp;
    DeviceBuf d_sel_reps;
    StreamSyncGuard deferred_sync_guard;
    AggSoaSet soa{};
    bool bloom_verified = false;
    auto flush_deferred_after_sync = [&]() {
        deferred_sync_guard.Disarm();
        deferred_agg_bufs.clear();
    };
    auto sync_and_flush_deferred = [&]() {
        if (!deferred_agg_bufs.empty()) {
            (void)SyncStream(stream);
            flush_deferred_after_sync();
        }
    };
    uint8_t *const d_sc_stage = sc.d_base() + 4096u;
    const size_t d_sc_stage_cap = (sc.d_cap() > 4096u) ? (sc.d_cap() - 4096u) : 0u;

    // Secondary tie-breaker & NULL-ordering flags (100% backward-compatible with zero-initialized plans):
    //   plan->order_desc bit0 (0x01): primary DESC (1) / ASC (0)
    //   plan->order_desc bit1 (0x02): primary NULLS FIRST (1) / NULLS LAST (0, default)
    //   plan->_pad[0]    bit0 (0x01): enable secondary group-key tie-breaker
    //   plan->_pad[0]    bit1 (0x02): secondary key DESC (1) / ASC (0)
    //   plan->_pad[0]    bit2 (0x04): secondary key NULLS FIRST (1) / NULLS LAST (0)
    //   plan->_pad[0]    bit3 (0x08): cascade tie-break across keys[sec_key_idx..num_keys-1]
    //   plan->_pad[1]               : secondary group key index (0..num_keys-1)
    const uint8_t primary_desc = static_cast<uint8_t>(plan->order_desc & 0x01u);
    const uint8_t primary_nulls_first = ((plan->order_desc & 0x02u) != 0u) ? 1u : 0u;
    const uint8_t sec_flags = plan->_pad[0];
    const uint8_t sec_key_idx = plan->_pad[1];
    const bool has_sec_tiebreak =
        ((sec_flags & 0x01u) != 0u) && (static_cast<uint32_t>(sec_key_idx) < ctx.keys.num_keys);
    const uint8_t sec_desc = ((sec_flags & 0x02u) != 0u) ? 1u : 0u;
    const uint8_t sec_nulls_first = ((sec_flags & 0x04u) != 0u) ? 1u : 0u;
    const uint8_t sec_cascade_keys = ((sec_flags & 0x08u) != 0u) ? 1u : 0u;

    const int32_t order_op = ctx.aggs.aggs[order_idx].agg_op;
    const bool limit_sum_safe =
        (plan->has_limit != 0u) &&
        (plan->limit_k <= std::numeric_limits<uint64_t>::max() - plan->offset_m);
    const uint64_t needed_window = limit_sum_safe ? (plan->limit_k + plan->offset_m) : 0ULL;
    const GaggAggDesc &ord_ad = ctx.aggs.aggs[order_idx];
    const bool order_agg_never_null =
        (order_op == TENZZA_AGG_OP_COUNT_STAR || order_op == TENZZA_AGG_OP_COUNT ||
         order_op == TENZZA_AGG_OP_COUNT_DISTINCT);
    const bool singleton_exact_eligible =
        !has_sec_tiebreak && (ord_ad.has_filter == 0u) &&
        (order_op == TENZZA_AGG_OP_COUNT_STAR ||
         (order_op == TENZZA_AGG_OP_COUNT && ord_ad.val_col.has_nulls == 0u));
    const bool defer_non_order_distinct =
        (plan->has_limit != 0u) && (plan->order_by_agg_idx != UINT32_MAX) &&
        (plan->order_by_agg_idx < ctx.aggs.num_aggs) &&
        (order_op != TENZZA_AGG_OP_COUNT_DISTINCT) && ctx.has_any_distinct;
    bool has_deferred_distinct = false;
    DeviceBuf d_deferred_row_gids;
    DeviceBuf d_deferred_row_ids_owner;
    const uint32_t *d_deferred_row_ids = nullptr;
    const uint64_t *d_deferred_global_filter = nullptr;
    uint64_t deferred_num_rows = 0ULL;

    bool key_pair32 = false;
    int key_hash_mode = 0;
    if (CanUseSimpleFixedInline64Key(ctx.keys, key_pair32)) {
        key_hash_mode = key_pair32 ? 2 : 1;
    } else if (CanUseSimpleFixed2Key128(ctx.keys)) {
        key_hash_mode = 3;
    }

    // Zero-d_row_slots deferred Top-K distinct eligibility: when grouping on inline64 keys with
    // fused multi-agg (no VARCHAR MIN/MAX) and LIMIT+OFFSET <= 256, Pass 1 skips allocating and
    // writing 400 MiB d_row_slots (and skips LocalMapSlotsToGids + A7RemapRowGids); after sorting
    // the groups, A7TopKInline64DistinctFixed64Kernel probes the <= 256 winning keys in SMEM!
    bool fused_ma_vmm_check = false;
    bool defer_inline64_zero_slots =
        defer_non_order_distinct && (key_hash_mode == 1 || key_hash_mode == 2) &&
        limit_sum_safe && (needed_window >= 1ULL) && (needed_window <= 256ULL) &&
        !IsPureFusedCountStar(ctx.aggs) &&
        CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_vmm_check) && !fused_ma_vmm_check;
    if (defer_inline64_zero_slots) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            const GaggAggDesc &ad = ctx.aggs.aggs[a];
            if (ad.agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            if (ad.val_col.is_flex_varchar != 0u || ad.val_col.data == nullptr ||
                !IsFixed64EncodableDType(ad.val_col.dtype) || ad.val_col.dtype == TENZZA_DTYPE_I128 ||
                ad.val_transform != TENZZA_AGG_VAL_IDENTITY ||
                ad.distinct_tier_hint == TENZZA_AGG_DISTINCT_SORT_DEDUP) {
                defer_inline64_zero_slots = false;
                break;
            }
        }
    }
    DeviceBuf *const pass1_row_gids_out =
        (defer_non_order_distinct && !defer_inline64_zero_slots) ? &d_deferred_row_gids : nullptr;


    bool skip_bloom = false;
    bool bloom_uniform_keys = false;
    uint64_t low_ndv_hint = 0ULL;
    bool deferred_ld_hashes_computed = false;
    const GaggKeySet *d_keys_ptr = nullptr;

    A7StageContext st{
        ctx,
        plan,
        result,
        device_id,
        tracker,
        stream,
        sc.h_meta(),
        sc.d_base(),
        d_sc_stage,
        d_sc_stage_cap,
        d_keys_ptr,
        order_idx,
        order_op,
        active_rows,
        d_act_rows,
        limit_sum_safe,
        needed_window,
        singleton_exact_eligible,
        defer_non_order_distinct,
        key_pair32,
        key_hash_mode,
        defer_inline64_zero_slots,
        pass1_row_gids_out,
        total_groups,
        d_rep_rows,
        d_soa_buf,
        deferred_agg_bufs,
        deferred_sync_guard,
        soa,
        bloom_verified,
        skip_bloom,
        bloom_uniform_keys,
        low_ndv_hint,
        has_deferred_distinct,
        d_deferred_row_gids,
        d_deferred_row_ids_owner,
        d_deferred_row_ids,
        d_deferred_global_filter,
        deferred_num_rows,
        deferred_ld_hashes_computed,
    };

    if (primary_nulls_first == 0u && !has_sec_tiebreak) {
        bool ld_handled = false;
        const int32_t ld_rc = TryRunA7LocalDictTopK(st, ld_handled);
        if (ld_handled) return ld_rc;
    }

    // Fail-safe: if Stage -1 deferred LocalDict hashing and exited before running the fused
    // Pass 1 kernel (e.g., non-constant sibling key or tight budget), materialize hashes now
    // on `stream` so Stage 0/1 and full fallback see 100% populated ephemeral hash tables.
    if (!deferred_ld_hashes_computed) {
        for (uint32_t k = 0u; k < ctx.keys.num_keys; ++k) {
            if (ctx.key_ephemeral_hashes_deferred[k]) {
                if (!MaterializeDeferredLocalDictHashes(stream, ctx, k)) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
            }
        }
    }

    if (primary_desc != 0u && (primary_nulls_first == 0u || order_agg_never_null)) {
        TryRunA7CmsStage0(st);
        TryRunA7BloomStage1(st);
    }

    if (!bloom_verified) {
        sync_and_flush_deferred();
        d_deferred_row_gids.Reset();
        d_deferred_row_ids_owner.Reset();
        has_deferred_distinct = false;
        d_rep_rows.Reset();
        d_soa_buf.Reset();
        const uint64_t hint_base = (plan->ndv_hint > 0ULL) ? plan->ndv_hint : low_ndv_hint;
        const uint64_t full_ndv_est =
            (hint_base > 0ULL) ? std::min<uint64_t>(hint_base, active_rows) : 0ULL;
        const int32_t arc = AggregateRowsIntoSoa(
            stream, sc.h_meta(), ctx, d_act_rows, active_rows, ctx.aggs.global_filter, full_ndv_est,
            total_groups, d_rep_rows, d_soa_buf, soa, tracker, pass1_row_gids_out,
            &deferred_agg_bufs, defer_non_order_distinct);
        if (!deferred_agg_bufs.empty()) deferred_sync_guard.Arm(stream);
        if (arc != TENZZA_AGG_OK) return arc;
        if (defer_non_order_distinct &&
            (d_deferred_row_gids.ptr != nullptr || defer_inline64_zero_slots)) {
            d_deferred_row_ids = d_act_rows;
            d_deferred_global_filter = ctx.aggs.global_filter;
            deferred_num_rows = active_rows;
            has_deferred_distinct = true;
        }
    }

    if (total_groups == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A7_BLOOM_TOPK, result);
    }

    const uint64_t offset = (plan->has_limit != 0u) ? plan->offset_m : 0ULL;
    const uint64_t limit = (plan->has_limit != 0u) ? plan->limit_k : total_groups;
    if (offset >= total_groups || limit == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A7_BLOOM_TOPK, result);
    }
    const uint64_t out_groups = std::min<uint64_t>(limit, total_groups - offset);
    if (out_groups > result->capacity_groups) return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;

    // Stage 2: Exact Top-K ordering by primary aggregate (+ optional secondary group-key tie-breaker,
    // exact ASC/DESC and NULLS FIRST/LAST, NaN > +Inf) + LIMIT/OFFSET.
    // For large total_groups (> 65536) and small bounded window (limit + offset <= 4096) on numeric
    // primary order columns with NULLS LAST, run GPU MSB radix-select pre-filtering to isolate
    // <= 32768 candidates before exact MergeSortPairs (never truncating tie plateaus when a
    // secondary tie-breaker key is active!).
    const bool use_tie_cmp = has_sec_tiebreak || (primary_nulls_first != 0u);
    A7GroupOrderLess base_cmp{ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], primary_desc};
    A7GroupOrderWithTieBreakLess tie_cmp{
        ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], ctx.keys, d_rep_rows.As<uint32_t>(),
        primary_desc, primary_nulls_first, static_cast<uint8_t>(has_sec_tiebreak ? 1u : 0u), sec_desc, sec_nulls_first,
        sec_cascade_keys, sec_key_idx, 0u};
    auto merge_sort_gids = [&](void *tmp_ptr, size_t &tmp_bytes, uint32_t *gids, uint8_t *dummy,
                               size_t count, hipStream_t s) -> hipError_t {
        if (use_tie_cmp) {
            return tenzza::runtime::prim::MergeSortPairs(tmp_ptr, tmp_bytes, gids, dummy, count,
                                                         tie_cmp, s);
        }
        return tenzza::runtime::prim::MergeSortPairs(tmp_ptr, tmp_bytes, gids, dummy, count,
                                                     base_cmp, s);
    };
    const bool is_varchar_order = IsVarcharMinMaxAgg(ctx.aggs.aggs[order_idx]);
    const bool use_radix_prefilter =
        limit_sum_safe && (needed_window > 0ULL) && (needed_window <= 4096ULL) &&
        (total_groups > 65536ULL) && !is_varchar_order && (primary_nulls_first == 0u);
    bool sorted_ready = false;

    if (use_radix_prefilter) {
        const uint64_t need_k = std::min<uint64_t>(needed_window, total_groups);
        const bool is_i128_order =
            (order_op == TENZZA_AGG_OP_SUM_I128) ||
            (IsMinMaxOp(order_op) && ctx.aggs.aggs[order_idx].val_col.dtype == TENZZA_DTYPE_I128);
        constexpr uint32_t kShifts[6] = {53u, 42u, 31u, 20u, 9u, 0u};
        constexpr uint32_t kBins[6] = {2048u, 2048u, 2048u, 2048u, 2048u, 512u};

        BumpAlloc radix_ba(d_sc_stage, d_sc_stage_cap);
        auto *d_hist_ptr = radix_ba.Alloc<uint32_t>(2048u);
        auto *d_ctrl_ptr = radix_ba.Alloc<uint32_t>(2u);
        if (d_hist_ptr && d_ctrl_ptr) {
            const auto *h_hist = reinterpret_cast<const uint32_t *>(sc.h_meta());
            const uint32_t ggrid = std::max<uint32_t>(1u, GridBlocksFor(total_groups));

            uint8_t collect_mode = 2u;
            uint64_t thresh_k0 = 0ULL;
            uint64_t thresh_k1 = 0ULL;
            uint32_t tie_budget = 0u;
            bool radix_ok = true;

            uint64_t prefix_mask = 0ULL;
            uint64_t prefix_val = 0ULL;
            uint64_t fixed_lt = 0ULL;
            uint64_t rem_k = need_k;
            bool early_done = false;

            for (uint32_t pass = 0u; pass < 6u; ++pass) {
                const uint32_t nb = kBins[pass];
                const uint32_t shift = kShifts[pass];
                const uint32_t bmask = nb - 1u;
                if (HipFail(hipMemsetAsync(d_hist_ptr, 0, static_cast<size_t>(nb) * sizeof(uint32_t),
                                           stream))) {
                    radix_ok = false;
                    break;
                }
                A7RadixHistPassKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                    ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], total_groups, primary_desc,
                    0u, 0ULL, prefix_mask, prefix_val, shift, bmask, nb, d_hist_ptr);
                if (HipFail(hipGetLastError()) ||
                    HipFail(hipMemcpyAsync(sc.h_meta(), d_hist_ptr,
                                           static_cast<size_t>(nb) * sizeof(uint32_t),
                                           hipMemcpyDeviceToHost, stream)) ||
                    !SyncStream(stream)) {
                    radix_ok = false;
                    break;
                }
                if (pass == 0u) {
                    flush_deferred_after_sync();
                    uint64_t n_valid = 0ULL;
                    for (uint32_t b = 0u; b < nb; ++b) n_valid += static_cast<uint64_t>(h_hist[b]);
                    if (n_valid < need_k) {
                        if (has_sec_tiebreak) {
                            if (total_groups <= kA7RadixMaxCands) {
                                collect_mode = 0u;
                                tie_budget = static_cast<uint32_t>(total_groups - n_valid);
                                early_done = true;
                            } else {
                                radix_ok = false;
                            }
                            break;
                        }
                        collect_mode = 0u;
                        tie_budget = static_cast<uint32_t>(need_k - n_valid);
                        early_done = true;
                        break;
                    }
                }
                uint64_t cum = 0ULL;
                uint32_t hit_b = nb - 1u;
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint64_t c = static_cast<uint64_t>(h_hist[b]);
                    if (cum + c >= rem_k) {
                        hit_b = b;
                        break;
                    }
                    cum += c;
                }
                const uint64_t bin_cnt = static_cast<uint64_t>(h_hist[hit_b]);
                const uint64_t total_le = fixed_lt + cum + bin_cnt;
                const uint64_t low_ones = (shift == 0u) ? 0ULL : ((1ULL << shift) - 1ULL);
                const uint64_t upper_k0 =
                    prefix_val | (static_cast<uint64_t>(hit_b) << shift) | low_ones;
                if (total_le <= kA7RadixMaxCands) {
                    collect_mode = 1u;
                    thresh_k0 = upper_k0;
                    early_done = true;
                    break;
                }
                fixed_lt += cum;
                rem_k -= cum;
                prefix_val |= (static_cast<uint64_t>(hit_b) << shift);
                prefix_mask |= (static_cast<uint64_t>(bmask) << shift);
            }

            if (radix_ok && !early_done) {
                thresh_k0 = prefix_val;
                if (!is_i128_order) {
                    if (has_sec_tiebreak) {
                        // Exact boundary tie plateau exceeds kA7RadixMaxCands: fall through to full
                        // exact GPU MergeSortPairs so zero tied secondary keys are ever truncated.
                        radix_ok = false;
                    } else {
                        collect_mode = 2u;
                        tie_budget = static_cast<uint32_t>(need_k - fixed_lt);
                    }
                } else {
                    // Refine I128 lower 64 bits among groups tied on upper 64 bits (thresh_k0).
                    uint64_t lo_mask = 0ULL;
                    uint64_t lo_val = 0ULL;
                    uint64_t lo_fixed_lt = 0ULL;
                    uint64_t lo_rem_k = need_k - fixed_lt;
                    bool lo_early = false;
                    for (uint32_t pass = 0u; pass < 6u; ++pass) {
                        const uint32_t nb = kBins[pass];
                        const uint32_t shift = kShifts[pass];
                        const uint32_t bmask = nb - 1u;
                        if (HipFail(hipMemsetAsync(d_hist_ptr, 0,
                                                   static_cast<size_t>(nb) * sizeof(uint32_t),
                                                   stream))) {
                            radix_ok = false;
                            break;
                        }
                        A7RadixHistPassKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                            ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], total_groups,
                            primary_desc, 1u, thresh_k0, lo_mask, lo_val, shift, bmask, nb,
                            d_hist_ptr);
                        if (HipFail(hipGetLastError()) ||
                            HipFail(hipMemcpyAsync(sc.h_meta(), d_hist_ptr,
                                                   static_cast<size_t>(nb) * sizeof(uint32_t),
                                                   hipMemcpyDeviceToHost, stream)) ||
                            !SyncStream(stream)) {
                            radix_ok = false;
                            break;
                        }
                        uint64_t cum = 0ULL;
                        uint32_t hit_b = nb - 1u;
                        for (uint32_t b = 0u; b < nb; ++b) {
                            const uint64_t c = static_cast<uint64_t>(h_hist[b]);
                            if (cum + c >= lo_rem_k) {
                                hit_b = b;
                                break;
                            }
                            cum += c;
                        }
                        const uint64_t bin_cnt = static_cast<uint64_t>(h_hist[hit_b]);
                        const uint64_t total_le = fixed_lt + lo_fixed_lt + cum + bin_cnt;
                        const uint64_t low_ones = (shift == 0u) ? 0ULL : ((1ULL << shift) - 1ULL);
                        const uint64_t upper_k1 =
                            lo_val | (static_cast<uint64_t>(hit_b) << shift) | low_ones;
                        if (total_le <= kA7RadixMaxCands) {
                            collect_mode = 3u;
                            thresh_k1 = upper_k1;
                            lo_early = true;
                            break;
                        }
                        lo_fixed_lt += cum;
                        lo_rem_k -= cum;
                        lo_val |= (static_cast<uint64_t>(hit_b) << shift);
                        lo_mask |= (static_cast<uint64_t>(bmask) << shift);
                    }
                    if (radix_ok && !lo_early) {
                        if (has_sec_tiebreak) {
                            radix_ok = false;
                        } else {
                            collect_mode = 4u;
                            thresh_k1 = lo_val;
                            tie_budget = static_cast<uint32_t>(need_k - fixed_lt - lo_fixed_lt);
                        }
                    }
                }
            }

            if (radix_ok) {
                const uint32_t cand_cap = static_cast<uint32_t>(kA7RadixMaxCands);
                DeviceBuf d_cands;
                if (d_cands.Alloc(static_cast<size_t>(cand_cap) * sizeof(uint32_t), &tracker) &&
                    !HipFail(hipMemsetAsync(d_ctrl_ptr, 0, 2u * sizeof(uint32_t), stream))) {
                    A7CollectTopKCandsKernel<<<ggrid, kBlockThreads, 0, stream>>>(
                        ctx.aggs.aggs[order_idx], soa.ptrs[order_idx], total_groups,
                        primary_desc, collect_mode, thresh_k0, thresh_k1, tie_budget, cand_cap,
                        d_cands.As<uint32_t>(), d_ctrl_ptr);
                    uint32_t cand_n = 0u;
                    if (!HipFail(hipGetLastError()) &&
                        !HipFail(hipMemcpyAsync(sc.h_meta(), d_ctrl_ptr, sizeof(uint32_t),
                                                hipMemcpyDeviceToHost, stream)) &&
                        SyncStream(stream)) {
                        std::memcpy(&cand_n, sc.h_meta(), sizeof(uint32_t));
                        if (cand_n >= offset + out_groups && cand_n <= cand_cap) {
                            const size_t cn = static_cast<size_t>(cand_n);
                            size_t stmp = 0u;
                            if (d_sort_dummy.Alloc(cn, &tracker) &&
                                !HipFail(merge_sort_gids(nullptr, stmp, d_cands.As<uint32_t>(),
                                                         d_sort_dummy.As<uint8_t>(), cn, nullptr))) {
                                if (d_sort_tmp.Alloc(std::max<size_t>(kScratchAlign, stmp),
                                                     &tracker)) {
                                    size_t ex = d_sort_tmp.bytes;
                                    if (!HipFail(merge_sort_gids(
                                            d_sort_tmp.ptr, ex, d_cands.As<uint32_t>(),
                                            d_sort_dummy.As<uint8_t>(), cn, stream))) {
                                        deferred_sync_guard.Arm(stream);
                                        d_sorted_gids = std::move(d_cands);
                                        sorted_ready = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (!sorted_ready) {
        const size_t ng = static_cast<size_t>(total_groups);
        if (!d_sorted_gids.Alloc(ng * sizeof(uint32_t), &tracker) ||
            !d_sort_dummy.Alloc(ng, &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (!LaunchFillArangeU32(stream, std::max<uint32_t>(1u, GridBlocksFor(ng)),
                                 d_sorted_gids.As<uint32_t>(), ng)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        size_t stmp = 0u;
        if (HipFail(merge_sort_gids(nullptr, stmp, d_sorted_gids.As<uint32_t>(),
                                    d_sort_dummy.As<uint8_t>(), ng, nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (!d_sort_tmp.Alloc(std::max<size_t>(kScratchAlign, stmp), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        size_t ex = d_sort_tmp.bytes;
        if (HipFail(merge_sort_gids(d_sort_tmp.ptr, ex, d_sorted_gids.As<uint32_t>(),
                                    d_sort_dummy.As<uint8_t>(), ng, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        deferred_sync_guard.Arm(stream);
    }

    if (!d_sel_reps.Alloc(static_cast<size_t>(out_groups) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    const uint32_t *d_sel_gids = d_sorted_gids.As<uint32_t>() + offset;
    if (!LaunchGatherU32(stream, std::max<uint32_t>(1u, GridBlocksFor(out_groups)),
                         d_rep_rows.As<uint32_t>(), d_sel_gids, out_groups,
                         d_sel_reps.As<uint32_t>())) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    if (has_deferred_distinct) {
        int32_t drc = TENZZA_AGG_OK;
        if (defer_inline64_zero_slots && d_deferred_row_gids.ptr == nullptr) {
            drc = ComputeDeferredTopKInline64Distinct(
                stream, sc.h_meta(), d_sc_stage, d_sc_stage_cap, ctx, key_pair32,
                d_deferred_global_filter, d_deferred_row_ids, deferred_num_rows, d_sel_gids,
                d_sel_reps.As<uint32_t>(), out_groups, /*scatter_into_old_soa=*/true, soa, tracker);
            if (drc == TENZZA_AGG_OK) flush_deferred_after_sync();
        } else if (d_deferred_row_gids.ptr != nullptr) {
            drc = ComputeDeferredDistinctForSelectedGroups(
                stream, sc.h_meta(), d_sc_stage, d_sc_stage_cap, ctx, d_deferred_global_filter,
                d_deferred_row_ids, d_deferred_row_gids.As<uint32_t>(), deferred_num_rows,
                total_groups, d_sel_gids, out_groups, /*scatter_into_old_soa=*/true, soa, tracker);
        }
        d_deferred_row_gids.Reset();
        d_deferred_row_ids_owner.Reset();
        if (drc != TENZZA_AGG_OK) return drc;
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups,
                                                d_sel_reps.As<uint32_t>(), soa, d_sel_gids,
                                                /*use_welford_soa=*/false, result, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    deferred_sync_guard.Disarm();
    result->executed_variant = TENZZA_AGG_VARIANT_A7_BLOOM_TOPK;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}


} // namespace tenzza::agg
