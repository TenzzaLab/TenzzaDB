// SPDX-License-Identifier: Apache-2.0
// Variant A4 global lock-free open-addressing hash aggregation host driver,
// L2-radix bridge, and cross-TU kernel launch wrappers.
// Enforces live MemoryArbitrator headroom clamping and zero-cliff A5 spill recovery.

#include "ops/agg/agg_global_hash_kernels.hpp"
#include "ops/agg/grouped_agg_l2_radix.hpp"

namespace tenzza::agg {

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
    auto query_live_soft_cap = [&]() -> uint64_t {
        uint64_t eff_free = 0ULL;
        uint64_t cap = ComputeAggEffectiveFreeVram(device_id, prof, eff_free);
        if (eff_free == 0ULL) cap = 0ULL;
        if (tracker.budget_bytes > 0ULL) {
            const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                     ? (tracker.budget_bytes - tracker.current_bytes)
                                     : 0ULL;
            cap = std::min<uint64_t>(cap, rem);
        }
        return cap;
    };
    auto query_live_hard_cap = [&]() -> uint64_t {
        bool have_free = false;
        const uint64_t eff_free =
            tenzza::runtime::QueryEffectiveFreeVramBytes(device_id, nullptr, nullptr, &have_free);
        uint64_t cap = std::numeric_limits<uint64_t>::max();
        if (have_free) {
            const uint64_t margin =
                (eff_free > (256ULL << 20)) ? (64ULL << 20) : (eff_free / 4ULL);
            cap = (eff_free > margin) ? (eff_free - margin) : 0ULL;
        }
        if (tracker.budget_bytes > 0ULL) {
            const uint64_t rem = (tracker.budget_bytes > tracker.current_bytes)
                                     ? (tracker.budget_bytes - tracker.current_bytes)
                                     : 0ULL;
            cap = std::min<uint64_t>(cap, rem);
        }
        return cap;
    };

    const uint64_t target_slots =
        (est_ndv >= 1000000ULL)
            ? ((est_ndv <= (std::numeric_limits<uint64_t>::max() - 3ULL) / 7ULL)
                   ? ((est_ndv * 7ULL + 3ULL) / 4ULL)
                   : (std::numeric_limits<uint64_t>::max() >> 1u))
            : ((est_ndv <= std::numeric_limits<uint64_t>::max() / 2ULL)
                   ? (est_ndv * 2ULL)
                   : (std::numeric_limits<uint64_t>::max() >> 1u));
    const uint64_t max_ht = NextPow2(std::max<uint64_t>(
        128ULL, (n <= (std::numeric_limits<uint64_t>::max() / 4ULL))
                    ? (n * 4ULL)
                    : (std::numeric_limits<uint64_t>::max() >> 1u)));
    uint64_t ht_cap = std::min<uint64_t>(max_ht, NextPow2(std::max<uint64_t>(64ULL, target_slots)));
    const uint64_t init_hard_cap = query_live_hard_cap();
    const bool tight_vram = (init_hard_cap < (512ULL << 20));
    if (init_hard_cap < std::numeric_limits<uint64_t>::max()) {
        const uint64_t init_ht_budget =
            std::max<uint64_t>(64ULL * sizeof(uint64_t), init_hard_cap / 2ULL);
        while (ht_cap > 64ULL && ht_cap > init_ht_budget / sizeof(uint64_t)) {
            ht_cap >>= 1u;
        }
    }
    if (n >= 1000000ULL && ht_cap < 32768ULL) {
        uint64_t floor_cap = std::min<uint64_t>(max_ht, 32768ULL);
        const uint64_t cap_limit =
            (tracker.budget_bytes > 0ULL) ? std::min<uint64_t>(init_hard_cap, tracker.budget_bytes)
                                          : init_hard_cap;
        while (floor_cap > ht_cap &&
               EstimateSingleTableGroupByBytes(ctx, floor_cap) + 65536ULL > cap_limit) {
            floor_cap >>= 1u;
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
    bool fused_ma_has_vmm = false;
    const bool can_fused_ma =
        !use_fused_cstar && CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm);
    bool use_inline128 = !use_inline64 && CanUseInlineFixed2Key128(ctx.keys);
    bool all_bin_keys = true;
    if (plan != nullptr && plan->keys != nullptr) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (plan->keys[k].collation_is_non_binary != 0u) all_bin_keys = false;
        }
    }
    const ShortStrCompositePlan short_str_plan =
        (!use_inline64 && !use_inline128) ? BuildShortStrCompositePlan(ctx.keys, all_bin_keys)
                                          : ShortStrCompositePlan{};
    bool use_short_str128 =
        !use_inline64 && !use_inline128 && CanSpeculativelyUseShortStr128(ctx.keys, short_str_plan);
    if (use_short_str128) {
        use_inline128 = true;
    }
    bool use_fused_multi_agg = can_fused_ma && (!fused_ma_has_vmm || use_inline64);

    DeviceBuf d_row_slots;
    DeviceBuf d_entries;
    DeviceBuf d_k0;
    DeviceBuf d_k1;
    DeviceBuf d_inline_keys;
    DeviceBuf d_inline_rep;
    DeviceBuf d_slot_cnt;
    DeviceBuf d_slot_soa_buf;
    AggSoaSet slot_soa{};
    const bool can_spill_to_a5 =
        !ctx.has_inline_filter && !ctx.has_inline_key_expr && !ctx.has_inline_agg_expr;
    auto spill_to_a5 = [&]() -> int32_t {
        d_slot_soa_buf.Reset();
        d_slot_cnt.Reset();
        d_inline_rep.Reset();
        d_inline_keys.Reset();
        d_k1.Reset();
        d_k0.Reset();
        d_entries.Reset();
        d_row_slots.Reset();
        sc.Release();
        return RunA5RadixPartitioned(ctx, plan, result, device_id, tracker);
    };

    constexpr uint64_t kTinyA4WorkingSetBytes = 4ULL << 20;
    auto *d_flags_ptr = reinterpret_cast<uint32_t *>(sc.d_base());
    const bool need_row_slots_init =
        (!use_fused_cstar && !use_fused_multi_agg) || (use_fused_multi_agg && ctx.has_any_distinct);
    if (need_row_slots_init) {
        size_t row_slots_bytes = 0u;
        if (!CheckedMul(static_cast<size_t>(n), sizeof(uint32_t), row_slots_bytes) ||
            (static_cast<uint64_t>(row_slots_bytes) > kTinyA4WorkingSetBytes &&
             static_cast<uint64_t>(row_slots_bytes) > query_live_hard_cap()) ||
            !d_row_slots.Alloc(row_slots_bytes, &tracker)) {
            return can_spill_to_a5 ? spill_to_a5() : TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }
    uint32_t out_groups = 0u;
    bool ht_grew = false;
    const volatile uint32_t *d_cancel_flag = tenzza::runtime::GetActiveThreadCancelFlag();
    for (uint32_t attempt = 0u;; ++attempt) {
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
        if (use_inline64) {
            const size_t per_slot = sizeof(uint64_t) + sizeof(uint32_t) +
                                    (use_fused_cstar ? sizeof(uint64_t) : sizeof(uint32_t));
            size_t need_inline = 0u;
            if (ht_cap >= 0xFFFFFFFFULL - inline64_extra ||
                !CheckedMul(static_cast<size_t>(ht_cap), per_slot, need_inline)) {
                use_inline64 = false;
            } else {
                if (tracker.budget_bytes > 0ULL && !tracker.CanReserve(need_inline + 65536u)) {
                    use_inline64 = false;
                }
                const bool large_i64 =
                    (need_inline > std::max<uint64_t>(l2_bytes, 32ULL << 20));
                if (use_inline64 &&
                    (large_i64 || (tight_vram && need_inline > kTinyA4WorkingSetBytes))) {
                    const uint64_t soft_cap = query_live_soft_cap();
                    const uint64_t hard_cap = query_live_hard_cap();
                    const uint64_t cap_64 =
                        large_i64 ? (std::min<uint64_t>(soft_cap, hard_cap) / 2ULL)
                                  : (hard_cap / 2ULL);
                    if (static_cast<uint64_t>(need_inline) > cap_64) {
                        use_inline64 = false;
                    }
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
                use_short_str128 = false;
            } else {
                if (tracker.budget_bytes > 0ULL && !tracker.CanReserve(need_128 + 65536u)) {
                    use_inline128 = false;
                    use_short_str128 = false;
                }
                const bool large_i128 =
                    (need_128 > std::max<uint64_t>(l2_bytes, 32ULL << 20));
                if (use_inline128 &&
                    (large_i128 || (tight_vram && need_128 > kTinyA4WorkingSetBytes))) {
                    const uint64_t soft_cap = query_live_soft_cap();
                    const uint64_t hard_cap = query_live_hard_cap();
                    const uint64_t cap_128 =
                        large_i128 ? (std::min<uint64_t>(soft_cap, hard_cap) / 4ULL)
                                   : (hard_cap / 4ULL);
                    if (static_cast<uint64_t>(need_128) > cap_128) {
                        use_inline128 = false;
                        use_short_str128 = false;
                    }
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
                    use_short_str128 = false;
                }
            }
        }
        if (!use_inline64 && !use_inline128) {
            size_t ent_bytes = 0u;
            if (!CheckedMul(static_cast<size_t>(ht_cap), sizeof(uint64_t), ent_bytes) ||
                (static_cast<uint64_t>(ent_bytes) > kTinyA4WorkingSetBytes &&
                 static_cast<uint64_t>(ent_bytes) > query_live_hard_cap()) ||
                !d_entries.Alloc(ent_bytes, &tracker)) {
                return can_spill_to_a5 ? spill_to_a5() : TENZZA_AGG_ERR_DEVICE_ALLOC;
            }
        }
        if (use_fused_multi_agg) {
            constexpr uint64_t kFusedMultiAggDynMaxCap = 1ULL << 26u; // up to 64M slots when VRAM permits
            bool ma_ok = (!fused_ma_has_vmm || use_inline64) &&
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
            }
            const bool large_soa =
                (slot_soa_bytes > std::max<uint64_t>(l2_bytes, 32ULL << 20) ||
                 ht_cap > kFusedMultiAggMaxCap);
            if (ma_ok &&
                (large_soa || (tight_vram && slot_soa_bytes > kTinyA4WorkingSetBytes))) {
                const uint64_t soft_cap = query_live_soft_cap();
                const uint64_t hard_cap = query_live_hard_cap();
                const uint64_t max_soa_b =
                    large_soa ? (std::min<uint64_t>(soft_cap, hard_cap) / 2ULL)
                              : (hard_cap / 2ULL);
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
                size_t rs_bytes = 0u;
                if (!d_row_slots.ptr &&
                    (!CheckedMul(static_cast<size_t>(n), sizeof(uint32_t), rs_bytes) ||
                     (static_cast<uint64_t>(rs_bytes) > kTinyA4WorkingSetBytes &&
                      static_cast<uint64_t>(rs_bytes) > query_live_hard_cap()) ||
                     !d_row_slots.Alloc(rs_bytes, &tracker))) {
                    return can_spill_to_a5 ? spill_to_a5() : TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }
        }
        if (use_fused_cstar) {
            const size_t cnt_slots =
                static_cast<size_t>(use_inline64 ? (ht_cap + inline64_extra) : ht_cap);
            size_t cnt_bytes = 0u;
            const bool cnt_ok =
                CheckedMul(cnt_slots, sizeof(uint64_t), cnt_bytes) &&
                (cnt_bytes <= kTinyA4WorkingSetBytes ||
                 (!tight_vram && cnt_bytes <= std::max<uint64_t>(l2_bytes, 32ULL << 20)) ||
                 static_cast<uint64_t>(cnt_bytes) <= query_live_hard_cap() / 2ULL);
            if (!cnt_ok || !d_slot_cnt.Alloc(cnt_bytes, &tracker)) {
                use_fused_cstar = false;
                size_t rs_bytes = 0u;
                if (!d_row_slots.ptr &&
                    (!CheckedMul(static_cast<size_t>(n), sizeof(uint32_t), rs_bytes) ||
                     (static_cast<uint64_t>(rs_bytes) > kTinyA4WorkingSetBytes &&
                      static_cast<uint64_t>(rs_bytes) > query_live_hard_cap()) ||
                     !d_row_slots.Alloc(rs_bytes, &tracker))) {
                    return can_spill_to_a5 ? spill_to_a5() : TENZZA_AGG_ERR_DEVICE_ALLOC;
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
            const bool init_all_rep = KeysHaveFloatDType(ctx.keys);
            if (HipFail(hipMemsetAsync(d_inline_keys.ptr, 0xFF,
                                       static_cast<size_t>(ht_cap) * sizeof(uint64_t), stream)) ||
                HipFail(hipMemsetAsync(
                    init_all_rep ? d_inline_rep.ptr
                                 : static_cast<void *>(d_inline_rep.As<uint32_t>() + ht_cap),
                    0xFF,
                    static_cast<size_t>(init_all_rep ? (ht_cap + inline64_extra) : inline64_extra) *
                        sizeof(uint32_t),
                    stream)) ||
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                uint32_t *d_rs_ptr = ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr;
                const bool has_vx = HasAnyValTransform(ctx.aggs);
                bool launched_preagg = false;
                if (!ht_grew && !fused_ma_has_vmm && !ctx.has_any_distinct && est_ndv > 0ULL &&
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
                if (!ht_grew && est_ndv > 0ULL && est_ndv <= kPreAggMaxNdv) {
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
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                const bool has_vx = HasAnyValTransform(ctx.aggs);
                bool launched_preagg = false;
                if (!ht_grew && !ctx.has_any_distinct && est_ndv > 0ULL &&
                    est_ndv <= kPreAggMaxNdv) {
                    launched_preagg = TryLaunchA4SmemPreAggInline128(
                        stream, igrid, ctx.keys, ctx.aggs, d_act_rows, n, est_ndv, has_vx,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        slot_soa, ht_cap, max_probe, &flags[0], d_cancel_flag,
                        use_short_str128 ? &short_str_plan : nullptr,
                        use_short_str128 ? &flags[2] : nullptr);
                }
                if (!launched_preagg) {
                    if (use_short_str128) {
                        if (!LaunchA4InsertShortStr128(
                                stream, igrid, ctx.keys, short_str_plan, ctx.aggs,
                                ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                                d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), nullptr, &slot_soa,
                                ht_cap - 1ULL, max_probe,
                                ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr,
                                &flags[0], &flags[2], false, true, d_cancel_flag)) {
                            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                        }
                    } else {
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
                            A4InsertInline128MultiAggKernel<kVx, kCS, false>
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
                }
            } else if (use_fused_cstar) {
                bool launched_preagg = false;
                if (!ht_grew && est_ndv > 0ULL && est_ndv <= kPreAggMaxNdv) {
                    AggSoaSet cstar_soa{};
                    cstar_soa.ptrs[0].u64_a = d_slot_cnt.As<uint64_t>();
                    launched_preagg = TryLaunchA4SmemPreAggInline128(
                        stream, igrid, ctx.keys, ctx.aggs, d_act_rows, n, est_ndv, false,
                        d_entries.As<uint64_t>(), d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                        cstar_soa, ht_cap, max_probe, &flags[0], d_cancel_flag,
                        use_short_str128 ? &short_str_plan : nullptr,
                        use_short_str128 ? &flags[2] : nullptr);
                }
                if (!launched_preagg) {
                    if (use_short_str128) {
                        A4InsertInline128Kernel<true, true><<<igrid, kBlockThreads, 0, stream>>>(
                            ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                            d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), d_slot_cnt.As<uint64_t>(),
                            ht_cap - 1ULL, max_probe, nullptr, &flags[0], d_cancel_flag,
                            short_str_plan, &flags[2]);
                    } else {
                        A4InsertInline128Kernel<true, false><<<igrid, kBlockThreads, 0, stream>>>(
                            ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                            d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), d_slot_cnt.As<uint64_t>(),
                            ht_cap - 1ULL, max_probe, nullptr, &flags[0], d_cancel_flag);
                    }
                }
            } else if (use_short_str128) {
                A4InsertInline128Kernel<false, true><<<igrid, kBlockThreads, 0, stream>>>(
                    ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                    d_k0.As<uint64_t>(), d_k1.As<uint64_t>(), nullptr, ht_cap - 1ULL, max_probe,
                    d_row_slots.As<uint32_t>(), &flags[0], d_cancel_flag, short_str_plan,
                    &flags[2]);
            } else {
                A4InsertInline128Kernel<false, false><<<igrid, kBlockThreads, 0, stream>>>(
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
                HipFail(hipMemsetAsync(flags, 0, sizeof(uint32_t) * 3u, stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (use_fused_multi_agg) {
                uint32_t *d_rs_ptr = ctx.has_any_distinct ? d_row_slots.As<uint32_t>() : nullptr;
                const bool has_vx = HasAnyValTransform(ctx.aggs);
                bool launched_preagg = false;
                if (!ht_grew && !fused_ma_has_vmm && !ctx.has_any_distinct && est_ndv > 0ULL &&
                    est_ndv <= kPreAggMaxNdv) {
                    launched_preagg = TryLaunchA4SmemPreAggGeneric(
                        stream, igrid, ctx.keys, ctx.aggs, d_act_rows, n, est_ndv, has_vx,
                        d_entries.As<uint64_t>(), slot_soa, ht_cap, max_probe, &flags[0],
                        d_cancel_flag);
                }
                if (!launched_preagg) {
                    if (!LaunchA4InsertRowsMultiAgg(
                            stream, igrid, ctx.keys, ctx.aggs, d_act_rows, n,
                            d_entries.As<uint64_t>(), slot_soa, ht_cap - 1ULL, max_probe, d_rs_ptr,
                            &flags[0], fused_ma_has_vmm, d_cancel_flag)) {
                        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                    }
                }
            } else if (use_fused_cstar) {
                bool launched_preagg = false;
                if (!ht_grew && est_ndv > 0ULL && est_ndv <= kPreAggMaxNdv) {
                    AggSoaSet cstar_soa{};
                    cstar_soa.ptrs[0].u64_a = d_slot_cnt.As<uint64_t>();
                    launched_preagg = TryLaunchA4SmemPreAggGeneric(
                        stream, igrid, ctx.keys, ctx.aggs, d_act_rows, n, est_ndv, false,
                        d_entries.As<uint64_t>(), cstar_soa, ht_cap, max_probe, &flags[0],
                        d_cancel_flag);
                }
                if (!launched_preagg) {
                    A4InsertRowsKernel<true><<<igrid, kBlockThreads, 0, stream>>>(
                        ctx.keys, ctx.aggs.global_filter, d_act_rows, n, d_entries.As<uint64_t>(),
                        d_slot_cnt.As<uint64_t>(), ht_cap - 1ULL, max_probe, nullptr, &flags[0],
                        d_cancel_flag);
                }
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
        uint32_t h_f[3] = {0u, 0u, 0u};
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), flags, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost,
                                   stream)) ||
            HipFail(hipStreamSynchronize(stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (tenzza::runtime::IsActiveThreadCancelled()) {
            return TENZZA_ERR_CANCELLED;
        }
        std::memcpy(h_f, sc.h_meta(), sizeof(h_f));
        ctx.pending_default_stream_work = false;
        if (use_short_str128 && h_f[2] != 0u) {
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_slot_cnt.Reset();
            d_slot_soa_buf.Reset();
            use_short_str128 = false;
            use_inline128 = false;
            use_fused_multi_agg =
                !use_fused_cstar && CanUseFusedInlineMultiAgg(ctx.aggs, fused_ma_has_vmm) &&
                !fused_ma_has_vmm;
            const bool need_rs = (!use_fused_cstar && !use_fused_multi_agg) ||
                                 (use_fused_multi_agg && ctx.has_any_distinct);
            if (need_rs && !d_row_slots.ptr) {
                size_t rs_bytes = 0u;
                if (!CheckedMul(static_cast<size_t>(n), sizeof(uint32_t), rs_bytes) ||
                    (static_cast<uint64_t>(rs_bytes) > kTinyA4WorkingSetBytes &&
                     static_cast<uint64_t>(rs_bytes) > query_live_hard_cap()) ||
                    !d_row_slots.Alloc(rs_bytes, &tracker)) {
                    return can_spill_to_a5 ? spill_to_a5() : TENZZA_AGG_ERR_DEVICE_ALLOC;
                }
            }
            continue;
        }
        if (h_f[0] != 0u) {
            ht_grew = true;
            d_entries.Reset();
            d_k0.Reset();
            d_k1.Reset();
            d_inline_keys.Reset();
            d_inline_rep.Reset();
            d_slot_cnt.Reset();
            d_slot_soa_buf.Reset();
            const uint64_t grow_shift =
                (ht_cap <= max_ht / 4ULL && ht_cap < n) ? 2u : 1u;
            const uint64_t next_cap = ht_cap << grow_shift;
            if (next_cap <= ht_cap || next_cap > max_ht) {
                return can_spill_to_a5 ? spill_to_a5() : TENZZA_AGG_ERR_OVERFLOW;
            }
            ht_cap = next_cap;
            size_t min_ent_bytes = 0u;
            if (!CheckedMul(static_cast<size_t>(ht_cap), sizeof(uint64_t), min_ent_bytes) ||
                (static_cast<uint64_t>(min_ent_bytes) > kTinyA4WorkingSetBytes &&
                 static_cast<uint64_t>(min_ent_bytes) > query_live_hard_cap())) {
                return can_spill_to_a5 ? spill_to_a5() : TENZZA_AGG_ERR_DEVICE_ALLOC;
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
    if (result->out_key_cols != nullptr && (use_inline64 || (use_inline128 && !use_short_str128))) {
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
                    : (use_short_str128
                           ? LaunchShortStr128VarPass2(stream, ctx.keys, short_str_plan, ctx.aggs,
                                                       ctx.aggs.global_filter, d_act_rows, n,
                                                       d_entries.As<uint64_t>(),
                                                       d_k0.As<uint64_t>(), d_k1.As<uint64_t>(),
                                                       ht_cap, slot_soa)
                           : (use_inline128
                                  ? LaunchInline128VarPass2(stream, ctx.keys, ctx.aggs,
                                                            ctx.aggs.global_filter, d_act_rows, n,
                                                            d_entries.As<uint64_t>(),
                                                            d_k0.As<uint64_t>(),
                                                            d_k1.As<uint64_t>(), ht_cap, slot_soa)
                                  : LaunchGenericVarPass2(stream, ctx.keys, ctx.aggs,
                                                          ctx.aggs.global_filter, d_act_rows, n,
                                                          d_entries.As<uint64_t>(), ht_cap,
                                                          slot_soa)));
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
                (use_inline128 && !use_short_str128) ? d_k0.As<uint64_t>() : nullptr,
                (use_inline128 && !use_short_str128) ? d_k1.As<uint64_t>() : nullptr, d_ck0_ptr,
                d_ck1_ptr);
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
            const bool reclaim_before_distinct =
                eager_free || (d_slot_soa_buf.bytes >= (128ULL << 20));
            const uint32_t *d_fused_sg = nullptr;
            if (reclaim_before_distinct) {
                const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(n));
                MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                    d_row_slots.As<uint32_t>());
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                stream_guard.Arm(stream);
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
                d_inline_keys.Reset();
                d_inline_rep.Reset();
                d_entries.Reset();
                d_k0.Reset();
                d_k1.Reset();
                d_slot_soa_buf.Reset();
                d_slot_gid.Reset();
            } else {
                d_fused_sg = d_slot_gid.As<uint32_t>();
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (tenzza::runtime::IsActiveThreadCancelled()) {
                    return TENZZA_ERR_CANCELLED;
                }
                if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, d_act_rows,
                    d_row_slots.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker,
                    d_fused_sg);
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
            if (out_groups > static_cast<uint64_t>(kAggCombMaxGroups)) {
                A4AggregateRowsHighNdvKernel<<<agrid, kBlockThreads, 0, stream>>>(
                    ctx.aggs, d_act_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                    soa);
            } else {
                A4AggregateRowsKernel<<<agrid, kBlockThreads, 0, stream>>>(
                    ctx.aggs, d_act_rows, d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                    out_groups, soa);
            }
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
            const uint32_t *d_fused_sg = nullptr;
            if (eager_free) {
                MapSlotsToGidsKernel<<<rgrid, kBlockThreads, 0, stream>>>(
                    d_row_slots.As<uint32_t>(), d_slot_gid.As<uint32_t>(), n,
                    d_row_slots.As<uint32_t>());
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                stream_guard.Arm(stream);
                if (!SyncAndReset(stream, d_slot_gid)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                stream_guard.Disarm();
            } else {
                d_fused_sg = d_slot_gid.As<uint32_t>();
            }
            for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
                if (tenzza::runtime::IsActiveThreadCancelled()) {
                    return TENZZA_ERR_CANCELLED;
                }
                if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
                const int32_t drc = ComputeCountDistinctForGroups(
                    stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, d_act_rows,
                    d_row_slots.As<uint32_t>(), n, out_groups, soa.ptrs[a].u64_a, tracker,
                    d_fused_sg);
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

bool LaunchA4InsertRowsMultiAgg(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                                const GaggAggSet &aggs, const uint32_t *d_row_ids_or_null,
                                uint64_t num_rows, uint64_t *d_entries, const AggSoaSet &slot_soa,
                                uint64_t cap_mask, uint64_t max_probe,
                                uint32_t *d_row_slots_or_null, uint32_t *d_need_grow,
                                bool fused_ma_has_vmm, const volatile uint32_t *d_cancel_flag) {
    const bool has_vx = HasAnyValTransform(aggs);
    const uint32_t comb_wps = LocalCombTotalWords(aggs, num_rows <= kLocalMultiNarrowMaxRows);
    const auto &cur_prof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
    const uint32_t max_dyn_words = A4DynPoolWordCap(cur_prof, 12288u, 4096u);
    auto launch = [&](auto vx_tag, auto vmm_tag) {
        constexpr bool kVx = decltype(vx_tag)::value;
        constexpr bool kVmm = decltype(vmm_tag)::value;
        auto go = [&](auto cs_tag) {
            constexpr uint32_t kCS = decltype(cs_tag)::value;
            const uint32_t pw =
                (comb_wps > 0u && comb_wps * kCS <= max_dyn_words) ? (comb_wps * kCS) : 0u;
            const size_t dsm = static_cast<size_t>(pw) * sizeof(SmemWord64);
            A4InsertFusedMultiAggGenericKernel<kVx, kVmm, kCS>
                <<<grid, kBlockThreads, dsm, stream>>>(
                    keys, aggs, d_row_ids_or_null, num_rows, d_entries, slot_soa, cap_mask,
                    max_probe, pw, d_row_slots_or_null, d_need_grow, d_cancel_flag);
        };
        if (!kVmm && comb_wps > 0u && comb_wps * 256u <= max_dyn_words) {
            go(std::integral_constant<uint32_t, 256u>{});
        } else if (comb_wps > 0u && comb_wps * 128u <= max_dyn_words) {
            go(std::integral_constant<uint32_t, 128u>{});
        } else if (comb_wps > 0u && comb_wps * 64u <= max_dyn_words) {
            go(std::integral_constant<uint32_t, 64u>{});
        } else {
            go(std::integral_constant<uint32_t, 32u>{});
        }
    };
    if (fused_ma_has_vmm) {
        if (has_vx) launch(std::true_type{}, std::true_type{});
        else launch(std::false_type{}, std::true_type{});
    } else {
        if (has_vx) launch(std::true_type{}, std::false_type{});
        else launch(std::false_type{}, std::false_type{});
    }
    return !HipFail(hipGetLastError());
}

bool LaunchA4InsertShortStr128(hipStream_t stream, uint32_t grid, const GaggKeySet &keys,
                               const ShortStrCompositePlan &sp, const GaggAggSet &aggs,
                               const uint64_t *global_filter_or_null,
                               const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                               uint64_t *d_entries, uint64_t *d_k0, uint64_t *d_k1,
                               uint64_t *d_slot_cnt_or_null, const AggSoaSet *slot_soa_or_null,
                               uint64_t cap_mask, uint64_t max_probe, uint32_t *d_row_slots_or_null,
                               uint32_t *d_need_grow, uint32_t *d_str_overflow,
                               bool use_fused_cstar, bool use_fused_multi_agg,
                               const volatile uint32_t *d_cancel_flag) {
    if (use_fused_cstar) {
        A4InsertInline128Kernel<true, true><<<grid, kBlockThreads, 0, stream>>>(
            keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_entries, d_k0, d_k1,
            d_slot_cnt_or_null, cap_mask, max_probe, nullptr, d_need_grow, d_cancel_flag, sp,
            d_str_overflow);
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
            A4InsertInline128MultiAggKernel<kVx, kCS, true>
                <<<grid, kBlockThreads, dsm, stream>>>(
                    keys, aggs, d_row_ids_or_null, num_rows, d_entries, d_k0, d_k1,
                    *slot_soa_or_null, cap_mask, max_probe, pw, d_row_slots_or_null, d_need_grow,
                    d_cancel_flag, sp, d_str_overflow);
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
        A4InsertInline128Kernel<false, true><<<grid, kBlockThreads, 0, stream>>>(
            keys, global_filter_or_null, d_row_ids_or_null, num_rows, d_entries, d_k0, d_k1,
            nullptr, cap_mask, max_probe, d_row_slots_or_null, d_need_grow, d_cancel_flag, sp,
            d_str_overflow);
    }
    return !HipFail(hipGetLastError());
}

int32_t LaunchGenericVarPass2(hipStream_t stream, const GaggKeySet &keys, const GaggAggSet &aggs,
                              const uint64_t *global_filter_or_null,
                              const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                              const uint64_t *d_entries, uint64_t ht_cap,
                              const AggSoaSet &slot_soa) {
    const uint32_t vgrid =
        std::min<uint32_t>(kAggCombMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    GenericVarPass2Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
        keys, aggs, global_filter_or_null, d_row_ids_or_null, num_rows, d_entries, ht_cap,
        slot_soa);
    return HipFail(hipGetLastError()) ? TENZZA_AGG_ERR_KERNEL_LAUNCH : TENZZA_AGG_OK;
}

int32_t LaunchShortStr128VarPass2(hipStream_t stream, const GaggKeySet &keys,
                                  const ShortStrCompositePlan &sp, const GaggAggSet &aggs,
                                  const uint64_t *global_filter_or_null,
                                  const uint32_t *d_row_ids_or_null, uint64_t num_rows,
                                  const uint64_t *d_entries, const uint64_t *d_k0,
                                  const uint64_t *d_k1, uint64_t ht_cap,
                                  const AggSoaSet &slot_soa) {
    const uint32_t vgrid =
        std::min<uint32_t>(kAggCombMaxBlocks, std::max<uint32_t>(1u, GridBlocksFor(num_rows)));
    ShortStr128VarPass2Kernel<<<vgrid, kBlockThreads, 0, stream>>>(
        keys, sp, aggs, global_filter_or_null, d_row_ids_or_null, num_rows, d_entries, d_k0, d_k1,
        ht_cap, slot_soa);
    return HipFail(hipGetLastError()) ? TENZZA_AGG_ERR_KERNEL_LAUNCH : TENZZA_AGG_OK;
}

bool LaunchA5BatchInsertMultiAgg(hipStream_t stream, dim3 grid, int key_mode,
                                 const GaggKeySet &keys, const InlineKeyPackPlan &kp,
                                 const ShortStrCompositePlan &sp, const GaggAggSet &aggs,
                                 const uint32_t *d_batch_rows, const A5BatchPartDesc *d_parts,
                                 uint64_t *d_main, uint32_t *d_inline_rep, uint64_t *d_k0,
                                 uint64_t *d_k1, const AggSoaSet &slot_soa,
                                 uint32_t *d_row_slots_or_null, uint32_t *d_part_ovf,
                                 uint32_t *d_str_ovf_or_null, bool has_vmm, uint64_t batch_rows,
                                 const volatile uint32_t *d_cancel_flag) {
    const bool has_vx = HasAnyValTransform(aggs);
    const uint32_t comb_wps = LocalCombTotalWords(aggs, batch_rows <= kLocalMultiNarrowMaxRows);
    const auto &cur_prof = tenzza::runtime::hw::GetGpuDeviceProfile(-1);
    const uint32_t max_dyn_words = A4DynPoolWordCap(cur_prof, 12288u, 3072u);
    auto dispatch_mode = [&](auto km_tag) {
        constexpr int kM = decltype(km_tag)::value;
        auto go = [&](auto vx_tag, auto vmm_tag, auto cs_tag) {
            constexpr bool kVx = decltype(vx_tag)::value;
            constexpr bool kVmm = decltype(vmm_tag)::value;
            constexpr uint32_t kCS = decltype(cs_tag)::value;
            const uint32_t pw =
                (comb_wps > 0u && comb_wps * kCS <= max_dyn_words) ? (comb_wps * kCS) : 0u;
            const size_t dsm = static_cast<size_t>(pw) * sizeof(SmemWord64);
            A5BatchInsertMultiAggKernel<kM, kVx, kVmm, kCS>
                <<<grid, kBlockThreads, dsm, stream>>>(
                    keys, kp, sp, aggs, d_batch_rows, d_parts, d_main, d_inline_rep, d_k0, d_k1,
                    slot_soa, pw, d_row_slots_or_null, d_part_ovf, d_str_ovf_or_null, batch_rows,
                    d_cancel_flag);
        };
        auto disp_cs = [&](auto vx_tag, auto vmm_tag) {
            if (comb_wps > 0u && comb_wps * 128u <= max_dyn_words) {
                go(vx_tag, vmm_tag, std::integral_constant<uint32_t, 128u>{});
            } else if (comb_wps > 0u && comb_wps * 64u <= max_dyn_words) {
                go(vx_tag, vmm_tag, std::integral_constant<uint32_t, 64u>{});
            } else {
                go(vx_tag, vmm_tag, std::integral_constant<uint32_t, 32u>{});
            }
        };
        if (has_vmm) {
            if (has_vx) disp_cs(std::true_type{}, std::true_type{});
            else disp_cs(std::false_type{}, std::true_type{});
        } else {
            if (has_vx) disp_cs(std::true_type{}, std::false_type{});
            else disp_cs(std::false_type{}, std::false_type{});
        }
    };
    if (key_mode == 1) dispatch_mode(std::integral_constant<int, 1>{});
    else if (key_mode == 2) dispatch_mode(std::integral_constant<int, 2>{});
    else if (key_mode == 3) dispatch_mode(std::integral_constant<int, 3>{});
    else dispatch_mode(std::integral_constant<int, 0>{});
    return !HipFail(hipGetLastError());
}

bool LaunchA5BatchCompactMultiAgg(hipStream_t stream, dim3 grid, int key_mode,
                                  const GaggAggSet &aggs, const A5BatchPartDesc *d_parts,
                                  const uint64_t *d_main, const uint32_t *d_inline_rep,
                                  const AggSoaSet &slot_soa, const uint32_t *d_part_ovf,
                                  uint32_t *d_slot_gid_or_null, uint32_t *d_rep_rows,
                                  const AggSoaSet &dst_soa, uint32_t *d_cursor) {
    auto go = [&](auto km_tag) {
        A5BatchCompactMultiAggKernel<decltype(km_tag)::value><<<grid, kBlockThreads, 0, stream>>>(
            aggs, d_parts, d_main, d_inline_rep, slot_soa, d_part_ovf, d_slot_gid_or_null,
            d_rep_rows, dst_soa, d_cursor);
    };
    if (key_mode == 1) go(std::integral_constant<int, 1>{});
    else if (key_mode == 2 || key_mode == 3) go(std::integral_constant<int, 2>{});
    else go(std::integral_constant<int, 0>{});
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
    if (num_groups > static_cast<uint64_t>(kAggCombMaxGroups)) {
        A4AggregateRowsHighNdvKernel<<<grid, kBlockThreads, 0, stream>>>(
            aggs, d_row_ids_or_null, d_row_slots, d_slot_gid, num_rows, soa);
    } else {
        A4AggregateRowsKernel<<<grid, kBlockThreads, 0, stream>>>(
            aggs, d_row_ids_or_null, d_row_slots, d_slot_gid, num_rows, num_groups, soa);
    }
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
