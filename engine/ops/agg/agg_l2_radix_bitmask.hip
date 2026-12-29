// SPDX-License-Identifier: Apache-2.0
// Host orchestration and C ABI entrypoint for Single-Pass L2-Radix Partitioned
// Grouped/Ungrouped Aggregation fused with 64-bit / 256-bit Per-Group Bitmask
// COUNT(DISTINCT) + L2-Radix Distinct / ShortStrKey128 / Inline-Filter Helpers.
// Hardware-agnostic sizing via DeviceContext::Profile().l2_cache_bytes and live
// MemoryArbitrator headroom clamping.

#include "ops/agg/agg_l2_radix_kernels.hpp"
#include "runtime/cancellation.hpp"

#include <memory>
#include <vector>

namespace tenzza::agg {

namespace {

// Returns live VRAM headroom allowed before allocation, strictly intersected with
// both MemoryArbitrator live headroom and the caller's ScratchBudgetTracker.
inline uint64_t QueryL2RadixLiveHeadroomBytes(int32_t device_id,
                                              const ScratchBudgetTracker &tracker) {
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
}

} // namespace

// ---------------------------------------------------------------------------
// Cross-TU L2-Radix ShortStrKey128, Inline-Filter & Per-Partition Distinct API
// ---------------------------------------------------------------------------

bool LaunchL2ShortStrHist(hipStream_t stream, uint32_t blocks, const GaggKeySet &keys,
                          const uint64_t *global_filter, const uint32_t *d_active_rows, uint64_t n,
                          uint32_t num_parts, uint32_t *d_hist, uint32_t *d_str_ovf) {
    InlineKeyPackPlan kp{};
    L2DistPartKernel<false><<<blocks, kBlockThreads, 0, stream>>>(
        keys, kp, 3, global_filter, d_active_rows, n, num_parts, d_hist, nullptr, nullptr, nullptr, d_str_ovf);
    return !HipFail(hipGetLastError());
}

bool LaunchL2ShortStrScatter(hipStream_t stream, uint32_t blocks, const GaggKeySet &keys,
                             const uint64_t *global_filter, const uint32_t *d_active_rows, uint64_t n,
                             uint32_t num_parts, uint32_t *d_boff, uint64_t *d_part_k0, uint64_t *d_part_k1,
                             uint32_t *d_part_rows, uint32_t *d_str_ovf) {
    InlineKeyPackPlan kp{};
    L2DistPartKernel<true><<<blocks, kBlockThreads, 0, stream>>>(
        keys, kp, 3, global_filter, d_active_rows, n, num_parts, d_boff, d_part_k0, d_part_k1, d_part_rows, d_str_ovf);
    return !HipFail(hipGetLastError());
}

int32_t CompactL2InlineFilteredRows(hipStream_t stream, const GaggResolvedContext &ctx,
                                    ScratchBudgetTracker &tracker, DeviceBuf &d_filtered_rows_out,
                                    uint64_t &filtered_count_out) {
    filtered_count_out = 0ULL;
    if (!ctx.has_inline_filter || ctx.d_inline_exprs == nullptr || ctx.active_row_count == 0ULL) return TENZZA_AGG_OK;
    const uint64_t n = ctx.active_row_count;
    const uint32_t blocks = std::min<uint32_t>(kBmMaxHistBlocks, std::max<uint32_t>(1u, GridBlocksFor(n)));
    size_t stb = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, stb, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), static_cast<size_t>(blocks) + 1u, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_cnt, d_off, d_tmp, d_ovf;
    if (!d_cnt.Alloc((static_cast<size_t>(blocks) + 1u) * sizeof(uint32_t), &tracker) ||
        !d_off.Alloc((static_cast<size_t>(blocks) + 1u) * sizeof(uint32_t), &tracker) ||
        !d_tmp.Alloc(std::max<size_t>(kScratchAlign, stb), &tracker) ||
        !d_ovf.Alloc(sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_cnt.As<uint32_t>() + blocks, 0, sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_ovf.ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    L2InlineFilterKernel<false><<<blocks, kBlockThreads, 0, stream>>>(
        ctx.d_inline_exprs, ctx.aggs.global_filter, ctx.d_active_rows, n, d_cnt.As<uint32_t>(), nullptr, d_ovf.As<uint32_t>());
    size_t ex_tb = d_tmp.bytes;
    uint32_t h_tot = 0u, h_ovf = 0u;
    if (HipFail(hipGetLastError()) ||
        HipFail(tenzza::runtime::prim::ExclusiveSum(
            d_tmp.ptr, ex_tb, d_cnt.As<uint32_t>(), d_off.As<uint32_t>(), static_cast<size_t>(blocks) + 1u, stream)) ||
        HipFail(hipMemcpyAsync(&h_tot, d_off.As<uint32_t>() + blocks, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        HipFail(hipMemcpyAsync(&h_ovf, d_ovf.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
        !SyncStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (h_ovf != 0u) { PropagateExternalOverflow(stream, ctx); return TENZZA_AGG_ERR_OVERFLOW; }
    filtered_count_out = static_cast<uint64_t>(h_tot);
    if (h_tot == 0u) return TENZZA_AGG_OK;
    if (!d_filtered_rows_out.Alloc(static_cast<size_t>(h_tot) * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    L2InlineFilterKernel<true><<<blocks, kBlockThreads, 0, stream>>>(
        ctx.d_inline_exprs, ctx.aggs.global_filter, ctx.d_active_rows, n, d_off.As<uint32_t>(),
        d_filtered_rows_out.As<uint32_t>(), d_ovf.As<uint32_t>());
    return (HipFail(hipGetLastError()) || !SyncStream(stream)) ? TENZZA_AGG_ERR_KERNEL_LAUNCH : TENZZA_AGG_OK;
}

int32_t TryRunL2RadixDistinctGroupBy(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                                     TenzzaAggResultDesc *result, int32_t device_id,
                                     ScratchBudgetTracker &tracker, uint64_t est_ndv_hint,
                                     bool &handled_out) {
    handled_out = false;
    if (ctx.active_row_count == 0ULL || !ctx.has_any_distinct || ctx.keys.num_keys == 0u ||
        ctx.has_inline_key_expr || ctx.has_inline_agg_expr || result->capacity_groups == 0ULL) {
        return TENZZA_AGG_OK;
    }
    const auto &prof = tenzza::runtime::GetDeviceContext(device_id).Profile();
    const uint64_t l2_target = std::max<uint64_t>(prof.l2_cache_bytes / 2ULL, 1ULL << 20);

    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 8192u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    DeviceBuf d_inline_filtered;
    StreamSyncGuard outer_guard;
    outer_guard.Arm(stream);
    uint64_t n = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    const uint64_t *eff_gfilter = ctx.aggs.global_filter;
    if (ctx.has_inline_filter) {
        uint64_t fcnt = 0ULL;
        const int32_t frc = CompactL2InlineFilteredRows(stream, ctx, tracker, d_inline_filtered, fcnt);
        if (frc != TENZZA_AGG_OK) return frc;
        if (fcnt == 0ULL) {
            handled_out = true;
            const int32_t ev = (plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                                   ? TENZZA_AGG_VARIANT_L2_RADIX
                                   : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
            return FinalizeEmptyResult(stream, ctx, ev, result);
        }
        n = fcnt;
        d_act_rows = d_inline_filtered.As<uint32_t>();
        eff_gfilter = nullptr;
    }

    const InlineKeyPackPlan kp = BuildInlineKeyPackPlan(ctx.keys);
    int key_mode = (kp.mode == 1u) ? 1 : ((kp.mode == 2u) ? 2
                   : ((ctx.keys.num_keys == 1u && ctx.keys.cols[0].dtype == TENZZA_DTYPE_VARCHAR) ? 3 : 0));
    const uint64_t est_ndv = std::min<uint64_t>(
        n, est_ndv_hint > 0ULL ? est_ndv_hint : (plan->ndv_hint > 0ULL ? plan->ndv_hint : 262144ULL));

    uint32_t num_parts = kBmMinParts;
    if (plan->partition_bits >= 4u && plan->partition_bits <= 9u) {
        num_parts = 1u << plan->partition_bits;
    } else {
        while (num_parts < kBmMaxParts) {
            const uint64_t p_ndv = std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts);
            const uint64_t p_rows = std::max<uint64_t>(256ULL, (n + num_parts - 1ULL) / num_parts);
            if (NextPow2(p_ndv * 2ULL) * 12ULL <= l2_target && p_rows * 16ULL <= l2_target * 4ULL) break;
            num_parts <<= 1u;
        }
    }

    const uint32_t hist_blocks = std::min<uint32_t>(
        kBmMaxHistBlocks, std::min<uint32_t>(std::max<uint32_t>(1u, prof.multiprocessor_count) * 8u,
                                             std::max<uint32_t>(1u, GridBlocksFor(n))));
    const size_t hist_len = static_cast<size_t>(num_parts) * static_cast<size_t>(hist_blocks);
    size_t scan_tmp = 0u;
    if (HipFail(tenzza::runtime::prim::ExclusiveSum(
            nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
            static_cast<uint32_t *>(nullptr), hist_len + 1u, nullptr))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    DeviceBuf d_hist, d_boff, d_scan_tmp, d_part_off, d_str_ovf;
    StreamSyncGuard hist_guard;
    if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
        !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
        !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker) ||
        !d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker) ||
        !d_str_ovf.Alloc(sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_OK;
    }
    hist_guard.Arm(stream);

    std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
    uint32_t total_passing = 0u;
    for (int retry = 0; retry < 2; ++retry) {
        if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_str_ovf.ptr, 0, sizeof(uint32_t), stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        L2DistPartKernel<false><<<hist_blocks, kBlockThreads, 0, stream>>>(
            ctx.keys, kp, key_mode, eff_gfilter, d_act_rows, n, num_parts, d_hist.As<uint32_t>(),
            nullptr, nullptr, nullptr, d_str_ovf.As<uint32_t>());
        size_t st = d_scan_tmp.bytes;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::ExclusiveSum(
                d_scan_tmp.ptr, st, d_hist.As<uint32_t>(), d_boff.As<uint32_t>(), hist_len + 1u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        BmExtractPartOffKernel<<<(num_parts + 256u) / 256u, 256u, 0, stream>>>(
            d_boff.As<uint32_t>(), num_parts, hist_blocks, d_part_off.As<uint32_t>());
        uint32_t h_ovf = 0u;
        const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&h_ovf, d_str_ovf.ptr, sizeof(uint32_t), hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (h_ovf != 0u && key_mode == 3) { key_mode = 0; continue; }
        std::memcpy(h_part_off.data(), sc.h_meta(), poff_bytes);
        total_passing = h_part_off[num_parts];
        break;
    }
    if (total_passing == 0u) {
        handled_out = true;
        const int32_t ev = (plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                               ? TENZZA_AGG_VARIANT_L2_RADIX : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
        return FinalizeEmptyResult(stream, ctx, ev, result);
    }

    d_hist.Reset(); d_scan_tmp.Reset();
    const uint64_t out_cap_est =
        std::min<uint64_t>(static_cast<uint64_t>(total_passing), result->capacity_groups);
    const size_t part_rows_bytes = static_cast<size_t>(total_passing) * sizeof(uint32_t);
    const size_t out_rep_bytes = static_cast<size_t>(out_cap_est) * sizeof(uint32_t);
    const size_t out_soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_cap_est, false, false);
    const uint64_t live_scatter_cap = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
    const uint64_t need_base_bytes = static_cast<uint64_t>(part_rows_bytes) +
                                     static_cast<uint64_t>(out_rep_bytes) +
                                     static_cast<uint64_t>(out_soa_bytes);
    if (need_base_bytes > live_scatter_cap) return TENZZA_AGG_OK;
    DeviceBuf d_part_rows;
    StreamSyncGuard scatter_guard;
    if (!d_part_rows.Alloc(part_rows_bytes, &tracker)) return TENZZA_AGG_OK;
    scatter_guard.Arm(stream);
    L2DistPartKernel<true><<<hist_blocks, kBlockThreads, 0, stream>>>(
        ctx.keys, kp, key_mode, eff_gfilter, d_act_rows, n, num_parts, d_boff.As<uint32_t>(),
        nullptr, nullptr, d_part_rows.As<uint32_t>(), d_str_ovf.As<uint32_t>());
    if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    scatter_guard.Disarm();
    hist_guard.Disarm();
    d_boff.Reset(); d_str_ovf.Reset(); d_inline_filtered.Reset();

    const uint64_t out_cap = std::min<uint64_t>(static_cast<uint64_t>(total_passing), result->capacity_groups);
    DeviceBuf d_rep_rows, d_soa_buf;
    if (!d_rep_rows.Alloc(static_cast<size_t>(out_cap) * sizeof(uint32_t), &tracker) ||
        !d_soa_buf.Alloc(EstimateAggSoaBytes(ctx.aggs, out_cap, false, false), &tracker)) {
        return TENZZA_AGG_OK;
    }
    BumpAlloc soa_ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet dst_soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_cap, soa_ba, stream, dst_soa, false, false)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    uint32_t max_part_rows = 0u;
    for (uint32_t p = 0u; p < num_parts; ++p) max_part_rows = std::max(max_part_rows, h_part_off[p + 1u] - h_part_off[p]);
    if (max_part_rows == 0u) return TENZZA_AGG_OK;

    // Batched multi-partition L2 processing: eliminates up to 512 serial SyncStream loops by
    // launching 1 grid of cur_b partitions (insert + compact in 1 sync) and batching
    // ComputeCountDistinctForGroups across the whole wave.
    const uint32_t sm_cnt = std::max<uint32_t>(1u, prof.multiprocessor_count);
    const uint64_t live_ht_headroom = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
    const uint64_t est_p_ndv = std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts);
    uint64_t part_ht_cap = NextPow2(std::max<uint64_t>(256ULL, est_p_ndv * 2ULL));
    const uint64_t max_p_cap_all =
        NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(max_part_rows) * 2ULL));
    part_ht_cap = std::min<uint64_t>(part_ht_cap, max_p_cap_all);
    if (live_ht_headroom < std::numeric_limits<uint64_t>::max()) {
        const uint64_t ht_budget = std::max<uint64_t>(256ULL * 12ULL, live_ht_headroom / 2ULL);
        while (part_ht_cap > 256ULL && part_ht_cap > ht_budget / 12ULL) {
            part_ht_cap >>= 1u;
        }
    }
    const uint64_t max_batch_ht_bytes = std::min<uint64_t>(
        std::max<uint64_t>(l2_target * 2ULL, 16ULL << 20),
        std::max<uint64_t>(256ULL * 12ULL, live_ht_headroom / 2ULL));
    const uint32_t target_batch_rows = std::max<uint32_t>(
        max_part_rows,
        static_cast<uint32_t>(std::min<uint64_t>(4194304ULL, std::max<uint64_t>(262144ULL, total_passing / 8u))));

    DeviceBuf d_p_row_slots, d_p_row_gids, d_p_rep, d_p_ctrl, d_p_entries, d_p_slot_gid;
    StreamSyncGuard part_guard;
    part_guard.Arm(stream);
    if (!d_p_ctrl.Alloc(2u * sizeof(uint32_t), &tracker)) return TENZZA_AGG_OK;

    uint32_t global_groups = 0u;
    GaggAggSet part_aggs = ctx.aggs;
    part_aggs.global_filter = nullptr;
    const bool has_non_dist = HasAnyNonDistinctAgg(part_aggs);

    for (uint32_t p_base = 0u; p_base < num_parts;) {
        if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
        while (p_base < num_parts && h_part_off[p_base + 1u] == h_part_off[p_base]) ++p_base;
        if (p_base >= num_parts) break;
        // Pick a wave [p_base .. p_base + cur_b - 1] whose total HT fits inside L2 target
        // and whose combined row slice stays within target_batch_rows.
        uint32_t max_b_for_ht = static_cast<uint32_t>(
            std::max<uint64_t>(1ULL, max_batch_ht_bytes / std::max<uint64_t>(1ULL, part_ht_cap * 12ULL)));
        max_b_for_ht = std::min<uint32_t>(max_b_for_ht, std::min<uint32_t>(32u, num_parts - p_base));
        uint32_t cur_b = 0u;
        uint32_t batch_rows = 0u;
        uint32_t batch_max_p_rows = 0u;
        while (cur_b < max_b_for_ht) {
            const uint32_t p = p_base + cur_b;
            const uint32_t p_cnt = h_part_off[p + 1u] - h_part_off[p];
            if (cur_b > 0u && batch_rows + p_cnt > target_batch_rows) break;
            batch_rows += p_cnt;
            if (p_cnt > batch_max_p_rows) batch_max_p_rows = p_cnt;
            ++cur_b;
        }
        if (cur_b == 0u) cur_b = 1u;
        if (batch_rows == 0u) {
            p_base += cur_b;
            continue;
        }

        const uint32_t batch_row_base = h_part_off[p_base];
        size_t row_buf_bytes = 0u;
        size_t row_buf_total = 0u;
        if (!CheckedMul(static_cast<size_t>(batch_rows), sizeof(uint32_t), row_buf_bytes) ||
            !CheckedMul(row_buf_bytes, static_cast<size_t>(3u), row_buf_total)) {
            return TENZZA_AGG_OK;
        }
        if (d_p_row_slots.bytes < row_buf_bytes) {
            if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            d_p_row_slots.Reset();
            d_p_row_gids.Reset();
            d_p_rep.Reset();
            const uint64_t row_headroom = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
            if (static_cast<uint64_t>(row_buf_total) > row_headroom ||
                !d_p_row_slots.Alloc(row_buf_bytes, &tracker) ||
                !d_p_row_gids.Alloc(row_buf_bytes, &tracker) ||
                !d_p_rep.Alloc(row_buf_bytes, &tracker)) {
                return TENZZA_AGG_OK;
            }
        }

        uint64_t max_p_cap =
            NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(batch_max_p_rows) * 2ULL));
        uint64_t cur_ht_cap = std::min<uint64_t>(max_p_cap, std::max<uint64_t>(256ULL, part_ht_cap));
        uint32_t batch_ng = 0u;
        bool batch_ok = false;

        for (uint32_t attempt = 0u; attempt < 16u; ++attempt) {
            size_t total_slots_b = 0u;
            size_t need_entries = 0u;
            size_t need_sgid = 0u;
            if (!CheckedMul(static_cast<size_t>(cur_b), static_cast<size_t>(cur_ht_cap), total_slots_b) ||
                !CheckedMul(total_slots_b, sizeof(uint64_t), need_entries) ||
                !CheckedMul(total_slots_b, sizeof(uint32_t), need_sgid)) {
                return TENZZA_AGG_OK;
            }
            if (d_p_entries.bytes < need_entries || d_p_slot_gid.bytes < need_sgid) {
                if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                d_p_entries.Reset();
                d_p_slot_gid.Reset();
                const uint64_t batch_headroom = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
                const bool fits_batch =
                    (static_cast<uint64_t>(need_entries) + static_cast<uint64_t>(need_sgid) <=
                     batch_headroom);
                if (!fits_batch ||
                    !d_p_entries.Alloc(need_entries, &tracker) ||
                    !d_p_slot_gid.Alloc(need_sgid, &tracker)) {
                    d_p_entries.Reset();
                    d_p_slot_gid.Reset();
                    if (cur_b > 1u) {
                        // Retry from the same p_base with a smaller single-partition batch.
                        cur_b = 1u;
                        batch_rows = h_part_off[p_base + 1u] - batch_row_base;
                        batch_max_p_rows = batch_rows;
                        max_p_cap = NextPow2(
                            std::max<uint64_t>(256ULL, static_cast<uint64_t>(batch_max_p_rows) * 2ULL));
                        cur_ht_cap = std::min<uint64_t>(cur_ht_cap, max_p_cap);
                        size_t single_e = 0u;
                        size_t single_s = 0u;
                        const uint64_t single_headroom =
                            QueryL2RadixLiveHeadroomBytes(device_id, tracker);
                        if (!CheckedMul(static_cast<size_t>(cur_ht_cap), sizeof(uint64_t), single_e) ||
                            !CheckedMul(static_cast<size_t>(cur_ht_cap), sizeof(uint32_t), single_s) ||
                            static_cast<uint64_t>(single_e) + static_cast<uint64_t>(single_s) >
                                single_headroom ||
                            !d_p_entries.Alloc(single_e, &tracker) ||
                            !d_p_slot_gid.Alloc(single_s, &tracker)) {
                            return TENZZA_AGG_OK;
                        }
                    } else {
                        return TENZZA_AGG_OK;
                    }
                }
            }
            const size_t cur_e_bytes =
                static_cast<size_t>(cur_b) * static_cast<size_t>(cur_ht_cap) * sizeof(uint64_t);
            if (HipFail(hipMemsetAsync(d_p_entries.ptr, 0xFF, cur_e_bytes, stream)) ||
                HipFail(hipMemsetAsync(d_p_ctrl.ptr, 0, 2u * sizeof(uint32_t), stream))) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            const uint32_t iblocks = std::max<uint32_t>(
                1u, std::min<uint32_t>((sm_cnt * 4u + cur_b - 1u) / cur_b,
                                       std::max<uint32_t>(1u, GridBlocksFor(batch_max_p_rows))));
            const uint32_t cblocks = std::max<uint32_t>(
                1u, std::min<uint32_t>((sm_cnt * 4u + cur_b - 1u) / cur_b,
                                       std::max<uint32_t>(1u, GridBlocksFor(cur_ht_cap))));
            L2DistBatchPartInsertKernel<<<dim3(iblocks, cur_b, 1u), kBlockThreads, 0, stream>>>(
                ctx.keys, kp, key_mode, d_part_rows.As<uint32_t>(), d_part_off.As<uint32_t>(),
                p_base, batch_row_base, cur_ht_cap, d_p_entries.As<uint64_t>(),
                d_p_row_slots.As<uint32_t>(), d_p_ctrl.As<uint32_t>());
            L2DistBatchCompactSlotsKernel<<<dim3(cblocks, cur_b, 1u), kBlockThreads, 0, stream>>>(
                d_p_entries.As<uint64_t>(), cur_ht_cap, batch_rows, d_p_ctrl.As<uint32_t>(),
                d_p_slot_gid.As<uint32_t>(), d_p_rep.As<uint32_t>(),
                d_p_ctrl.As<uint32_t>() + 1u);
            uint32_t h_ctrl[2] = {0u, 0u};
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(sc.h_meta(), d_p_ctrl.ptr, sizeof(h_ctrl),
                                       hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) {
                return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            std::memcpy(h_ctrl, sc.h_meta(), sizeof(h_ctrl));
            if (h_ctrl[0] == 0u) {
                batch_ng = h_ctrl[1];
                if (cur_ht_cap > part_ht_cap) part_ht_cap = cur_ht_cap;
                batch_ok = true;
                break;
            }
            if (cur_ht_cap >= max_p_cap) break;
            cur_ht_cap = std::min<uint64_t>(max_p_cap, cur_ht_cap << 1u);
        }
        if (!batch_ok) return TENZZA_AGG_OK;
        if (batch_ng == 0u) {
            p_base += cur_b;
            continue;
        }
        if (static_cast<uint64_t>(global_groups) + static_cast<uint64_t>(batch_ng) > out_cap) {
            result->out_num_groups =
                static_cast<uint64_t>(global_groups) + static_cast<uint64_t>(batch_ng);
            handled_out = true;
            return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }

        const uint32_t mblocks = std::max<uint32_t>(
            1u, std::min<uint32_t>((sm_cnt * 4u + cur_b - 1u) / cur_b,
                                   std::max<uint32_t>(1u, GridBlocksFor(batch_max_p_rows))));
        L2DistBatchMapRowGidsKernel<<<dim3(mblocks, cur_b, 1u), kBlockThreads, 0, stream>>>(
            d_part_off.As<uint32_t>(), p_base, batch_row_base, cur_ht_cap,
            d_p_row_slots.As<uint32_t>(), d_p_slot_gid.As<uint32_t>(), d_p_row_gids.As<uint32_t>());
        L2CopyRepSliceKernel<<<std::max<uint32_t>(1u, GridBlocksFor(batch_ng)), kBlockThreads, 0,
                               stream>>>(
            d_p_rep.As<uint32_t>(), batch_ng, d_rep_rows.As<uint32_t>(), global_groups);
        if (has_non_dist) {
            const uint32_t bgrid = std::max<uint32_t>(1u, GridBlocksFor(batch_rows));
            L2DistAccumNonDistinctKernel<<<bgrid, kBlockThreads, 0, stream>>>(
                part_aggs, d_part_rows.As<uint32_t>(), batch_row_base,
                d_p_row_gids.As<uint32_t>(), batch_rows, dst_soa, global_groups);
            if (ctx.has_any_var) {
                L2DistVarPass2Kernel<<<bgrid, kBlockThreads, 0, stream>>>(
                    part_aggs, d_part_rows.As<uint32_t>(), batch_row_base,
                    d_p_row_gids.As<uint32_t>(), batch_rows, dst_soa, global_groups);
            }
        }
        if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        for (uint32_t a = 0u; a < part_aggs.num_aggs; ++a) {
            if (part_aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), part_aggs.aggs[a], nullptr,
                d_part_rows.As<uint32_t>() + batch_row_base, d_p_row_gids.As<uint32_t>(),
                batch_rows, batch_ng, dst_soa.ptrs[a].u64_a + global_groups, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
        }
        global_groups += batch_ng;
        p_base += cur_b;
    }

    if (!SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    d_p_entries.Reset(); d_p_slot_gid.Reset(); d_p_row_slots.Reset();
    d_p_row_gids.Reset(); d_p_rep.Reset(); d_p_ctrl.Reset(); d_part_off.Reset(); d_part_rows.Reset();
    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, global_groups,
                                                d_rep_rows.As<uint32_t>(), dst_soa, nullptr, false, result, tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    result->out_num_groups = global_groups;
    result->executed_variant = (plan->variant_hint == TENZZA_AGG_VARIANT_L2_RADIX)
                                   ? TENZZA_AGG_VARIANT_L2_RADIX : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
    result->spill_triggered = 0u;
    result->partitions_processed = num_parts;
    part_guard.Disarm();
    outer_guard.Disarm();
    handled_out = true;
    return TENZZA_AGG_OK;
}

} // namespace tenzza::agg

// ============================================================================
// Public C ABI: Single-Pass L2-Radix + 64b/256b Bitmask Distinct Aggregation
// ============================================================================

extern "C" int32_t tenzza_agg_l2_radix_bitmask_eval(const TenzzaTableDesc *table,
                                                    const TenzzaAggPlanDesc *plan,
                                                    const TenzzaBitmaskDistinctHint *hints,
                                                    uint32_t num_hints,
                                                    TenzzaAggResultDesc *result_inout,
                                                    int32_t device_id) {
    using namespace tenzza::agg;

    if (!table || !plan || !result_inout) return TENZZA_AGG_ERR_INVALID_ARG;
    if (num_hints > 0u && !hints) return TENZZA_AGG_ERR_INVALID_ARG;
    if (num_hints == 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
    if (plan->num_aggs == 0u || plan->num_aggs > TENZZA_AGG_MAX_AGGS || !plan->aggs ||
        !result_inout->out_agg_cols || plan->num_keys > TENZZA_AGG_MAX_KEYS ||
        (plan->num_keys > 0u && !plan->keys) || (table->num_cols > 0u && !table->cols)) {
        return TENZZA_AGG_ERR_INVALID_ARG;
    }
    if (plan->has_limit != 0u || table->row_count > static_cast<uint64_t>(UINT32_MAX - 1u)) {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }
    if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
    const int32_t vrc = ValidateDevice(device_id);
    if (vrc != TENZZA_AGG_OK) return vrc;

    int32_t agg_hint_map[TENZZA_AGG_MAX_AGGS];
    for (uint32_t a = 0u; a < TENZZA_AGG_MAX_AGGS; ++a) agg_hint_map[a] = -1;
    uint32_t total_bm_words = 0u;
    for (uint32_t i = 0u; i < num_hints; ++i) {
        const TenzzaBitmaskDistinctHint &h = hints[i];
        if (h.agg_index >= plan->num_aggs || agg_hint_map[h.agg_index] >= 0) return TENZZA_AGG_ERR_INVALID_ARG;
        if (h.stats_verified == 0u || plan->aggs[h.agg_index].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT ||
            (h.max_span != 64u && h.max_span != 256u)) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (h.is_signed != 0u) {
            if (h.max_val < h.min_val ||
                (static_cast<uint64_t>(h.max_val) - static_cast<uint64_t>(h.min_val)) >= static_cast<uint64_t>(h.max_span)) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
        } else {
            const uint64_t umin = static_cast<uint64_t>(h.min_val), umax = static_cast<uint64_t>(h.max_val);
            if (umax < umin || (umax - umin) >= static_cast<uint64_t>(h.max_span)) return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        agg_hint_map[h.agg_index] = static_cast<int32_t>(i);
        total_bm_words += (h.max_span == 64u) ? 1u : 4u;
    }
    if (total_bm_words == 0u || total_bm_words > kBmMaxWordsPerGroup) return TENZZA_AGG_ERR_UNSUPPORTED;

    BmPlanDev hplan{};
    hplan.num_keys = plan->num_keys;
    hplan.num_aggs = plan->num_aggs;
    hplan.total_bm_words = total_bm_words;
    hplan.global_filter = plan->d_global_filter_bitmask_or_null;

    struct BmInlineExprStage {
        TenzzaExprProgramDesc prog{};
        tenzza::expr::ExprProgramMeta meta{};
        std::vector<tenzza::expr::ExprDeviceCol> inputs;
    };
    std::vector<std::shared_ptr<void>> pins;
    std::vector<BmInlineExprStage> h_inline_exprs;
    int32_t key_expr_idx[2] = {-1, -1};
    int32_t std_expr_idx[TENZZA_AGG_MAX_AGGS], hint_expr_idx[TENZZA_AGG_MAX_AGGS];
    for (uint32_t i = 0u; i < TENZZA_AGG_MAX_AGGS; ++i) { std_expr_idx[i] = -1; hint_expr_idx[i] = -1; }

    auto resolve_scalar = [&](uint8_t is_expr, const TenzzaExprProgramDesc *prog, uint32_t col_idx,
                              bool distinct_only, tenzza::expr::CompressedFixedColDev &col_out,
                              uint8_t &dtype_out, int32_t &expr_idx_out) -> int32_t {
        if (is_expr != 0u) {
            if (!prog) return TENZZA_AGG_ERR_INVALID_ARG;
            if (prog->collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            if (prog->num_instructions == 0u ||
                prog->num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
                return TENZZA_AGG_ERR_INVALID_ARG;
            }
            if (distinct_only ? !IsBmDistinctInputDType(prog->output_dtype) : !IsBmFixedScalarDType(prog->output_dtype)) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            // Densely remap referenced TENZZA_EOP_COLUMN indices so wide tables (>32 cols
            // or tables containing unreferenced VARCHAR columns) stay inline-evaluable.
            TenzzaExprProgramDesc remapped = *prog;
            uint32_t used_orig[tenzza::expr::inlined::kInlineMaxInputs]{};
            TenzzaColumnView used_views[tenzza::expr::inlined::kInlineMaxInputs]{};
            uint32_t num_used = 0u;
            const uint32_t max_col =
                (prog->num_inputs > 0u) ? static_cast<uint32_t>(prog->num_inputs) : table->num_cols;
            for (uint16_t pc = 0u; pc < remapped.num_instructions; ++pc) {
                TenzzaExprInstr &ins = remapped.instructions[pc];
                if (ins.opcode != TENZZA_EOP_COLUMN) continue;
                const uint32_t orig_c = ins.src0_reg;
                if (orig_c >= max_col || orig_c >= table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
                uint32_t dense = num_used;
                for (uint32_t s = 0u; s < num_used; ++s) {
                    if (used_orig[s] == orig_c) { dense = s; break; }
                }
                if (dense == num_used) {
                    if (num_used >= tenzza::expr::inlined::kInlineMaxInputs) {
                        return TENZZA_AGG_ERR_UNSUPPORTED;
                    }
                    if (table->cols[orig_c].d_indexed_row_ids != nullptr) {
                        return TENZZA_AGG_ERR_UNSUPPORTED;
                    }
                    used_orig[num_used] = orig_c;
                    used_views[num_used] = table->cols[orig_c];
                    ++num_used;
                }
                ins.src0_reg = static_cast<uint8_t>(dense);
            }
            remapped.num_inputs = static_cast<uint8_t>(num_used);

            BmInlineExprStage stage{};
            stage.prog = remapped;
            if (!tenzza::expr::inlined::CanInlineEvalFixedProgram(
                    &stage.prog, (num_used > 0u) ? used_views : nullptr, num_used,
                    table->row_count, stage.meta)) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            stage.inputs.resize(num_used);
            for (uint32_t c = 0u; c < num_used; ++c) {
                const int32_t rrc = tenzza::expr::ResolveDeviceCol(
                    used_views[c], table->row_count, device_id, pins, stage.inputs[c]);
                if (rrc != TENZZA_EXPR_OK) return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            dtype_out = stage.prog.output_dtype;
            expr_idx_out = static_cast<int32_t>(h_inline_exprs.size());
            h_inline_exprs.push_back(std::move(stage));
            return TENZZA_AGG_OK;
        }
        if (col_idx >= table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
        const TenzzaColumnView &cv = table->cols[col_idx];
        if (cv.d_indexed_row_ids != nullptr) return TENZZA_AGG_ERR_UNSUPPORTED;
        if (distinct_only ? !IsBmDistinctInputDType(cv.dtype) : !IsBmFixedScalarDType(cv.dtype)) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        bool used_comp = false;
        if (tenzza::expr::ResolveCompressedOrFlatCol(cv, table->row_count, device_id, pins, col_out, used_comp) != TENZZA_EXPR_OK) {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
        dtype_out = static_cast<uint8_t>(cv.dtype);
        expr_idx_out = -1;
        return TENZZA_AGG_OK;
    };

    GaggResolvedContext str_ctx;
    std::vector<GaggFlexVarcharRef> h_flex;
    std::vector<const tenzza::storage::internal::GpuVarcharNativeCompCol *> h_vnative;
    std::vector<uint8_t> h_need_ephem;
    DeviceBuf d_flex_buf;

    if (plan->num_keys == 0u) {
        hplan.key_mode = 0;
    } else if (plan->num_keys <= 2u) {
        bool all_fixed = true;
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            const TenzzaAggKeySpec &ks = plan->keys[k];
            if (ks.collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
            if (ks.is_expr == 0u) {
                if (ks.col_idx >= table->num_cols) return TENZZA_AGG_ERR_INVALID_ARG;
                if (!IsBmFixedScalarDType(table->cols[ks.col_idx].dtype)) all_fixed = false;
            }
        }
        if (all_fixed) {
            hplan.key_mode = (plan->num_keys == 1u) ? 1 : 2;
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                const TenzzaAggKeySpec &ks = plan->keys[k];
                const int32_t krc = resolve_scalar(ks.is_expr, ks.expr_program_or_null, ks.col_idx, false,
                                                   hplan.fkeys[k].col, hplan.fkeys[k].dtype, key_expr_idx[k]);
                if (krc != TENZZA_AGG_OK) return krc;
                if (hplan.fkeys[k].dtype == TENZZA_DTYPE_F32 || hplan.fkeys[k].dtype == TENZZA_DTYPE_F64) {
                    return TENZZA_AGG_ERR_UNSUPPORTED;
                }
                hplan.fkeys[k].has_expr = (key_expr_idx[k] >= 0) ? 1u : 0u;
                if (result_inout->out_key_cols != nullptr &&
                    result_inout->out_key_cols[k].dtype != static_cast<int32_t>(hplan.fkeys[k].dtype)) {
                    return TENZZA_AGG_ERR_INVALID_ARG;
                }
            }
        } else if (plan->num_keys == 1u && plan->keys[0].is_expr == 0u &&
                   table->cols[plan->keys[0].col_idx].dtype == TENZZA_DTYPE_VARCHAR) {
            hplan.key_mode = 3;
            int32_t flex_idx = -1;
            const int32_t rrc = ResolveInputColumn(
                table->cols[plan->keys[0].col_idx], table->row_count, device_id, str_ctx, h_flex,
                h_vnative, h_need_ephem, false, flex_idx, hplan.str_key_col, nullptr);
            if (rrc != TENZZA_AGG_OK) return rrc;
            if (result_inout->out_key_cols != nullptr &&
                result_inout->out_key_cols[0].dtype != TENZZA_DTYPE_VARCHAR) return TENZZA_AGG_ERR_INVALID_ARG;
        } else {
            return TENZZA_AGG_ERR_UNSUPPORTED;
        }
    } else {
        return TENZZA_AGG_ERR_UNSUPPORTED;
    }

    uint16_t cur_bm_woff = 0u;
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        const TenzzaAggSpec &as = plan->aggs[a];
        if (as.collation_is_non_binary != 0u) return TENZZA_AGG_ERR_NON_BINARY_COLLATION;
        if (as.val_transform != TENZZA_AGG_VAL_IDENTITY) return TENZZA_AGG_ERR_UNSUPPORTED;
        const int32_t odt = result_inout->out_agg_cols[a].dtype;

        if (as.agg_op == TENZZA_AGG_OP_COUNT_DISTINCT) {
            const int32_t hi = agg_hint_map[a];
            if (hi < 0) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (odt != TENZZA_DTYPE_I64 && odt != TENZZA_DTYPE_U64) return TENZZA_AGG_ERR_INVALID_ARG;
            const TenzzaBitmaskDistinctHint &h = hints[hi];
            BmDistinctHintDev hd{};
            hd.min_val = h.min_val; hd.max_val = h.max_val; hd.agg_index = a;
            hd.max_span = h.max_span; hd.word_offset = cur_bm_woff;
            cur_bm_woff += (h.max_span == 64u) ? 1u : 4u;
            hd.is_signed = h.is_signed;
            hd.has_filter = as.has_filter_mask ? 1u : 0u;
            hd.filter_bits = as.d_filter_bitmask_or_null;
            uint8_t dummy_dt = 0u;
            const int32_t drc = resolve_scalar(as.has_expr_input, as.expr_input_or_null, as.value_col_idx, true,
                                               hd.col, dummy_dt, hint_expr_idx[hplan.num_hints]);
            if (drc != TENZZA_AGG_OK) return drc;
            hd.has_expr = (hint_expr_idx[hplan.num_hints] >= 0) ? 1u : 0u;
            hplan.hints[hplan.num_hints++] = hd;
            continue;
        }
        if (as.agg_op < TENZZA_AGG_OP_COUNT_STAR || as.agg_op > TENZZA_AGG_OP_MAX) return TENZZA_AGG_ERR_UNSUPPORTED;

        BmStdAggDev sa{};
        sa.agg_op = as.agg_op; sa.agg_index = a; sa.out_dtype = static_cast<uint8_t>(odt);
        sa.has_filter = as.has_filter_mask ? 1u : 0u; sa.filter_bits = as.d_filter_bitmask_or_null;
        if (as.agg_op != TENZZA_AGG_OP_COUNT_STAR) {
            const int32_t arc = resolve_scalar(as.has_expr_input, as.expr_input_or_null, as.value_col_idx, false,
                                               sa.col, sa.in_dtype, std_expr_idx[hplan.num_std_aggs]);
            if (arc != TENZZA_AGG_OK) return arc;
            sa.has_expr = (std_expr_idx[hplan.num_std_aggs] >= 0) ? 1u : 0u;
            if (as.agg_op == TENZZA_AGG_OP_SUM_I128 &&
                (sa.in_dtype == TENZZA_DTYPE_F32 || sa.in_dtype == TENZZA_DTYPE_F64)) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (as.agg_op == TENZZA_AGG_OP_AVG &&
                (tenzza::expr::IsSignedIntDType(sa.in_dtype) || tenzza::expr::IsUnsignedIntDType(sa.in_dtype))) {
                sa.is_int_avg = 1u;
            }
        }
        if (as.agg_op == TENZZA_AGG_OP_COUNT_STAR || as.agg_op == TENZZA_AGG_OP_COUNT) {
            if (odt != TENZZA_DTYPE_I64 && odt != TENZZA_DTYPE_U64) return TENZZA_AGG_ERR_INVALID_ARG;
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_I128) {
            if (odt != TENZZA_DTYPE_I128 && odt != TENZZA_DTYPE_I64) return TENZZA_AGG_ERR_UNSUPPORTED;
        } else if (as.agg_op == TENZZA_AGG_OP_SUM_F64 || as.agg_op == TENZZA_AGG_OP_AVG) {
            if (odt != TENZZA_DTYPE_F64 && odt != TENZZA_DTYPE_F32) return TENZZA_AGG_ERR_UNSUPPORTED;
        } else if (odt != static_cast<int32_t>(sa.in_dtype)) {
            return TENZZA_AGG_ERR_INVALID_ARG;
        }
        hplan.std_aggs[hplan.num_std_aggs++] = sa;
    }

    if (hplan.key_mode == 0 && result_inout->capacity_groups < 1ULL) {
        result_inout->out_num_groups = 1ULL;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    ScratchBudgetTracker tracker(plan->vram_budget_bytes);
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(
        tenzza::runtime::arena_pool::ExecLane::FAST, 4096u, device_id);
    if (!sc || !sc.Ensure(4096u, 8192u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, nullptr)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (hplan.key_mode != 0 && table->row_count == 0ULL) return FinalizeBmEmptyGrouped(stream, plan, result_inout);

    DeviceBuf d_owned_rep;
    uint32_t *d_rep_out = result_inout->d_rep_row_ids_out;
    if (hplan.key_mode == 3 && d_rep_out == nullptr && result_inout->capacity_groups > 0ULL) {
        if (!d_owned_rep.Alloc(static_cast<size_t>(result_inout->capacity_groups) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        d_rep_out = d_owned_rep.As<uint32_t>();
    }

    BmOutViewsDev ov{};
    ov.capacity_groups = result_inout->capacity_groups;
    ov.d_rep_out = d_rep_out;
    ov.has_out_keys = (result_inout->out_key_cols != nullptr && plan->num_keys > 0u) ? 1u : 0u;
    if (ov.has_out_keys != 0u && (hplan.key_mode == 1 || hplan.key_mode == 2)) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            if (result_inout->capacity_groups > 0ULL && !result_inout->out_key_cols[k].d_data) return TENZZA_AGG_ERR_INVALID_ARG;
            ov.out_key_data[k] = result_inout->out_key_cols[k].d_data;
            ov.out_key_valid[k] = result_inout->out_key_cols[k].d_valid_bits;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        if (result_inout->capacity_groups > 0ULL && !result_inout->out_agg_cols[a].d_data) return TENZZA_AGG_ERR_INVALID_ARG;
        ov.out_agg_data[a] = result_inout->out_agg_cols[a].d_data;
        ov.out_agg_valid[a] = result_inout->out_agg_cols[a].d_valid_bits;
        ov.out_agg_dtype[a] = static_cast<uint8_t>(result_inout->out_agg_cols[a].dtype);
    }

    DeviceBuf d_inline_buf, d_plan_buf, d_meta, d_flags;
    StreamSyncGuard eval_guard;
    eval_guard.Arm(stream);

    if (!h_flex.empty()) {
        if (!d_flex_buf.Alloc(h_flex.size() * sizeof(GaggFlexVarcharRef), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
        if (!StageH2DAsync(d_flex_buf.ptr, h_flex.data(), h_flex.size() * sizeof(GaggFlexVarcharRef), stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        hplan.str_key_col.d_flex = d_flex_buf.As<GaggFlexVarcharRef>();
    }
    if (!h_inline_exprs.empty()) {
        const size_t prog_sz = AlignUp(sizeof(TenzzaExprProgramDesc), 64u);
        const size_t meta_sz = AlignUp(sizeof(tenzza::expr::ExprProgramMeta), 64u);
        std::vector<size_t> item_offs(h_inline_exprs.size(), 0u);
        size_t total_bytes = 0u;
        for (size_t i = 0u; i < h_inline_exprs.size(); ++i) {
            item_offs[i] = total_bytes;
            const size_t in_sz = AlignUp(
                std::max<size_t>(1u, h_inline_exprs[i].inputs.size()) *
                    sizeof(tenzza::expr::ExprDeviceCol),
                64u);
            total_bytes += prog_sz + meta_sz + in_sz;
        }
        std::vector<uint8_t> h_blob(total_bytes, 0u);
        for (size_t i = 0u; i < h_inline_exprs.size(); ++i) {
            uint8_t *dst = h_blob.data() + item_offs[i];
            std::memcpy(dst, &h_inline_exprs[i].prog, sizeof(TenzzaExprProgramDesc));
            std::memcpy(dst + prog_sz, &h_inline_exprs[i].meta,
                        sizeof(tenzza::expr::ExprProgramMeta));
            if (!h_inline_exprs[i].inputs.empty()) {
                std::memcpy(dst + prog_sz + meta_sz, h_inline_exprs[i].inputs.data(),
                            h_inline_exprs[i].inputs.size() * sizeof(tenzza::expr::ExprDeviceCol));
            }
        }
        if (!d_inline_buf.Alloc(total_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (!StageH2DAsync(d_inline_buf.ptr, h_blob.data(), total_bytes, stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        const uint8_t *d_base = d_inline_buf.As<uint8_t>();
        auto make_ref = [&](int32_t idx) -> tenzza::expr::inlined::ExprInlineProgramRef {
            tenzza::expr::inlined::ExprInlineProgramRef ref{};
            const uint8_t *p = d_base + item_offs[static_cast<size_t>(idx)];
            const auto &st = h_inline_exprs[static_cast<size_t>(idx)];
            ref.d_prog = reinterpret_cast<const TenzzaExprProgramDesc *>(p);
            ref.d_meta = reinterpret_cast<const tenzza::expr::ExprProgramMeta *>(p + prog_sz);
            ref.d_inputs = st.inputs.empty()
                               ? nullptr
                               : reinterpret_cast<const tenzza::expr::ExprDeviceCol *>(
                                     p + prog_sz + meta_sz);
            ref.num_inputs = static_cast<uint32_t>(st.inputs.size());
            ref.active = 1u;
            ref.output_dtype = st.prog.output_dtype;
            return ref;
        };
        for (uint32_t k = 0u; k < 2u; ++k) if (key_expr_idx[k] >= 0) hplan.fkeys[k].inline_expr = make_ref(key_expr_idx[k]);
        for (uint32_t s = 0u; s < hplan.num_std_aggs; ++s) if (std_expr_idx[s] >= 0) hplan.std_aggs[s].inline_expr = make_ref(std_expr_idx[s]);
        for (uint32_t h = 0u; h < hplan.num_hints; ++h) if (hint_expr_idx[h] >= 0) hplan.hints[h].inline_expr = make_ref(hint_expr_idx[h]);
    }

    if (!d_plan_buf.Alloc(sizeof(BmPlanDev), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    if (!StageH2DAsync(d_plan_buf.ptr, &hplan, sizeof(BmPlanDev), stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    const BmPlanDev *d_plan_ptr = d_plan_buf.As<BmPlanDev>();

    const size_t meta_cnt = 4u + TENZZA_AGG_MAX_AGGS;
    if (!d_meta.Alloc(meta_cnt * sizeof(uint32_t), &tracker) || !d_flags.Alloc(8u * sizeof(uint32_t), &tracker) ||
        HipFail(hipMemsetAsync(d_meta.ptr, 0, meta_cnt * sizeof(uint32_t), stream)) ||
        HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_DEVICE_ALLOC;

    auto clear_out_valid_bits = [&](uint64_t cap_rows) -> bool {
        const uint64_t vw = NumBitmaskWords(cap_rows);
        if (vw == 0ULL) return true;
        const size_t vb = static_cast<size_t>(vw) * sizeof(uint64_t);
        if (ov.has_out_keys != 0u && (hplan.key_mode == 1 || hplan.key_mode == 2)) {
            for (uint32_t k = 0u; k < plan->num_keys; ++k) {
                if (ov.out_key_valid[k] != nullptr && HipFail(hipMemsetAsync(ov.out_key_valid[k], 0, vb, stream))) return false;
            }
        }
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            if (ov.out_agg_valid[a] != nullptr && HipFail(hipMemsetAsync(ov.out_agg_valid[a], 0, vb, stream))) return false;
        }
        return true;
    };

    uint32_t h_flags[8]{}, h_meta[4u + TENZZA_AGG_MAX_AGGS]{};

    // --- Path A: Ungrouped (num_keys == 0) ---
    if (hplan.key_mode == 0) {
        if (!clear_out_valid_bits(1ULL)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        DeviceBuf d_std_one, d_bm_one;
        const size_t std_b = std::max<size_t>(1u, hplan.num_std_aggs) * sizeof(BmAggSlot);
        const size_t bm_b = static_cast<size_t>(hplan.total_bm_words) * sizeof(uint64_t);
        if (!d_std_one.Alloc(std_b, &tracker) || !d_bm_one.Alloc(bm_b, &tracker) ||
            HipFail(hipMemsetAsync(d_bm_one.ptr, 0, bm_b, stream))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        BmInitSlotsKernel<<<1u, 1u, 0, stream>>>(d_plan_ptr, 1ULL, d_std_one.As<BmAggSlot>());
        if (table->row_count > 0ULL) {
            const uint32_t grid = std::min<uint32_t>(1024u, std::max<uint32_t>(1u, GridBlocksFor(table->row_count)));
            BmUngroupedKernel<<<grid, kBlockThreads, 0, stream>>>(
                d_plan_ptr, table->row_count, d_std_one.As<BmAggSlot>(), d_bm_one.As<uint64_t>(), d_flags.As<uint32_t>());
        }
        BmFinalizeUngroupedKernel<<<1u, 1u, 0, stream>>>(
            d_plan_ptr, ov, d_std_one.As<BmAggSlot>(), d_bm_one.As<uint64_t>(), d_meta.As<uint32_t>(), d_flags.As<uint32_t>());
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_meta, d_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (h_flags[2] != 0u || h_meta[1] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
        if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
        for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
            result_inout->out_agg_cols[a].row_count = 1ULL;
            result_inout->out_agg_cols[a].has_nulls = (h_meta[4u + a] != 0u) ? 1u : 0u;
        }
        result_inout->out_num_groups = 1ULL;
        result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
        result_inout->spill_triggered = 0u;
        result_inout->partitions_processed = 1u;
        result_inout->peak_scratch_bytes = tracker.peak_bytes;
        eval_guard.Disarm();
        return TENZZA_AGG_OK;
    }

    // --- Hardware-Agnostic L2 Sizing from DeviceContext ---
    const auto &prof = tenzza::runtime::GetDeviceContext(device_id).Profile();
    const uint64_t l2_bytes = prof.l2_cache_bytes;
    const uint64_t l2_half = std::max<uint64_t>(l2_bytes / 2ULL, 1ULL << 20);
    const uint64_t n = table->row_count;

    uint64_t est_ndv = (plan->ndv_hint > 0ULL) ? std::min<uint64_t>(plan->ndv_hint, n) : std::min<uint64_t>(n, 65536ULL);
    if ((plan->ndv_hint == 0ULL || plan->ndv_hint > 64ULL) && n >= 262144ULL) {
        DeviceBuf d_samp;
        const size_t sb = AlignUp(static_cast<size_t>(kBmSampleCap) * sizeof(uint64_t)) +
                          AlignUp(static_cast<size_t>(kBmSampleCap) * sizeof(uint32_t)) + AlignUp(3u * sizeof(uint32_t));
        if (d_samp.Alloc(sb, &tracker) && !HipFail(hipMemsetAsync(d_samp.ptr, 0, d_samp.bytes, stream))) {
            BumpAlloc sba(d_samp.As<uint8_t>(), d_samp.bytes);
            auto *d_sht = sba.Alloc<uint64_t>(kBmSampleCap);
            auto *d_scnt = sba.Alloc<uint32_t>(kBmSampleCap);
            auto *d_sstat = sba.Alloc<uint32_t>(3u);
            uint64_t step = n / kBmSampleRows;
            if (step > 1ULL && (step & 1ULL) == 0ULL) --step;
            BmSampleNdvKernel<<<kBmSampleRows / kBlockThreads, kBlockThreads, 0, stream>>>(
                d_plan_ptr, n, step, d_sht, d_scnt, d_sstat, d_flags.As<uint32_t>());
            uint32_t h_st[3]{};
            if (!HipFail(hipGetLastError()) &&
                !HipFail(hipMemcpyAsync(h_st, d_sstat, sizeof(h_st), hipMemcpyDeviceToHost, stream)) &&
                !HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) &&
                SyncStream(stream)) {
                if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
                if (h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
                const uint64_t s_dist = h_st[1], s_ge2 = h_st[2];
                if (s_dist > 0ULL) {
                    const uint64_t sing = (s_dist > s_ge2) ? (s_dist - s_ge2) : 0ULL;
                    const uint64_t est = (s_ge2 == 0ULL) ? n : (s_dist + (sing * sing) / (2ULL * s_ge2));
                    est_ndv = std::min<uint64_t>(n, std::max<uint64_t>(s_dist, est));
                }
            }
        }
    }

    const uint64_t slot_bytes = sizeof(uint64_t) + sizeof(uint32_t) +
                                static_cast<uint64_t>(hplan.num_std_aggs) * sizeof(BmAggSlot) +
                                static_cast<uint64_t>(hplan.total_bm_words) * sizeof(uint64_t);
    uint32_t parts_processed = 1u;
    bool finished = false;

    // --- Path B: Single-Pass L2-Resident Hash + Bitmask ---
    const uint64_t single_cap = NextPow2(std::max<uint64_t>(64ULL, est_ndv * 2ULL));
    const uint64_t live_bm_headroom = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
    if (single_cap <= (1ULL << 20u) && single_cap * slot_bytes <= l2_half &&
        single_cap * slot_bytes <= live_bm_headroom / 2ULL) {
        uint64_t ht_cap = single_cap;
        for (uint32_t attempt = 0u; attempt < 2u && ht_cap * slot_bytes <= l2_bytes; ++attempt) {
            const uint64_t slot_stride = (hplan.key_mode == 1) ? (ht_cap + 2ULL) : ht_cap;
            DeviceBuf d_ht_main, d_ht_rep, d_std, d_bm;
            StreamSyncGuard b_guard;
            b_guard.Arm(stream);
            const size_t main_b = static_cast<size_t>(ht_cap) * sizeof(uint64_t);
            const size_t rep_b = static_cast<size_t>(slot_stride) * sizeof(uint32_t);
            const size_t std_b = std::max<size_t>(1u, static_cast<size_t>(slot_stride) * hplan.num_std_aggs) * sizeof(BmAggSlot);
            const size_t bm_b = static_cast<size_t>(slot_stride) * hplan.total_bm_words * sizeof(uint64_t);
            const uint64_t req_b = static_cast<uint64_t>(main_b) + static_cast<uint64_t>(rep_b) +
                                   static_cast<uint64_t>(std_b) + static_cast<uint64_t>(bm_b);
            const uint64_t cur_headroom = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
            if (req_b > cur_headroom / 2ULL ||
                !d_ht_main.Alloc(main_b, &tracker) || !d_ht_rep.Alloc(rep_b, &tracker) ||
                !d_std.Alloc(std_b, &tracker) || !d_bm.Alloc(bm_b, &tracker)) break;
            if (HipFail(hipMemsetAsync(d_ht_main.ptr, 0xFF, d_ht_main.bytes, stream)) ||
                HipFail(hipMemsetAsync(d_ht_rep.ptr, 0xFF, d_ht_rep.bytes, stream)) ||
                HipFail(hipMemsetAsync(d_bm.ptr, 0, d_bm.bytes, stream)) ||
                HipFail(hipMemsetAsync(d_meta.ptr, 0, meta_cnt * sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (hplan.num_std_aggs > 0u) {
                BmInitSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(slot_stride)), kBlockThreads, 0, stream>>>(
                    d_plan_ptr, slot_stride, d_std.As<BmAggSlot>());
            }
            const uint32_t igrid = std::min<uint32_t>(2048u, std::max<uint32_t>(1u, GridBlocksFor(n)));
            BmGroupedInsertKernel<<<dim3(igrid, 1u, 1u), kBlockThreads, 0, stream>>>(
                d_plan_ptr, nullptr, nullptr, 0u, 1u, n, ht_cap, slot_stride, d_ht_main.As<uint64_t>(),
                d_ht_rep.As<uint32_t>(), d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_flags.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
            if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (h_flags[4] != 0u) { ht_cap <<= 1u; continue; }
            if (!clear_out_valid_bits(result_inout->capacity_groups)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            BmCompactBatchKernel<<<dim3(std::max<uint32_t>(1u, GridBlocksFor(slot_stride)), 1u, 1u), kBlockThreads, 0, stream>>>(
                d_plan_ptr, ov, 1u, ht_cap, slot_stride, d_ht_main.As<uint64_t>(), d_ht_rep.As<uint32_t>(),
                d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_meta.As<uint32_t>(), d_flags.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_meta, d_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            parts_processed = 1u; finished = true; b_guard.Disarm(); break;
        }
    }

    // --- Path C: High-Cardinality L2-Radix Partitioned Execution ---
    if (!finished) {
        uint32_t num_parts = kBmMinParts;
        if (plan->partition_bits >= 4u && plan->partition_bits <= 9u) num_parts = 1u << plan->partition_bits;
        else {
            while (num_parts < kBmMaxParts) {
                const uint64_t p_ndv = std::max<uint64_t>(64ULL, (est_ndv + num_parts - 1ULL) / num_parts);
                if (NextPow2(p_ndv * 2ULL) * slot_bytes <= l2_half) break;
                num_parts <<= 1u;
            }
        }
        const uint32_t hist_blocks = std::min<uint32_t>(
            kBmMaxHistBlocks, std::min<uint32_t>(std::max<uint32_t>(1u, prof.multiprocessor_count) * 8u,
                                                 std::max<uint32_t>(1u, GridBlocksFor(n))));
        const size_t hist_len = static_cast<size_t>(num_parts) * static_cast<size_t>(hist_blocks);
        size_t scan_tmp = 0u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                nullptr, scan_tmp, static_cast<const uint32_t *>(nullptr),
                static_cast<uint32_t *>(nullptr), hist_len + 1u, nullptr))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        DeviceBuf d_hist, d_boff, d_scan_tmp, d_part_off;
        if (!d_hist.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
            !d_boff.Alloc((hist_len + 1u) * sizeof(uint32_t), &tracker) ||
            !d_scan_tmp.Alloc(std::max<size_t>(kScratchAlign, scan_tmp), &tracker) ||
            !d_part_off.Alloc((num_parts + 1u) * sizeof(uint32_t), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        if (HipFail(hipMemsetAsync(d_hist.As<uint32_t>() + hist_len, 0, sizeof(uint32_t), stream)) ||
            HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        BmRadixPartKernel<false><<<hist_blocks, kBlockThreads, 0, stream>>>(
            d_plan_ptr, n, num_parts, d_hist.As<uint32_t>(), nullptr, d_flags.As<uint32_t>());
        size_t st = d_scan_tmp.bytes;
        if (HipFail(hipGetLastError()) ||
            HipFail(tenzza::runtime::prim::ExclusiveSum(
                d_scan_tmp.ptr, st, d_hist.As<uint32_t>(), d_boff.As<uint32_t>(), hist_len + 1u, stream))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        BmExtractPartOffKernel<<<(num_parts + 256u) / 256u, 256u, 0, stream>>>(
            d_boff.As<uint32_t>(), num_parts, hist_blocks, d_part_off.As<uint32_t>());
        std::vector<uint32_t> h_part_off(num_parts + 1u, 0u);
        const size_t poff_bytes = (num_parts + 1u) * sizeof(uint32_t);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_part_off.ptr, poff_bytes, hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
        if (h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
        std::memcpy(h_part_off.data(), sc.h_meta(), poff_bytes);
        const uint32_t total_passing = h_part_off[num_parts];
        if (total_passing == 0u) return FinalizeBmEmptyGrouped(stream, plan, result_inout);

        d_hist.Reset(); d_scan_tmp.Reset();
        bool use_packed16 =
            (hplan.key_mode == 1 && !IsFloatKeyDType(hplan.fkeys[0].dtype) &&
             hplan.fkeys[0].has_expr == 0u && hplan.hints[0].has_expr == 0u &&
             hplan.num_hints == 1u && hplan.hints[0].max_span <= 64u && hplan.hints[0].has_filter == 0u &&
             hplan.num_std_aggs <= 1u && result_inout->d_rep_row_ids_out == nullptr);
        if (use_packed16 && hplan.num_std_aggs == 1u) {
            const auto &sa0 = hplan.std_aggs[0];
            const bool ok_op = (sa0.agg_op == TENZZA_AGG_OP_COUNT_STAR || sa0.agg_op == TENZZA_AGG_OP_COUNT ||
                                sa0.agg_op == TENZZA_AGG_OP_MIN || sa0.agg_op == TENZZA_AGG_OP_MAX ||
                                sa0.agg_op == TENZZA_AGG_OP_SUM_I128);
            const bool ok_dt = (sa0.agg_op == TENZZA_AGG_OP_COUNT_STAR || sa0.agg_op == TENZZA_AGG_OP_COUNT ||
                                (sa0.in_dtype != TENZZA_DTYPE_F32 && sa0.in_dtype != TENZZA_DTYPE_F64 &&
                                 sa0.in_dtype <= TENZZA_DTYPE_BOOL));
            if (sa0.has_filter != 0u || !ok_op || !ok_dt) use_packed16 = false;
        }
        DeviceBuf d_part_packed;
        DeviceBuf d_part_rows;
        size_t packed_bytes = 0u;
        const uint64_t pack_headroom = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
        const bool packed_fits =
            use_packed16 &&
            CheckedMul(static_cast<size_t>(total_passing), sizeof(BmPackedRow16), packed_bytes) &&
            (static_cast<uint64_t>(packed_bytes) + (64ULL << 20) <= pack_headroom);
        if (packed_fits && d_part_packed.Alloc(packed_bytes, &tracker)) {
            if (HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            BmRadixPartPackedKernel<true><<<hist_blocks, kBlockThreads, 0, stream>>>(
                d_plan_ptr, n, num_parts, d_boff.As<uint32_t>(), d_part_packed.As<BmPackedRow16>(), d_flags.As<uint32_t>());
            if (HipFail(hipGetLastError()) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
            if (h_flags[0] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (h_flags[1] != 0u) {
                d_part_packed.Reset();
                use_packed16 = false;
            }
        } else {
            use_packed16 = false;
        }
        if (!use_packed16) {
            size_t part_rows_bytes = 0u;
            const uint64_t rows_headroom = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
            if (!CheckedMul(static_cast<size_t>(total_passing), sizeof(uint32_t), part_rows_bytes) ||
                static_cast<uint64_t>(part_rows_bytes) > rows_headroom ||
                !d_part_rows.Alloc(part_rows_bytes, &tracker)) {
                return TENZZA_AGG_ERR_UNSUPPORTED;
            }
            BmRadixPartKernel<true><<<hist_blocks, kBlockThreads, 0, stream>>>(
                d_plan_ptr, n, num_parts, d_boff.As<uint32_t>(), d_part_rows.As<uint32_t>(), d_flags.As<uint32_t>());
            if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        d_boff.Reset();

        uint32_t max_np = 0u;
        for (uint32_t p = 0u; p < num_parts; ++p) max_np = std::max(max_np, h_part_off[p + 1u] - h_part_off[p]);
        const uint64_t max_p_cap = NextPow2(std::max<uint64_t>(256ULL, static_cast<uint64_t>(max_np) * 2ULL));
        uint64_t part_ht_cap = std::min<uint64_t>(max_p_cap, NextPow2(std::max<uint64_t>(256ULL, ((est_ndv + num_parts - 1ULL) / num_parts) * 2ULL)));
        const uint64_t part_headroom0 = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
        if (part_headroom0 < std::numeric_limits<uint64_t>::max()) {
            const uint64_t init_p_budget = std::max<uint64_t>(256ULL * slot_bytes, part_headroom0 / 2ULL);
            while (part_ht_cap > 256ULL && part_ht_cap > init_p_budget / slot_bytes) {
                part_ht_cap >>= 1u;
            }
        }

        for (uint32_t attempt = 0u; attempt < 16u; ++attempt) {
            const uint64_t slot_stride = (hplan.key_mode == 1) ? (part_ht_cap + 2ULL) : part_ht_cap;
            const uint64_t ws_per_part = std::max<uint64_t>(4096ULL, slot_stride * slot_bytes);
            const uint64_t cur_headroom = QueryL2RadixLiveHeadroomBytes(device_id, tracker);
            const uint64_t batch_ws_cap = std::min<uint64_t>(l2_bytes * 2ULL, cur_headroom);
            uint32_t batch_cnt = 1u;
            const uint32_t max_b = std::min<uint32_t>(num_parts, 16u);
            while ((batch_cnt << 1u) <= max_b && static_cast<uint64_t>(batch_cnt << 1u) * ws_per_part <= batch_ws_cap) batch_cnt <<= 1u;
            DeviceBuf d_ht_main, d_ht_rep, d_std, d_bm;
            StreamSyncGuard c_guard;
            c_guard.Arm(stream);
            bool alloc_ok = false;
            while (batch_cnt >= 1u) {
                const uint64_t tot_ht = static_cast<uint64_t>(batch_cnt) * part_ht_cap;
                const uint64_t tot_sl = static_cast<uint64_t>(batch_cnt) * slot_stride;
                size_t main_b = 0u, rep_b = 0u, std_slots = 0u, std_b = 0u, bm_words = 0u, bm_b = 0u;
                const bool mul_ok =
                    CheckedMul(static_cast<size_t>(tot_ht), sizeof(uint64_t), main_b) &&
                    CheckedMul(static_cast<size_t>(tot_sl), sizeof(uint32_t), rep_b) &&
                    CheckedMul(static_cast<size_t>(tot_sl), static_cast<size_t>(hplan.num_std_aggs), std_slots) &&
                    CheckedMul(std::max<size_t>(1u, std_slots), sizeof(BmAggSlot), std_b) &&
                    CheckedMul(static_cast<size_t>(tot_sl), static_cast<size_t>(hplan.total_bm_words), bm_words) &&
                    CheckedMul(bm_words, sizeof(uint64_t), bm_b);
                const uint64_t tot_req =
                    static_cast<uint64_t>(main_b) + static_cast<uint64_t>(rep_b) +
                    static_cast<uint64_t>(std_b) + static_cast<uint64_t>(bm_b);
                if (mul_ok && tot_req <= cur_headroom &&
                    d_ht_main.Alloc(main_b, &tracker) && d_ht_rep.Alloc(rep_b, &tracker) &&
                    d_std.Alloc(std_b, &tracker) && d_bm.Alloc(bm_b, &tracker)) { alloc_ok = true; break; }
                d_ht_main.Reset(); d_ht_rep.Reset(); d_std.Reset(); d_bm.Reset();
                if (batch_cnt == 1u) break;
                batch_cnt >>= 1u;
            }
            if (!alloc_ok) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (HipFail(hipMemsetAsync(d_meta.ptr, 0, meta_cnt * sizeof(uint32_t), stream)) ||
                HipFail(hipMemsetAsync(d_flags.ptr, 0, 8u * sizeof(uint32_t), stream)) ||
                !clear_out_valid_bits(result_inout->capacity_groups)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

            for (uint32_t p0 = 0u; p0 < num_parts; p0 += batch_cnt) {
                if (tenzza::runtime::IsActiveThreadCancelled()) return TENZZA_ERR_CANCELLED;
                const uint32_t bc = std::min<uint32_t>(batch_cnt, num_parts - p0);
                uint32_t b_max_np = 0u;
                for (uint32_t b = 0u; b < bc; ++b) b_max_np = std::max(b_max_np, h_part_off[p0 + b + 1u] - h_part_off[p0 + b]);
                if (b_max_np == 0u) continue;
                const uint64_t act_ht = static_cast<uint64_t>(bc) * part_ht_cap;
                const uint64_t act_sl = static_cast<uint64_t>(bc) * slot_stride;
                if (HipFail(hipMemsetAsync(d_ht_main.ptr, 0xFF, static_cast<size_t>(act_ht) * sizeof(uint64_t), stream)) ||
                    HipFail(hipMemsetAsync(d_ht_rep.ptr, 0xFF, static_cast<size_t>(act_sl) * sizeof(uint32_t), stream)) ||
                    HipFail(hipMemsetAsync(d_bm.ptr, 0, static_cast<size_t>(act_sl) * hplan.total_bm_words * sizeof(uint64_t), stream))) {
                    return TENZZA_AGG_ERR_KERNEL_LAUNCH;
                }
                if (hplan.num_std_aggs > 0u) {
                    BmInitSlotsKernel<<<std::max<uint32_t>(1u, GridBlocksFor(act_sl)), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, act_sl, d_std.As<BmAggSlot>());
                }
                const uint32_t igrid = std::min<uint32_t>(256u, std::max<uint32_t>(1u, GridBlocksFor(b_max_np)));
                if (use_packed16) {
                    BmGroupedInsertPackedKernel<<<dim3(igrid, bc, 1u), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, d_part_packed.As<BmPackedRow16>(), d_part_off.As<uint32_t>(), p0, bc,
                        part_ht_cap, slot_stride, d_ht_main.As<uint64_t>(), d_std.As<BmAggSlot>(),
                        d_bm.As<uint64_t>(), d_flags.As<uint32_t>());
                    BmCompactBatchPackedKernel<<<dim3(std::max<uint32_t>(1u, GridBlocksFor(part_ht_cap)), bc, 1u), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, ov, bc, part_ht_cap, slot_stride, d_ht_main.As<uint64_t>(),
                        d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_meta.As<uint32_t>(), d_flags.As<uint32_t>());
                } else {
                    BmGroupedInsertKernel<<<dim3(igrid, bc, 1u), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, d_part_rows.As<uint32_t>(), d_part_off.As<uint32_t>(), p0, bc, 0ULL, part_ht_cap, slot_stride,
                        d_ht_main.As<uint64_t>(), d_ht_rep.As<uint32_t>(), d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_flags.As<uint32_t>());
                    BmCompactBatchKernel<<<dim3(std::max<uint32_t>(1u, GridBlocksFor(slot_stride)), bc, 1u), kBlockThreads, 0, stream>>>(
                        d_plan_ptr, ov, bc, part_ht_cap, slot_stride, d_ht_main.As<uint64_t>(), d_ht_rep.As<uint32_t>(),
                        d_std.As<BmAggSlot>(), d_bm.As<uint64_t>(), d_meta.As<uint32_t>(), d_flags.As<uint32_t>());
                }
                if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            }
            if (HipFail(hipMemcpyAsync(h_meta, d_meta.ptr, sizeof(h_meta), hipMemcpyDeviceToHost, stream)) ||
                HipFail(hipMemcpyAsync(h_flags, d_flags.ptr, sizeof(h_flags), hipMemcpyDeviceToHost, stream)) ||
                !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
            if (h_flags[2] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
            if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;
            if (h_flags[4] != 0u) {
                if (part_ht_cap >= max_p_cap) return TENZZA_AGG_ERR_UNSUPPORTED;
                part_ht_cap = std::min<uint64_t>(max_p_cap, part_ht_cap << 1u);
                continue;
            }
            parts_processed = num_parts; finished = true; c_guard.Disarm(); break;
        }
    }

    if (!finished) return TENZZA_AGG_ERR_UNSUPPORTED;
    if (h_flags[2] != 0u || h_meta[1] != 0u) return TENZZA_AGG_ERR_OVERFLOW;
    if (h_flags[0] != 0u || h_flags[1] != 0u || h_flags[3] != 0u) return TENZZA_AGG_ERR_UNSUPPORTED;

    const uint64_t out_groups = static_cast<uint64_t>(h_meta[0]);
    if (out_groups == 0ULL) return FinalizeBmEmptyGrouped(stream, plan, result_inout);
    if (out_groups > result_inout->capacity_groups) {
        result_inout->out_num_groups = out_groups;
        return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
    }

    if (hplan.key_mode == 3 && ov.has_out_keys != 0u) {
        TenzzaColumnView &okc = result_inout->out_key_cols[0];
        if (!okc.d_offs) return TENZZA_AGG_ERR_INVALID_ARG;
        DeviceBuf d_slen, d_stot, d_sany;
        if (!d_slen.Alloc(static_cast<size_t>(out_groups + 1ULL) * sizeof(uint32_t), &tracker) ||
            !d_stot.Alloc(sizeof(uint64_t), &tracker) || !d_sany.Alloc(sizeof(uint32_t), &tracker) ||
            HipFail(hipMemsetAsync(d_stot.ptr, 0, sizeof(uint64_t), stream)) ||
            HipFail(hipMemsetAsync(d_sany.ptr, 0, sizeof(uint32_t), stream))) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        BmShortStrLenKernel<<<std::max<uint32_t>(1u, GridBlocksFor(NumBitmaskWords(out_groups))), kBlockThreads, 0, stream>>>(
            hplan.str_key_col, d_rep_out, out_groups, d_slen.As<uint32_t>(), okc.d_valid_bits,
            d_sany.As<uint32_t>(), d_stot.As<uint64_t>(), d_flags.As<uint32_t>() + 3u);
        uint64_t htot = 0ULL; uint32_t hany = 0u;
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(&htot, d_stot.ptr, sizeof(htot), hipMemcpyDeviceToHost, stream)) ||
            HipFail(hipMemcpyAsync(&hany, d_sany.ptr, sizeof(hany), hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        if (htot > 0ULL && ((okc.byte_count > 0ULL && htot > okc.byte_count) || !okc.d_data)) {
            okc.byte_count = htot; result_inout->out_num_groups = out_groups; return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;
        }
        size_t stb = 0u;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                nullptr, stb, d_slen.As<uint32_t>(), okc.d_offs, static_cast<size_t>(out_groups + 1ULL), nullptr))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        DeviceBuf d_stmp;
        if (!d_stmp.Alloc(std::max<size_t>(kScratchAlign, stb), &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
        size_t ex_tb = d_stmp.bytes;
        if (HipFail(tenzza::runtime::prim::ExclusiveSum(
                d_stmp.ptr, ex_tb, d_slen.As<uint32_t>(), okc.d_offs, static_cast<size_t>(out_groups + 1ULL), stream)) ||
            (okc.d_lens != nullptr && HipFail(hipMemcpyAsync(okc.d_lens, d_slen.ptr, static_cast<size_t>(out_groups) * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream)))) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        if (htot > 0ULL) {
            BmShortStrUnpackKernel<<<std::max<uint32_t>(1u, GridBlocksFor(out_groups)), kBlockThreads, 0, stream>>>(
                hplan.str_key_col, d_rep_out, out_groups, okc.d_offs, static_cast<uint8_t *>(okc.d_data), d_flags.As<uint32_t>() + 3u);
        }
        if (HipFail(hipGetLastError()) || !SyncStream(stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        okc.row_count = out_groups; okc.byte_count = htot; okc.has_nulls = (hany != 0u) ? 1u : 0u;
    } else if (ov.has_out_keys != 0u) {
        for (uint32_t k = 0u; k < plan->num_keys; ++k) {
            result_inout->out_key_cols[k].row_count = out_groups;
            result_inout->out_key_cols[k].has_nulls = (h_meta[2u + k] != 0u) ? 1u : 0u;
        }
    }
    for (uint32_t a = 0u; a < plan->num_aggs; ++a) {
        result_inout->out_agg_cols[a].row_count = out_groups;
        result_inout->out_agg_cols[a].has_nulls = (h_meta[4u + a] != 0u) ? 1u : 0u;
    }
    result_inout->out_num_groups = out_groups;
    result_inout->executed_variant = TENZZA_AGG_VARIANT_L2_RADIX_BITMASK_DISTINCT;
    result_inout->spill_triggered = 0u;
    result_inout->partitions_processed = parts_processed;
    result_inout->peak_scratch_bytes = tracker.peak_bytes;
    eval_guard.Disarm();
    return TENZZA_AGG_OK;
}
