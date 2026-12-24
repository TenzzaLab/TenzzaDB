// SPDX-License-Identifier: Apache-2.0
// Variant A8: 2-Path Exact Unordered LIMIT K (Early-Stop Discovery + Exact Full Probe).

#include "ops/agg/grouped_agg_internal.hpp"

namespace tenzza::agg {
namespace {

// ---------------------------------------------------------------------------
// Variant A8: 2-Path Exact Unordered LIMIT Kernels
// ---------------------------------------------------------------------------

__global__ void A8EarlyStopDiscoverKernel(GaggKeySet keys, const uint64_t *global_filter,
                                          const uint32_t *d_active_rows_or_null, uint64_t start_row,
                                          uint64_t tile_len, uint32_t target, uint64_t *d_entries,
                                          uint64_t cap_mask, uint32_t *d_found_cnt) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tile_len;
         i += stride) {
        if (AtomicLoadU32(d_found_cnt) >= target) return;
        const uint64_t idx = start_row + i;
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[idx]) : idx;
        if (global_filter != nullptr && !RowIsValid(global_filter, r)) continue;
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
        for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            uint64_t cur = AtomicLoadU64(&d_entries[sl]);
            if (cur == kEmptyEntryU64) {
                if (AtomicLoadU32(d_found_cnt) >= target) return;
                const uint64_t prev = AtomicCasU64(&d_entries[sl], kEmptyEntryU64, desired);
                if (prev == kEmptyEntryU64) {
                    atomicAdd(d_found_cnt, 1u);
                    break;
                }
                cur = prev;
            }
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && KeyTuplesEqual(keys, crow, r)) break;
        }
    }
}

__global__ void A8BuildReadOnlyProbeKernel(GaggKeySet keys, const uint32_t *d_kept_reps,
                                           uint64_t num_kept, uint64_t *d_ro_entries,
                                           uint32_t *d_ro_gid, uint64_t cap_mask) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t g = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < num_kept;
         g += stride) {
        const uint32_t r = d_kept_reps[g];
        const uint64_t h64 = HashKeyTuple(keys, r);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        const uint64_t desired = (static_cast<uint64_t>(tag) << 32u) | static_cast<uint64_t>(r);
        for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            const uint64_t prev = AtomicCasU64(&d_ro_entries[sl], kEmptyEntryU64, desired);
            if (prev == kEmptyEntryU64) {
                d_ro_gid[sl] = static_cast<uint32_t>(g);
                break;
            }
        }
    }
}

__global__ void A8ProbeAndAggregateKernel(GaggKeySet keys, GaggAggSet aggs,
                                          const uint32_t *d_active_rows_or_null, uint64_t num_rows,
                                          const uint64_t *d_ro_entries, const uint32_t *d_ro_gid,
                                          uint64_t cap_mask, AggSoaSet soa,
                                          uint32_t *d_row_gids_or_null) {
    __shared__ uint32_t s_gid[kAggCombMaxSlots];
    __shared__ SmemWord64 s_pool[kAggCombPoolWords];
    __shared__ uint16_t s_agg_off[TENZZA_AGG_MAX_AGGS];
    const uint32_t comb_slots = SmemCombSetup(aggs, s_gid, s_pool, s_agg_off);

    uint64_t row_begin = 0ULL;
    uint64_t row_end = 0ULL;
    ComputeBlockRowChunk(num_rows, row_begin, row_end);
    VNativeSegCursor seg_cur{};

    for (uint64_t i = row_begin + threadIdx.x; i < row_end; i += kBlockThreads) {
        const uint64_t r = d_active_rows_or_null ? static_cast<uint64_t>(d_active_rows_or_null[i]) : i;
        if (aggs.global_filter != nullptr && !RowIsValid(aggs.global_filter, r)) {
            if (d_row_gids_or_null) d_row_gids_or_null[i] = kInvalidGroupId;
            continue;
        }
        const uint64_t h64 = FastHashKeyWithCursor(keys, r, seg_cur);
        const uint32_t tag = static_cast<uint32_t>(h64 >> 32u);
        uint32_t matched_gid = kInvalidGroupId;
        for (uint64_t step = 0ULL; step <= cap_mask; ++step) {
            const uint64_t sl = (h64 + step) & cap_mask;
            const uint64_t cur = d_ro_entries[sl];
            if (cur == kEmptyEntryU64) break;
            const uint32_t ctag = static_cast<uint32_t>(cur >> 32u);
            const uint32_t crow = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            if (ctag == tag && KeyTuplesEqual(keys, crow, r)) {
                matched_gid = d_ro_gid[sl];
                break;
            }
        }
        if (d_row_gids_or_null) d_row_gids_or_null[i] = matched_gid;
        if (matched_gid != kInvalidGroupId) {
            (void)SmemCombAccumulateRow(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots,
                                        matched_gid, static_cast<uint32_t>(r));
        }
    }
    SmemCombFlushToSoa(aggs, soa, s_gid, s_pool, s_agg_off, comb_slots);
}


} // namespace

// ---------------------------------------------------------------------------
// Variant A8: 2-Path Exact Unordered LIMIT K (Early-Stop Discovery + Exact Full Probe)
// ---------------------------------------------------------------------------

int32_t RunA8UnorderedLimit(const GaggResolvedContext &ctx, const TenzzaAggPlanDesc *plan,
                            TenzzaAggResultDesc *result, int32_t device_id,
                            ScratchBudgetTracker &tracker) {
    DefaultStreamFence fence;
    auto sc = tenzza::runtime::arena_pool::ArenaPool().Acquire(tenzza::runtime::arena_pool::ExecLane::FAST, 4096u,
                                                   device_id);
    if (!sc || !sc.Ensure(4096u, 4096u, device_id)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    hipStream_t stream = sc.stream();
    if (!fence.Wait(stream, ctx.caller_stream)) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const uint64_t active_rows = ctx.active_row_count;
    const uint32_t *d_act_rows = ctx.d_active_rows;
    if (active_rows == 0ULL || (plan->has_limit != 0u && plan->limit_k == 0ULL)) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }

    const uint64_t target_u64 =
        (plan->has_limit != 0u) ? (plan->limit_k + plan->offset_m) : result->capacity_groups;
    if (target_u64 == 0ULL) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }
    const uint32_t target = static_cast<uint32_t>(std::min<uint64_t>(target_u64, active_rows));

    // Path 1: Early-stop group discovery in exponentially growing tiles (stops immediately on
    // high-NDV inputs while bounding driver syncs on low-NDV inputs to O(log N + N/4M)).
    const uint64_t disc_cap = NextPow2(std::max<uint64_t>(64ULL, static_cast<uint64_t>(target) * 4ULL));
    DeviceBuf d_disc_entries(stream);
    if (!d_disc_entries.Alloc(static_cast<size_t>(disc_cap) * sizeof(uint64_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    auto *d_found_cnt_ptr = reinterpret_cast<uint32_t *>(sc.d_base());
    if (HipFail(hipMemsetAsync(d_disc_entries.ptr, 0xFF,
                               static_cast<size_t>(disc_cap) * sizeof(uint64_t), stream)) ||
        HipFail(hipMemsetAsync(d_found_cnt_ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }

    uint64_t disc_tile = 4096ULL;
    uint32_t h_found = 0u;
    for (uint64_t start = 0ULL; start < active_rows; ) {
        const uint64_t m = std::min<uint64_t>(disc_tile, active_rows - start);
        A8EarlyStopDiscoverKernel<<<std::max<uint32_t>(1u, GridBlocksFor(m)), kBlockThreads, 0,
                                    stream>>>(ctx.keys, ctx.aggs.global_filter, d_act_rows, start,
                                              m, target, d_disc_entries.As<uint64_t>(),
                                              disc_cap - 1ULL, d_found_cnt_ptr);
        if (HipFail(hipGetLastError()) ||
            HipFail(hipMemcpyAsync(sc.h_meta(), d_found_cnt_ptr, sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::memcpy(&h_found, sc.h_meta(), sizeof(uint32_t));
        if (h_found >= target) break;
        start += m;
        if (disc_tile < 4194304ULL) {
            disc_tile = std::min<uint64_t>(disc_tile * 4ULL, 4194304ULL);
        }
    }

    if (h_found == 0u) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }

    // Compact discovered representative rows and apply [offset, offset + limit_k).
    DeviceBuf d_all_reps(stream);
    if (!d_all_reps.Alloc(static_cast<size_t>(disc_cap) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_found_cnt_ptr, 0, sizeof(uint32_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    if (!LaunchLocalCompactSlots(stream, std::max<uint32_t>(1u, GridBlocksFor(disc_cap)),
                                 d_disc_entries.As<uint64_t>(), disc_cap, nullptr,
                                 d_all_reps.As<uint32_t>(), d_found_cnt_ptr)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    uint32_t actual_found = 0u;
    if (
        HipFail(hipMemcpyAsync(sc.h_meta(), d_found_cnt_ptr, sizeof(uint32_t),
                               hipMemcpyDeviceToHost, stream)) ||
        !SyncStream(stream)) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    std::memcpy(&actual_found, sc.h_meta(), sizeof(uint32_t));
    d_disc_entries.Reset();

    const uint64_t kept_total = std::min<uint64_t>(actual_found, target_u64);
    if (actual_found > kept_total && actual_found <= 4096u) {
        std::vector<uint32_t> h_reps(actual_found);
        if (HipFail(hipMemcpyAsync(h_reps.data(), d_all_reps.ptr,
                                   static_cast<size_t>(actual_found) * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream)) ||
            !SyncStream(stream)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
        std::sort(h_reps.begin(), h_reps.end());
        if (tenzza::runtime::StageH2DAsync(d_all_reps.ptr, h_reps.data(),
                                           static_cast<size_t>(kept_total) * sizeof(uint32_t),
                                           device_id, stream) != TENZZA_PRIM_OK) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    const uint64_t offset = (plan->has_limit != 0u) ? plan->offset_m : 0ULL;
    if (offset >= kept_total) {
        return FinalizeEmptyResult(stream, ctx, TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT, result);
    }
    const uint64_t out_groups =
        (plan->has_limit != 0u) ? std::min<uint64_t>(plan->limit_k, kept_total - offset) : kept_total;
    if (out_groups > result->capacity_groups) return TENZZA_AGG_ERR_BUFFER_TOO_SMALL;

    const uint32_t *d_kept_reps = d_all_reps.As<uint32_t>() + offset;

    // Path 2: Build compact read-only probe table for ONLY those `out_groups` groups and perform
    // 100% exact full-table aggregation!
    const uint64_t ro_cap = NextPow2(std::max<uint64_t>(64ULL, out_groups * 4ULL));
    DeviceBuf d_ro_entries(stream);
    DeviceBuf d_ro_gid(stream);
    if (!d_ro_entries.Alloc(static_cast<size_t>(ro_cap) * sizeof(uint64_t), &tracker) ||
        !d_ro_gid.Alloc(static_cast<size_t>(ro_cap) * sizeof(uint32_t), &tracker)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }
    if (HipFail(hipMemsetAsync(d_ro_entries.ptr, 0xFF,
                               static_cast<size_t>(ro_cap) * sizeof(uint64_t), stream))) {
        return TENZZA_AGG_ERR_KERNEL_LAUNCH;
    }
    A8BuildReadOnlyProbeKernel<<<std::max<uint32_t>(1u, GridBlocksFor(out_groups)), kBlockThreads,
                                 0, stream>>>(ctx.keys, d_kept_reps, out_groups,
                                              d_ro_entries.As<uint64_t>(), d_ro_gid.As<uint32_t>(),
                                              ro_cap - 1ULL);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    const size_t soa_bytes = EstimateAggSoaBytes(ctx.aggs, out_groups, /*alloc_welford=*/false);
    DeviceBuf d_soa_buf(stream);
    if (!d_soa_buf.Alloc(soa_bytes, &tracker)) return TENZZA_AGG_ERR_DEVICE_ALLOC;
    BumpAlloc ba(d_soa_buf.As<uint8_t>(), d_soa_buf.bytes);
    AggSoaSet soa{};
    if (!AllocAndInitAggSoa(ctx.aggs, out_groups, ba, stream, soa, /*alloc_welford=*/false)) {
        return TENZZA_AGG_ERR_DEVICE_ALLOC;
    }

    DeviceBuf d_row_gids(stream);
    if (ctx.has_any_var || ctx.has_any_distinct) {
        if (!d_row_gids.Alloc(static_cast<size_t>(active_rows) * sizeof(uint32_t), &tracker)) {
            return TENZZA_AGG_ERR_DEVICE_ALLOC;
        }
    }

    const uint32_t rgrid = std::max<uint32_t>(1u, GridBlocksFor(active_rows));
    const uint32_t agrid = std::min<uint32_t>(kAggCombMaxBlocks, rgrid);
    A8ProbeAndAggregateKernel<<<agrid, kBlockThreads, 0, stream>>>(
        ctx.keys, ctx.aggs, d_act_rows, active_rows, d_ro_entries.As<uint64_t>(),
        d_ro_gid.As<uint32_t>(), ro_cap - 1ULL, soa,
        d_row_gids.ptr ? d_row_gids.As<uint32_t>() : nullptr);
    if (HipFail(hipGetLastError())) return TENZZA_AGG_ERR_KERNEL_LAUNCH;

    if (ctx.has_any_var) {
        if (!LaunchLocalVariancePass2(stream, agrid, ctx.aggs, d_act_rows,
                                      d_row_gids.As<uint32_t>(), active_rows, soa)) {
            return TENZZA_AGG_ERR_KERNEL_LAUNCH;
        }
    }
    if (ctx.has_any_distinct) {
        for (uint32_t a = 0u; a < ctx.aggs.num_aggs; ++a) {
            if (ctx.aggs.aggs[a].agg_op != TENZZA_AGG_OP_COUNT_DISTINCT) continue;
            const int32_t drc = ComputeCountDistinctForGroups(
                stream, sc.h_meta(), ctx.aggs.aggs[a], ctx.aggs.global_filter, d_act_rows,
                d_row_gids.As<uint32_t>(), active_rows, out_groups, soa.ptrs[a].u64_a, tracker);
            if (drc != TENZZA_AGG_OK) return drc;
        }
    }

    const int32_t mrc = MaterializeFinalOutputs(stream, sc.h_meta(), ctx, out_groups, d_kept_reps,
                                                soa, nullptr, /*use_welford_soa=*/false, result,
                                                tracker);
    if (mrc != TENZZA_AGG_OK) return mrc;
    result->executed_variant = TENZZA_AGG_VARIANT_A8_UNORDERED_LIMIT;
    result->spill_triggered = 0u;
    result->partitions_processed = 0u;
    return TENZZA_AGG_OK;
}


} // namespace tenzza::agg
