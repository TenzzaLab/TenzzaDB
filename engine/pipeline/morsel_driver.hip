// SPDX-License-Identifier: Apache-2.0
// Multi-stream overlapped MorselDriver implementation.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "pipeline/morsel_driver.hpp"
#include "pipeline/stream_ring.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/device_context.hpp"
#include "runtime/primitives_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>

namespace tenzza::pipeline {
namespace {

inline uint64_t SaturatingAdd(uint64_t a, uint64_t b) noexcept {
    return (b > std::numeric_limits<uint64_t>::max() - a) ? std::numeric_limits<uint64_t>::max()
                                                          : (a + b);
}

inline uint64_t PercentOf(uint64_t value, uint64_t pct) noexcept {
    return (value / 100ULL) * pct + ((value % 100ULL) * pct) / 100ULL;
}

bool CheckAndRelieveMemoryPressure(runtime::DeviceContext &dev_ctx,
                                   uint64_t threshold_pct,
                                   uint32_t &reclaim_triggers_inout) noexcept {
    if (threshold_pct == 0ULL || threshold_pct > 100ULL) return false;
    TenzzaMemoryArbitratorStats ms{};
    dev_ctx.Arbitrator().GetStats(&ms);
    const uint64_t budget = ms.effective_budget_bytes;
    if (budget == 0ULL) return false;

    const uint64_t used = SaturatingAdd(
        SaturatingAdd(ms.query_live_bytes, ms.scratch_live_bytes), ms.store_pinned_bytes);
    const uint64_t ceiling = PercentOf(budget, threshold_pct);
    if (used <= ceiling) return false;

    const uint64_t target_free = std::max<uint64_t>(used - ceiling, budget / 8ULL);
    uint64_t freed = 0ULL;
    (void)dev_ctx.Arbitrator().Reclaim(target_free, &freed);
    ++reclaim_triggers_inout;

    // Re-check whether memory pressure still warrants operator-level host spilling.
    dev_ctx.Arbitrator().GetStats(&ms);
    const uint64_t used_after = SaturatingAdd(
        SaturatingAdd(ms.query_live_bytes, ms.scratch_live_bytes), ms.store_pinned_bytes);
    return used_after > ceiling;
}

int32_t ExecuteMorselStages(PipelineOperator &op,
                            MorselExecutionContext &ctx,
                            MorselBatchState &state) {
    state.rows_in = ctx.range.row_count;
    if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;

    int32_t rc = op.StageAsyncIoH2D(ctx, state);
    if (rc != TENZZA_PRIM_OK) return rc;
    if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;

    rc = op.StageDecode(ctx, state);
    if (rc != TENZZA_PRIM_OK) return rc;
    if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;

    rc = op.StageCompute(ctx, state);
    if (rc != TENZZA_PRIM_OK) return rc;
    if (ctx.IsCancelled()) return TENZZA_PRIM_ERR_CANCELLED;

    rc = op.StageSpill(ctx, state);
    if (rc != TENZZA_PRIM_OK) return rc;
    return ctx.CheckCancelled();
}

} // namespace

int32_t MorselDriver::Run(const TenzzaMorselPlan &plan,
                          PipelineOperator &op,
                          const MorselDriverConfig &cfg,
                          MorselDriverStats *stats_out) const {
    MorselDriverStats stats{};
    auto publish_stats = [&](int32_t rc) -> int32_t {
        if (rc == TENZZA_PRIM_ERR_CANCELLED) {
            stats.cancelled = true;
        }
        if (stats_out != nullptr) {
            *stats_out = stats;
        }
        return rc;
    };

    const int32_t dev_rc = runtime::prim_core::ValidateDevice(cfg.device_id);
    if (dev_rc != TENZZA_PRIM_OK) {
        return publish_stats(dev_rc);
    }

    const uint64_t eff_tok = (cfg.cancel_token_handle != 0ULL)
                                 ? cfg.cancel_token_handle
                                 : runtime::GetActiveThreadCancelTokenHandle();

    std::optional<runtime::ScopedCancelTokenBind> token_bind;
    if (cfg.bind_cancel_token_to_thread && eff_tok != 0ULL &&
        eff_tok != runtime::GetActiveThreadCancelTokenHandle()) {
        token_bind.emplace(eff_tok);
    }

    if (eff_tok != 0ULL && runtime::IsCancelTokenTriggered(eff_tok)) {
        return publish_stats(TENZZA_PRIM_ERR_CANCELLED);
    }

    const volatile uint32_t *d_cancel_flag = nullptr;
    if (eff_tok != 0ULL) {
        (void)tenzza_cancel_token_device_flag(eff_tok, &d_cancel_flag);
    }

    runtime::DeviceContext &dev_ctx = runtime::GetDeviceContext(cfg.device_id);
    MorselScheduler scheduler(plan);
    stats.morsels_planned = scheduler.TotalMorsels();
    stats.used_resident_fast_path = (plan.adaptive_resident_fast_path != 0u);

    int32_t rc = op.Prepare(cfg.device_id, plan, cfg.query_id, eff_tok);
    if (rc != TENZZA_PRIM_OK) {
        return publish_stats(rc);
    }

    if (scheduler.TotalMorsels() == 0u) {
        rc = op.Finalize(cfg.device_id, eff_tok);
        return publish_stats(rc);
    }

    // Zero-overhead VRAM-resident whole-table fast path (avoids StreamRing setup).
    if (plan.adaptive_resident_fast_path != 0u) {
        TenzzaMorselRange range{};
        (void)scheduler.Next(&range);

        MorselExecutionContext ctx{};
        ctx.device_id = cfg.device_id;
        ctx.query_id = cfg.query_id;
        ctx.cancel_token_handle = eff_tok;
        ctx.d_cancel_flag = d_cancel_flag;
        ctx.range = range;
        ctx.stream = nullptr;
        ctx.arbitrator = &dev_ctx.Arbitrator();
        ctx.spill_manager = &dev_ctx.SpillManager();

        MorselBatchState state{};
        state.memory_pressure = CheckAndRelieveMemoryPressure(
            dev_ctx, cfg.spill_pressure_threshold_pct, stats.reclaim_triggers);

        rc = ExecuteMorselStages(op, ctx, state);
        if (rc == TENZZA_PRIM_OK) {
            rc = runtime::WaitStreamCooperative(nullptr, eff_tok);
        }
        if (rc == TENZZA_PRIM_OK) {
            ++stats.morsels_completed;
            stats.total_rows_processed += range.row_count;
            stats.total_bytes_staged += state.bytes_staged;
            stats.total_bytes_spilled += state.bytes_spilled;
        }
        op.ReleaseSlotState(cfg.device_id, state);
        if (rc != TENZZA_PRIM_OK) {
            return publish_stats(rc);
        }
        rc = op.Finalize(cfg.device_id, eff_tok);
        return publish_stats(rc);
    }

    // Overlapped multi-stream morsel streaming path (2..3 non-blocking streams).
    const uint32_t ring_streams =
        std::clamp<uint32_t>(plan.num_streams, StreamRing::kMinOverlappedStreams,
                             StreamRing::kMaxStreams);
    StreamRing ring;
    rc = ring.Init(cfg.device_id, ring_streams);
    if (rc != TENZZA_PRIM_OK) {
        return publish_stats(rc);
    }
    if (cfg.fence_default_stream) {
        rc = ring.FenceAfterDefaultStream();
        if (rc != TENZZA_PRIM_OK) {
            return publish_stats(rc);
        }
    }

    std::array<MorselBatchState, StreamRing::kMaxStreams> slot_states{};
    std::array<uint64_t, StreamRing::kMaxStreams> slot_rows{};
    std::array<bool, StreamRing::kMaxStreams> slot_active{};

    auto release_all_active_slots = [&]() noexcept {
        for (uint32_t s = 0u; s < ring_streams; ++s) {
            if (slot_active[s]) {
                if (hipStream_t st = ring.Stream(s)) {
                    (void)hipStreamSynchronize(st);
                    (void)hipGetLastError();
                }
                op.ReleaseSlotState(cfg.device_id, slot_states[s]);
                slot_rows[s] = 0ULL;
                slot_active[s] = false;
            }
        }
    };

    auto retire_slot = [&](uint32_t slot) -> int32_t {
        if (!slot_active[slot]) return TENZZA_PRIM_OK;
        const int32_t wrc = ring.WaitSlot(slot, eff_tok);
        if (wrc == TENZZA_PRIM_OK) {
            ++stats.morsels_completed;
            stats.total_rows_processed += slot_rows[slot];
            stats.total_bytes_staged += slot_states[slot].bytes_staged;
            stats.total_bytes_spilled += slot_states[slot].bytes_spilled;
        }
        op.ReleaseSlotState(cfg.device_id, slot_states[slot]);
        slot_rows[slot] = 0ULL;
        slot_active[slot] = false;
        return wrc;
    };

    TenzzaMorselRange range{};
    while (scheduler.Next(&range)) {
        if (eff_tok != 0ULL && runtime::IsCancelTokenTriggered(eff_tok)) {
            release_all_active_slots();
            return publish_stats(TENZZA_PRIM_ERR_CANCELLED);
        }

        const uint32_t slot = range.stream_slot % ring_streams;
        if (slot_active[slot]) {
            rc = retire_slot(slot);
            if (rc != TENZZA_PRIM_OK) {
                release_all_active_slots();
                return publish_stats(rc);
            }
        }

        MorselBatchState &state = slot_states[slot];
        state.ResetCounters();
        state.memory_pressure = CheckAndRelieveMemoryPressure(
            dev_ctx, cfg.spill_pressure_threshold_pct, stats.reclaim_triggers);

        MorselExecutionContext ctx{};
        ctx.device_id = cfg.device_id;
        ctx.query_id = cfg.query_id;
        ctx.cancel_token_handle = eff_tok;
        ctx.d_cancel_flag = d_cancel_flag;
        ctx.range = range;
        ctx.stream = ring.Stream(slot);
        ctx.arbitrator = &dev_ctx.Arbitrator();
        ctx.spill_manager = &dev_ctx.SpillManager();

        rc = ExecuteMorselStages(op, ctx, state);
        if (rc != TENZZA_PRIM_OK) {
            op.ReleaseSlotState(cfg.device_id, state);
            release_all_active_slots();
            return publish_stats(rc);
        }

        rc = ring.RecordSlot(slot);
        if (rc != TENZZA_PRIM_OK) {
            op.ReleaseSlotState(cfg.device_id, state);
            release_all_active_slots();
            return publish_stats(rc);
        }
        slot_rows[slot] = range.row_count;
        slot_active[slot] = true;
    }

    // Drain remaining in-flight streams cooperatively.
    for (uint32_t s = 0u; s < ring_streams; ++s) {
        if (!slot_active[s]) continue;
        rc = retire_slot(s);
        if (rc != TENZZA_PRIM_OK) {
            release_all_active_slots();
            return publish_stats(rc);
        }
    }

    rc = op.Finalize(cfg.device_id, eff_tok);
    return publish_stats(rc);
}

} // namespace tenzza::pipeline
