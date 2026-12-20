// SPDX-License-Identifier: Apache-2.0
// Per-device VRAM-aware GpuAdmissionGate implementation & C ABI exports (3 symbols).
// Portable across NVIDIA CUDA and AMD ROCm HIP (zero vendor-specific APIs).
#include "runtime/admission_gate.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/device_context.hpp"
#include "runtime/primitives_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace tenzza::runtime {
namespace {

constexpr uint64_t kMiB = 1ULL << 20;
constexpr uint64_t kRowGroupRows = 122880ULL;
constexpr uint64_t kMaxFastLaneConcurrency = 8ULL;
constexpr uint64_t kFastLaneCapBytes = 512ULL * kMiB;
constexpr uint64_t kFastLaneMinBytes = 16ULL * kMiB;
constexpr uint64_t kMorselQuotaCapBytes = 256ULL * kMiB;
constexpr uint64_t kMorselQuotaFloorBytes = 32ULL * kMiB;

struct AdmissionGateRegistry {
    static constexpr int32_t kFastSlots = 16;
    std::mutex mu;
    std::array<std::atomic<GpuAdmissionGate *>, kFastSlots> fast{};
    std::unordered_map<int32_t, GpuAdmissionGate *> overflow;

    AdmissionGateRegistry() {
        for (auto &slot : fast) {
            slot.store(nullptr, std::memory_order_relaxed);
        }
    }
};

AdmissionGateRegistry &GetGateRegistry() {
    static auto *reg = new AdmissionGateRegistry();
    return *reg;
}

} // namespace

GpuAdmissionGate::GpuAdmissionGate(int32_t device_id) noexcept : device_id_(device_id) {}

GpuAdmissionGate::HeadroomSnapshot GpuAdmissionGate::QueryHeadroomOutsideLock() const {
    HeadroomSnapshot snap{};
    DeviceContext &ctx = GetDeviceContext(device_id_);
    TenzzaMemoryArbitratorStats mst{};
    ctx.Arbitrator().GetStats(&mst);

    snap.total_vram = mst.total_vram_bytes ? mst.total_vram_bytes : (8192ULL * kMiB);
    snap.explicit_budget = ctx.Arbitrator().ExplicitBudgetBytes();
    const uint64_t soft_ceiling =
        mst.effective_budget_bytes
            ? mst.effective_budget_bytes
            : ((snap.total_vram / 100ULL) * 78ULL + ((snap.total_vram % 100ULL) * 78ULL) / 100ULL);

    if (mst.store_live_bytes < soft_ceiling) {
        snap.base_headroom = soft_ceiling - mst.store_live_bytes;
    } else if (mst.store_pinned_bytes < soft_ceiling) {
        // Unpinned store entries above soft_ceiling can be evicted on demand.
        snap.base_headroom = soft_ceiling - mst.store_pinned_bytes;
    } else {
        snap.base_headroom = 0ULL;
    }

    uint64_t fast_thresh =
        std::min<uint64_t>(kFastLaneCapBytes, std::max<uint64_t>(kFastLaneMinBytes, snap.total_vram / 16ULL));
    if (snap.explicit_budget > 0ULL) {
        fast_thresh = std::min<uint64_t>(fast_thresh, snap.explicit_budget / 4ULL);
    }
    snap.fast_lane_threshold = fast_thresh;

    uint64_t morsel_q = std::min<uint64_t>(
        kMorselQuotaCapBytes, std::max<uint64_t>(kMorselQuotaFloorBytes, snap.base_headroom / 4ULL));
    if (snap.base_headroom > 0ULL && snap.base_headroom < kMorselQuotaFloorBytes) {
        morsel_q = std::max<uint64_t>(kMiB, snap.base_headroom / 2ULL);
    }
    snap.min_morsel_quota = morsel_q;
    return snap;
}

uint64_t GpuAdmissionGate::ComputeRecommendedMorselRows(uint64_t quota_bytes,
                                                        uint64_t explicit_budget) noexcept {
    // Estimate ~64 bytes/row working set per morsel; align cleanly to RowGroup size (122,880 rows).
    const uint64_t eff_quota =
        (explicit_budget > 0ULL && explicit_budget < quota_bytes) ? explicit_budget : quota_bytes;
    const uint64_t raw_rows = eff_quota / 64ULL;
    if (eff_quota >= 256ULL * kMiB) {
        return 32ULL * kRowGroupRows; // 3,932,160 (~4M)
    }
    if (eff_quota >= 128ULL * kMiB) {
        return 16ULL * kRowGroupRows; // 1,966,080 (~2M)
    }
    if (eff_quota >= 64ULL * kMiB) {
        return 9ULL * kRowGroupRows; // 1,105,920 (~1.1M)
    }
    if (raw_rows >= kRowGroupRows) {
        const uint64_t rgs = std::max<uint64_t>(1ULL, std::min<uint64_t>(8ULL, raw_rows / kRowGroupRows));
        return rgs * kRowGroupRows;
    }
    return std::max<uint64_t>(65536ULL, raw_rows);
}

uint64_t GpuAdmissionGate::NextGrantIdLocked() noexcept {
    uint64_t id = next_grant_id_++;
    if (id == 0ULL) {
        id = next_grant_id_++;
    }
    return id;
}

int32_t GpuAdmissionGate::Acquire(const TenzzaAdmissionRequest &req,
                                  TenzzaAdmissionGrant *grant_out) {
    if (!grant_out) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    std::memset(grant_out, 0, sizeof(*grant_out));

    if (req.cancel_token_handle != 0ULL && IsCancelTokenTriggered(req.cancel_token_handle)) {
        return TENZZA_PRIM_ERR_CANCELLED;
    }

    HeadroomSnapshot snap = QueryHeadroomOutsideLock();
    const bool has_deadline = (req.timeout_ms > 0u);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(req.timeout_ms);

    std::unique_lock<std::mutex> lk(mu_);
    bool entered_wait = false;

    auto finish_grant = [&](uint8_t lane, uint64_t granted_bytes, uint8_t use_morsel,
                            uint64_t morsel_rows) -> int32_t {
        if (entered_wait && queued_waiters_ > 0ULL) {
            --queued_waiters_;
        }
        const uint64_t gid = NextGrantIdLocked();
        ActiveGrant g{};
        g.query_id = req.query_id;
        g.reserved_bytes = granted_bytes;
        g.lane = lane;
        active_grants_.emplace(gid, g);

        if (lane == static_cast<uint8_t>(TENZZA_ADMISSION_LANE_FAST)) {
            ++active_fast_grants_;
            ++fast_lane_admitted_;
        } else {
            ++active_heavy_grants_;
            if (lane == static_cast<uint8_t>(TENZZA_ADMISSION_LANE_MORSEL_SPILL)) {
                ++morsel_spill_admitted_;
            } else {
                ++heavy_lane_admitted_;
            }
        }
        reserved_vram_bytes_ += granted_bytes;

        grant_out->grant_id = gid;
        grant_out->granted_vram_bytes = granted_bytes;
        grant_out->recommended_morsel_rows = morsel_rows;
        grant_out->lane = lane;
        grant_out->use_morsel_pipeline = use_morsel;
        return TENZZA_PRIM_OK;
    };

    for (;;) {
        if (req.cancel_token_handle != 0ULL && IsCancelTokenTriggered(req.cancel_token_handle)) {
            if (entered_wait) {
                if (queued_waiters_ > 0ULL) --queued_waiters_;
                ++cancelled_while_waiting_;
            }
            return TENZZA_PRIM_ERR_CANCELLED;
        }

        // 1. Fast Lane: small interactive queries bypass heavy lane saturation completely.
        if (req.estimated_vram_bytes <= snap.fast_lane_threshold) {
            if (active_fast_grants_ < kMaxFastLaneConcurrency) {
                return finish_grant(static_cast<uint8_t>(TENZZA_ADMISSION_LANE_FAST),
                                    req.estimated_vram_bytes, 0u, 0ULL);
            }
        } else {
            const uint64_t avail = (snap.base_headroom > reserved_vram_bytes_)
                                       ? (snap.base_headroom - reserved_vram_bytes_)
                                       : 0ULL;

            // 2. Heavy Lane: fits cleanly within available headroom without spilling.
            if (req.estimated_vram_bytes <= avail) {
                return finish_grant(static_cast<uint8_t>(TENZZA_ADMISSION_LANE_HEAVY),
                                    req.estimated_vram_bytes, 0u, 0ULL);
            }

            // 3. Morsel Spill Negotiation: bounded quota when query exceeds headroom or tight budget.
            if (req.allow_morsel_spill != 0u) {
                const uint64_t spill_cap =
                    (snap.explicit_budget > 0ULL)
                        ? std::min<uint64_t>(
                              kMorselQuotaCapBytes,
                              std::max<uint64_t>(snap.min_morsel_quota, snap.base_headroom / 2ULL))
                        : kMorselQuotaCapBytes;
                if (avail >= snap.min_morsel_quota) {
                    const uint64_t granted = std::min<uint64_t>(spill_cap, avail);
                    const uint64_t rows = ComputeRecommendedMorselRows(granted, snap.explicit_budget);
                    return finish_grant(static_cast<uint8_t>(TENZZA_ADMISSION_LANE_MORSEL_SPILL),
                                        granted, 1u, rows);
                }
                if (active_heavy_grants_ == 0ULL && active_fast_grants_ == 0ULL) {
                    // Tight explicit budget with zero active queries: never deadlock.
                    const uint64_t granted =
                        (avail > 0ULL) ? std::min<uint64_t>(spill_cap, avail)
                                       : std::max<uint64_t>(kMiB, snap.min_morsel_quota);
                    const uint64_t rows = ComputeRecommendedMorselRows(granted, snap.explicit_budget);
                    return finish_grant(static_cast<uint8_t>(TENZZA_ADMISSION_LANE_MORSEL_SPILL),
                                        granted, 1u, rows);
                }
            } else if (req.estimated_vram_bytes > snap.base_headroom && active_heavy_grants_ == 0ULL) {
                // Non-spillable query exceeds total device budget with no active heavy queries to wait on.
                if (entered_wait && queued_waiters_ > 0ULL) {
                    --queued_waiters_;
                }
                return TENZZA_PRIM_ERR_DEVICE_ALLOC;
            }
        }

        // 4. Interruptible Queued Wait (1ms CV wakeups checking cancellation token & timeout).
        if (!entered_wait) {
            entered_wait = true;
            ++queued_waiters_;
            ++total_wait_events_;
        }
        if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
            if (queued_waiters_ > 0ULL) --queued_waiters_;
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        cv_.wait_for(lk, std::chrono::microseconds(500));
        if (req.cancel_token_handle != 0ULL && IsCancelTokenTriggered(req.cancel_token_handle)) {
            if (queued_waiters_ > 0ULL) --queued_waiters_;
            ++cancelled_while_waiting_;
            return TENZZA_PRIM_ERR_CANCELLED;
        }
        lk.unlock();
        snap = QueryHeadroomOutsideLock();
        lk.lock();
    }
}

int32_t GpuAdmissionGate::Release(uint64_t grant_id) {
    if (grant_id == 0ULL) {
        return TENZZA_PRIM_OK;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = active_grants_.find(grant_id);
        if (it == active_grants_.end()) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        const ActiveGrant g = it->second;
        active_grants_.erase(it);
        if (g.lane == static_cast<uint8_t>(TENZZA_ADMISSION_LANE_FAST)) {
            if (active_fast_grants_ > 0ULL) --active_fast_grants_;
        } else {
            if (active_heavy_grants_ > 0ULL) --active_heavy_grants_;
        }
        reserved_vram_bytes_ = (reserved_vram_bytes_ >= g.reserved_bytes)
                                   ? (reserved_vram_bytes_ - g.reserved_bytes)
                                   : 0ULL;
    }
    cv_.notify_all();
    return TENZZA_PRIM_OK;
}

void GpuAdmissionGate::GetStats(TenzzaAdmissionStats *stats_out) const {
    if (!stats_out) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    stats_out->fast_lane_admitted = fast_lane_admitted_;
    stats_out->heavy_lane_admitted = heavy_lane_admitted_;
    stats_out->morsel_spill_admitted = morsel_spill_admitted_;
    stats_out->queued_waiters = queued_waiters_;
    stats_out->total_wait_events = total_wait_events_;
    stats_out->cancelled_while_waiting = cancelled_while_waiting_;
    stats_out->active_grants = static_cast<uint64_t>(active_grants_.size());
    stats_out->reserved_vram_bytes = reserved_vram_bytes_;
}

GpuAdmissionGate &GetAdmissionGate(int32_t device_id) {
    if (device_id < 0) {
        device_id = 0;
    }
    auto &reg = GetGateRegistry();
    if (device_id < AdmissionGateRegistry::kFastSlots) {
        const auto idx = static_cast<size_t>(device_id);
        if (GpuAdmissionGate *existing = reg.fast[idx].load(std::memory_order_acquire)) {
            return *existing;
        }
        std::lock_guard<std::mutex> lk(reg.mu);
        if (GpuAdmissionGate *existing = reg.fast[idx].load(std::memory_order_relaxed)) {
            return *existing;
        }
        auto *created = new GpuAdmissionGate(device_id);
        reg.fast[idx].store(created, std::memory_order_release);
        return *created;
    }
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.overflow.find(device_id);
    if (it != reg.overflow.end()) {
        return *it->second;
    }
    auto *created = new GpuAdmissionGate(device_id);
    reg.overflow.emplace(device_id, created);
    return *created;
}

} // namespace tenzza::runtime

// ============================================================================
// Pure-C ABI Exports: GpuAdmissionGate (3 symbols)
// ============================================================================

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_admission_acquire(
    int32_t device_id, const TenzzaAdmissionRequest *req, TenzzaAdmissionGrant *grant_out) {
    using namespace tenzza::runtime::prim_core;
    if (!req || !grant_out) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) {
        return dev_rc;
    }
    return tenzza::runtime::GetAdmissionGate(device_id).Acquire(*req, grant_out);
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_admission_release(int32_t device_id,
                                                                   uint64_t grant_id) {
    using namespace tenzza::runtime::prim_core;
    if (grant_id == 0ULL) {
        return TENZZA_PRIM_OK;
    }
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) {
        return dev_rc;
    }
    return tenzza::runtime::GetAdmissionGate(device_id).Release(grant_id);
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_admission_stats(int32_t device_id,
                                                                 TenzzaAdmissionStats *stats_out) {
    using namespace tenzza::runtime::prim_core;
    if (!stats_out) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) {
        return dev_rc;
    }
    tenzza::runtime::GetAdmissionGate(device_id).GetStats(stats_out);
    return TENZZA_PRIM_OK;
}
