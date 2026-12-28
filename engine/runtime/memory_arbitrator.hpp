// SPDX-License-Identifier: Apache-2.0
// Per-device unified MemoryArbitrator: query-scoped leases, hot slab arena reuse,
// dynamic headroom-aware peak VRAM governance, and 3-tier reclamation
// (Tier 1 idle slabs/scratch -> Tier 2 unpinned store LRU -> Tier 3 host spill signal).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_primitives_api.h"
#include "common/runtime_utils/memory_arbitrator_core.hpp"
#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/host_spill.hpp"
#include "runtime/workspace_policy.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tenzza::runtime {

class MemoryArbitrator {
public:
    MemoryArbitrator(int32_t device_id,
                     const hw::GpuDeviceProfile &profile,
                     HostSpillManager &spill_manager);
    ~MemoryArbitrator() = default;

    MemoryArbitrator(const MemoryArbitrator &) = delete;
    MemoryArbitrator &operator=(const MemoryArbitrator &) = delete;

    // Query lease lifecycle (called by tenzza_mem_begin_query / tenzza_mem_end_query).
    int32_t BeginQuery(uint64_t query_id, uint64_t soft_quota_bytes);
    int32_t EndQuery(uint64_t query_id);

    // Unified device allocation & release (serves both tenzza_mem_*_for_query and tenzza_device_*).
    int32_t Alloc(uint64_t query_id, uint64_t bytes, int32_t pool_class, void **d_ptr_out);
    int32_t Free(uint64_t query_id, void *d_ptr);
    int32_t FreeOnStream(uint64_t query_id, void *d_ptr, hipStream_t stream);
    uint64_t DrainDeferredFrees(bool sync_all);

    // Budget override (0 = auto) and 3-tier reclamation.
    int32_t SetBudget(uint64_t budget_bytes);
    int32_t Reclaim(uint64_t target_free_bytes, uint64_t *freed_bytes_out);

    // Telemetry & idle slab management.
    void GetStats(TenzzaMemoryArbitratorStats *out) const;
    uint64_t EffectiveBudgetBytes() const noexcept;
    uint64_t ExplicitBudgetBytes() const noexcept;
    uint64_t CachedIdleBytes() const noexcept;
    uint64_t TrimIdleByBytes(uint64_t target_free_bytes);
    uint64_t ColdUploadHeadroomBytes() const noexcept;

private:
    using PoolArenaExtent = tenzza::common::runtime_utils::PoolArenaExtent;
    using PoolArenaSlab = tenzza::common::runtime_utils::PoolArenaSlab;
    using LiveAllocMeta = tenzza::common::runtime_utils::LiveAllocMeta;
    using QueryLease = tenzza::common::runtime_utils::QueryLease;
    using RuntimeEnvConfig = tenzza::common::runtime_utils::RuntimeEnvConfig;

    struct DeferredFreeEntry {
        void *ptr = nullptr;
        hipEvent_t ev = nullptr;
        uint64_t query_id = 0ULL;
    };

    RuntimeEnvConfig ReadEnvConfig() const noexcept;
    uint64_t SampleExternalVramOutsideLock(uint64_t store_live, uint64_t scratch_live) const;
    workspace::DynamicPoolLimits ComputeLimitsOutsideLock(const RuntimeEnvConfig &env) const;
    int32_t FreeImmediate(uint64_t query_id, void *d_ptr, uint64_t *standalone_freed_out = nullptr);
    uint64_t TrimIdleByBytesNoDrain(uint64_t target_free_bytes);
    hipEvent_t AcquireDeferredEvent();
    void RecycleDeferredEvent(hipEvent_t ev);
    void *ArenaAllocLocked(uint64_t query_id, int32_t pool_class, uint64_t req_bytes,
                           uint64_t need_bytes);
    static void ArenaFreeExtentLocked(PoolArenaSlab &slab, uint64_t off, uint64_t len);
    uint64_t ArenaIdleBytesLocked() const noexcept;
    uint64_t EvictIdleSlabsLocked(uint64_t target_free_bytes, std::vector<void *> &to_free);
    void FreeDevicePtrList(const std::vector<void *> &to_free) const;
    void AddLiveLocked(uint64_t query_id, int32_t pool_class, uint64_t bytes);
    void SubLiveLocked(uint64_t query_id, int32_t pool_class, uint64_t bytes);

    int32_t device_id_ = 0;
    hw::GpuDeviceProfile profile_{};
    uint64_t baseline_external_vram_bytes_ = 0ULL;
    mutable std::atomic<uint64_t> cached_external_vram_bytes_{0ULL};
    mutable std::atomic<int64_t> cached_external_vram_ms_{0LL};
    HostSpillManager &spill_manager_;

    mutable std::mutex mu_;
    std::unordered_map<void *, LiveAllocMeta> allocs_;
    std::unordered_map<uint64_t, QueryLease> queries_;
    std::vector<PoolArenaSlab> slabs_;

    uint64_t next_slab_id_ = 0ULL;
    uint64_t use_seq_ = 0ULL;
    uint64_t total_live_bytes_ = 0ULL;
    uint64_t query_live_bytes_ = 0ULL;
    uint64_t query_peak_bytes_ = 0ULL;
    uint64_t scratch_arb_live_bytes_ = 0ULL;
    uint64_t store_arb_live_bytes_ = 0ULL;
    uint64_t standalone_live_bytes_ = 0ULL;
    uint64_t total_slab_bytes_ = 0ULL;
    uint64_t pending_slab_bytes_ = 0ULL;

    std::atomic<uint64_t> explicit_budget_bytes_{0ULL};
    std::atomic<uint64_t> driver_alloc_count_{0ULL};
    std::atomic<uint64_t> slab_reuse_count_{0ULL};
    std::atomic<uint64_t> reclaim_tier1_count_{0ULL};
    std::atomic<uint64_t> reclaim_tier2_count_{0ULL};
    std::atomic<uint64_t> reclaim_tier3_spill_count_{0ULL};

    // Stream-ordered deferred frees and immortal pooled completion events.
    // Lock order: drain_sync_mu_ -> deferred_mu_; never acquired while holding mu_.
    static constexpr size_t kMaxDeferredFrees = 64u;
    mutable std::mutex drain_sync_mu_;
    mutable std::mutex deferred_mu_;
    std::condition_variable deferred_drain_cv_;
    std::vector<DeferredFreeEntry> deferred_frees_;
    std::vector<hipEvent_t> deferred_event_pool_;
    std::atomic<size_t> deferred_free_count_{0u};
    std::atomic<uint32_t> deferred_in_flight_{0u};
};

// Cross-device helper used by tenzza_device_vram_stats and tenzza_pool_trim.
void GetGlobalDeviceVramStats(uint64_t *live_bytes_out, uint64_t *peak_bytes_out);
void TrimAllDevicePoolsToKeepBytes(uint64_t keep_bytes);

// Cached per-device total physical VRAM lookup (single driver query per device via
// GpuDeviceProfile; returns 0 if unavailable).
inline uint64_t QueryDeviceTotalVramBytesCached(int32_t device_id = -1) {
    return hw::GetGpuDeviceProfile(device_id).total_vram_bytes;
}

// Single centralized effective free VRAM headroom helper for operator scratch sizing.
// Honors BOTH physical free device VRAM (plus reusable idle query-pool slabs) AND any
// active MemoryArbitrator effective budget ceiling:
//   eff_free = min(device_free + query_pool_cached_bytes,
//                  max(0, effective_budget_bytes - (store_live + query_live + scratch_live)))
//
// Out-parameters (all optional):
//   *arb_rem_out:    remaining arbitrator budget bytes (UINT64_MAX if no budget active)
//   *total_vram_out: physical device total VRAM from driver query (0 if driver query failed)
//   *have_free_out:  true iff either physical free VRAM OR an active arbitrator budget was read
//
// Lock-order contract: MUST NEVER be called while holding MemoryArbitrator::mu_ or
// GpuStoreManager::mu (invokes tenzza_mem_arbitrator_stats -> MemoryArbitrator::GetStats()).
inline uint64_t QueryEffectiveFreeVramBytes(int32_t device_id,
                                            uint64_t *arb_rem_out = nullptr,
                                            uint64_t *total_vram_out = nullptr,
                                            bool *have_free_out = nullptr) {
    if (device_id < 0) {
        int cur = 0;
        if (hipGetDevice(&cur) == hipSuccess && cur >= 0) {
            device_id = static_cast<int32_t>(cur);
        } else {
            (void)hipGetLastError();
            device_id = 0;
        }
    }

    int prev_dev = -1;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess && prev_dev >= 0);
    if (!have_prev) (void)hipGetLastError();
    bool switched = false;
    bool dev_ready = true;
    if (!have_prev || prev_dev != device_id) {
        if (hipSetDevice(device_id) == hipSuccess) {
            switched = true;
        } else {
            (void)hipGetLastError();
            dev_ready = false;
        }
    }

    size_t free_b = 0u;
    size_t total_b = 0u;
    bool have_hip = false;
    if (dev_ready) {
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
            have_hip = true;
        } else {
            (void)hipGetLastError();
        }
    }
    if (switched && have_prev) {
        if (hipSetDevice(prev_dev) != hipSuccess) (void)hipGetLastError();
    }

    TenzzaMemoryArbitratorStats mst{};
    const bool have_arb =
        (tenzza_mem_arbitrator_stats(device_id, &mst) == TENZZA_PRIM_OK);
    const uint64_t idle_pool =
        have_arb ? mst.query_pool_cached_bytes : tenzza_pool_idle_bytes(device_id);
    const uint64_t free_u64 = static_cast<uint64_t>(free_b);
    const uint64_t phys_avail =
        have_hip
            ? ((free_u64 > std::numeric_limits<uint64_t>::max() - idle_pool)
                   ? std::numeric_limits<uint64_t>::max()
                   : (free_u64 + idle_pool))
            : 0ULL;

    uint64_t eff_free = phys_avail;
    uint64_t arb_rem = std::numeric_limits<uint64_t>::max();
    bool have_free = have_hip;
    if (have_arb && mst.effective_budget_bytes > 0ULL) {
        uint64_t used_b = mst.store_live_bytes;
        used_b = (mst.query_live_bytes > std::numeric_limits<uint64_t>::max() - used_b)
                     ? std::numeric_limits<uint64_t>::max()
                     : (used_b + mst.query_live_bytes);
        used_b = (mst.scratch_live_bytes > std::numeric_limits<uint64_t>::max() - used_b)
                     ? std::numeric_limits<uint64_t>::max()
                     : (used_b + mst.scratch_live_bytes);
        arb_rem = (mst.effective_budget_bytes > used_b)
                      ? (mst.effective_budget_bytes - used_b)
                      : 0ULL;
        eff_free = have_hip ? std::min<uint64_t>(phys_avail, arb_rem) : arb_rem;
        have_free = true;
    }

    if (arb_rem_out) *arb_rem_out = arb_rem;
    if (total_vram_out) *total_vram_out = have_hip ? static_cast<uint64_t>(total_b) : 0ULL;
    if (have_free_out) *have_free_out = have_free;
    return eff_free;
}

} // namespace tenzza::runtime
