// SPDX-License-Identifier: Apache-2.0
// Per-device unified MemoryArbitrator: query-scoped leases, hot slab arena reuse,
// dynamic headroom-aware peak VRAM governance, and 3-tier reclamation
// (Tier 1 idle slabs/scratch -> Tier 2 unpinned store LRU -> Tier 3 host spill signal).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "tenzza_primitives_api.h"
#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_device_profile.hpp"
#include "runtime/host_spill.hpp"
#include "runtime/workspace_policy.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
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
    uint64_t TrimIdleToKeepBytes(uint64_t keep_bytes);
    uint64_t ColdUploadHeadroomBytes() const noexcept;

private:
    struct PoolArenaExtent {
        uint64_t off = 0ULL;
        uint64_t len = 0ULL;
    };

    struct PoolArenaSlab {
        uint64_t id = 0ULL;
        uint8_t *base = nullptr;
        uint64_t bytes = 0ULL;
        uint64_t used_bytes = 0ULL;
        uint64_t last_use_seq = 0ULL;
        std::vector<PoolArenaExtent> free_extents; // ascending by off, always coalesced
    };

    struct LiveAllocMeta {
        uint64_t req_bytes = 0ULL;
        uint64_t alloc_bytes = 0ULL;
        uint64_t slab_id = 0ULL; // 0 == standalone unpooled hipMalloc
        uint64_t slab_off = 0ULL;
        uint64_t query_id = 0ULL;
        int32_t pool_class = static_cast<int32_t>(TENZZA_MEM_POOL_QUERY);
        int32_t _pad = 0;
    };

    struct QueryLease {
        uint64_t query_id = 0ULL;
        uint64_t soft_quota_bytes = 0ULL;
        uint64_t live_bytes = 0ULL;
        uint64_t peak_bytes = 0ULL;
    };

    struct RuntimeEnvConfig {
        uint64_t force_oom_bytes = 0ULL;
        uint64_t vram_limit_bytes = 0ULL;
        uint64_t pool_max_override_bytes = 0ULL;
        bool pool_disabled = false;
    };

    struct DeferredFreeEntry {
        void *ptr = nullptr;
        hipEvent_t ev = nullptr;
        uint64_t query_id = 0ULL;
    };

    RuntimeEnvConfig ReadEnvConfig() const noexcept;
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

} // namespace tenzza::runtime
