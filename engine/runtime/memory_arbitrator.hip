// SPDX-License-Identifier: Apache-2.0
// Budget-source metadata reporting in GetStats is licensed under LicenseRef-MITNAR-1.0.
// Per-device unified MemoryArbitrator implementation & C ABI exports (7 symbols).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#include "runtime/memory_arbitrator.hpp"
#include "runtime/device_context.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tenzza::runtime {
namespace {

constexpr uint64_t kPoolArenaAlignBytes = workspace::alignment;
constexpr uint64_t kPoolMinBlockBytes = 4096ULL;
constexpr uint64_t kPoolHeadroomCheckMinBytes = 32ULL << 20;
constexpr uint64_t kLargeIdleSlabCheckBytes = 64ULL << 20;

// Internal non-ABI budget-source metadata carried in TenzzaMemoryArbitratorStats::_pad[0].
// Zero means legacy engine / Metal / unknown source -> caller conservatively forbids borrowing.
constexpr uint8_t kArbBudgetMetaKnownFlag = 0x01u;
constexpr uint8_t kArbBudgetMetaApiOverrideFlag = 0x02u;
constexpr uint8_t kArbBudgetMetaEnvVramOnlyFlag = 0x04u;
constexpr uint8_t kArbBudgetMetaEnvBaseBorrowPermittedFlag = 0x08u;

uint64_t ParseEnvU64OrZero(const char *name) {
    const char *raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return 0ULL;
    char *end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (end == raw || !end || *end != '\0') return 0ULL;
    return static_cast<uint64_t>(val);
}

uint64_t MiBToBytesClamped(uint64_t mb) {
    if (mb == 0ULL) return 0ULL;
    if (mb > (std::numeric_limits<uint64_t>::max() >> 20u)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return mb << 20u;
}

uint64_t AlignArenaBytes(uint64_t req) {
    if (req == 0ULL) return 0ULL;
    if (req > std::numeric_limits<uint64_t>::max() - (kPoolArenaAlignBytes - 1ULL)) return req;
    return (req + kPoolArenaAlignBytes - 1ULL) & ~(kPoolArenaAlignBytes - 1ULL);
}

struct GlobalVramCounters {
    std::atomic<uint64_t> live{0ULL};
    std::atomic<uint64_t> peak{0ULL};
    std::atomic<uint64_t> deferred_pending{0ULL};
};

GlobalVramCounters &GetGlobalVramCounters() {
    static auto *c = new GlobalVramCounters();
    return *c;
}

void RecordGlobalAlloc(uint64_t bytes) {
    auto &g = GetGlobalVramCounters();
    const uint64_t now = g.live.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    uint64_t prev = g.peak.load(std::memory_order_relaxed);
    while (now > prev && !g.peak.compare_exchange_weak(prev, now, std::memory_order_relaxed)) {
    }
}

void RecordGlobalFree(uint64_t bytes) {
    auto &g = GetGlobalVramCounters();
    uint64_t cur = g.live.load(std::memory_order_relaxed);
    while (cur > 0ULL) {
        const uint64_t next = (cur >= bytes) ? (cur - bytes) : 0ULL;
        if (g.live.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
            break;
        }
    }
}

struct QueryRouter {
    std::mutex mu;
    std::unordered_map<uint64_t, int32_t> query_to_device;
    std::atomic<uint64_t> next_query_id{1ULL};
};

QueryRouter &GetQueryRouter() {
    static auto *router = new QueryRouter();
    return *router;
}

uint64_t QueryStoreLiveBytesForDevice(int32_t device_id) {
    if (device_id != 0) return 0ULL;
    return tenzza::storage::internal::Store().UsedBytes();
}

uint64_t QueryStorePinnedBytesForDevice(int32_t device_id) {
    if (device_id != 0) return 0ULL;
    return tenzza::storage::internal::Store().PinnedBytes();
}

uint64_t QueryScratchLiveBytesForDevice(int32_t device_id) {
    if (device_id != 0) return 0ULL;
    return tenzza::runtime::arena_pool::ArenaPool().ResidentScratchBytes();
}

bool ExceedsHardVramLimit(uint64_t force_oom_bytes, uint64_t vram_limit_bytes,
                          uint64_t live_bytes, uint64_t req_bytes) {
    if (force_oom_bytes > 0ULL &&
        (req_bytes >= force_oom_bytes ||
         live_bytes > std::numeric_limits<uint64_t>::max() - req_bytes ||
         (live_bytes + req_bytes) >= force_oom_bytes)) {
        return true;
    }
    if (vram_limit_bytes > 0ULL) {
        if (live_bytes > vram_limit_bytes || req_bytes > (vram_limit_bytes - live_bytes)) {
            return true;
        }
    }
    return false;
}

struct ScopedDeviceGuard {
    int prev_dev = -1;
    bool have_prev = false;
    bool switched = false;
    bool ok = true;

    explicit ScopedDeviceGuard(int32_t target_dev) noexcept {
        if (hipGetDevice(&prev_dev) == hipSuccess && prev_dev >= 0) {
            have_prev = true;
        }
        if (!have_prev || prev_dev != target_dev) {
            if (hipSetDevice(target_dev) == hipSuccess) {
                switched = true;
            } else {
                ok = false;
            }
        }
    }

    ~ScopedDeviceGuard() {
        if (switched && have_prev) {
            (void)hipSetDevice(prev_dev);
        }
    }
};

} // namespace

MemoryArbitrator::MemoryArbitrator(int32_t device_id,
                                   const hw::GpuDeviceProfile &profile,
                                   HostSpillManager &spill_manager)
    : device_id_(device_id), profile_(profile), spill_manager_(spill_manager) {
    deferred_frees_.reserve(kMaxDeferredFrees);
    deferred_event_pool_.reserve(kMaxDeferredFrees);
    {
        ScopedDeviceGuard dev_guard(device_id_);
        size_t free_b = 0u, total_b = 0u;
        if (dev_guard.ok && hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b >= free_b) {
            const uint64_t used_now = static_cast<uint64_t>(total_b - free_b);
            const uint64_t store_now = QueryStoreLiveBytesForDevice(device_id_);
            const uint64_t scratch_now = QueryScratchLiveBytesForDevice(device_id_);
            const uint64_t own_now = store_now + scratch_now;
            baseline_external_vram_bytes_ = (used_now > own_now) ? (used_now - own_now) : 0ULL;
            cached_external_vram_bytes_.store(baseline_external_vram_bytes_,
                                              std::memory_order_relaxed);
            const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count();
            cached_external_vram_ms_.store(now_ms ? now_ms : 1LL, std::memory_order_release);
        } else {
            (void)hipGetLastError();
        }
    }
}

MemoryArbitrator::RuntimeEnvConfig MemoryArbitrator::ReadEnvConfig() const noexcept {
    RuntimeEnvConfig cfg{};
    cfg.force_oom_bytes = ParseEnvU64OrZero("TENZZA_TEST_FORCE_GPU_OOM_BYTES");
    cfg.vram_limit_bytes = MiBToBytesClamped(ParseEnvU64OrZero("TENZZA_GPU_VRAM_LIMIT_MB"));
    cfg.pool_max_override_bytes = MiBToBytesClamped(ParseEnvU64OrZero("TENZZA_POOL_MAX_MB"));
    cfg.pool_disabled = (ParseEnvU64OrZero("TENZZA_POOL_DISABLE") != 0ULL) ||
                        (cfg.force_oom_bytes != 0ULL);
    return cfg;
}

uint64_t MemoryArbitrator::ExplicitBudgetBytes() const noexcept {
    uint64_t b = explicit_budget_bytes_.load(std::memory_order_acquire);
    if (b == 0ULL) {
        b = MiBToBytesClamped(ParseEnvU64OrZero("TENZZA_VRAM_BUDGET_MB"));
    }
    if (b > 0ULL && profile_.total_vram_bytes > 0ULL) {
        b = std::min<uint64_t>(b, profile_.total_vram_bytes);
    }
    return b;
}

uint64_t MemoryArbitrator::EffectiveBudgetBytes() const noexcept {
    const uint64_t explicit_b = ExplicitBudgetBytes();
    if (explicit_b > 0ULL) return explicit_b;
    const uint64_t total = profile_.total_vram_bytes;
    if (total == 0ULL) return 8192ULL << 20;
    return (total / 100ULL) * 78ULL + ((total % 100ULL) * 78ULL) / 100ULL;
}

uint64_t MemoryArbitrator::SampleExternalVramOutsideLock(uint64_t store_live,
                                                         uint64_t scratch_live) const {
    constexpr int64_t kExternalSampleTtlMs = 500LL;
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
    const int64_t last_ms = cached_external_vram_ms_.load(std::memory_order_acquire);
    if (last_ms != 0LL && now_ms >= last_ms && (now_ms - last_ms) < kExternalSampleTtlMs) {
        return cached_external_vram_bytes_.load(std::memory_order_relaxed);
    }

    uint64_t arb_tracked = 0ULL;
    {
        std::lock_guard<std::mutex> lk(mu_);
        arb_tracked =
            (total_slab_bytes_ <= std::numeric_limits<uint64_t>::max() - standalone_live_bytes_)
                ? (total_slab_bytes_ + standalone_live_bytes_)
                : std::numeric_limits<uint64_t>::max();
    }
    auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
        return (a <= std::numeric_limits<uint64_t>::max() - b)
                   ? (a + b)
                   : std::numeric_limits<uint64_t>::max();
    };
    const uint64_t tracked = sat_add(sat_add(store_live, scratch_live), arb_tracked);

    // Strictly outside mu_ and Store().mu (lock-order safe).
    uint64_t sampled = cached_external_vram_bytes_.load(std::memory_order_relaxed);
    ScopedDeviceGuard dev_guard(device_id_);
    if (dev_guard.ok) {
        size_t free_b = 0u, total_b = 0u;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b >= free_b) {
            const uint64_t used_b = static_cast<uint64_t>(total_b - free_b);
            sampled = (used_b > tracked) ? (used_b - tracked) : 0ULL;
        } else {
            (void)hipGetLastError();
        }
    }
    cached_external_vram_bytes_.store(sampled, std::memory_order_relaxed);
    cached_external_vram_ms_.store(now_ms ? now_ms : 1LL, std::memory_order_release);
    return sampled;
}

workspace::DynamicPoolLimits MemoryArbitrator::ComputeLimitsOutsideLock(
    const RuntimeEnvConfig &env) const {
    const uint64_t store_live = QueryStoreLiveBytesForDevice(device_id_);
    const uint64_t scratch_live = QueryScratchLiveBytesForDevice(device_id_);
    const uint64_t explicit_b = ExplicitBudgetBytes();
    uint64_t external_vram = 0ULL;
    if (env.pool_max_override_bytes == 0ULL && explicit_b == 0ULL &&
        env.vram_limit_bytes == 0ULL && profile_.total_vram_bytes > 0ULL) {
        external_vram = SampleExternalVramOutsideLock(store_live, scratch_live);
    }
    return workspace::ComputeDynamicPoolLimits(
        profile_.total_vram_bytes, explicit_b, store_live, scratch_live,
        env.pool_max_override_bytes, env.vram_limit_bytes, external_vram);
}

uint64_t MemoryArbitrator::ColdUploadHeadroomBytes() const noexcept {
    const RuntimeEnvConfig env = ReadEnvConfig();
    const uint64_t explicit_b = ExplicitBudgetBytes();
    return workspace::ComputeDynamicPoolLimits(
               profile_.total_vram_bytes, explicit_b, 0ULL, 0ULL,
               env.pool_max_override_bytes, env.vram_limit_bytes)
        .cold_upload_headroom;
}

void *MemoryArbitrator::ArenaAllocLocked(uint64_t query_id, int32_t pool_class,
                                         uint64_t req_bytes, uint64_t need_bytes) {
    size_t best_s = slabs_.size();
    size_t best_e = 0u;
    uint64_t best_len = std::numeric_limits<uint64_t>::max();
    bool best_used_slab = false;
    const bool prefer_used_slab = (need_bytes <= (128ULL << 20));
    for (size_t s = 0u; s < slabs_.size(); ++s) {
        const auto &slab = slabs_[s];
        const bool is_used = (slab.used_bytes > 0ULL);
        for (size_t e = 0u; e < slab.free_extents.size(); ++e) {
            const uint64_t elen = slab.free_extents[e].len;
            if (elen < need_bytes) continue;
            bool better = false;
            if (best_s == slabs_.size()) {
                better = true;
            } else if (prefer_used_slab && is_used != best_used_slab) {
                better = is_used;
            } else if (elen < best_len) {
                better = true;
            }
            if (better) {
                best_s = s;
                best_e = e;
                best_len = elen;
                best_used_slab = is_used;
            }
        }
    }
    if (best_s == slabs_.size()) return nullptr;
    auto &slab = slabs_[best_s];
    const uint64_t off = slab.free_extents[best_e].off;
    if (slab.free_extents[best_e].len == need_bytes) {
        slab.free_extents.erase(slab.free_extents.begin() + static_cast<std::ptrdiff_t>(best_e));
    } else {
        slab.free_extents[best_e].off += need_bytes;
        slab.free_extents[best_e].len -= need_bytes;
    }
    slab.used_bytes += need_bytes;
    slab.last_use_seq = ++use_seq_;
    void *ptr = static_cast<void *>(slab.base + off);
    allocs_[ptr] = LiveAllocMeta{req_bytes, need_bytes, slab.id, off, query_id, pool_class, 0};
    slab_reuse_count_.fetch_add(1ULL, std::memory_order_relaxed);
    return ptr;
}

void MemoryArbitrator::ArenaFreeExtentLocked(PoolArenaSlab &slab, uint64_t off, uint64_t len) {
    slab.used_bytes = (len <= slab.used_bytes) ? (slab.used_bytes - len) : 0ULL;
    size_t pos = 0u;
    while (pos < slab.free_extents.size() && slab.free_extents[pos].off < off) {
        ++pos;
    }
    const bool merge_left =
        (pos > 0u && slab.free_extents[pos - 1u].off + slab.free_extents[pos - 1u].len == off);
    const bool merge_right =
        (pos < slab.free_extents.size() && off + len == slab.free_extents[pos].off);
    if (merge_left && merge_right) {
        slab.free_extents[pos - 1u].len += len + slab.free_extents[pos].len;
        slab.free_extents.erase(slab.free_extents.begin() + static_cast<std::ptrdiff_t>(pos));
    } else if (merge_left) {
        slab.free_extents[pos - 1u].len += len;
    } else if (merge_right) {
        slab.free_extents[pos].off = off;
        slab.free_extents[pos].len += len;
    } else {
        slab.free_extents.insert(slab.free_extents.begin() + static_cast<std::ptrdiff_t>(pos),
                                 PoolArenaExtent{off, len});
    }
}

uint64_t MemoryArbitrator::ArenaIdleBytesLocked() const noexcept {
    uint64_t idle = 0ULL;
    for (const auto &slab : slabs_) {
        if (slab.used_bytes == 0ULL) idle += slab.bytes;
    }
    return idle;
}

uint64_t MemoryArbitrator::EvictIdleSlabsLocked(uint64_t target_free_bytes,
                                                std::vector<void *> &to_free) {
    uint64_t freed = 0ULL;
    while (freed < target_free_bytes) {
        size_t best_s = slabs_.size();
        uint64_t best_seq = std::numeric_limits<uint64_t>::max();
        for (size_t s = 0u; s < slabs_.size(); ++s) {
            const auto &slab = slabs_[s];
            if (slab.used_bytes != 0ULL) continue;
            if (slab.last_use_seq < best_seq) {
                best_seq = slab.last_use_seq;
                best_s = s;
            }
        }
        if (best_s == slabs_.size()) break;
        const uint64_t ev_bytes = slabs_[best_s].bytes;
        to_free.push_back(static_cast<void *>(slabs_[best_s].base));
        total_slab_bytes_ =
            (ev_bytes <= total_slab_bytes_) ? (total_slab_bytes_ - ev_bytes) : 0ULL;
        slabs_.erase(slabs_.begin() + static_cast<std::ptrdiff_t>(best_s));
        freed += ev_bytes;
    }
    return freed;
}

void MemoryArbitrator::FreeDevicePtrList(const std::vector<void *> &to_free) const {
    if (to_free.empty()) return;
    int cur_dev = -1;
    const bool have_cur = (hipGetDevice(&cur_dev) == hipSuccess && cur_dev >= 0);
    if (!have_cur) (void)hipGetLastError();
    const bool need_switch = (!have_cur || cur_dev != device_id_);
    if (need_switch) {
        (void)hipSetDevice(device_id_);
    }
    for (void *ptr : to_free) {
        (void)hipFree(ptr);
    }
    if (need_switch && have_cur) {
        (void)hipSetDevice(cur_dev);
    }
    (void)hipGetLastError();
}

void MemoryArbitrator::AddLiveLocked(uint64_t query_id, int32_t pool_class, uint64_t bytes) {
    total_live_bytes_ += bytes;
    RecordGlobalAlloc(bytes);
    if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_QUERY)) {
        query_live_bytes_ += bytes;
        if (query_live_bytes_ > query_peak_bytes_) {
            query_peak_bytes_ = query_live_bytes_;
        }
    } else if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_SCRATCH)) {
        scratch_arb_live_bytes_ += bytes;
    } else if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_STORE)) {
        store_arb_live_bytes_ += bytes;
    }
    if (query_id != 0ULL) {
        auto qit = queries_.find(query_id);
        if (qit != queries_.end()) {
            qit->second.live_bytes += bytes;
            if (qit->second.live_bytes > qit->second.peak_bytes) {
                qit->second.peak_bytes = qit->second.live_bytes;
            }
        }
    }
}

void MemoryArbitrator::SubLiveLocked(uint64_t query_id, int32_t pool_class, uint64_t bytes) {
    total_live_bytes_ = (bytes <= total_live_bytes_) ? (total_live_bytes_ - bytes) : 0ULL;
    RecordGlobalFree(bytes);
    if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_QUERY)) {
        query_live_bytes_ = (bytes <= query_live_bytes_) ? (query_live_bytes_ - bytes) : 0ULL;
    } else if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_SCRATCH)) {
        scratch_arb_live_bytes_ =
            (bytes <= scratch_arb_live_bytes_) ? (scratch_arb_live_bytes_ - bytes) : 0ULL;
    } else if (pool_class == static_cast<int32_t>(TENZZA_MEM_POOL_STORE)) {
        store_arb_live_bytes_ =
            (bytes <= store_arb_live_bytes_) ? (store_arb_live_bytes_ - bytes) : 0ULL;
    }
    if (query_id != 0ULL) {
        auto qit = queries_.find(query_id);
        if (qit != queries_.end()) {
            qit->second.live_bytes =
                (bytes <= qit->second.live_bytes) ? (qit->second.live_bytes - bytes) : 0ULL;
        }
    }
}

int32_t MemoryArbitrator::BeginQuery(uint64_t query_id, uint64_t soft_quota_bytes) {
    if (query_id == 0ULL) return TENZZA_PRIM_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(mu_);
    queries_[query_id] = QueryLease{query_id, soft_quota_bytes, 0ULL, 0ULL};
    return TENZZA_PRIM_OK;
}

int32_t MemoryArbitrator::EndQuery(uint64_t query_id) {
    if (query_id == 0ULL) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (deferred_free_count_.load(std::memory_order_acquire) != 0u) {
        (void)DrainDeferredFrees(/*sync_all=*/false);
    }
    bool found = false;
    uint64_t slab_total = 0ULL;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = queries_.find(query_id);
        if (it != queries_.end()) {
            queries_.erase(it);
            found = true;
        }
        slab_total = total_slab_bytes_;
    }
    if (!found) return TENZZA_PRIM_ERR_INVALID_ARG;

    // Trim only excess idle slabs above the dynamic headroom cap, keeping warm slabs reusable.
    if (slab_total > 0ULL) {
        const RuntimeEnvConfig env = ReadEnvConfig();
        const auto lim = ComputeLimitsOutsideLock(env);
        if (slab_total > lim.max_cache_bytes) {
            (void)TrimIdleByBytes(slab_total - lim.max_cache_bytes);
        }
    }
    return TENZZA_PRIM_OK;
}

uint64_t MemoryArbitrator::CachedIdleBytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return ArenaIdleBytesLocked();
}

uint64_t MemoryArbitrator::TrimIdleByBytesNoDrain(uint64_t target_free_bytes) {
    if (target_free_bytes == 0ULL) return 0ULL;
    std::vector<void *> to_free;
    uint64_t freed = 0ULL;
    {
        std::lock_guard<std::mutex> lk(mu_);
        freed = EvictIdleSlabsLocked(target_free_bytes, to_free);
    }
    FreeDevicePtrList(to_free);
    return freed;
}

uint64_t MemoryArbitrator::TrimIdleByBytes(uint64_t target_free_bytes) {
    if (target_free_bytes == 0ULL) return 0ULL;
    const uint64_t deferred_freed = DrainDeferredFrees(/*sync_all=*/true);
    const uint64_t slab_freed = TrimIdleByBytesNoDrain(target_free_bytes);
    return deferred_freed + slab_freed;
}

hipEvent_t MemoryArbitrator::AcquireDeferredEvent() {
    {
        std::lock_guard<std::mutex> lk(deferred_mu_);
        if (!deferred_event_pool_.empty()) {
            hipEvent_t ev = deferred_event_pool_.back();
            deferred_event_pool_.pop_back();
            return ev;
        }
    }
    hipEvent_t ev = nullptr;
    const bool had_prior_err = (hipPeekAtLastError() != hipSuccess);
    if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess || ev == nullptr) {
        if (!had_prior_err) (void)hipGetLastError();
        return nullptr;
    }
    return ev;
}

void MemoryArbitrator::RecycleDeferredEvent(hipEvent_t ev) {
    if (ev == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(deferred_mu_);
        if (deferred_event_pool_.size() < kMaxDeferredFrees) {
            deferred_event_pool_.push_back(ev);
            return;
        }
    }
    const bool had_prior_err = (hipPeekAtLastError() != hipSuccess);
    if (hipEventDestroy(ev) != hipSuccess && !had_prior_err) {
        (void)hipGetLastError();
    }
}

uint64_t MemoryArbitrator::DrainDeferredFrees(bool sync_all) {
    if (deferred_free_count_.load(std::memory_order_acquire) == 0u &&
        (!sync_all || deferred_in_flight_.load(std::memory_order_acquire) == 0u)) {
        return 0ULL;
    }

    uint64_t standalone_freed = 0ULL;
    if (!sync_all) {
        DeferredFreeEntry ready[kMaxDeferredFrees];
        size_t ready_count = 0u;
        hipEvent_t bad_events[kMaxDeferredFrees];
        size_t bad_count = 0u;
        {
            std::lock_guard<std::mutex> lk(deferred_mu_);
            if (deferred_frees_.empty()) {
                deferred_free_count_.store(0u, std::memory_order_release);
                return 0ULL;
            }
            size_t write_idx = 0u;
            for (size_t i = 0u; i < deferred_frees_.size(); ++i) {
                DeferredFreeEntry entry = deferred_frees_[i];
                bool is_ready = (entry.ev == nullptr);
                bool ev_ok = true;
                if (!is_ready) {
                    const hipError_t q = hipEventQuery(entry.ev);
                    if (q == hipSuccess) {
                        is_ready = true;
                    } else if (q == hipErrorNotReady) {
                        ClearHipNotReadyLastError();
                    } else {
                        is_ready = true;
                        ev_ok = false;
                    }
                }
                if (is_ready && ready_count < kMaxDeferredFrees) {
                    if (!ev_ok && entry.ev != nullptr) {
                        bad_events[bad_count++] = entry.ev;
                        entry.ev = nullptr;
                    }
                    ready[ready_count++] = entry;
                } else {
                    deferred_frees_[write_idx++] = entry;
                }
            }
            deferred_frees_.resize(write_idx);
            if (ready_count > 0u) {
                deferred_in_flight_.fetch_add(1u, std::memory_order_acq_rel);
            }
            deferred_free_count_.store(deferred_frees_.size(), std::memory_order_release);
        }
        if (ready_count == 0u) return 0ULL;

        for (size_t i = 0u; i < bad_count; ++i) {
            const bool had_prior_err = (hipPeekAtLastError() != hipSuccess);
            if (hipEventDestroy(bad_events[i]) != hipSuccess && !had_prior_err) {
                (void)hipGetLastError();
            }
        }
        for (size_t i = 0u; i < ready_count; ++i) {
            if (ready[i].ev != nullptr) {
                RecycleDeferredEvent(ready[i].ev);
            }
            (void)FreeImmediate(ready[i].query_id, ready[i].ptr, &standalone_freed);
        }
        GetGlobalVramCounters().deferred_pending.fetch_sub(
            static_cast<uint64_t>(ready_count), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(deferred_mu_);
            if (deferred_in_flight_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                deferred_drain_cv_.notify_all();
            }
        }
        return standalone_freed;
    }

    std::lock_guard<std::mutex> sync_lk(drain_sync_mu_);
    for (;;) {
        DeferredFreeEntry batch[kMaxDeferredFrees];
        size_t batch_count = 0u;
        {
            std::unique_lock<std::mutex> lk(deferred_mu_);
            if (deferred_frees_.empty()) {
                deferred_free_count_.store(0u, std::memory_order_release);
                if (deferred_in_flight_.load(std::memory_order_acquire) == 0u) {
                    break;
                }
                deferred_drain_cv_.wait(lk, [&] {
                    return !deferred_frees_.empty() ||
                           deferred_in_flight_.load(std::memory_order_acquire) == 0u;
                });
                continue;
            }
            batch_count = std::min(deferred_frees_.size(), kMaxDeferredFrees);
            for (size_t i = 0u; i < batch_count; ++i) {
                batch[i] = deferred_frees_[i];
            }
            deferred_frees_.erase(
                deferred_frees_.begin(),
                deferred_frees_.begin() + static_cast<std::ptrdiff_t>(batch_count));
            deferred_in_flight_.fetch_add(1u, std::memory_order_acq_rel);
            deferred_free_count_.store(deferred_frees_.size(), std::memory_order_release);
        }

        for (size_t i = 0u; i < batch_count; ++i) {
            if (batch[i].ev != nullptr) {
                const bool had_prior_err = (hipPeekAtLastError() != hipSuccess);
                const hipError_t s_err = hipEventSynchronize(batch[i].ev);
                if (s_err == hipSuccess) {
                    RecycleDeferredEvent(batch[i].ev);
                } else {
                    if (!had_prior_err) (void)hipGetLastError();
                    const bool had_err2 = (hipPeekAtLastError() != hipSuccess);
                    if (hipEventDestroy(batch[i].ev) != hipSuccess && !had_err2) {
                        (void)hipGetLastError();
                    }
                }
            }
            (void)FreeImmediate(batch[i].query_id, batch[i].ptr, &standalone_freed);
        }
        GetGlobalVramCounters().deferred_pending.fetch_sub(
            static_cast<uint64_t>(batch_count), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(deferred_mu_);
            if (deferred_in_flight_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                deferred_drain_cv_.notify_all();
            }
        }
    }
    return standalone_freed;
}

int32_t MemoryArbitrator::FreeOnStream(uint64_t query_id, void *d_ptr, hipStream_t stream) {
    if (!d_ptr) return TENZZA_PRIM_OK;

    // Ensure `device_id_` is the current device before querying or recording on `stream`
    // because legacy default stream 0 (`stream == nullptr`) is per-device.
    ScopedDeviceGuard dev_guard(device_id_);
    if (!dev_guard.ok) {
        (void)hipStreamSynchronize(stream);
        return Free(query_id, d_ptr);
    }

    const hipError_t q = hipStreamQuery(stream);
    if (q == hipSuccess) {
        // Zero-overhead hot path (including legacy default stream 0): stream is already
        // complete (0 events, 0 stalls, 0 hipGetLastError calls).
        return Free(query_id, d_ptr);
    }
    if (q != hipErrorNotReady) {
        // Sticky stream error or runtime teardown: sync if possible and free immediately
        // without swallowing any pending non-NotReady error from the caller.
        (void)hipStreamSynchronize(stream);
        return Free(query_id, d_ptr);
    }
    ClearHipNotReadyLastError();

    // Prevent unbounded growth if a caller repeatedly defers frees without allocating.
    if (deferred_free_count_.load(std::memory_order_acquire) >= 8u) {
        (void)DrainDeferredFrees(/*sync_all=*/false);
    }
    if (deferred_free_count_.load(std::memory_order_acquire) >= kMaxDeferredFrees) {
        // Queue remains at hard bound even after non-blocking drain: sync and free now.
        (void)hipStreamSynchronize(stream);
        return Free(query_id, d_ptr);
    }

    hipEvent_t ev = AcquireDeferredEvent();
    bool recorded = false;
    if (ev != nullptr) {
        const bool had_prior_err = (hipPeekAtLastError() != hipSuccess);
        if (hipEventRecord(ev, stream) == hipSuccess) {
            recorded = true;
        } else {
            if (!had_prior_err) (void)hipGetLastError();
            const bool had_err2 = (hipPeekAtLastError() != hipSuccess);
            if (hipEventDestroy(ev) != hipSuccess && !had_err2) {
                (void)hipGetLastError();
            }
            ev = nullptr;
        }
    }

    if (!recorded) {
        (void)hipStreamSynchronize(stream);
        return Free(query_id, d_ptr);
    }

    bool enqueued = false;
    {
        std::lock_guard<std::mutex> lk(deferred_mu_);
        if (deferred_frees_.size() < kMaxDeferredFrees) {
            deferred_frees_.push_back(DeferredFreeEntry{d_ptr, ev, query_id});
            deferred_free_count_.store(deferred_frees_.size(), std::memory_order_release);
            GetGlobalVramCounters().deferred_pending.fetch_add(1ULL, std::memory_order_release);
            enqueued = true;
            deferred_drain_cv_.notify_one();
        }
    }

    if (!enqueued) {
        const bool had_prior_err = (hipPeekAtLastError() != hipSuccess);
        if (hipStreamSynchronize(stream) == hipSuccess) {
            RecycleDeferredEvent(ev);
        } else {
            if (!had_prior_err) (void)hipGetLastError();
            const bool had_err2 = (hipPeekAtLastError() != hipSuccess);
            if (hipEventDestroy(ev) != hipSuccess && !had_err2) {
                (void)hipGetLastError();
            }
        }
        return Free(query_id, d_ptr);
    }
    return TENZZA_PRIM_OK;
}

int32_t MemoryArbitrator::Alloc(uint64_t query_id, uint64_t bytes, int32_t pool_class,
                                void **d_ptr_out) {
    using namespace tenzza::runtime::prim_core;
    if (!d_ptr_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    *d_ptr_out = nullptr;
    if (pool_class < static_cast<int32_t>(TENZZA_MEM_POOL_STORE) ||
        pool_class > static_cast<int32_t>(TENZZA_MEM_POOL_SCRATCH)) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (bytes == 0ULL) return TENZZA_PRIM_OK;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    if (deferred_free_count_.load(std::memory_order_acquire) != 0u) {
        (void)DrainDeferredFrees(/*sync_all=*/false);
    }

    const RuntimeEnvConfig env = ReadEnvConfig();
    const uint64_t need_bytes = AlignArenaBytes(bytes);
    const bool pool_eligible = (!env.pool_disabled &&
                                pool_class != static_cast<int32_t>(TENZZA_MEM_POOL_STORE));

    // RAII live-bytes reservation guarantees exact rollback on every error path.
    struct LiveGuard {
        MemoryArbitrator &arb;
        uint64_t qid;
        int32_t pclass;
        uint64_t req;
        bool active = false;
        LiveGuard(MemoryArbitrator &a, uint64_t q, int32_t p, uint64_t r)
            : arb(a), qid(q), pclass(p), req(r) {}
        LiveGuard(const LiveGuard &) = delete;
        LiveGuard &operator=(const LiveGuard &) = delete;
        void Commit() noexcept { active = false; }
        ~LiveGuard() {
            if (active) {
                std::lock_guard<std::mutex> lk(arb.mu_);
                arb.SubLiveLocked(qid, pclass, req);
            }
        }
    } live_guard(*this, query_id, pool_class, bytes);

    bool query_soft_quota_exceeded = false;
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool retry_after_deferred_drain = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (query_id != 0ULL) {
                auto qit = queries_.find(query_id);
                if (qit == queries_.end()) return TENZZA_PRIM_ERR_INVALID_ARG;
                if (qit->second.soft_quota_bytes > 0ULL &&
                    (bytes > qit->second.soft_quota_bytes ||
                     qit->second.live_bytes > qit->second.soft_quota_bytes - bytes)) {
                    query_soft_quota_exceeded = true;
                }
            }
            if (ExceedsHardVramLimit(env.force_oom_bytes, env.vram_limit_bytes, total_live_bytes_,
                                     bytes)) {
                if (attempt == 0 &&
                    (deferred_free_count_.load(std::memory_order_acquire) != 0u ||
                     deferred_in_flight_.load(std::memory_order_acquire) != 0u)) {
                    retry_after_deferred_drain = true;
                } else {
                    return TENZZA_PRIM_ERR_DEVICE_ALLOC;
                }
            } else {
                AddLiveLocked(query_id, pool_class, bytes);
                live_guard.active = true;

                // Fast hot-path: reuse warm slab extent with zero Store().mu lock and zero hipMalloc.
                if (pool_eligible) {
                    if (void *cached_ptr =
                            ArenaAllocLocked(query_id, pool_class, bytes, need_bytes)) {
                        live_guard.Commit();
                        *d_ptr_out = cached_ptr;
                        return TENZZA_PRIM_OK;
                    }
                }
            }
        }
        if (!retry_after_deferred_drain) break;
        (void)DrainDeferredFrees(/*sync_all=*/true);
        query_soft_quota_exceeded = false;
    }

    // Cold/miss path strictly outside mu_.
    if (ValidateDeviceFast(device_id_, /*ensure_current=*/true) != TENZZA_PRIM_OK) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    const auto lim = ComputeLimitsOutsideLock(env);
    const uint64_t explicit_b = ExplicitBudgetBytes();
    const bool use_pool = (pool_eligible && lim.max_cache_bytes >= kPoolMinBlockBytes &&
                           need_bytes <= lim.max_block_bytes && need_bytes <= lim.max_cache_bytes);

    struct SlabReservation {
        MemoryArbitrator &arb;
        uint64_t bytes = 0ULL;
        explicit SlabReservation(MemoryArbitrator &a) : arb(a) {}
        SlabReservation(const SlabReservation &) = delete;
        SlabReservation &operator=(const SlabReservation &) = delete;
        void ReserveLocked(uint64_t n) {
            bytes = n;
            arb.pending_slab_bytes_ += n;
        }
        void UpdateLocked(uint64_t new_n) {
            if (new_n <= bytes) {
                arb.pending_slab_bytes_ -= (bytes - new_n);
            } else {
                arb.pending_slab_bytes_ += (new_n - bytes);
            }
            bytes = new_n;
        }
        void ReleaseLocked() {
            arb.pending_slab_bytes_ =
                (bytes <= arb.pending_slab_bytes_) ? (arb.pending_slab_bytes_ - bytes) : 0ULL;
            bytes = 0ULL;
        }
        ~SlabReservation() {
            if (bytes > 0ULL) {
                std::lock_guard<std::mutex> lk(arb.mu_);
                ReleaseLocked();
            }
        }
    } reservation(*this);

    uint64_t slab_sz = 0ULL;
    if (use_pool) {
        const uint64_t target = workspace::SlabTarget(need_bytes, lim.max_block_bytes);
        std::vector<void *> to_free;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (void *hit = ArenaAllocLocked(query_id, pool_class, bytes, need_bytes)) {
                live_guard.Commit();
                *d_ptr_out = hit;
                return TENZZA_PRIM_OK;
            }
            const auto room = [&]() {
                return workspace::Available(
                    workspace::Available(lim.max_cache_bytes, total_slab_bytes_),
                    pending_slab_bytes_);
            };
            const uint64_t available = room();
            if (need_bytes > available && pending_slab_bytes_ < lim.max_cache_bytes) {
                const uint64_t deficit = need_bytes - available;
                (void)EvictIdleSlabsLocked(deficit, to_free);
            }
            slab_sz = workspace::Fit(need_bytes, target, room());
            reservation.ReserveLocked(slab_sz);
        }
        FreeDevicePtrList(to_free);
    }

    uint64_t alloc_bytes = (slab_sz > 0ULL) ? slab_sz : bytes;

    // Proactive peak-VRAM & explicit-budget governance before invoking driver hipMalloc.
    const bool check_headroom = (alloc_bytes >= kPoolHeadroomCheckMinBytes) ||
                                (explicit_b > 0ULL) || query_soft_quota_exceeded;
    if (check_headroom) {
        uint64_t slab_snapshot = 0ULL;
        uint64_t standalone_snapshot = 0ULL;
        {
            std::lock_guard<std::mutex> lk(mu_);
            slab_snapshot = total_slab_bytes_;
            standalone_snapshot = standalone_live_bytes_;
        }
        const uint64_t store_live = QueryStoreLiveBytesForDevice(device_id_);
        const uint64_t scratch_live = QueryScratchLiveBytesForDevice(device_id_);
        const uint64_t tracked_base =
            store_live + scratch_live + slab_snapshot + standalone_snapshot;
        const uint64_t projected_tracked =
            (tracked_base <= std::numeric_limits<uint64_t>::max() - alloc_bytes)
                ? (tracked_base + alloc_bytes)
                : std::numeric_limits<uint64_t>::max();

        size_t free_b = 0u, total_b = 0u;
        const bool mem_ok = (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0u);
        if (!mem_ok) (void)hipGetLastError();

        const uint64_t raw_phys_used =
            (mem_ok && total_b >= free_b) ? static_cast<uint64_t>(total_b - free_b) : 0ULL;
        const bool dynamic_ext_active =
            (env.pool_max_override_bytes == 0ULL && explicit_b == 0ULL &&
             env.vram_limit_bytes == 0ULL && profile_.total_vram_bytes > 0ULL);
        const uint64_t ext_vram_for_phys =
            dynamic_ext_active
                ? cached_external_vram_bytes_.load(std::memory_order_relaxed)
                : baseline_external_vram_bytes_;
        const uint64_t phys_used =
            (raw_phys_used > ext_vram_for_phys) ? (raw_phys_used - ext_vram_for_phys) : 0ULL;
        const bool over_soft_ceiling =
            (projected_tracked > lim.soft_vram_ceiling) ||
            (mem_ok && phys_used + alloc_bytes > lim.phys_vram_ceiling) ||
            query_soft_quota_exceeded;

        // Tier 1 (Proactive): shrink slab slack and drain idle slabs/scratch WITHOUT evicting store.
        if (over_soft_ceiling) {
            if (slab_sz > need_bytes) {
                std::lock_guard<std::mutex> lk(mu_);
                reservation.UpdateLocked(need_bytes);
                slab_sz = need_bytes;
                alloc_bytes = need_bytes;
            }
            uint64_t excess = 0ULL;
            if (projected_tracked > lim.soft_vram_ceiling) {
                excess = std::max<uint64_t>(excess, projected_tracked - lim.soft_vram_ceiling);
            }
            if (mem_ok && phys_used + alloc_bytes > lim.phys_vram_ceiling) {
                excess = std::max<uint64_t>(excess, (phys_used + alloc_bytes) - lim.phys_vram_ceiling);
            }
            if (excess == 0ULL) excess = alloc_bytes;

            uint64_t tier1_freed = TrimIdleByBytes(excess);
            if (device_id_ == 0) {
                const uint64_t eff_budget = EffectiveBudgetBytes();
                const bool aggressive_scratch =
                    (scratch_live > eff_budget / 4ULL) || (projected_tracked > eff_budget);
                tier1_freed += tenzza::runtime::arena_pool::ArenaPool().TrimIdleHeavySlots(
                    device_id_, aggressive_scratch);
                tenzza::storage::internal::DrainIdleScratchPools();
            }
            if (tier1_freed > 0ULL) {
                reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            if (use_pool) {
                std::lock_guard<std::mutex> lk(mu_);
                if (void *reclaimed = ArenaAllocLocked(query_id, pool_class, bytes, need_bytes)) {
                    reservation.ReleaseLocked();
                    live_guard.Commit();
                    *d_ptr_out = reclaimed;
                    return TENZZA_PRIM_OK;
                }
            }
            (void)ValidateDeviceFast(device_id_, /*ensure_current=*/true);
            if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
                (void)hipGetLastError();
            }
        }

        // Tier 2: evict unpinned store columns ONLY if physical free VRAM is below hard reserve
        // OR an explicit arbitrator budget override requires store contraction.
        const uint64_t hard_need = workspace::WithMargin(alloc_bytes, lim.reserve_bytes);
        uint64_t tier2_deficit = 0ULL;
        if (mem_ok && static_cast<uint64_t>(free_b) < hard_need) {
            const uint64_t raw_def = hard_need - static_cast<uint64_t>(free_b);
            const uint64_t extra_t1 = TrimIdleByBytes(raw_def);
            if (extra_t1 > 0ULL) {
                reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
                (void)ValidateDeviceFast(device_id_, /*ensure_current=*/true);
                if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) (void)hipGetLastError();
            }
            if (static_cast<uint64_t>(free_b) < hard_need) {
                tier2_deficit = hard_need - static_cast<uint64_t>(free_b);
            }
        }
        if (explicit_b > 0ULL && device_id_ == 0) {
            const uint64_t cur_store = QueryStoreLiveBytesForDevice(0);
            uint64_t cur_live = 0ULL;
            {
                std::lock_guard<std::mutex> lk(mu_);
                cur_live = total_live_bytes_;
            }
            if (cur_store > 0ULL && cur_store + cur_live > explicit_b &&
                (deferred_free_count_.load(std::memory_order_acquire) != 0u ||
                 deferred_in_flight_.load(std::memory_order_acquire) != 0u)) {
                (void)DrainDeferredFrees(/*sync_all=*/true);
                std::lock_guard<std::mutex> lk(mu_);
                cur_live = total_live_bytes_;
            }
            if (cur_store > 0ULL && cur_store + cur_live > explicit_b) {
                tier2_deficit = std::max<uint64_t>(tier2_deficit, (cur_store + cur_live) - explicit_b);
            }
        }
        if (tier2_deficit > 0ULL && device_id_ == 0) {
            // Tier 1.5: Reclaim detachable soft caches (lazy_flat + idle d_local_weights) FIRST
            // without evicting permanent base columns or incrementing eviction_count.
            const uint64_t t15 =
                tenzza::storage::internal::Store().ReclaimDetachableCaches(tier2_deficit);
            if (t15 > 0ULL) {
                reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            const uint64_t rem_deficit = (t15 < tier2_deficit) ? (tier2_deficit - t15) : 0ULL;
            if (rem_deficit > 0ULL) {
                const uint64_t evicted = tenzza::storage::internal::Store().EvictToFree(rem_deficit);
                if (evicted > 0ULL) {
                    reclaim_tier2_count_.fetch_add(1ULL, std::memory_order_relaxed);
                }
                if (evicted < rem_deficit) {
                    reclaim_tier3_spill_count_.fetch_add(1ULL, std::memory_order_relaxed);
                }
            }
            (void)ValidateDeviceFast(device_id_, /*ensure_current=*/true);
        }
    }

    // Driver allocation with 3-tier OOM recovery cascade.
    void *ptr = nullptr;
    bool ok = (!HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) && ptr != nullptr);
    if (!ok && slab_sz > bytes) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            reservation.ReleaseLocked();
        }
        slab_sz = 0ULL;
        alloc_bytes = bytes;
        ok = (!HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) && ptr != nullptr);
    }
    if (!ok) {
        // OOM Recovery Tier 1: drain all idle slabs, scratch slots, fast_pool, codec workspaces.
        uint64_t t1 = TrimIdleByBytes(std::numeric_limits<uint64_t>::max());
        if (device_id_ == 0) {
            t1 += tenzza::runtime::arena_pool::ArenaPool().TrimIdleHeavySlots(
                device_id_, /*aggressive=*/true);
            tenzza::storage::internal::DrainIdleScratchPools();
            if (use_pool) {
                std::lock_guard<std::mutex> lk(mu_);
                if (void *reclaimed = ArenaAllocLocked(query_id, pool_class, bytes, need_bytes)) {
                    reservation.ReleaseLocked();
                    live_guard.Commit();
                    *d_ptr_out = reclaimed;
                    return TENZZA_PRIM_OK;
                }
            }
        }
        if (t1 > 0ULL) {
            reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        (void)hipGetLastError();
        (void)ValidateDeviceFast(device_id_, /*ensure_current=*/true);
        ok = (!HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) && ptr != nullptr);
    }
    if (!ok && device_id_ == 0) {
        // OOM Recovery Tier 1.5: reclaim detachable soft caches before evicting base columns.
        const uint64_t t15 =
            tenzza::storage::internal::Store().ReclaimDetachableCaches(alloc_bytes);
        if (t15 > 0ULL) {
            reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
            (void)hipGetLastError();
            (void)ValidateDeviceFast(device_id_, /*ensure_current=*/true);
            ok = (!HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) && ptr != nullptr);
        }
    }
    if (!ok && device_id_ == 0) {
        // OOM Recovery Tier 2: LRU evict unpinned store columns.
        const uint64_t evicted = tenzza::storage::internal::Store().EvictToFree(alloc_bytes);
        if (evicted > 0ULL) {
            reclaim_tier2_count_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        (void)hipGetLastError();
        (void)ValidateDeviceFast(device_id_, /*ensure_current=*/true);
        ok = (!HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) && ptr != nullptr);
    }
    if (!ok) {
        // OOM Recovery Tier 3: signal spill readiness and roll back reservation cleanly.
        reclaim_tier3_spill_count_.fetch_add(1ULL, std::memory_order_relaxed);
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }

    driver_alloc_count_.fetch_add(1ULL, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mu_);
        reservation.ReleaseLocked();
        if (slab_sz > 0ULL) {
            PoolArenaSlab slab{};
            slab.id = ++next_slab_id_;
            slab.base = static_cast<uint8_t *>(ptr);
            slab.bytes = slab_sz;
            slab.used_bytes = need_bytes;
            slab.last_use_seq = ++use_seq_;
            if (slab_sz > need_bytes) {
                slab.free_extents.push_back(PoolArenaExtent{need_bytes, slab_sz - need_bytes});
            }
            const uint64_t sid = slab.id;
            slabs_.push_back(std::move(slab));
            total_slab_bytes_ += slab_sz;
            allocs_[ptr] = LiveAllocMeta{bytes, need_bytes, sid, 0ULL, query_id, pool_class, 0};
        } else {
            standalone_live_bytes_ += alloc_bytes;
            allocs_[ptr] = LiveAllocMeta{bytes, alloc_bytes, 0ULL, 0ULL, query_id, pool_class, 0};
        }
    }
    live_guard.Commit();
    *d_ptr_out = ptr;
    return TENZZA_PRIM_OK;
}

int32_t MemoryArbitrator::Free(uint64_t query_id, void *d_ptr) {
    if (deferred_free_count_.load(std::memory_order_acquire) != 0u) {
        (void)DrainDeferredFrees(/*sync_all=*/false);
    }
    return FreeImmediate(query_id, d_ptr, nullptr);
}

int32_t MemoryArbitrator::FreeImmediate(uint64_t query_id, void *d_ptr,
                                        uint64_t *standalone_freed_out) {
    using namespace tenzza::runtime::prim_core;
    if (!d_ptr) return TENZZA_PRIM_OK;

    bool found = false;
    bool returned_to_pool = false;
    bool became_idle_slab = false;
    uint64_t idle_slab_bytes = 0ULL;
    uint64_t total_slabs_after = 0ULL;
    uint64_t standalone_alloc_bytes = 0ULL;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = allocs_.find(d_ptr);
        if (it != allocs_.end()) {
            const LiveAllocMeta meta = it->second;
            if (query_id != 0ULL && meta.query_id != 0ULL && meta.query_id != query_id) {
                return TENZZA_PRIM_ERR_INVALID_ARG;
            }
            found = true;
            SubLiveLocked(meta.query_id, meta.pool_class, meta.req_bytes);
            allocs_.erase(it);
            if (meta.slab_id != 0ULL) {
                for (auto &slab : slabs_) {
                    if (slab.id == meta.slab_id) {
                        ArenaFreeExtentLocked(slab, meta.slab_off, meta.alloc_bytes);
                        slab.last_use_seq = ++use_seq_;
                        returned_to_pool = true;
                        if (slab.used_bytes == 0ULL) {
                            became_idle_slab = true;
                            idle_slab_bytes = slab.bytes;
                        }
                        break;
                    }
                }
            } else {
                standalone_alloc_bytes = meta.alloc_bytes;
                standalone_live_bytes_ = (meta.alloc_bytes <= standalone_live_bytes_)
                                             ? (standalone_live_bytes_ - meta.alloc_bytes)
                                             : 0ULL;
            }
            total_slabs_after = total_slab_bytes_;
        }
    }

    if (!found) {
        if (query_id != 0ULL) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (ValidateDeviceFast(device_id_, /*ensure_current=*/true) != TENZZA_PRIM_OK) {
            return TENZZA_PRIM_ERR_INVALID_ARG;
        }
        if (HipFail(hipFree(d_ptr))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        return TENZZA_PRIM_OK;
    }

    if (returned_to_pool) {
        // Dynamically trim idle slabs only when a slab became completely idle and exceeds
        // dynamic headroom limits (zero overhead on warm steady-state reuse).
        if (became_idle_slab && total_slabs_after > 0ULL) {
            const RuntimeEnvConfig env = ReadEnvConfig();
            const auto lim = ComputeLimitsOutsideLock(env);
            if (total_slabs_after > lim.max_cache_bytes) {
                (void)TrimIdleByBytesNoDrain(total_slabs_after - lim.max_cache_bytes);
            } else if (idle_slab_bytes >= kLargeIdleSlabCheckBytes) {
                const uint64_t store_live = QueryStoreLiveBytesForDevice(device_id_);
                const uint64_t scratch_live = QueryScratchLiveBytesForDevice(device_id_);
                const uint64_t occupied = store_live + scratch_live;
                if (occupied + total_slabs_after > lim.soft_vram_ceiling) {
                    const uint64_t allowed =
                        (lim.soft_vram_ceiling > occupied)
                            ? std::max<uint64_t>(lim.warm_floor_bytes,
                                                 lim.soft_vram_ceiling - occupied)
                            : lim.warm_floor_bytes;
                    if (total_slabs_after > allowed) {
                        (void)TrimIdleByBytesNoDrain(total_slabs_after - allowed);
                    }
                } else if (lim.reserve_bytes > 0ULL) {
                    int cur_dev = -1;
                    if (hipGetDevice(&cur_dev) == hipSuccess && cur_dev == device_id_) {
                        size_t free_b = 0u, total_b = 0u;
                        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
                            (void)hipGetLastError();
                        } else if (static_cast<uint64_t>(free_b) < lim.reserve_bytes) {
                            (void)TrimIdleByBytesNoDrain(lim.reserve_bytes -
                                                         static_cast<uint64_t>(free_b));
                        }
                    } else {
                        (void)hipGetLastError();
                    }
                }
            }
        }
        return TENZZA_PRIM_OK;
    }

    if (ValidateDeviceFast(device_id_, /*ensure_current=*/true) != TENZZA_PRIM_OK) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (HipFail(hipFree(d_ptr))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    if (standalone_freed_out) *standalone_freed_out += standalone_alloc_bytes;
    return TENZZA_PRIM_OK;
}

int32_t MemoryArbitrator::SetBudget(uint64_t budget_bytes) {
    explicit_budget_bytes_.store(budget_bytes, std::memory_order_release);
    if (budget_bytes > 0ULL) {
        (void)DrainDeferredFrees(/*sync_all=*/true);
    }
    if (device_id_ == 0) {
        tenzza::runtime::arena_pool::ArenaPool().SetArbitratorBudgetBytes(budget_bytes);
        if (budget_bytes > 0ULL) {
            const uint64_t store_share = (budget_bytes * 75ULL) / 100ULL;
            const size_t store_budget = static_cast<size_t>(
                std::min<uint64_t>(budget_bytes, std::max<uint64_t>(16ULL << 20, store_share)));
            tenzza::storage::internal::Store().SetArbitratorBudget(store_budget);

            // Proactively trim idle slabs and excess unpinned store columns to honor new budget.
            const RuntimeEnvConfig env = ReadEnvConfig();
            const auto lim = ComputeLimitsOutsideLock(env);
            uint64_t slab_total = 0ULL;
            {
                std::lock_guard<std::mutex> lk(mu_);
                slab_total = total_slab_bytes_;
            }
            if (slab_total > lim.max_cache_bytes) {
                const uint64_t t1 = TrimIdleByBytes(slab_total - lim.max_cache_bytes);
                if (t1 > 0ULL) {
                    reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
                }
            }
            const uint64_t store_used = QueryStoreLiveBytesForDevice(0);
            if (store_used > static_cast<uint64_t>(store_budget)) {
                const uint64_t excess = store_used - static_cast<uint64_t>(store_budget);
                const uint64_t t15 =
                    tenzza::storage::internal::Store().ReclaimDetachableCaches(excess);
                if (t15 > 0ULL) {
                    reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
                }
                const uint64_t rem_excess = (t15 < excess) ? (excess - t15) : 0ULL;
                if (rem_excess > 0ULL) {
                    const uint64_t evicted =
                        tenzza::storage::internal::Store().EvictToFree(rem_excess);
                    if (evicted > 0ULL) {
                        reclaim_tier2_count_.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                }
            }
        } else {
            tenzza::storage::internal::Store().SetArbitratorBudget(0u);
        }
    } else if (budget_bytes > 0ULL) {
        const RuntimeEnvConfig env = ReadEnvConfig();
        const auto lim = ComputeLimitsOutsideLock(env);
        uint64_t slab_total = 0ULL;
        {
            std::lock_guard<std::mutex> lk(mu_);
            slab_total = total_slab_bytes_;
        }
        if (slab_total > lim.max_cache_bytes) {
            const uint64_t t1 = TrimIdleByBytes(slab_total - lim.max_cache_bytes);
            if (t1 > 0ULL) {
                reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
            }
        }
    }
    return TENZZA_PRIM_OK;
}

int32_t MemoryArbitrator::Reclaim(uint64_t target_free_bytes, uint64_t *freed_bytes_out) {
    using namespace tenzza::runtime::prim_core;
    if (freed_bytes_out) *freed_bytes_out = 0ULL;
    if (target_free_bytes == 0ULL) return TENZZA_PRIM_OK;
    const int32_t dev_rc = ValidateDeviceFast(device_id_, /*ensure_current=*/true);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    uint64_t total_freed = 0ULL;

    // Tier 1: Drain deferred stream-ordered frees, idle query pool slabs, then idle scratch buffers.
    uint64_t tier1_freed = DrainDeferredFrees(/*sync_all=*/true);
    if (tier1_freed < target_free_bytes) {
        tier1_freed += TrimIdleByBytesNoDrain(target_free_bytes - tier1_freed);
    }
    if (tier1_freed < target_free_bytes && device_id_ == 0) {
        size_t free_before = 0u, total_b = 0u;
        const bool had_before =
            (hipMemGetInfo(&free_before, &total_b) == hipSuccess && total_b > 0u);
        if (!had_before) (void)hipGetLastError();

        tenzza::storage::internal::DrainIdleScratchPools();
        const uint64_t scratch_freed =
            tenzza::runtime::arena_pool::ArenaPool().TrimIdleHeavySlots(
                device_id_, /*aggressive=*/true);

        uint64_t extra_freed = scratch_freed;
        if (had_before) {
            size_t free_after = 0u;
            if (hipMemGetInfo(&free_after, &total_b) == hipSuccess && free_after > free_before) {
                const uint64_t delta = static_cast<uint64_t>(free_after - free_before);
                if (delta > extra_freed) extra_freed = delta;
            } else {
                (void)hipGetLastError();
            }
        }
        tier1_freed += extra_freed;
    }
    if (tier1_freed > 0ULL) {
        reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
        total_freed += tier1_freed;
    }

    // Tier 1.5: Reclaim detachable soft caches (lazy_flat + idle d_local_weights) before evicting
    // permanent base columns (zero eviction_count increment).
    if (total_freed < target_free_bytes && device_id_ == 0) {
        const uint64_t deficit = target_free_bytes - total_freed;
        const uint64_t t15 = tenzza::storage::internal::Store().ReclaimDetachableCaches(deficit);
        if (t15 > 0ULL) {
            reclaim_tier1_count_.fetch_add(1ULL, std::memory_order_relaxed);
            total_freed += t15;
        }
    }

    // Tier 2: LRU evict unpinned resident column store entries.
    if (total_freed < target_free_bytes && device_id_ == 0) {
        const uint64_t deficit = target_free_bytes - total_freed;
        const uint64_t tier2_freed = tenzza::storage::internal::Store().EvictToFree(deficit);
        if (tier2_freed > 0ULL) {
            reclaim_tier2_count_.fetch_add(1ULL, std::memory_order_relaxed);
            total_freed += tier2_freed;
        }
    }

    // Tier 3: Signal spill availability when idle + unpinned store could not satisfy target.
    if (total_freed < target_free_bytes) {
        reclaim_tier3_spill_count_.fetch_add(1ULL, std::memory_order_relaxed);
    }

    if (freed_bytes_out) *freed_bytes_out = total_freed;
    return TENZZA_PRIM_OK;
}

void MemoryArbitrator::GetStats(TenzzaMemoryArbitratorStats *out) const {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));

    // Query Store and ScratchArenaPool strictly outside mu_ to guarantee global deadlock freedom.
    const uint64_t store_live_base = QueryStoreLiveBytesForDevice(device_id_);
    const uint64_t store_pinned = QueryStorePinnedBytesForDevice(device_id_);
    const uint64_t scratch_live_base = QueryScratchLiveBytesForDevice(device_id_);

    uint64_t q_live = 0ULL;
    uint64_t q_peak = 0ULL;
    uint64_t q_cached = 0ULL;
    uint64_t scratch_arb = 0ULL;
    uint64_t store_arb = 0ULL;
    {
        std::lock_guard<std::mutex> lk(mu_);
        q_live = query_live_bytes_;
        q_peak = query_peak_bytes_;
        q_cached = ArenaIdleBytesLocked();
        scratch_arb = scratch_arb_live_bytes_;
        store_arb = store_arb_live_bytes_;
    }

    const uint64_t api_budget = explicit_budget_bytes_.load(std::memory_order_acquire);
    const uint64_t env_vram_budget = MiBToBytesClamped(ParseEnvU64OrZero("TENZZA_VRAM_BUDGET_MB"));
    const bool env_store_budget_present = (std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES") != nullptr);
    uint64_t eff_explicit = (api_budget > 0ULL) ? api_budget : env_vram_budget;
    if (eff_explicit > 0ULL && profile_.total_vram_bytes > 0ULL) {
        eff_explicit = std::min<uint64_t>(eff_explicit, profile_.total_vram_bytes);
    }
    uint64_t eff_budget = eff_explicit;
    if (eff_budget == 0ULL) {
        const uint64_t total = profile_.total_vram_bytes;
        eff_budget = (total == 0ULL)
                         ? (8192ULL << 20)
                         : ((total / 100ULL) * 78ULL + ((total % 100ULL) * 78ULL) / 100ULL);
    }
    uint8_t budget_meta = kArbBudgetMetaKnownFlag;
    if (api_budget > 0ULL) {
        budget_meta |= kArbBudgetMetaApiOverrideFlag;
    } else if (env_vram_budget > 0ULL) {
        budget_meta |= kArbBudgetMetaEnvVramOnlyFlag;
        if (device_id_ == 0 && !env_store_budget_present) {
            budget_meta |= kArbBudgetMetaEnvBaseBorrowPermittedFlag;
        }
    }

    out->total_vram_bytes = profile_.total_vram_bytes;
    out->effective_budget_bytes = eff_budget;
    out->store_live_bytes = store_live_base + store_arb;
    out->store_pinned_bytes = store_pinned;
    out->query_live_bytes = q_live;
    out->query_peak_bytes = q_peak;
    out->query_pool_cached_bytes = q_cached;
    out->scratch_live_bytes = scratch_live_base + scratch_arb;
    out->host_spill_live_bytes = spill_manager_.LiveBytes();
    out->host_spill_peak_bytes = spill_manager_.PeakBytes();
    out->spill_out_bytes_total = spill_manager_.SpillOutBytesTotal();
    out->spill_in_bytes_total = spill_manager_.SpillInBytesTotal();
    out->driver_alloc_count = driver_alloc_count_.load(std::memory_order_relaxed);
    out->slab_reuse_count = slab_reuse_count_.load(std::memory_order_relaxed);
    out->reclaim_tier1_count = reclaim_tier1_count_.load(std::memory_order_relaxed);
    out->reclaim_tier2_count = reclaim_tier2_count_.load(std::memory_order_relaxed);
    out->reclaim_tier3_spill_count = reclaim_tier3_spill_count_.load(std::memory_order_relaxed);
    out->unified_memory = profile_.unified_memory;
    out->_pad[0] = budget_meta;
}

void GetGlobalDeviceVramStats(uint64_t *live_bytes_out, uint64_t *peak_bytes_out) {
    auto &g = GetGlobalVramCounters();
    if (g.deferred_pending.load(std::memory_order_acquire) != 0ULL) {
        ForEachDeviceContext([](DeviceContext &ctx) {
            (void)ctx.Arbitrator().DrainDeferredFrees(/*sync_all=*/false);
        });
    }
    if (live_bytes_out) *live_bytes_out = g.live.load(std::memory_order_relaxed);
    if (peak_bytes_out) *peak_bytes_out = g.peak.load(std::memory_order_relaxed);
}

void TrimAllDevicePoolsToKeepBytes(uint64_t keep_bytes) {
    uint64_t total_idle = 0ULL;
    ForEachDeviceContext([&](DeviceContext &ctx) {
        (void)ctx.Arbitrator().DrainDeferredFrees(/*sync_all=*/true);
        total_idle += ctx.Arbitrator().CachedIdleBytes();
    });
    if (total_idle <= keep_bytes) return;
    uint64_t remaining = total_idle - keep_bytes;
    ForEachDeviceContext([&](DeviceContext &ctx) {
        if (remaining == 0ULL) return;
        const uint64_t freed = ctx.Arbitrator().TrimIdleByBytes(remaining);
        remaining = (freed <= remaining) ? (remaining - freed) : 0ULL;
    });
}

} // namespace tenzza::runtime

// ============================================================================
// Pure-C ABI Exports: MemoryArbitrator (7 symbols)
// ============================================================================

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_mem_begin_query(
    int32_t device_id, uint64_t soft_quota_bytes, uint64_t *query_id_out) {
    using namespace tenzza::runtime::prim_core;
    if (!query_id_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    *query_id_out = 0ULL;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    auto &router = tenzza::runtime::GetQueryRouter();
    uint64_t qid = router.next_query_id.fetch_add(1ULL, std::memory_order_relaxed);
    if (qid == 0ULL) qid = router.next_query_id.fetch_add(1ULL, std::memory_order_relaxed);

    const int32_t rc =
        tenzza::runtime::GetDeviceContext(device_id).Arbitrator().BeginQuery(qid, soft_quota_bytes);
    if (rc != TENZZA_PRIM_OK) return rc;
    {
        std::lock_guard<std::mutex> lk(router.mu);
        router.query_to_device[qid] = device_id;
    }
    *query_id_out = qid;
    return TENZZA_PRIM_OK;
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_mem_end_query(uint64_t query_id) {
    if (query_id == 0ULL) return TENZZA_PRIM_ERR_INVALID_ARG;
    auto &router = tenzza::runtime::GetQueryRouter();
    int32_t device_id = -1;
    {
        std::lock_guard<std::mutex> lk(router.mu);
        auto it = router.query_to_device.find(query_id);
        if (it == router.query_to_device.end()) return TENZZA_PRIM_ERR_INVALID_ARG;
        device_id = it->second;
        router.query_to_device.erase(it);
    }
    return tenzza::runtime::GetDeviceContext(device_id).Arbitrator().EndQuery(query_id);
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_mem_alloc_for_query(
    uint64_t query_id, uint64_t bytes, int32_t pool_class, void **d_ptr_out, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!d_ptr_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    *d_ptr_out = nullptr;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    return tenzza::runtime::GetDeviceContext(device_id)
        .Arbitrator()
        .Alloc(query_id, bytes, pool_class, d_ptr_out);
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_mem_free_for_query(
    uint64_t query_id, void *d_ptr, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    return tenzza::runtime::GetDeviceContext(device_id).Arbitrator().Free(query_id, d_ptr);
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_mem_arbitrator_stats(
    int32_t device_id, TenzzaMemoryArbitratorStats *out) {
    using namespace tenzza::runtime::prim_core;
    if (!out) return TENZZA_PRIM_ERR_INVALID_ARG;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    auto &arb = tenzza::runtime::GetDeviceContext(device_id).Arbitrator();
    (void)arb.DrainDeferredFrees(/*sync_all=*/false);
    arb.GetStats(out);
    return TENZZA_PRIM_OK;
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_mem_set_budget(
    int32_t device_id, uint64_t budget_bytes) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    return tenzza::runtime::GetDeviceContext(device_id).Arbitrator().SetBudget(budget_bytes);
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_mem_reclaim(
    int32_t device_id, uint64_t target_free_bytes, uint64_t *freed_bytes_out) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    return tenzza::runtime::GetDeviceContext(device_id)
        .Arbitrator()
        .Reclaim(target_free_bytes, freed_bytes_out);
}
