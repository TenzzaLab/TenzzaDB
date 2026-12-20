// SPDX-License-Identifier: Apache-2.0
// Pure-C11 Pure native GPU Tenzza Device Arena Pool, Pinned Staging Transfers &
// Base128 / Batch Readback Helpers.
// Portable across NVIDIA CUDA and AMD ROCm HIP (zero CUB/rocPRIM headers).

#include "runtime/primitives_internal.hpp"
#include "runtime/workspace_policy.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tenzza::storage::internal {
void DrainIdleScratchPools();
} // namespace tenzza::storage::internal

namespace {

constexpr uint64_t kPoolArenaAlignBytes = tenzza::runtime::workspace::alignment;
constexpr uint64_t kPoolMinBlockBytes = 4096ULL;
constexpr uint64_t kPoolHeadroomCheckMinBytes = 64ULL << 20;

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
    int32_t device_id = 0;
    std::vector<PoolArenaExtent> free_extents; // ascending by off, always coalesced
};

struct LiveAllocMeta {
    uint64_t req_bytes = 0ULL;
    uint64_t alloc_bytes = 0ULL;
    uint64_t slab_id = 0ULL; // 0 == standalone unpooled hipMalloc
    uint64_t slab_off = 0ULL;
    int32_t device_id = 0;
};

struct DevicePoolConfig {
    uint64_t max_cache_bytes = 0ULL;
    uint64_t max_block_bytes = 0ULL;
    uint64_t reserve_bytes = 0ULL;
    uint64_t force_oom_bytes = 0ULL;
    uint64_t vram_limit_bytes = 0ULL;
};

struct DeviceAllocTracker {
    std::mutex mu;
    std::unordered_map<void *, LiveAllocMeta> allocs;
    std::vector<PoolArenaSlab> slabs;
    uint64_t next_slab_id = 0ULL;
    uint64_t use_seq = 0ULL;
    uint64_t live_bytes = 0ULL;
    uint64_t live_alloc_bytes = 0ULL;
    uint64_t peak_bytes = 0ULL;
    uint64_t total_slab_bytes = 0ULL;
    uint64_t pending_slab_bytes = 0ULL;
};

// Reserve pool capacity under the same mutex as the cache lookup. The driver
// allocation and any eviction callbacks always execute with the mutex released.
struct SlabReservation {
    DeviceAllocTracker &tracker;
    uint64_t bytes = 0u;
    explicit SlabReservation(DeviceAllocTracker &t) : tracker(t) {}
    SlabReservation(const SlabReservation &) = delete;
    SlabReservation &operator=(const SlabReservation &) = delete;
    void ReserveLocked(uint64_t n) {
        bytes = n;
        tracker.pending_slab_bytes += n;
    }
    void ReleaseLocked() {
        tracker.pending_slab_bytes -= bytes;
        bytes = 0u;
    }
    ~SlabReservation() {
        if (bytes) {
            std::lock_guard<std::mutex> lk(tracker.mu);
            ReleaseLocked();
        }
    }
};

// Immortal singleton avoids hipFree during static destruction after GPU runtime teardown.
DeviceAllocTracker &GetDeviceAllocTracker() {
    static auto *tracker = new DeviceAllocTracker();
    return *tracker;
}

uint64_t ParseEnvU64OrZero(const char *name) {
    const char *raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return 0ULL;
    char *end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (!end || *end != '\0') return 0ULL;
    return static_cast<uint64_t>(val);
}

bool IsDevicePoolDisabled() {
    return ParseEnvU64OrZero("TENZZA_POOL_DISABLE") != 0ULL;
}

uint64_t CachedDeviceTotalVramBytes(int32_t device_id) {
    constexpr int32_t kMaxCachedDevices = 16;
    static std::atomic<uint64_t> cached_totals[kMaxCachedDevices] = {};
    if (device_id >= 0 && device_id < kMaxCachedDevices) {
        const uint64_t v = cached_totals[device_id].load(std::memory_order_relaxed);
        if (v != 0ULL) return v;
    }
    int cur = -1;
    const bool need_switch = (hipGetDevice(&cur) != hipSuccess || cur != device_id);
    if (need_switch) {
        (void)hipSetDevice(device_id);
    }
    size_t free_b = 0u, total_b = 0u;
    uint64_t v = 0ULL;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0u) {
        v = static_cast<uint64_t>(total_b);
        if (device_id >= 0 && device_id < kMaxCachedDevices) {
            cached_totals[device_id].store(v, std::memory_order_relaxed);
        }
    } else {
        (void)hipGetLastError();
    }
    if (need_switch && cur >= 0) {
        (void)hipSetDevice(cur);
    }
    return v;
}

DevicePoolConfig GetDevicePoolConfig(int32_t device_id) {
    DevicePoolConfig cfg{};
    cfg.force_oom_bytes = ParseEnvU64OrZero("TENZZA_TEST_FORCE_GPU_OOM_BYTES");
    const uint64_t limit_mb = ParseEnvU64OrZero("TENZZA_GPU_VRAM_LIMIT_MB");
    if (limit_mb > 0ULL) {
        cfg.vram_limit_bytes = (limit_mb > (std::numeric_limits<uint64_t>::max() >> 20u))
                                   ? std::numeric_limits<uint64_t>::max()
                                   : (limit_mb << 20u);
    }
    if (IsDevicePoolDisabled() || cfg.force_oom_bytes != 0ULL) {
        return cfg;
    }

    const uint64_t env_mb = ParseEnvU64OrZero("TENZZA_POOL_MAX_MB");
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    const auto limits = tenzza::runtime::workspace::DeviceLimits(
        CachedDeviceTotalVramBytes(device_id), env_mb > (max >> 20u) ? max : env_mb << 20u,
        cfg.vram_limit_bytes);
    cfg.max_cache_bytes = limits.cache;
    cfg.max_block_bytes = limits.block;
    cfg.reserve_bytes = limits.reserve;
    return cfg;
}

uint64_t AlignArenaBytes(uint64_t req) {
    if (req == 0ULL) return 0ULL;
    if (req > std::numeric_limits<uint64_t>::max() - (kPoolArenaAlignBytes - 1ULL)) return req;
    return (req + kPoolArenaAlignBytes - 1ULL) & ~(kPoolArenaAlignBytes - 1ULL);
}

void *ArenaAllocLocked(DeviceAllocTracker &tr, int32_t device_id, uint64_t req_bytes,
                       uint64_t need_bytes) {
    size_t best_s = tr.slabs.size();
    size_t best_e = 0u;
    uint64_t best_len = std::numeric_limits<uint64_t>::max();
    bool best_used_slab = false;
    const bool prefer_used_slab = (need_bytes <= (128ULL << 20));
    for (size_t s = 0u; s < tr.slabs.size(); ++s) {
        const auto &slab = tr.slabs[s];
        if (slab.device_id != device_id) continue;
        const bool is_used = (slab.used_bytes > 0ULL);
        for (size_t e = 0u; e < slab.free_extents.size(); ++e) {
            const uint64_t elen = slab.free_extents[e].len;
            if (elen < need_bytes) continue;
            bool better = false;
            if (best_s == tr.slabs.size()) {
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
    if (best_s == tr.slabs.size()) return nullptr;
    auto &slab = tr.slabs[best_s];
    const uint64_t off = slab.free_extents[best_e].off;
    if (slab.free_extents[best_e].len == need_bytes) {
        slab.free_extents.erase(slab.free_extents.begin() + static_cast<std::ptrdiff_t>(best_e));
    } else {
        slab.free_extents[best_e].off += need_bytes;
        slab.free_extents[best_e].len -= need_bytes;
    }
    slab.used_bytes += need_bytes;
    slab.last_use_seq = ++tr.use_seq;
    tr.live_alloc_bytes += need_bytes;
    void *ptr = static_cast<void *>(slab.base + off);
    tr.allocs[ptr] = LiveAllocMeta{req_bytes, need_bytes, slab.id, off, device_id};
    return ptr;
}

void ArenaFreeExtentLocked(PoolArenaSlab &slab, uint64_t off, uint64_t len) {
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

uint64_t ArenaIdleBytesLocked(const DeviceAllocTracker &tr, int32_t filter_device_id) {
    uint64_t idle = 0ULL;
    for (const auto &slab : tr.slabs) {
        if (filter_device_id >= 0 && slab.device_id != filter_device_id) continue;
        if (slab.used_bytes == 0ULL) idle += slab.bytes;
    }
    return idle;
}

uint64_t EvictIdleSlabsLocked(DeviceAllocTracker &tr, int32_t filter_device_id,
                              uint64_t target_free_bytes,
                              std::vector<std::pair<int32_t, void *>> &to_free) {
    uint64_t freed = 0ULL;
    while (freed < target_free_bytes) {
        size_t best_s = tr.slabs.size();
        uint64_t best_seq = std::numeric_limits<uint64_t>::max();
        for (size_t s = 0u; s < tr.slabs.size(); ++s) {
            const auto &slab = tr.slabs[s];
            if (filter_device_id >= 0 && slab.device_id != filter_device_id) continue;
            if (slab.used_bytes != 0ULL) continue;
            if (slab.last_use_seq < best_seq) {
                best_seq = slab.last_use_seq;
                best_s = s;
            }
        }
        if (best_s == tr.slabs.size()) break;
        const auto &ev = tr.slabs[best_s];
        const uint64_t ev_bytes = ev.bytes;
        to_free.emplace_back(ev.device_id, static_cast<void *>(ev.base));
        tr.total_slab_bytes =
            (ev_bytes <= tr.total_slab_bytes) ? (tr.total_slab_bytes - ev_bytes) : 0ULL;
        tr.slabs.erase(tr.slabs.begin() + static_cast<std::ptrdiff_t>(best_s));
        freed += ev_bytes;
    }
    return freed;
}

void FreeDevicePtrList(const std::vector<std::pair<int32_t, void *>> &to_free) {
    if (to_free.empty()) return;
    int cur_dev = -1;
    const bool have_cur = (hipGetDevice(&cur_dev) == hipSuccess && cur_dev >= 0);
    int active_dev = have_cur ? cur_dev : -1;
    for (const auto &ev : to_free) {
        if (ev.first != active_dev) {
            (void)hipSetDevice(ev.first);
            active_dev = ev.first;
        }
        (void)hipFree(ev.second);
    }
    if (have_cur && active_dev != cur_dev) {
        (void)hipSetDevice(cur_dev);
    }
    (void)hipGetLastError();
}

uint64_t TrimDevicePoolForDeviceByBytes(DeviceAllocTracker &tr, int32_t device_id,
                                     uint64_t target_free_bytes) {
    if (target_free_bytes == 0ULL) return 0ULL;
    std::vector<std::pair<int32_t, void *>> to_free;
    uint64_t freed = 0ULL;
    {
        std::lock_guard<std::mutex> lk(tr.mu);
        freed = EvictIdleSlabsLocked(tr, device_id, target_free_bytes, to_free);
    }
    FreeDevicePtrList(to_free);
    return freed;
}

void DrainDevicePoolForDevice(DeviceAllocTracker &tr, int32_t device_id) {
    std::vector<std::pair<int32_t, void *>> to_free;
    {
        std::lock_guard<std::mutex> lk(tr.mu);
        (void)EvictIdleSlabsLocked(tr, device_id, std::numeric_limits<uint64_t>::max(), to_free);
    }
    FreeDevicePtrList(to_free);
}

bool ExceedsConfiguredVramLimit(const DevicePoolConfig &cfg, uint64_t live_bytes, uint64_t req_bytes) {
    if (cfg.force_oom_bytes > 0ULL &&
        (req_bytes >= cfg.force_oom_bytes ||
         live_bytes > std::numeric_limits<uint64_t>::max() - req_bytes ||
         (live_bytes + req_bytes) >= cfg.force_oom_bytes)) {
        return true;
    }
    if (cfg.vram_limit_bytes > 0ULL) {
        if (live_bytes > cfg.vram_limit_bytes || req_bytes > (cfg.vram_limit_bytes - live_bytes)) {
            return true;
        }
    }
    return false;
}

// Immortal pool of pinned host staging buffers + events for zero-blocking small H2D/D2H copies.
struct PinnedStageSlot {
    uint8_t *buf = nullptr;
    hipEvent_t ev = nullptr;
    bool in_use = false;
    bool has_event = false;
};

struct PinnedStagingPool {
    static constexpr size_t kNumSlots = 8u;
    static constexpr size_t kSlotBytes = 65536u; // 64 KiB per slot
    std::mutex mu;
    PinnedStageSlot slots[kNumSlots]{};
    size_t rr_cursor = 0u;
};

PinnedStagingPool &GetPinnedStagingPool() {
    static auto *pool = new PinnedStagingPool();
    return *pool;
}

int AcquirePinnedStageSlot(uint8_t **buf_out, hipEvent_t *ev_out) {
    auto &pool = GetPinnedStagingPool();
    int picked = -1;
    hipEvent_t wait_ev = nullptr;
    bool need_alloc = false;
    {
        std::lock_guard<std::mutex> lk(pool.mu);
        // Pass 1: prefer an idle, already-initialized, already-completed slot.
        for (size_t k = 0u; k < PinnedStagingPool::kNumSlots; ++k) {
            const size_t idx = (pool.rr_cursor + k) % PinnedStagingPool::kNumSlots;
            auto &s = pool.slots[idx];
            if (s.in_use || s.buf == nullptr) continue;
            if (!s.has_event || hipEventQuery(s.ev) == hipSuccess) {
                s.has_event = false;
                s.in_use = true;
                pool.rr_cursor = (idx + 1u) % PinnedStagingPool::kNumSlots;
                *buf_out = s.buf;
                *ev_out = s.ev;
                return static_cast<int>(idx);
            }
            (void)hipGetLastError();
        }
        // Pass 2: lazily allocate an uninitialized slot.
        for (size_t k = 0u; k < PinnedStagingPool::kNumSlots; ++k) {
            const size_t idx = (pool.rr_cursor + k) % PinnedStagingPool::kNumSlots;
            auto &s = pool.slots[idx];
            if (!s.in_use && s.buf == nullptr) {
                s.in_use = true;
                pool.rr_cursor = (idx + 1u) % PinnedStagingPool::kNumSlots;
                picked = static_cast<int>(idx);
                need_alloc = true;
                break;
            }
        }
        // Pass 3: wait on an idle slot whose prior async H2D event is still in flight.
        if (picked < 0) {
            for (size_t k = 0u; k < PinnedStagingPool::kNumSlots; ++k) {
                const size_t idx = (pool.rr_cursor + k) % PinnedStagingPool::kNumSlots;
                auto &s = pool.slots[idx];
                if (!s.in_use && s.buf != nullptr) {
                    s.in_use = true;
                    wait_ev = s.has_event ? s.ev : nullptr;
                    s.has_event = false;
                    pool.rr_cursor = (idx + 1u) % PinnedStagingPool::kNumSlots;
                    picked = static_cast<int>(idx);
                    *buf_out = s.buf;
                    *ev_out = s.ev;
                    break;
                }
            }
        }
    }
    if (picked < 0) return -1;
    if (need_alloc) {
        uint8_t *p = nullptr;
        hipEvent_t e = nullptr;
        if (hipHostMalloc(&p, PinnedStagingPool::kSlotBytes) != hipSuccess || p == nullptr ||
            hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess || e == nullptr) {
            (void)hipGetLastError();
            if (e != nullptr) (void)hipEventDestroy(e);
            if (p != nullptr) (void)hipHostFree(p);
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.slots[picked].in_use = false;
            return -1;
        }
        {
            std::lock_guard<std::mutex> lk(pool.mu);
            pool.slots[picked].buf = p;
            pool.slots[picked].ev = e;
            pool.slots[picked].has_event = false;
        }
        *buf_out = p;
        *ev_out = e;
        return picked;
    }
    if (wait_ev != nullptr) {
        (void)hipEventSynchronize(wait_ev);
        (void)hipGetLastError();
    }
    return picked;
}

void ReleasePinnedStageSlot(int idx, bool has_pending_event) {
    if (idx < 0) return;
    auto &pool = GetPinnedStagingPool();
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.slots[idx].has_event = has_pending_event;
    pool.slots[idx].in_use = false;
}

} // namespace

#include "runtime/flat_base128.hpp"
extern "C" TENZZA_INTERNAL_EXPORT void tenzza_pool_trim(size_t keep_bytes) {
    auto &tr = GetDeviceAllocTracker();
    std::vector<std::pair<int32_t, void *>> to_free;
    {
        std::lock_guard<std::mutex> lk(tr.mu);
        const uint64_t keep_u64 = static_cast<uint64_t>(keep_bytes);
        const uint64_t idle_b = ArenaIdleBytesLocked(tr, -1);
        if (idle_b > keep_u64) {
            (void)EvictIdleSlabsLocked(tr, -1, idle_b - keep_u64, to_free);
        }
    }
    FreeDevicePtrList(to_free);
}

extern "C" TENZZA_INTERNAL_EXPORT uint64_t tenzza_pool_idle_bytes(int32_t device_id) {
    auto &tr = GetDeviceAllocTracker();
    std::lock_guard<std::mutex> lk(tr.mu);
    return ArenaIdleBytesLocked(tr, device_id);
}

extern "C" int32_t tenzza_device_alloc(uint64_t bytes, void **d_ptr_out, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!d_ptr_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    *d_ptr_out = nullptr;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (bytes == 0u) return TENZZA_PRIM_OK;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }

    auto &tr = GetDeviceAllocTracker();
    const DevicePoolConfig cfg = GetDevicePoolConfig(device_id);
    const uint64_t need_bytes = AlignArenaBytes(bytes);
    const bool use_pool = (cfg.max_cache_bytes >= kPoolMinBlockBytes &&
                           need_bytes <= cfg.max_block_bytes && need_bytes <= cfg.max_cache_bytes);

    {
        std::lock_guard<std::mutex> lk(tr.mu);
        if (ExceedsConfiguredVramLimit(cfg, tr.live_bytes, bytes)) {
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        // Reserve atomically before arena pop or hipMalloc so concurrent allocations cannot overshoot cap.
        tr.live_bytes += bytes;
        if (tr.live_bytes > tr.peak_bytes) {
            tr.peak_bytes = tr.live_bytes;
        }
        if (use_pool) {
            void *cached_ptr = ArenaAllocLocked(tr, device_id, bytes, need_bytes);
            if (cached_ptr != nullptr) {
                *d_ptr_out = cached_ptr;
                return TENZZA_PRIM_OK;
            }
        }
    }

    // Strictly outside tr.mu: switch active device and service OS hipMalloc miss.
    if (ValidateDeviceFast(device_id, /*ensure_current=*/true) != TENZZA_PRIM_OK) {
        std::lock_guard<std::mutex> lk(tr.mu);
        tr.live_bytes = (bytes <= tr.live_bytes) ? (tr.live_bytes - bytes) : 0ULL;
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }

    using namespace tenzza::runtime::workspace;
    SlabReservation reservation(tr);
    uint64_t slab_sz = 0;
    if (use_pool) {
        const uint64_t target = SlabTarget(need_bytes, cfg.max_block_bytes);
        std::vector<std::pair<int32_t, void *>> to_free;
        {
            std::lock_guard<std::mutex> lk(tr.mu);
            if (auto *hit = ArenaAllocLocked(tr, device_id, bytes, need_bytes)) {
                *d_ptr_out = hit;
                return TENZZA_PRIM_OK;
            }
            const auto room = [&]() {
                return Available(Available(cfg.max_cache_bytes, tr.total_slab_bytes), tr.pending_slab_bytes);
            };
            const uint64_t available = room();
            if (need_bytes > available && tr.pending_slab_bytes < cfg.max_cache_bytes) {
                const uint64_t deficit = need_bytes - available;
                const uint64_t freed = EvictIdleSlabsLocked(tr, device_id, deficit, to_free);
                if (freed < deficit) EvictIdleSlabsLocked(tr, -1, deficit - freed, to_free);
            }
            slab_sz = Fit(need_bytes, target, room());
            reservation.ReserveLocked(slab_sz);
        }
        FreeDevicePtrList(to_free);
    }

    uint64_t alloc_bytes = (slab_sz > 0ULL) ? slab_sz : bytes;
    // Proactive VRAM headroom guard: ONLY on super-slab / large standalone hipMalloc misses
    // (zero hipMemGetInfo on arena hits). Reclaims non-Tenzza scratch pools first (retrying arena
    // reuse if e.g. FixedCompMru just freed an extent inside an existing super-slab!).
    if (alloc_bytes >= kPoolHeadroomCheckMinBytes) {
        size_t free_b = 0u, total_b = 0u;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0u) {
            const uint64_t reserve = DeviceLimits(total_b, 0u, 0u).reserve;
            const uint64_t soft_reserve =
                SoftHeadroomBytes(static_cast<uint64_t>(total_b), reserve);
            if (slab_sz > need_bytes &&
                static_cast<uint64_t>(free_b) < WithMargin(alloc_bytes, soft_reserve)) {
                slab_sz = need_bytes;
                alloc_bytes = need_bytes;
            }
            bool drained_other = false;
            const uint64_t soft_need = WithMargin(alloc_bytes, soft_reserve);
            if (device_id == 0 && static_cast<uint64_t>(free_b) < soft_need) {
                tenzza::storage::internal::DrainIdleScratchPools();
                drained_other = true;
                if (use_pool) {
                    std::lock_guard<std::mutex> lk(tr.mu);
                    void *reclaimed = ArenaAllocLocked(tr, device_id, bytes, need_bytes);
                    if (reclaimed != nullptr) {
                        reservation.ReleaseLocked();
                        *d_ptr_out = reclaimed;
                        return TENZZA_PRIM_OK;
                    }
                }
                (void)ValidateDeviceFast(device_id, /*ensure_current=*/true);
                if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
                    (void)hipGetLastError();
                }
            }
            const uint64_t need = WithMargin(alloc_bytes, reserve);
            if (static_cast<uint64_t>(free_b) < need) {
                if (device_id == 0 && !drained_other) {
                    tenzza::storage::internal::DrainIdleScratchPools();
                    if (use_pool) {
                        std::lock_guard<std::mutex> lk(tr.mu);
                        void *reclaimed = ArenaAllocLocked(tr, device_id, bytes, need_bytes);
                        if (reclaimed != nullptr) {
                            reservation.ReleaseLocked();
                            *d_ptr_out = reclaimed;
                            return TENZZA_PRIM_OK;
                        }
                    }
                    (void)ValidateDeviceFast(device_id, /*ensure_current=*/true);
                    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
                        (void)hipGetLastError();
                    }
                }
                if (static_cast<uint64_t>(free_b) < need) {
                    const uint64_t deficit = need - static_cast<uint64_t>(free_b);
                    const uint64_t trimmed = TrimDevicePoolForDeviceByBytes(tr, device_id, deficit);
                    if (trimmed > 0ULL) {
                        (void)ValidateDeviceFast(device_id, /*ensure_current=*/true);
                        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
                            (void)hipGetLastError();
                        }
                    }
                }
                if (device_id == 0 && static_cast<uint64_t>(free_b) < need) {
                    const uint64_t deficit = need - static_cast<uint64_t>(free_b);
                    if (const auto *store_api = tenzza_storage_column_store_api();
                        store_api && store_api->evict_to_free) {
                        (void)store_api->evict_to_free(deficit, nullptr);
                    } else {
                        (void)tenzza::storage::internal::Store().EvictToFree(deficit);
                    }
                    (void)ValidateDeviceFast(device_id, /*ensure_current=*/true);
                }
            }
        } else {
            (void)hipGetLastError();
        }
    }

    void *ptr = nullptr;
    bool ok = (!HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) && ptr != nullptr);
    if (!ok && slab_sz > bytes) {
        slab_sz = 0;
        alloc_bytes = bytes;
        ok = !HipFail(hipMalloc(&ptr, static_cast<size_t>(bytes))) && ptr != nullptr;
    }
    if (!ok) {
        if (device_id == 0) {
            tenzza::storage::internal::DrainIdleScratchPools();
            if (use_pool) {
                std::lock_guard<std::mutex> lk(tr.mu);
                void *reclaimed = ArenaAllocLocked(tr, device_id, bytes, need_bytes);
                if (reclaimed != nullptr) {
                    reservation.ReleaseLocked();
                    *d_ptr_out = reclaimed;
                    return TENZZA_PRIM_OK;
                }
            }
        }
        DrainDevicePoolForDevice(tr, device_id);
        (void)hipGetLastError();
        (void)ValidateDeviceFast(device_id, /*ensure_current=*/true);
        ok = (!HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) && ptr != nullptr);
    }
    if (!ok) {
        if (device_id == 0) {
            if (const auto *store_api = tenzza_storage_column_store_api();
                store_api && store_api->evict_to_free) {
                (void)store_api->evict_to_free(alloc_bytes, nullptr);
            } else {
                (void)tenzza::storage::internal::Store().EvictToFree(alloc_bytes);
            }
        }
        (void)hipGetLastError();
        (void)ValidateDeviceFast(device_id, /*ensure_current=*/true);
        ok = (!HipFail(hipMalloc(&ptr, static_cast<size_t>(alloc_bytes))) && ptr != nullptr);
    }
    if (!ok) {
        std::lock_guard<std::mutex> lk(tr.mu);
        tr.live_bytes = (bytes <= tr.live_bytes) ? (tr.live_bytes - bytes) : 0ULL;
        return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    }
    {
        std::lock_guard<std::mutex> lk(tr.mu);
        reservation.ReleaseLocked();
        if (slab_sz > 0ULL) {
            PoolArenaSlab slab{};
            slab.id = ++tr.next_slab_id;
            slab.base = static_cast<uint8_t *>(ptr);
            slab.bytes = slab_sz;
            slab.used_bytes = need_bytes;
            slab.last_use_seq = ++tr.use_seq;
            slab.device_id = device_id;
            if (slab_sz > need_bytes) {
                slab.free_extents.push_back(PoolArenaExtent{need_bytes, slab_sz - need_bytes});
            }
            const uint64_t sid = slab.id;
            tr.slabs.push_back(std::move(slab));
            tr.total_slab_bytes += slab_sz;
            tr.live_alloc_bytes += need_bytes;
            tr.allocs[ptr] = LiveAllocMeta{bytes, need_bytes, sid, 0ULL, device_id};
        } else {
            tr.live_alloc_bytes += alloc_bytes;
            tr.allocs[ptr] = LiveAllocMeta{bytes, alloc_bytes, 0ULL, 0ULL, device_id};
        }
    }
    *d_ptr_out = ptr;
    return TENZZA_PRIM_OK;
}

extern "C" int32_t tenzza_device_free(void *d_ptr, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!d_ptr) return TENZZA_PRIM_OK;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    auto &tr = GetDeviceAllocTracker();
    const DevicePoolConfig cfg = GetDevicePoolConfig(device_id);
    bool returned_to_pool = false;
    bool large_slab_idle = false;
    std::vector<std::pair<int32_t, void *>> evicted_to_free;
    {
        std::lock_guard<std::mutex> lk(tr.mu);
        auto it = tr.allocs.find(d_ptr);
        if (it != tr.allocs.end()) {
            const LiveAllocMeta meta = it->second;
            tr.live_bytes =
                (meta.req_bytes <= tr.live_bytes) ? (tr.live_bytes - meta.req_bytes) : 0ULL;
            tr.live_alloc_bytes = (meta.alloc_bytes <= tr.live_alloc_bytes)
                                      ? (tr.live_alloc_bytes - meta.alloc_bytes)
                                      : 0ULL;
            tr.allocs.erase(it);
            if (meta.slab_id != 0ULL) {
                for (auto &slab : tr.slabs) {
                    if (slab.id == meta.slab_id) {
                        ArenaFreeExtentLocked(slab, meta.slab_off, meta.alloc_bytes);
                        slab.last_use_seq = ++tr.use_seq;
                        returned_to_pool = true;
                        large_slab_idle =
                            (slab.used_bytes == 0ULL && slab.bytes >= kPoolHeadroomCheckMinBytes);
                        break;
                    }
                }
                if (tr.total_slab_bytes > cfg.max_cache_bytes) {
                    (void)EvictIdleSlabsLocked(tr, -1, tr.total_slab_bytes - cfg.max_cache_bytes,
                                               evicted_to_free);
                }
            }
        }
    }

    FreeDevicePtrList(evicted_to_free);
    if (returned_to_pool) {
        if (large_slab_idle && cfg.reserve_bytes > 0ULL) {
            int cur_dev = -1;
            if (hipGetDevice(&cur_dev) == hipSuccess && cur_dev == device_id) {
                size_t free_b = 0u, total_b = 0u;
                if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
                    (void)hipGetLastError();
                } else if (static_cast<uint64_t>(free_b) < cfg.reserve_bytes) {
                    (void)TrimDevicePoolForDeviceByBytes(
                        tr, device_id, cfg.reserve_bytes - static_cast<uint64_t>(free_b));
                }
            }
        }
        return TENZZA_PRIM_OK;
    }
    if (ValidateDeviceFast(device_id, /*ensure_current=*/true) != TENZZA_PRIM_OK) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    if (HipFail(hipFree(d_ptr))) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    return TENZZA_PRIM_OK;
}

extern "C" int32_t tenzza_memcpy_h2d(void *d_dst, const void *h_src, uint64_t bytes,
                                          int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (bytes == 0u) return TENZZA_PRIM_OK;
    if (!d_dst || !h_src) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    const size_t nbytes = static_cast<size_t>(bytes);
    if (device_id == 0 && nbytes <= PinnedStagingPool::kSlotBytes) {
        uint8_t *pin_buf = nullptr;
        hipEvent_t ev = nullptr;
        const int slot = AcquirePinnedStageSlot(&pin_buf, &ev);
        if (slot >= 0) {
            std::memcpy(pin_buf, h_src, nbytes);
            if (HipFail(hipMemcpyAsync(d_dst, pin_buf, nbytes, hipMemcpyHostToDevice, nullptr))) {
                ReleasePinnedStageSlot(slot, false);
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            const bool recorded = !HipFail(hipEventRecord(ev, nullptr));
            if (!recorded) {
                (void)hipStreamSynchronize(nullptr);
            }
            ReleasePinnedStageSlot(slot, recorded);
            return TENZZA_PRIM_OK;
        }
    }
    if (HipFail(hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, nullptr)) ||
        HipFail(hipStreamSynchronize(nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_PRIM_OK;
}

extern "C" int32_t tenzza_memcpy_d2h(void *h_dst, const void *d_src, uint64_t bytes,
                                          int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (bytes == 0u) return TENZZA_PRIM_OK;
    if (!h_dst || !d_src) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    const size_t nbytes = static_cast<size_t>(bytes);
    if (device_id == 0 && nbytes <= PinnedStagingPool::kSlotBytes) {
        uint8_t *pin_buf = nullptr;
        hipEvent_t ev = nullptr;
        const int slot = AcquirePinnedStageSlot(&pin_buf, &ev);
        if (slot >= 0) {
            const bool fail =
                HipFail(hipMemcpyAsync(pin_buf, d_src, nbytes, hipMemcpyDeviceToHost, nullptr)) ||
                HipFail(hipStreamSynchronize(nullptr));
            if (!fail) {
                std::memcpy(h_dst, pin_buf, nbytes);
            }
            ReleasePinnedStageSlot(slot, false);
            return fail ? TENZZA_PRIM_ERR_KERNEL_LAUNCH : TENZZA_PRIM_OK;
        }
    }
    if (HipFail(hipMemcpyAsync(h_dst, d_src, nbytes, hipMemcpyDeviceToHost, nullptr)) ||
        HipFail(hipStreamSynchronize(nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_PRIM_OK;
}
#include "runtime/readback_batch.hpp"
extern "C" int32_t tenzza_device_memset(void *d_dst, int32_t byte_value, uint64_t bytes,
                                             int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (bytes == 0u) return TENZZA_PRIM_OK;
    if (!d_dst) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return TENZZA_PRIM_ERR_OVERFLOW;
    }
    if (HipFail(hipMemsetAsync(d_dst, byte_value, static_cast<size_t>(bytes), nullptr))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_PRIM_OK;
}

extern "C" int32_t tenzza_device_sync(int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    if (HipFail(hipDeviceSynchronize())) return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    return TENZZA_PRIM_OK;
}

extern "C" int32_t tenzza_device_vram_stats(uint64_t *live_bytes_out,
                                                uint64_t *peak_bytes_out) {
    auto &tr = GetDeviceAllocTracker();
    std::lock_guard<std::mutex> lk(tr.mu);
    if (live_bytes_out) *live_bytes_out = tr.live_bytes;
    if (peak_bytes_out) *peak_bytes_out = tr.peak_bytes;
    return TENZZA_PRIM_OK;
}
