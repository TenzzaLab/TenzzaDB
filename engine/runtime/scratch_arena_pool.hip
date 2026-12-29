// SPDX-License-Identifier: Apache-2.0
// Multi-stream GPU ScratchArenaPool implementation (Fast/Heavy Anti-HOL lanes,
// lazy per-slot allocation, anti-bloat dynamic borrow, out-of-lock hipFree).
// Portable across NVIDIA CUDA and AMD ROCm HIP; zero external framework dependency.
#include "runtime/gpu_device_profile.hpp"
#include "runtime/scratch_arena_pool.hpp"
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstring>

namespace tenzza::runtime::arena_pool {
namespace {

constexpr size_t kFastGrowAlignBytes = 16ULL << 20;
constexpr size_t kBorrowAlignBytes = 4ULL << 20;
constexpr size_t kHostMetaAlignBytes = 1ULL << 20;
constexpr uint32_t kMaxOomEvictRetries = 32u;

inline size_t AlignUp(size_t value, size_t align) {
    return (value + align - 1u) & ~(align - 1u);
}

inline bool EnsureDevice(int device_id) {
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || cur != device_id) {
        if (hipSetDevice(device_id) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
    }
    return true;
}

inline uint64_t CachedDeviceTotalVramBytes(int device_id) {
    return tenzza::runtime::hw::GetGpuDeviceProfile(device_id).total_vram_bytes;
}

inline uint64_t ScratchAllocMarginBytes(int device_id) {
    const uint64_t total_b = CachedDeviceTotalVramBytes(device_id);
    if (total_b == 0ULL) return 256ULL << 20;
    return std::clamp<uint64_t>(total_b / 64ULL, 128ULL << 20, 512ULL << 20);
}

inline size_t HeavySlotBaseBytes(int device_id) {
    const uint64_t total_vram_b = CachedDeviceTotalVramBytes(device_id);
    if (total_vram_b == 0ULL) return 32ULL << 20;
    return static_cast<size_t>(
        std::clamp<uint64_t>(total_vram_b / 512ULL, 32ULL << 20, kHeavySlotDefaultBytes));
}

inline void SubAtomicClamped(std::atomic<uint64_t> &counter, uint64_t delta) {
    if (delta == 0ULL) return;
    uint64_t cur = counter.load(std::memory_order_relaxed);
    while (cur > 0ULL) {
        const uint64_t next = (cur >= delta) ? (cur - delta) : 0ULL;
        if (counter.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
            break;
        }
    }
}

inline uint32_t ParseConfiguredSlots() {
    const char *env = std::getenv("TENZZA_GPU_EXEC_SLOTS");
    if (!env || !env[0]) {
        return kDefaultExecSlots;
    }
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end == env || (end && *end != '\0')) {
        return kDefaultExecSlots;
    }
    if (parsed < kMinExecSlots) return kMinExecSlots;
    if (parsed > kMaxExecSlots) return kMaxExecSlots;
    return static_cast<uint32_t>(parsed);
}

struct OptionalArenaPoolOps {
    using AllocFn = int32_t (*)(uint64_t, void **, int32_t);
    using FreeFn = int32_t (*)(void *, int32_t);
    AllocFn alloc_fn = nullptr;
    FreeFn free_fn = nullptr;
};

inline const OptionalArenaPoolOps &GetOptionalArenaPoolOps() {
    static const OptionalArenaPoolOps ops = []() -> OptionalArenaPoolOps {
        OptionalArenaPoolOps res{};
#if !defined(_WIN32)
        auto resolve = [](const char *sym_name) -> void * {
            void *sym = dlsym(RTLD_DEFAULT, sym_name);
            if (!sym) {
                Dl_info info{};
                if (dladdr(reinterpret_cast<const void *>(&GetOptionalArenaPoolOps), &info) != 0 &&
                    info.dli_fname != nullptr) {
                    if (void *self_h = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY)) {
                        sym = dlsym(self_h, sym_name);
                        dlclose(self_h);
                    }
                }
            }
            return sym;
        };
        void *sa = resolve("tenzza_device_alloc");
        void *sf = resolve("tenzza_device_free");
        if (sa && sf) {
            std::memcpy(&res.alloc_fn, &sa, sizeof(res.alloc_fn));
            std::memcpy(&res.free_fn, &sf, sizeof(res.free_fn));
        }
#endif
        return res;
    }();
    return ops;
}

inline void SyncStreamIfBusy(hipStream_t stream) {
    if (!stream) return;
    const hipError_t q = hipStreamQuery(stream);
    if (q == hipSuccess) return;
    if (q == hipErrorNotReady) {
        (void)hipGetLastError();
        (void)hipStreamSynchronize(stream);
    } else {
        (void)hipGetLastError();
        (void)hipStreamSynchronize(stream);
    }
}

inline bool TryBorrowFromOptionalDevicePool(uint8_t **out_ptr, size_t alloc_bytes, int device_id) {
    if (!out_ptr || alloc_bytes == 0u) return false;
    const auto &ops = GetOptionalArenaPoolOps();
    if (!ops.alloc_fn || !ops.free_fn) return false;
    void *p = nullptr;
    if (ops.alloc_fn(static_cast<uint64_t>(alloc_bytes), &p, static_cast<int32_t>(device_id)) == 0 &&
        p != nullptr) {
        *out_ptr = static_cast<uint8_t *>(p);
        return true;
    }
    return false;
}

inline void FreeBorrowToOptionalDevicePool(void *ptr, int device_id) {
    if (!ptr) return;
    const auto &ops = GetOptionalArenaPoolOps();
    if (ops.free_fn) {
        (void)ops.free_fn(ptr, static_cast<int32_t>(device_id));
    } else {
        (void)hipFree(ptr);
    }
}

inline void FreeBorrowedScratch(ExecContextSlot *slot,
                                std::atomic<uint64_t> &dynamic_borrow_bytes,
                                std::atomic<uint64_t> &direct_borrow_bytes) {
    if (!slot || !slot->d_borrow) {
        return;
    }
    SyncStreamIfBusy(slot->stream);
    if (slot->d_borrow_from_pool) {
        FreeBorrowToOptionalDevicePool(slot->d_borrow, slot->device_id);
    } else {
        (void)hipFree(slot->d_borrow);
    }
    const uint64_t freed = static_cast<uint64_t>(slot->d_borrow_cap);
    const bool was_from_pool = slot->d_borrow_from_pool;
    slot->d_borrow = nullptr;
    slot->d_borrow_cap = 0u;
    slot->d_borrow_from_pool = false;
    if (!was_from_pool) {
        SubAtomicClamped(direct_borrow_bytes, freed);
    }
    uint64_t cur = dynamic_borrow_bytes.load(std::memory_order_relaxed);
    while (cur > 0u) {
        const uint64_t next = (cur >= freed) ? (cur - freed) : 0u;
        if (dynamic_borrow_bytes.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
            break;
        }
    }
}

inline bool AllocDeviceWithEvict(uint8_t **out_ptr, size_t alloc_bytes,
                                 BudgetEvictCallback evict_cb,
                                 int device_id) {
    if (!out_ptr || alloc_bytes == 0u) return false;
    *out_ptr = nullptr;
    // Decouple transient scratch allocations from store residency budget: only reclaim
    // idle scratch pools (and resident columns as a last resort) when physical free VRAM
    // is genuinely below `alloc_bytes + margin` or hipMalloc returns OOM.
    if (evict_cb) {
        const uint64_t margin = ScratchAllocMarginBytes(device_id);
        const uint64_t alloc_u64 = static_cast<uint64_t>(alloc_bytes);
        const uint64_t target_free_u64 =
            (alloc_u64 <= std::numeric_limits<uint64_t>::max() - margin)
                ? (alloc_u64 + margin)
                : std::numeric_limits<uint64_t>::max();
        size_t free_b = 0u, total_b = 0u;
        const bool info_ok = (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0u);
        if (!info_ok) {
            (void)hipGetLastError();
        }
        if (!info_ok || static_cast<uint64_t>(free_b) < target_free_u64) {
            const size_t target_sz = static_cast<size_t>(std::min<uint64_t>(
                target_free_u64, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
            evict_cb(target_sz > 0u ? target_sz : alloc_bytes);
        }
    }
    if (hipMalloc(out_ptr, alloc_bytes) == hipSuccess) {
        return true;
    }
    (void)hipGetLastError();
    if (!evict_cb) {
        return false;
    }
    for (uint32_t attempt = 0u; attempt < kMaxOomEvictRetries; ++attempt) {
        size_t free_before = 0u, total_b = 0u;
        (void)hipMemGetInfo(&free_before, &total_b);
        evict_cb(0u);
        if (hipMalloc(out_ptr, alloc_bytes) == hipSuccess) {
            return true;
        }
        (void)hipGetLastError();
        size_t free_after = 0u;
        if (hipMemGetInfo(&free_after, &total_b) == hipSuccess && free_after <= free_before) {
            break;
        }
    }
    return false;
}

inline bool EnsureSlotResourcesInitialized(ExecContextSlot *slot, int device_id,
                                           BudgetEvictCallback evict_cb,
                                           std::atomic<uint64_t> &resident_base_bytes) {
    if (!slot) return false;
    if (!EnsureDevice(device_id)) return false;
    slot->device_id = device_id;

    if (!slot->stream) {
        if (hipStreamCreateWithFlags(&slot->stream, hipStreamNonBlocking) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
    }
    if (!slot->h_meta) {
        uint8_t *hm = nullptr;
        if (hipHostMalloc(&hm, kDefaultHostMetaBytes) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        slot->h_meta = hm;
        slot->h_meta_cap = kDefaultHostMetaBytes;
    }
    if (!slot->d_base) {
        const uint64_t total_vram_b = CachedDeviceTotalVramBytes(device_id);
        const size_t fast_base =
            (total_vram_b > 0ULL)
                ? static_cast<size_t>(std::clamp<uint64_t>(
                      total_vram_b / 1024ULL, 16ULL << 20, kFastSlotDefaultBytes))
                : (16ULL << 20);
        const size_t heavy_base =
            (total_vram_b > 0ULL)
                ? static_cast<size_t>(std::clamp<uint64_t>(
                      total_vram_b / 512ULL, 32ULL << 20, kHeavySlotDefaultBytes))
                : (32ULL << 20);
        const size_t base_bytes = (slot->lane == ExecLane::FAST) ? fast_base : heavy_base;
        uint8_t *db = nullptr;
        if (!AllocDeviceWithEvict(&db, base_bytes, evict_cb, device_id)) {
            return false;
        }
        slot->d_base = db;
        slot->d_cap = base_bytes;
        resident_base_bytes.fetch_add(static_cast<uint64_t>(base_bytes), std::memory_order_relaxed);
    }
    return true;
}

} // namespace

bool ExecSlotLease::Ensure(size_t need_bytes, size_t need_hmeta, int device_id) {
    if (!pool_ || !slot_) return false;
    return pool_->EnsureSlotCapacity(slot_, need_bytes, need_hmeta, device_id);
}

void ExecSlotLease::Release() {
    if (!pool_ || !slot_) return;
    ScratchArenaPool *pool = pool_;
    ExecContextSlot *slot = slot_;
    const bool track = track_thread_order_;
    pool_ = nullptr;
    slot_ = nullptr;
    track_thread_order_ = false;
    pool->ReleaseSlot(slot, track);
}

ScratchArenaPool::ScratchArenaPool() {
    total_slots_ = ParseConfiguredSlots();
    fast_slots_ = std::max<uint32_t>(kMinFastLaneSlots, (total_slots_ + 1u) / 3u);
    if (fast_slots_ >= total_slots_) {
        fast_slots_ = kMinFastLaneSlots;
    }
    heavy_slots_ = total_slots_ - fast_slots_;
    slots_.reserve(total_slots_);
    for (uint32_t i = 0u; i < total_slots_; ++i) {
        auto *slot = new ExecContextSlot();
        slot->slot_idx = static_cast<int>(i);
        slot->lane = (i < fast_slots_) ? ExecLane::FAST : ExecLane::HEAVY;
        slots_.push_back(slot);
    }
}

bool ScratchArenaPool::EnsureInitializedLocked(int device_id) {
    if (!initialized_) {
        device_id_ = device_id;
        initialized_ = true;
    }
    return !slots_.empty();
}

size_t ScratchArenaPool::EffectiveVramBudgetBytes() const {
    const uint64_t arb_b = arbitrator_budget_bytes_.load(std::memory_order_acquire);
    if (arb_b > 0ULL) {
        return static_cast<size_t>(arb_b);
    }
    if (const char *env = std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES")) {
        const uint64_t v = std::strtoull(env, nullptr, 10);
        if (v >= (16ULL << 20)) {
            return static_cast<size_t>(v);
        }
    }
    if (const char *env = std::getenv("TENZZA_VRAM_BUDGET_MB")) {
        const uint64_t mb = std::strtoull(env, nullptr, 10);
        if (mb > 0ULL) {
            return static_cast<size_t>(mb << 20u);
        }
    }
    const auto &profile = tenzza::runtime::hw::GetGpuDeviceProfile(device_id_ >= 0 ? device_id_ : 0);
    const uint64_t total_b = profile.total_vram_bytes;
    if (total_b > 0ULL) {
        const uint64_t total_gib = total_b >> 30;
        const uint64_t ratio_pct =
            72ULL + std::clamp<uint64_t>(
                        (total_gib > 16ULL) ? ((total_gib - 16ULL) * 8ULL) / 48ULL : 0ULL,
                        0ULL, 8ULL);
        return std::max<size_t>(256ULL << 20, static_cast<size_t>((total_b * ratio_pct) / 100ULL));
    }
    return 12ULL << 30;
}

bool ScratchArenaPool::Warm(int device_id) {
    ExecContextSlot *slot0 = nullptr;
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (!EnsureInitializedLocked(device_id) || slots_.empty()) {
            return false;
        }
        slot0 = slots_[0];
        if (slot0->in_use.load(std::memory_order_relaxed)) {
            return true;
        }
        if (slot0->stream && slot0->h_meta && slot0->d_base) {
            return true;
        }
        slot0->in_use.store(true, std::memory_order_relaxed);
    }
    const BudgetEvictCallback cb = budget_evict_cb_.load(std::memory_order_acquire);
    const bool ok = EnsureSlotResourcesInitialized(slot0, device_id, cb, resident_base_bytes_);
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        slot0->in_use.store(false, std::memory_order_relaxed);
    }
    slot_cv_.notify_all();
    return ok;
}

ExecSlotLease ScratchArenaPool::Acquire(ExecLane lane, size_t min_scratch_bytes, int device_id,
                                        bool track_thread_order) {
    tenzza::runtime::lock_order::AssertCanAcquire(tenzza::runtime::lock_order::kExecContextSlot);

    const uint64_t total_vram_b = CachedDeviceTotalVramBytes(device_id);
    const size_t fast_resident_cap =
        (total_vram_b > 0ULL)
            ? static_cast<size_t>(std::clamp<uint64_t>(
                  total_vram_b / 768ULL, 16ULL << 20, kFastSlotMaxResidentBytes))
            : kFastSlotDefaultBytes;

    ExecContextSlot *claimed = nullptr;
    {
        std::unique_lock<std::mutex> lk(pool_mu_);
        if (!EnsureInitializedLocked(device_id)) {
            return ExecSlotLease{};
        }

        auto try_pick_range = [&](uint32_t begin, uint32_t end) -> ExecContextSlot * {
            // Prefer an already-initialized free slot to minimize cold hipMalloc latency.
            for (uint32_t i = begin; i < end; ++i) {
                ExecContextSlot *s = slots_[i];
                if (!s->in_use.load(std::memory_order_relaxed) && s->d_base != nullptr) {
                    return s;
                }
            }
            for (uint32_t i = begin; i < end; ++i) {
                ExecContextSlot *s = slots_[i];
                if (!s->in_use.load(std::memory_order_relaxed)) {
                    return s;
                }
            }
            return nullptr;
        };

        auto try_pick = [&]() -> ExecContextSlot * {
            if (lane == ExecLane::FAST) {
                if (min_scratch_bytes > fast_resident_cap) {
                    if (ExecContextSlot *s = try_pick_range(fast_slots_, total_slots_)) {
                        return s;
                    }
                    return try_pick_range(0u, fast_slots_);
                }
                if (ExecContextSlot *s = try_pick_range(0u, fast_slots_)) {
                    return s;
                }
                return try_pick_range(fast_slots_, total_slots_);
            }
            // HEAVY Lane strictly acquires HEAVY slots and NEVER steals reserved FAST slots.
            return try_pick_range(fast_slots_, total_slots_);
        };

        claimed = try_pick();
        if (!claimed) {
            const auto wait_start = std::chrono::steady_clock::now();
            slot_cv_.wait(lk, [&]() {
                claimed = try_pick();
                return claimed != nullptr;
            });
            const auto wait_end = std::chrono::steady_clock::now();
            const uint64_t wait_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(wait_end - wait_start)
                    .count());
            if (lane == ExecLane::FAST) {
                fast_wait_ns_ += wait_ns;
            } else {
                heavy_wait_ns_ += wait_ns;
            }
        }

        claimed->in_use.store(true, std::memory_order_relaxed);
        if (claimed->lane == ExecLane::FAST) {
            ++active_fast_;
        } else {
            ++active_heavy_;
        }
        const uint32_t active_now = active_fast_ + active_heavy_;
        if (active_now > max_concurrent_active_) {
            max_concurrent_active_ = active_now;
        }
        if (lane == ExecLane::FAST) {
            ++fast_acquires_;
        } else {
            ++heavy_acquires_;
        }
    }

    if (track_thread_order) {
        tenzza::runtime::lock_order::OnAcquire(tenzza::runtime::lock_order::kExecContextSlot);
    }

    if (!EnsureSlotCapacity(claimed, min_scratch_bytes, /*need_hmeta=*/0u, device_id)) {
        ReleaseSlot(claimed, track_thread_order);
        return ExecSlotLease{};
    }

    return ExecSlotLease(this, claimed, track_thread_order);
}

bool ScratchArenaPool::EnsureSlotCapacity(ExecContextSlot *slot, size_t need_bytes,
                                          size_t need_hmeta, int device_id) {
    if (!slot) return false;
    const BudgetEvictCallback cb = budget_evict_cb_.load(std::memory_order_acquire);
    if (!EnsureSlotResourcesInitialized(slot, device_id, cb, resident_base_bytes_)) {
        return false;
    }

    // Grow pinned host metadata up to kMaxHostMetaBytes (8 MiB) on demand, outside pool_mu_.
    if (need_hmeta > slot->h_meta_cap) {
        if (need_hmeta > kMaxHostMetaBytes) {
            return false;
        }
        const size_t target_h =
            std::min<size_t>(kMaxHostMetaBytes, AlignUp(need_hmeta, kHostMetaAlignBytes));
        if (slot->stream) {
            (void)hipStreamSynchronize(slot->stream);
        }
        uint8_t *new_hm = nullptr;
        if (hipHostMalloc(&new_hm, target_h) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        if (slot->h_meta) {
            (void)hipHostFree(slot->h_meta);
        }
        slot->h_meta = new_hm;
        slot->h_meta_cap = target_h;
    }

    if (need_bytes == 0u) {
        return true;
    }

    if (slot->d_borrow != nullptr) {
        if (need_bytes <= slot->d_borrow_cap) {
            return true;
        }
        FreeBorrowedScratch(slot, dynamic_borrow_bytes_, direct_borrow_bytes_);
    } else if (need_bytes <= slot->d_cap) {
        return true;
    }

    // Scale per-slot resident scratch smoothly by physical VRAM so smaller GPUs keep
    // non-drainable base slots lean and route larger borrows through drainable DevicePool slabs,
    // while large-VRAM GPUs retain reusable heavy scratch without hard capacity cliffs.
    const uint64_t total_vram_b = CachedDeviceTotalVramBytes(device_id);
    size_t resident_cap = 0u;
    if (slot->lane == ExecLane::FAST) {
        resident_cap =
            (total_vram_b > 0ULL)
                ? static_cast<size_t>(std::clamp<uint64_t>(
                      total_vram_b / 768ULL, 16ULL << 20, kFastSlotMaxResidentBytes))
                : (16ULL << 20);
    } else if (slot->slot_idx == static_cast<int>(fast_slots_)) {
        const size_t min_base =
            (total_vram_b > 0ULL)
                ? static_cast<size_t>(std::clamp<uint64_t>(
                      total_vram_b / 512ULL, 32ULL << 20, kHeavySlotDefaultBytes))
                : (32ULL << 20);
        const uint64_t extra_vram =
            (total_vram_b > (32ULL << 30)) ? (total_vram_b - (32ULL << 30)) : 0ULL;
        const size_t hw_cap =
            (extra_vram > 0ULL)
                ? static_cast<size_t>(std::min<uint64_t>(
                      kPrimaryHeavyMaxResidentBytes,
                      static_cast<uint64_t>(min_base) + extra_vram / 8ULL))
                : min_base;
        const size_t budget_cap = EffectiveVramBudgetBytes() / 4u;
        resident_cap = std::max<size_t>(min_base, std::min<size_t>(hw_cap, budget_cap));
    } else if (total_vram_b >= (64ULL << 30) &&
               std::getenv("TENZZA_GPU_STORE_BUDGET_BYTES") == nullptr) {
        size_t free_b = 0u, total_b = 0u;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b >= (64ULL << 30) &&
            free_b >= total_b / 4u) {
            const size_t per_slot_budget =
                EffectiveVramBudgetBytes() / std::max<size_t>(1u, size_t(heavy_slots_) * 4u);
            resident_cap = std::max<size_t>(
                kHeavySlotDefaultBytes,
                std::min<size_t>(1024ULL << 20, per_slot_budget));
        }
    }
    if (resident_cap > 0u && need_bytes <= resident_cap) {
        size_t target =
            std::min<size_t>(resident_cap, AlignUp(need_bytes, kFastGrowAlignBytes));
        if (slot->stream) {
            (void)hipStreamSynchronize(slot->stream);
        }
        if (slot->d_base) {
            SubAtomicClamped(resident_base_bytes_, static_cast<uint64_t>(slot->d_cap));
            (void)hipFree(slot->d_base);
            slot->d_base = nullptr;
            slot->d_cap = 0u;
        }
        uint8_t *new_base = nullptr;
        if (!AllocDeviceWithEvict(&new_base, target, cb, device_id)) {
            target = need_bytes;
            if (!AllocDeviceWithEvict(&new_base, target, cb, device_id)) {
                return false;
            }
        }
        slot->d_base = new_base;
        slot->d_cap = target;
        resident_base_bytes_.fetch_add(static_cast<uint64_t>(target), std::memory_order_relaxed);
        return true;
    }

    // Anti-bloat temporary dynamic borrow (freed strictly outside locks on ReleaseSlot).
    const size_t aligned_need = AlignUp(need_bytes, kBorrowAlignBytes);

    uint8_t *d_ptr = nullptr;
    size_t alloc_bytes = aligned_need;
    bool from_pool = TryBorrowFromOptionalDevicePool(&d_ptr, alloc_bytes, device_id);
    if (!from_pool) {
        if (!AllocDeviceWithEvict(&d_ptr, alloc_bytes, cb, device_id)) {
            alloc_bytes = need_bytes;
            from_pool = TryBorrowFromOptionalDevicePool(&d_ptr, alloc_bytes, device_id);
            if (!from_pool) {
                if (!AllocDeviceWithEvict(&d_ptr, alloc_bytes, cb, device_id)) {
                    return false;
                }
            }
        }
    }

    slot->d_borrow = d_ptr;
    slot->d_borrow_cap = alloc_bytes;
    slot->d_borrow_from_pool = from_pool;
    if (!from_pool) {
        direct_borrow_bytes_.fetch_add(static_cast<uint64_t>(alloc_bytes),
                                       std::memory_order_relaxed);
    }

    const uint64_t now_borrow =
        dynamic_borrow_bytes_.fetch_add(static_cast<uint64_t>(alloc_bytes),
                                        std::memory_order_relaxed) +
        static_cast<uint64_t>(alloc_bytes);
    uint64_t prev_peak = dynamic_borrow_peak_bytes_.load(std::memory_order_relaxed);
    while (now_borrow > prev_peak &&
           !dynamic_borrow_peak_bytes_.compare_exchange_weak(prev_peak, now_borrow,
                                                             std::memory_order_relaxed)) {
    }
    return true;
}

void ScratchArenaPool::ReleaseSlot(ExecContextSlot *slot, bool track_thread_order) {
    if (!slot) return;

    // Strictly outside pool_mu_: drain any pending work on slot->stream and free temporary d_borrow.
    if (slot->d_borrow != nullptr) {
        FreeBorrowedScratch(slot, dynamic_borrow_bytes_, direct_borrow_bytes_);
    } else if (slot->stream) {
        SyncStreamIfBusy(slot->stream);
    }

    // Trim oversized heavy slots back to base size lazily when VRAM headroom drops below 20%
    // or an explicit tighter budget is active so large heavy arenas are never pinned indefinitely.
    if (slot->lane == ExecLane::HEAVY && slot->d_base != nullptr) {
        const size_t heavy_base = HeavySlotBaseBytes(slot->device_id);
        if (slot->d_cap > heavy_base) {
            bool should_trim = (slot->d_cap > EffectiveVramBudgetBytes() / 4u);
            if (!should_trim && EnsureDevice(slot->device_id)) {
                size_t free_b = 0u, total_b = 0u;
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0u) {
                    should_trim = (free_b < total_b / 5u);
                } else {
                    (void)hipGetLastError();
                }
            }
            if (should_trim && EnsureDevice(slot->device_id)) {
                if (slot->stream) SyncStreamIfBusy(slot->stream);
                SubAtomicClamped(resident_base_bytes_, static_cast<uint64_t>(slot->d_cap));
                (void)hipFree(slot->d_base);
                (void)hipGetLastError();
                slot->d_base = nullptr;
                slot->d_cap = 0u;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        slot->in_use.store(false, std::memory_order_relaxed);
        if (slot->lane == ExecLane::FAST) {
            if (active_fast_ > 0u) --active_fast_;
        } else {
            if (active_heavy_ > 0u) --active_heavy_;
        }
    }

    if (track_thread_order) {
        tenzza::runtime::lock_order::OnRelease(tenzza::runtime::lock_order::kExecContextSlot);
    }

    slot_cv_.notify_all();
}

void ScratchArenaPool::SetBudgetEvictCallback(BudgetEvictCallback cb) {
    budget_evict_cb_.store(cb, std::memory_order_release);
}

void ScratchArenaPool::SetArbitratorBudgetBytes(uint64_t budget_bytes) {
    arbitrator_budget_bytes_.store(budget_bytes, std::memory_order_release);
    if (budget_bytes > 0ULL) {
        int target_dev = 0;
        {
            std::unique_lock<std::mutex> lk(pool_mu_, std::try_to_lock);
            if (lk.owns_lock() && device_id_ >= 0) {
                target_dev = device_id_;
            }
        }
        const bool aggressive = (ResidentScratchBytes() > budget_bytes / 4ULL);
        (void)TrimIdleHeavySlots(target_dev, aggressive);
    }
}

uint64_t ScratchArenaPool::ResidentScratchBytes() const noexcept {
    return resident_base_bytes_.load(std::memory_order_relaxed) +
           direct_borrow_bytes_.load(std::memory_order_relaxed);
}

uint64_t ScratchArenaPool::TrimIdleHeavySlots(int device_id, bool aggressive) {
    const size_t heavy_base = HeavySlotBaseBytes(device_id);
    const size_t eff_budget = EffectiveVramBudgetBytes();
    const bool trim_all_idle =
        aggressive || (eff_budget > 0u && ResidentScratchBytes() > eff_budget / 4u);
    std::vector<ExecContextSlot *> claimed;
    {
        // Use try_to_lock so VRAM-pressure reclamation from any lock level is deadlock-free.
        std::unique_lock<std::mutex> lk(pool_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return 0ULL;
        for (ExecContextSlot *slot : slots_) {
            if (!slot || slot->in_use.load(std::memory_order_relaxed)) continue;
            if (slot->d_base == nullptr || slot->device_id != device_id) continue;
            if (trim_all_idle || (slot->lane == ExecLane::HEAVY && slot->d_cap > heavy_base)) {
                slot->in_use.store(true, std::memory_order_relaxed);
                claimed.push_back(slot);
            }
        }
    }
    if (claimed.empty()) return 0ULL;

    uint64_t freed_bytes = 0ULL;
    const bool dev_ok = EnsureDevice(device_id);
    if (dev_ok) {
        for (ExecContextSlot *slot : claimed) {
            if (slot->stream) SyncStreamIfBusy(slot->stream);
            if (slot->d_base) {
                const uint64_t cap_b = static_cast<uint64_t>(slot->d_cap);
                (void)hipFree(slot->d_base);
                (void)hipGetLastError();
                slot->d_base = nullptr;
                slot->d_cap = 0u;
                SubAtomicClamped(resident_base_bytes_, cap_b);
                freed_bytes += cap_b;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        for (ExecContextSlot *slot : claimed) {
            slot->in_use.store(false, std::memory_order_relaxed);
        }
    }
    slot_cv_.notify_all();
    return freed_bytes;
}

void ScratchArenaPool::RecordSingleFlightCoalesced() {
    single_flight_coalesced_.fetch_add(1u, std::memory_order_relaxed);
}

void ScratchArenaPool::GetStats(TenzzaArenaPoolStats *out) const {
    if (!out) return;
    std::lock_guard<std::mutex> lk(pool_mu_);
    out->total_slots = total_slots_;
    out->fast_slots = fast_slots_;
    out->heavy_slots = heavy_slots_;
    out->active_fast_slots = active_fast_;
    out->active_heavy_slots = active_heavy_;
    out->max_concurrent_active = max_concurrent_active_;
    out->fast_acquires = fast_acquires_;
    out->heavy_acquires = heavy_acquires_;
    out->fast_wait_ns = fast_wait_ns_;
    out->heavy_wait_ns = heavy_wait_ns_;
    out->dynamic_borrow_bytes = dynamic_borrow_bytes_.load(std::memory_order_relaxed);
    out->dynamic_borrow_peak_bytes = dynamic_borrow_peak_bytes_.load(std::memory_order_relaxed);
    out->single_flight_coalesced = single_flight_coalesced_.load(std::memory_order_relaxed);
}

ScratchArenaPool &ArenaPool() {
    // Intentionally immortal singleton so GPU runtime teardown at process exit
    // never races with static destructor ordering on CUDA/HIP.
    static ScratchArenaPool *instance = new ScratchArenaPool();
    return *instance;
}

} // namespace tenzza::runtime::arena_pool

extern "C" int32_t tenzza_storage_arena_pool_stats(TenzzaArenaPoolStats *out) {
    if (!out) return -1;
    tenzza::runtime::arena_pool::ArenaPool().GetStats(out);
    return 0;
}
