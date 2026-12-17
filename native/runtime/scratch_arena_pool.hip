// SPDX-License-Identifier: Apache-2.0
// Multi-stream GPU ScratchArenaPool implementation (Fast/Heavy Anti-HOL lanes,
// lazy per-slot allocation, anti-bloat dynamic borrow, out-of-lock hipFree).
// Portable across NVIDIA CUDA and AMD ROCm HIP; zero LibTorch dependency.
#include "runtime/scratch_arena_pool.hpp"
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstring>

namespace tqex_arena_pool {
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
    constexpr int kMaxCachedDevices = 16;
    static std::atomic<uint64_t> cached_totals[kMaxCachedDevices] = {};
    if (device_id >= 0 && device_id < kMaxCachedDevices) {
        const uint64_t v = cached_totals[device_id].load(std::memory_order_relaxed);
        if (v != 0ULL) return v;
    }
    int cur = -1;
    const bool need_switch = (hipGetDevice(&cur) != hipSuccess || cur != device_id);
    if (need_switch && hipSetDevice(device_id) != hipSuccess) {
        (void)hipGetLastError();
        return 0ULL;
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

inline uint32_t ParseConfiguredSlots() {
    const char *env = std::getenv("TQEX_GPU_EXEC_SLOTS");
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

struct OptionalArenaTcrOps {
    using AllocFn = int32_t (*)(uint64_t, void **, int32_t);
    using FreeFn = int32_t (*)(void *, int32_t);
    AllocFn alloc_fn = nullptr;
    FreeFn free_fn = nullptr;
};

inline const OptionalArenaTcrOps &GetOptionalArenaTcrOps() {
    static const OptionalArenaTcrOps ops = []() -> OptionalArenaTcrOps {
        OptionalArenaTcrOps res{};
#if !defined(_WIN32)
        auto resolve = [](const char *sym_name) -> void * {
            void *sym = dlsym(RTLD_DEFAULT, sym_name);
            if (!sym) {
                Dl_info info{};
                if (dladdr(reinterpret_cast<const void *>(&GetOptionalArenaTcrOps), &info) != 0 &&
                    info.dli_fname != nullptr) {
                    if (void *self_h = dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY)) {
                        sym = dlsym(self_h, sym_name);
                        dlclose(self_h);
                    }
                }
            }
            return sym;
        };
        void *sa = resolve("tqex_tcr_device_alloc_v1");
        void *sf = resolve("tqex_tcr_device_free_v1");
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

inline bool TryBorrowFromOptionalTcrPool(uint8_t **out_ptr, size_t alloc_bytes, int device_id) {
    if (!out_ptr || alloc_bytes == 0u) return false;
    const auto &ops = GetOptionalArenaTcrOps();
    if (!ops.alloc_fn || !ops.free_fn) return false;
    void *p = nullptr;
    if (ops.alloc_fn(static_cast<uint64_t>(alloc_bytes), &p, static_cast<int32_t>(device_id)) == 0 &&
        p != nullptr) {
        *out_ptr = static_cast<uint8_t *>(p);
        return true;
    }
    return false;
}

inline void FreeBorrowToOptionalTcrPool(void *ptr, int device_id) {
    if (!ptr) return;
    const auto &ops = GetOptionalArenaTcrOps();
    if (ops.free_fn) {
        (void)ops.free_fn(ptr, static_cast<int32_t>(device_id));
    } else {
        (void)hipFree(ptr);
    }
}

inline void FreeBorrowedScratch(ExecContextSlot *slot,
                                std::atomic<uint64_t> &dynamic_borrow_bytes) {
    if (!slot || !slot->d_borrow) {
        return;
    }
    SyncStreamIfBusy(slot->stream);
    if (slot->d_borrow_from_tcr) {
        FreeBorrowToOptionalTcrPool(slot->d_borrow, slot->device_id);
    } else {
        (void)hipFree(slot->d_borrow);
    }
    const uint64_t freed = static_cast<uint64_t>(slot->d_borrow_cap);
    slot->d_borrow = nullptr;
    slot->d_borrow_cap = 0u;
    slot->d_borrow_from_tcr = false;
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
                                 size_t evict_hint_bytes) {
    if (!out_ptr || alloc_bytes == 0u) return false;
    *out_ptr = nullptr;
    // Only pre-evict resident store columns when free VRAM is genuinely low or an
    // explicit tight VRAM budget env override is active; otherwise use free headroom first.
    bool should_pre_evict = false;
    if (evict_cb && evict_hint_bytes > 0u) {
        if (std::getenv("TQEX_GPU_STORE_BUDGET_BYTES") != nullptr) {
            should_pre_evict = true;
        } else {
            size_t free_b = 0u, total_b = 0u;
            if (hipMemGetInfo(&free_b, &total_b) != hipSuccess ||
                free_b < alloc_bytes + (256ULL << 20)) {
                should_pre_evict = true;
            }
        }
    }
    if (should_pre_evict) {
        evict_cb(evict_hint_bytes);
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
                                           BudgetEvictCallback evict_cb) {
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
        const bool small_gpu = (total_vram_b > 0ULL && total_vram_b < (40ULL << 30));
        const size_t base_bytes =
            (slot->lane == ExecLane::FAST)
                ? (small_gpu ? (16ULL << 20) : kFastSlotDefaultBytes)
                : (small_gpu ? (32ULL << 20) : kHeavySlotDefaultBytes);
        uint8_t *db = nullptr;
        if (!AllocDeviceWithEvict(&db, base_bytes, evict_cb, /*evict_hint_bytes=*/0u)) {
            return false;
        }
        slot->d_base = db;
        slot->d_cap = base_bytes;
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
    if (const char *env = std::getenv("TQEX_GPU_STORE_BUDGET_BYTES")) {
        const uint64_t v = std::strtoull(env, nullptr, 10);
        if (v >= (256ULL << 20)) {
            return static_cast<size_t>(v);
        }
    }
    const uint64_t total_b = CachedDeviceTotalVramBytes(device_id_ >= 0 ? device_id_ : 0);
    if (total_b > 0ULL) {
        const size_t total_sz = static_cast<size_t>(total_b);
        const size_t reserve = (total_sz >= (16ULL << 30)) ? (7ULL << 30) : (total_sz / 3u);
        return (total_sz > reserve) ? (total_sz - reserve) : (total_sz / 2u);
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
    const bool ok = EnsureSlotResourcesInitialized(slot0, device_id, cb);
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        slot0->in_use.store(false, std::memory_order_relaxed);
    }
    slot_cv_.notify_all();
    return ok;
}

ExecSlotLease ScratchArenaPool::Acquire(ExecLane lane, size_t min_scratch_bytes, int device_id,
                                        bool track_thread_order) {
    tqex_lock_order::AssertCanAcquire(tqex_lock_order::kExecContextSlot);

    const uint64_t total_vram_b = CachedDeviceTotalVramBytes(device_id);
    const size_t fast_resident_cap =
        (total_vram_b >= (40ULL << 30)) ? kFastSlotMaxResidentBytes : kFastSlotDefaultBytes;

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
        tqex_lock_order::OnAcquire(tqex_lock_order::kExecContextSlot);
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
    if (!EnsureSlotResourcesInitialized(slot, device_id, cb)) {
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
        FreeBorrowedScratch(slot, dynamic_borrow_bytes_);
    } else if (need_bytes <= slot->d_cap) {
        return true;
    }

    // Fast Lane resident growth capped at 32 MiB on <40 GiB GPUs (64 MiB on >=40 GiB GPUs).
    // Primary Heavy slot (slot_idx == fast_slots_) retains reusable scratch up to 256 MiB on
    // <40 GiB GPUs (and up to kPrimaryHeavyMaxResidentBytes on >=40 GiB GPUs, bounded by
    // budget/4) so hot queries avoid per-query hipMalloc/hipFree stalls without inflating idle
    // peak VRAM on <=32 GiB GPUs, while secondary Heavy slots stay lean (64 MiB) and extreme
    // allocations (> cap) use temporary d_borrow freed out-of-lock on ReleaseSlot.
    const uint64_t total_vram_b = CachedDeviceTotalVramBytes(device_id);
    size_t resident_cap = 0u;
    if (slot->lane == ExecLane::FAST) {
        resident_cap =
            (total_vram_b >= (40ULL << 30)) ? kFastSlotMaxResidentBytes : (16ULL << 20);
    } else if (slot->slot_idx == static_cast<int>(fast_slots_)) {
        const bool large_gpu = (total_vram_b >= (40ULL << 30));
        const size_t hw_cap = large_gpu ? kPrimaryHeavyMaxResidentBytes : (32ULL << 20);
        const size_t min_base = large_gpu ? kHeavySlotDefaultBytes : (32ULL << 20);
        const size_t budget_cap = EffectiveVramBudgetBytes() / 4u;
        resident_cap = std::max<size_t>(min_base, std::min<size_t>(hw_cap, budget_cap));
    } else if (total_vram_b >= (64ULL << 30) &&
               std::getenv("TQEX_GPU_STORE_BUDGET_BYTES") == nullptr) {
        // On high-VRAM GPUs (>= 64 GiB), retain bounded reusable scratch on secondary Heavy
        // slots too so concurrent heavy queries avoid per-query hipMalloc/hipFree TLB shootdowns.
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
            (void)hipFree(slot->d_base);
            slot->d_base = nullptr;
            slot->d_cap = 0u;
        }
        uint8_t *new_base = nullptr;
        if (!AllocDeviceWithEvict(&new_base, target, cb, target)) {
            target = need_bytes;
            if (!AllocDeviceWithEvict(&new_base, target, cb, target)) {
                return false;
            }
        }
        slot->d_base = new_base;
        slot->d_cap = target;
        return true;
    }

    // Anti-bloat temporary dynamic borrow (freed strictly outside locks on ReleaseSlot).
    const size_t aligned_need = AlignUp(need_bytes, kBorrowAlignBytes);
    const size_t cur_borrow =
        static_cast<size_t>(dynamic_borrow_bytes_.load(std::memory_order_relaxed));
    const size_t evict_hint =
        std::min<size_t>(EffectiveVramBudgetBytes(), cur_borrow + aligned_need);

    uint8_t *d_ptr = nullptr;
    size_t alloc_bytes = aligned_need;
    bool from_tcr = TryBorrowFromOptionalTcrPool(&d_ptr, alloc_bytes, device_id);
    if (!from_tcr) {
        if (!AllocDeviceWithEvict(&d_ptr, alloc_bytes, cb, evict_hint)) {
            alloc_bytes = need_bytes;
            from_tcr = TryBorrowFromOptionalTcrPool(&d_ptr, alloc_bytes, device_id);
            if (!from_tcr) {
                const size_t retry_hint =
                    std::min<size_t>(EffectiveVramBudgetBytes(), cur_borrow + alloc_bytes);
                if (!AllocDeviceWithEvict(&d_ptr, alloc_bytes, cb, retry_hint)) {
                    return false;
                }
            }
        }
    }

    slot->d_borrow = d_ptr;
    slot->d_borrow_cap = alloc_bytes;
    slot->d_borrow_from_tcr = from_tcr;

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
        FreeBorrowedScratch(slot, dynamic_borrow_bytes_);
    } else if (slot->stream) {
        SyncStreamIfBusy(slot->stream);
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
        tqex_lock_order::OnRelease(tqex_lock_order::kExecContextSlot);
    }

    slot_cv_.notify_all();
}

void ScratchArenaPool::SetBudgetEvictCallback(BudgetEvictCallback cb) {
    budget_evict_cb_.store(cb, std::memory_order_release);
}

void ScratchArenaPool::RecordSingleFlightCoalesced() {
    single_flight_coalesced_.fetch_add(1u, std::memory_order_relaxed);
}

void ScratchArenaPool::GetStats(tqex_gpu_store::TqexArenaPoolStats *out) const {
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

} // namespace tqex_arena_pool

extern "C" int tqex_gpu_arena_pool_stats_v1(tqex_gpu_store::TqexArenaPoolStats *out) {
    if (!out) return -1;
    tqex_arena_pool::ArenaPool().GetStats(out);
    return 0;
}
