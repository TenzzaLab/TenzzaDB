// SPDX-License-Identifier: Apache-2.0
// Multi-stream GPU ScratchArenaPool & global deadlock-free lock-order guard.
// Portable across NVIDIA and AMD ROCm HIP; zero external framework dependency.
#pragma once

#include "tenzza_storage_api.h"
#include "runtime/gpu_compat.hpp"

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace tenzza::runtime::lock_order {

// Strict global lock hierarchy (acquire strictly in ascending level order):
//   1: upload_stripes[ascending]
//   2: PinnedRingPool::slot_mu / PinnedSlotLease
//   3: ExecContextSlot lease (max 1 per thread; NEVER acquire PinnedSlotLease under ExecContextSlot)
//   4: GpuStoreManager::mu
enum LockLevel : int {
    kNone = 0,
    kUploadStripes = 1,
    kPinnedRingSlot = 2,
    kExecContextSlot = 3,
    kStoreMu = 4,
};

struct ThreadLockState {
    uint32_t held_mask = 0u;
    uint32_t exec_slot_depth = 0u;
    uint32_t pinned_slot_depth = 0u;
};

inline ThreadLockState &CurrentThreadLockState() {
    static thread_local ThreadLockState state;
    return state;
}

inline bool LockOrderCheckEnabled() {
#ifndef NDEBUG
    return true;
#else
    static const bool enabled = []() {
        const char *env = std::getenv("TENZZA_LOCK_ORDER_STRICT");
        return env && env[0] == '1' && env[1] == '\0';
    }();
    return enabled;
#endif
}

inline void AssertCanAcquire(LockLevel level) {
    if (!LockOrderCheckEnabled()) {
        return;
    }
    const auto &st = CurrentThreadLockState();
    const uint32_t higher_or_eq_mask = ~((1u << static_cast<uint32_t>(level)) - 1u);
    if (level == kExecContextSlot && st.exec_slot_depth > 0u) {
        std::fprintf(stderr,
                     "Tenzza lock-order violation: thread attempted recursive ExecContextSlot acquire\n");
        std::abort();
    }
    if ((st.held_mask & higher_or_eq_mask) != 0u) {
        // Re-entering kUploadStripes in ascending stripe order is checked by the stripe guard.
        if (level != kUploadStripes || (st.held_mask & ~(1u << kUploadStripes)) != 0u) {
            std::fprintf(stderr,
                         "Tenzza lock-order violation: acquiring level %d while held_mask=0x%x\n",
                         static_cast<int>(level), st.held_mask);
            std::abort();
        }
    }
}

inline void OnAcquire(LockLevel level) {
    AssertCanAcquire(level);
    auto &st = CurrentThreadLockState();
    st.held_mask |= (1u << static_cast<uint32_t>(level));
    if (level == kExecContextSlot) {
        ++st.exec_slot_depth;
    } else if (level == kPinnedRingSlot) {
        ++st.pinned_slot_depth;
    }
}

inline void OnRelease(LockLevel level) {
    auto &st = CurrentThreadLockState();
    if (level == kExecContextSlot) {
        if (st.exec_slot_depth > 0u) {
            --st.exec_slot_depth;
        }
        if (st.exec_slot_depth == 0u) {
            st.held_mask &= ~(1u << static_cast<uint32_t>(level));
        }
    } else if (level == kPinnedRingSlot) {
        if (st.pinned_slot_depth > 0u) {
            --st.pinned_slot_depth;
        }
        if (st.pinned_slot_depth == 0u) {
            st.held_mask &= ~(1u << static_cast<uint32_t>(level));
        }
    } else {
        st.held_mask &= ~(1u << static_cast<uint32_t>(level));
    }
}

class ScopedLockLevel {
public:
    explicit ScopedLockLevel(LockLevel level) : level_(level), active_(true) {
        OnAcquire(level_);
    }
    ~ScopedLockLevel() {
        if (active_) {
            OnRelease(level_);
        }
    }
    ScopedLockLevel(const ScopedLockLevel &) = delete;
    ScopedLockLevel &operator=(const ScopedLockLevel &) = delete;

private:
    LockLevel level_;
    bool active_;
};

} // namespace tenzza::runtime::lock_order

namespace tenzza::runtime::arena_pool {

enum class ExecLane : uint8_t {
    FAST = 0,
    HEAVY = 1,
};

constexpr uint32_t kMinExecSlots = 4u;
constexpr uint32_t kMaxExecSlots = 8u;
constexpr uint32_t kDefaultExecSlots = 6u;
constexpr uint32_t kMinFastLaneSlots = 2u;
constexpr size_t kFastSlotDefaultBytes = 32ULL << 20;     // 32 MiB resident fast scratch
constexpr size_t kFastSlotMaxResidentBytes = 64ULL << 20; // 64 MiB cap (never bloats)
constexpr size_t kHeavySlotDefaultBytes = 64ULL << 20;    // 64 MiB resident heavy base
constexpr size_t kPrimaryHeavyMaxResidentBytes = 2048ULL << 20; // 2 GiB reusable primary heavy slot
constexpr size_t kDefaultHostMetaBytes = 2ULL << 20;      // 2 MiB pinned host metadata
constexpr size_t kMaxHostMetaBytes = 8ULL << 20;          // 8 MiB growable host metadata

// One independent execution slot (dedicated stream, scratch VRAM, pinned host metadata).
// Reserved exclusively via atomic/CV lease tokens rather than a held std::mutex so cross-thread
// C API handles (e.g., streaming dictionary builders) remain 100% UB-free.
struct ExecContextSlot {
    int slot_idx = -1;
    ExecLane lane = ExecLane::FAST;
    std::atomic<bool> in_use{false};
    int device_id = 0;

    uint8_t *d_base = nullptr;
    size_t d_cap = 0;

    // Temporary large scratch borrowed for heavy operators; freed on lease release outside locks.
    uint8_t *d_borrow = nullptr;
    size_t d_borrow_cap = 0;
    bool d_borrow_from_pool = false;

    uint8_t *h_meta = nullptr;
    size_t h_meta_cap = 0;

    hipStream_t stream = nullptr;
};

class ScratchArenaPool;

// Movable RAII lease for one ExecContextSlot.
class ExecSlotLease {
public:
    ExecSlotLease() = default;
    ExecSlotLease(ScratchArenaPool *pool, ExecContextSlot *slot, bool track_thread_order)
        : pool_(pool), slot_(slot), track_thread_order_(track_thread_order) {}

    ExecSlotLease(const ExecSlotLease &) = delete;
    ExecSlotLease &operator=(const ExecSlotLease &) = delete;

    ExecSlotLease(ExecSlotLease &&other) noexcept
        : pool_(other.pool_),
          slot_(other.slot_),
          track_thread_order_(other.track_thread_order_) {
        other.pool_ = nullptr;
        other.slot_ = nullptr;
        other.track_thread_order_ = false;
    }

    ExecSlotLease &operator=(ExecSlotLease &&other) noexcept {
        if (this != &other) {
            Release();
            pool_ = other.pool_;
            slot_ = other.slot_;
            track_thread_order_ = other.track_thread_order_;
            other.pool_ = nullptr;
            other.slot_ = nullptr;
            other.track_thread_order_ = false;
        }
        return *this;
    }

    ~ExecSlotLease() { Release(); }

    explicit operator bool() const { return slot_ != nullptr; }

    ExecContextSlot *raw() const { return slot_; }
    int slot_idx() const { return slot_ ? slot_->slot_idx : -1; }
    ExecLane lane() const { return slot_ ? slot_->lane : ExecLane::FAST; }
    hipStream_t stream() const { return slot_ ? slot_->stream : nullptr; }

    uint8_t *d_base() const {
        if (!slot_) return nullptr;
        return slot_->d_borrow ? slot_->d_borrow : slot_->d_base;
    }
    size_t d_cap() const {
        if (!slot_) return 0u;
        return slot_->d_borrow ? slot_->d_borrow_cap : slot_->d_cap;
    }
    uint8_t *h_meta() const { return slot_ ? slot_->h_meta : nullptr; }
    size_t h_meta_cap() const { return slot_ ? slot_->h_meta_cap : 0u; }

    // Ensures at least `need_bytes` of device scratch and `need_hmeta` of pinned host metadata.
    // Requests exceeding the resident slot cap allocate a temporary `d_borrow` buffer freed on
    // Release() so Fast Lane slots never bloat.
    bool Ensure(size_t need_bytes, size_t need_hmeta = 0u, int device_id = 0);

    // Detaches thread-local lock-order accounting for handles handed across host threads.
    void DetachThreadOwnership() {
        if (slot_ && track_thread_order_) {
            tenzza::runtime::lock_order::OnRelease(tenzza::runtime::lock_order::kExecContextSlot);
            track_thread_order_ = false;
        }
    }

    void Release();

private:
    ScratchArenaPool *pool_ = nullptr;
    ExecContextSlot *slot_ = nullptr;
    bool track_thread_order_ = false;
};

// Optional callback invoked when a Heavy Lane dynamic borrow needs VRAM headroom from the
// resident column store LRU cache. Called strictly outside ScratchArenaPool's internal mutex.
using BudgetEvictCallback = void (*)(size_t bytes_needed);

class ScratchArenaPool {
public:
    ScratchArenaPool();
    ~ScratchArenaPool() = default;

    ScratchArenaPool(const ScratchArenaPool &) = delete;
    ScratchArenaPool &operator=(const ScratchArenaPool &) = delete;

    bool Warm(int device_id = 0);

    // Acquires a dedicated ExecContextSlot on `lane`. Fast Lane operators may use any free
    // FAST slot (and spill to a free HEAVY slot if all FAST slots are busy); HEAVY Lane
    // operators strictly acquire HEAVY slots so short queries never experience HOL blocking.
    ExecSlotLease Acquire(ExecLane lane, size_t min_scratch_bytes = 0u, int device_id = 0,
                          bool track_thread_order = true);

    bool EnsureSlotCapacity(ExecContextSlot *slot, size_t need_bytes, size_t need_hmeta,
                            int device_id);
    void ReleaseSlot(ExecContextSlot *slot, bool track_thread_order);

    void SetBudgetEvictCallback(BudgetEvictCallback cb);
    void SetArbitratorBudgetBytes(uint64_t budget_bytes);
    uint64_t ResidentScratchBytes() const noexcept;
    uint64_t TrimIdleHeavySlots(int device_id, bool aggressive = false);
    void RecordSingleFlightCoalesced();
    void GetStats(TenzzaArenaPoolStats *out) const;

private:
    bool EnsureInitializedLocked(int device_id);
    size_t EffectiveVramBudgetBytes() const;

    mutable std::mutex pool_mu_;
    std::condition_variable slot_cv_;
    bool initialized_ = false;
    int device_id_ = 0;
    uint32_t total_slots_ = kDefaultExecSlots;
    uint32_t fast_slots_ = kMinFastLaneSlots;
    uint32_t heavy_slots_ = kDefaultExecSlots - kMinFastLaneSlots;
    std::vector<ExecContextSlot *> slots_;

    uint32_t active_fast_ = 0u;
    uint32_t active_heavy_ = 0u;
    uint32_t max_concurrent_active_ = 0u;
    uint64_t fast_acquires_ = 0u;
    uint64_t heavy_acquires_ = 0u;
    uint64_t fast_wait_ns_ = 0u;
    uint64_t heavy_wait_ns_ = 0u;

    std::atomic<uint64_t> resident_base_bytes_{0u};
    std::atomic<uint64_t> direct_borrow_bytes_{0u};
    std::atomic<uint64_t> arbitrator_budget_bytes_{0u};
    std::atomic<uint64_t> dynamic_borrow_bytes_{0u};
    std::atomic<uint64_t> dynamic_borrow_peak_bytes_{0u};
    std::atomic<uint64_t> single_flight_coalesced_{0u};
    std::atomic<BudgetEvictCallback> budget_evict_cb_{nullptr};
};

ScratchArenaPool &ArenaPool();

} // namespace tenzza::runtime::arena_pool

extern "C" int32_t tenzza_storage_arena_pool_stats(TenzzaArenaPoolStats *out);
