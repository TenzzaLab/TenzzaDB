// SPDX-License-Identifier: Apache-2.0
// Pure-C11 Pure native GPU Tenzza Device Allocation Bridge, Pinned Staging Transfers &
// Base128 / Batch Readback Helpers.
// Routes device slab allocations & pool trimming through the per-device MemoryArbitrator.
// Portable across NVIDIA CUDA and AMD ROCm HIP (zero CUB/rocPRIM headers).

#include "runtime/cancellation.hpp"
#include "runtime/device_context.hpp"
#include "runtime/primitives_internal.hpp"
#include "runtime/stream_scoped_buf.hpp"
#include "storage/column_store_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

// Immortal pool of pinned host staging buffers + events for zero-blocking small H2D/D2H copies.
struct PinnedStageSlot {
    uint8_t *buf = nullptr;
    hipEvent_t ev = nullptr;
    bool in_use = false;
    bool has_event = false;
};

struct PinnedStagingPool {
    static constexpr size_t kNumSlots = 16u;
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
            if (!s.has_event) {
                s.in_use = true;
                pool.rr_cursor = (idx + 1u) % PinnedStagingPool::kNumSlots;
                *buf_out = s.buf;
                *ev_out = s.ev;
                return static_cast<int>(idx);
            }
            const hipError_t eq = hipEventQuery(s.ev);
            if (eq == hipSuccess) {
                s.has_event = false;
                s.in_use = true;
                pool.rr_cursor = (idx + 1u) % PinnedStagingPool::kNumSlots;
                *buf_out = s.buf;
                *ev_out = s.ev;
                return static_cast<int>(idx);
            }
            if (eq == hipErrorNotReady) {
                ClearHipNotReadyLastError();
            }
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
        const bool had_prior_err = (hipPeekAtLastError() != hipSuccess);
        if (hipHostMalloc(&p, PinnedStagingPool::kSlotBytes) != hipSuccess || p == nullptr ||
            hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess || e == nullptr) {
            if (!had_prior_err) (void)hipGetLastError();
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
        const bool had_prior_err = (hipPeekAtLastError() != hipSuccess);
        if (hipEventSynchronize(wait_ev) != hipSuccess && !had_prior_err) {
            (void)hipGetLastError();
        }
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

namespace tenzza::runtime {

int32_t DeviceFreeOnStream(void *d_ptr, int32_t device_id, hipStream_t stream) {
    using namespace tenzza::runtime::prim_core;
    if (!d_ptr) return TENZZA_PRIM_OK;
    if (device_id < 0) {
        int cur = 0;
        if (hipGetDevice(&cur) == hipSuccess && cur >= 0) {
            device_id = static_cast<int32_t>(cur);
        } else {
            device_id = 0;
        }
    }
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    return GetDeviceContext(device_id).Arbitrator().FreeOnStream(/*query_id=*/0ULL, d_ptr, stream);
}

int32_t StageH2DAsync(void *d_dst, const void *h_src, size_t bytes, int32_t device_id,
                      hipStream_t stream) {
    using namespace tenzza::runtime::prim_core;
    if (bytes == 0u) return TENZZA_PRIM_OK;
    if (!d_dst || !h_src) return TENZZA_PRIM_ERR_INVALID_ARG;
    bool device_already_current = false;
    if (device_id < 0) {
        int cur = 0;
        if (hipGetDevice(&cur) == hipSuccess && cur >= 0) {
            device_id = static_cast<int32_t>(cur);
            device_already_current = true;
        } else {
            device_id = 0;
        }
    }
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/!device_already_current);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    constexpr size_t kMaxChunkedStageBytes = 4u * PinnedStagingPool::kSlotBytes; // 256 KiB
    size_t off = 0u;
    if (device_id == 0 && bytes <= kMaxChunkedStageBytes &&
        !GetDeviceContext(device_id).IsUnifiedMemory()) {
        const auto *src_bytes = static_cast<const uint8_t *>(h_src);
        auto *dst_bytes = static_cast<uint8_t *>(d_dst);
        while (off < bytes) {
            const size_t chunk = std::min<size_t>(bytes - off, PinnedStagingPool::kSlotBytes);
            uint8_t *pin_buf = nullptr;
            hipEvent_t ev = nullptr;
            const int slot = AcquirePinnedStageSlot(&pin_buf, &ev);
            if (slot < 0) break;
            std::memcpy(pin_buf, src_bytes + off, chunk);
            if (HipFail(hipMemcpyAsync(dst_bytes + off, pin_buf, chunk, hipMemcpyHostToDevice,
                                       stream))) {
                ReleasePinnedStageSlot(slot, false);
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            const bool recorded = !HipFail(hipEventRecord(ev, stream));
            if (!recorded) {
                const bool sync_failed = HipFail(hipStreamSynchronize(stream));
                ReleasePinnedStageSlot(slot, false);
                if (sync_failed) {
                    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
                }
            } else {
                ReleasePinnedStageSlot(slot, true);
            }
            off += chunk;
        }
        if (off == bytes) return TENZZA_PRIM_OK;
    }

    const size_t rem = bytes - off;
    const auto *src_rem = static_cast<const uint8_t *>(h_src) + off;
    auto *dst_rem = static_cast<uint8_t *>(d_dst) + off;
    if (HipFail(hipMemcpyAsync(dst_rem, src_rem, rem, hipMemcpyHostToDevice, stream)) ||
        HipFail(hipStreamSynchronize(stream))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    return TENZZA_PRIM_OK;
}

} // namespace tenzza::runtime

#include "runtime/flat_base128.hpp"

extern "C" TENZZA_INTERNAL_EXPORT void tenzza_pool_trim(size_t keep_bytes) {
    tenzza::runtime::TrimAllDevicePoolsToKeepBytes(static_cast<uint64_t>(keep_bytes));
}

extern "C" TENZZA_INTERNAL_EXPORT uint64_t tenzza_pool_idle_bytes(int32_t device_id) {
    if (device_id < 0) {
        uint64_t total = 0ULL;
        tenzza::runtime::ForEachDeviceContext([&](tenzza::runtime::DeviceContext &ctx) {
            (void)ctx.Arbitrator().DrainDeferredFrees(/*sync_all=*/false);
            total += ctx.Arbitrator().CachedIdleBytes();
        });
        return total;
    }
    if (tenzza::runtime::prim_core::ValidateDeviceFast(device_id, /*ensure_current=*/false) !=
        TENZZA_PRIM_OK) {
        return 0ULL;
    }
    auto &arb = tenzza::runtime::GetDeviceContext(device_id).Arbitrator();
    (void)arb.DrainDeferredFrees(/*sync_all=*/false);
    return arb.CachedIdleBytes();
}

extern "C" int32_t tenzza_device_alloc(uint64_t bytes, void **d_ptr_out, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!d_ptr_out) return TENZZA_PRIM_ERR_INVALID_ARG;
    *d_ptr_out = nullptr;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    return tenzza::runtime::GetDeviceContext(device_id)
        .Arbitrator()
        .Alloc(/*query_id=*/0ULL, bytes, static_cast<int32_t>(TENZZA_MEM_POOL_QUERY), d_ptr_out);
}

extern "C" int32_t tenzza_device_free(void *d_ptr, int32_t device_id) {
    using namespace tenzza::runtime::prim_core;
    if (!d_ptr) return TENZZA_PRIM_OK;
    const int32_t dev_rc = ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;
    return tenzza::runtime::GetDeviceContext(device_id)
        .Arbitrator()
        .Free(/*query_id=*/0ULL, d_ptr);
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
    return tenzza::runtime::StageH2DAsync(d_dst, h_src, static_cast<size_t>(bytes), device_id,
                                          nullptr);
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
    if (device_id == 0 && nbytes <= PinnedStagingPool::kSlotBytes &&
        !tenzza::runtime::GetDeviceContext(device_id).IsUnifiedMemory()) {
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

namespace {

struct PendingD2HSlice {
    uint8_t *h_dst = nullptr;
    size_t pin_off = 0u;
    size_t len = 0u;
};

struct PinnedD2HDoubleRing {
    static constexpr size_t kChunkBytes = 4ULL << 20; // 4 MiB per half (8 MiB double-buffered)
    static constexpr uint32_t kNumHalves = 2u;

    uint8_t *pin[kNumHalves] = {nullptr, nullptr};
    hipStream_t streams[kNumHalves] = {nullptr, nullptr};
    hipEvent_t events[kNumHalves] = {nullptr, nullptr};
    hipEvent_t fence_ev = nullptr;
    bool slot_pending[kNumHalves] = {false, false};
    bool in_use = false;
    std::vector<PendingD2HSlice> slices[kNumHalves];
};

struct PerDeviceD2HRingPool {
    static constexpr size_t kMaxRings = 4u;
    std::vector<std::unique_ptr<PinnedD2HDoubleRing>> rings;
};

struct GlobalD2HRingRegistry {
    std::mutex mu;
    std::unordered_map<int32_t, PerDeviceD2HRingPool> by_device;
};

GlobalD2HRingRegistry &GetD2HRingRegistry() {
    static auto *reg = new GlobalD2HRingRegistry();
    return *reg;
}

std::unique_ptr<PinnedD2HDoubleRing> AllocateD2HDoubleRing() {
    auto ring = std::make_unique<PinnedD2HDoubleRing>();
    auto cleanup = [&]() {
        if (ring->fence_ev != nullptr) {
            (void)hipEventDestroy(ring->fence_ev);
            ring->fence_ev = nullptr;
        }
        for (uint32_t i = 0u; i < PinnedD2HDoubleRing::kNumHalves; ++i) {
            if (ring->events[i] != nullptr) {
                (void)hipEventDestroy(ring->events[i]);
                ring->events[i] = nullptr;
            }
            if (ring->streams[i] != nullptr) {
                (void)hipStreamDestroy(ring->streams[i]);
                ring->streams[i] = nullptr;
            }
            if (ring->pin[i] != nullptr) {
                (void)hipHostFree(ring->pin[i]);
                ring->pin[i] = nullptr;
            }
        }
        (void)hipGetLastError();
    };

    if (hipEventCreateWithFlags(&ring->fence_ev, hipEventDisableTiming) != hipSuccess ||
        ring->fence_ev == nullptr) {
        cleanup();
        return nullptr;
    }
    for (uint32_t i = 0u; i < PinnedD2HDoubleRing::kNumHalves; ++i) {
        void *raw_pin = nullptr;
        if (hipHostMalloc(&raw_pin, PinnedD2HDoubleRing::kChunkBytes) != hipSuccess ||
            raw_pin == nullptr) {
            cleanup();
            return nullptr;
        }
        ring->pin[i] = static_cast<uint8_t *>(raw_pin);
        if (hipStreamCreateWithFlags(&ring->streams[i], hipStreamNonBlocking) != hipSuccess ||
            ring->streams[i] == nullptr) {
            cleanup();
            return nullptr;
        }
        if (hipEventCreateWithFlags(&ring->events[i], hipEventDisableTiming) != hipSuccess ||
            ring->events[i] == nullptr) {
            cleanup();
            return nullptr;
        }
    }
    return ring;
}

PinnedD2HDoubleRing *AcquireD2HDoubleRing(int32_t device_id) {
    auto &reg = GetD2HRingRegistry();
    bool should_alloc = false;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        auto &pool = reg.by_device[device_id];
        // Pass 1: prefer an idle ring with zero pending async events.
        for (auto &up : pool.rings) {
            if (up->in_use) continue;
            bool busy_ev = false;
            for (uint32_t s = 0u; s < PinnedD2HDoubleRing::kNumHalves; ++s) {
                if (up->slot_pending[s]) {
                    const hipError_t eq = hipEventQuery(up->events[s]);
                    if (eq == hipSuccess) {
                        up->slot_pending[s] = false;
                    } else {
                        if (eq == hipErrorNotReady) {
                            ClearHipNotReadyLastError();
                        }
                        busy_ev = true;
                    }
                }
            }
            if (!busy_ev) {
                up->in_use = true;
                return up.get();
            }
        }
        // Pass 2: lazily allocate a new ring up to kMaxRings outside the lock.
        if (pool.rings.size() < PerDeviceD2HRingPool::kMaxRings) {
            should_alloc = true;
        } else {
            // Pass 3: borrow any idle ring (caller will cooperatively wait on pending events).
            for (auto &up : pool.rings) {
                if (!up->in_use) {
                    up->in_use = true;
                    return up.get();
                }
            }
        }
    }
    if (!should_alloc) return nullptr;

    auto fresh = AllocateD2HDoubleRing();
    if (!fresh) return nullptr;
    fresh->in_use = true;
    PinnedD2HDoubleRing *raw_ptr = fresh.get();
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        auto &pool = reg.by_device[device_id];
        if (pool.rings.size() < PerDeviceD2HRingPool::kMaxRings) {
            pool.rings.push_back(std::move(fresh));
            return raw_ptr;
        }
    }
    // Race: another thread filled the pool while we allocated; destroy redundant ring.
    if (fresh->fence_ev != nullptr) (void)hipEventDestroy(fresh->fence_ev);
    for (uint32_t i = 0u; i < PinnedD2HDoubleRing::kNumHalves; ++i) {
        if (fresh->events[i] != nullptr) (void)hipEventDestroy(fresh->events[i]);
        if (fresh->streams[i] != nullptr) (void)hipStreamDestroy(fresh->streams[i]);
        if (fresh->pin[i] != nullptr) (void)hipHostFree(fresh->pin[i]);
    }
    (void)hipGetLastError();
    return nullptr;
}

void ReleaseD2HDoubleRing(PinnedD2HDoubleRing *ring) {
    if (ring == nullptr) return;
    ring->slices[0].clear();
    ring->slices[1].clear();
    auto &reg = GetD2HRingRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    ring->in_use = false;
}

int32_t CopyD2HBatchChunkedDirect(void *const *h_dsts, const void *const *d_srcs,
                                  const uint64_t *bytes_arr, uint32_t num_bufs, uint64_t eff_tok) {
    using namespace tenzza::runtime::prim_core;
    constexpr size_t kChunk = PinnedD2HDoubleRing::kChunkBytes;
    for (uint32_t b = 0u; b < num_bufs; ++b) {
        if (eff_tok != 0ULL && tenzza::runtime::IsCancelTokenTriggered(eff_tok)) {
            return TENZZA_PRIM_ERR_CANCELLED;
        }
        const uint64_t total = bytes_arr[b];
        if (total == 0ULL) continue;
        auto *dst = static_cast<uint8_t *>(h_dsts[b]);
        const auto *src = static_cast<const uint8_t *>(d_srcs[b]);
        uint64_t off = 0ULL;
        while (off < total) {
            if (eff_tok != 0ULL && tenzza::runtime::IsCancelTokenTriggered(eff_tok)) {
                return TENZZA_PRIM_ERR_CANCELLED;
            }
            const size_t chunk =
                static_cast<size_t>(std::min<uint64_t>(total - off, static_cast<uint64_t>(kChunk)));
            if (HipFail(hipMemcpyAsync(dst + off, src + off, chunk, hipMemcpyDeviceToHost,
                                       nullptr))) {
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            const int32_t wrc = tenzza::runtime::WaitStreamCooperative(nullptr, eff_tok);
            if (wrc != TENZZA_PRIM_OK) return wrc;
            off += static_cast<uint64_t>(chunk);
        }
    }
    return TENZZA_PRIM_OK;
}

} // namespace

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_memcpy_d2h_pinned_batch(
    int32_t device_id,
    void *const *h_dsts,
    const void *const *d_srcs,
    const uint64_t *bytes_arr,
    uint32_t num_bufs,
    uint64_t cancel_token_handle) {
    using namespace tenzza::runtime::prim_core;
    const uint64_t eff_tok = (cancel_token_handle != 0ULL)
                                 ? cancel_token_handle
                                 : tenzza::runtime::GetActiveThreadCancelTokenHandle();
    if (eff_tok != 0ULL && tenzza::runtime::IsCancelTokenTriggered(eff_tok)) {
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    if (num_bufs == 0u) return TENZZA_PRIM_OK;
    if (!h_dsts || !d_srcs || !bytes_arr) return TENZZA_PRIM_ERR_INVALID_ARG;

    const int32_t dev_rc = ValidateDevice(device_id);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    bool any_bytes = false;
    for (uint32_t i = 0u; i < num_bufs; ++i) {
        const uint64_t n = bytes_arr[i];
        if (n == 0ULL) continue;
        any_bytes = true;
        if (!h_dsts[i] || !d_srcs[i]) return TENZZA_PRIM_ERR_INVALID_ARG;
        if (n > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return TENZZA_PRIM_ERR_OVERFLOW;
        }
    }
    if (!any_bytes) return TENZZA_PRIM_OK;

    // UMA platforms avoid double-buffered pinned host bounce overhead entirely.
    if (tenzza::runtime::GetDeviceContext(device_id).IsUnifiedMemory()) {
        return CopyD2HBatchChunkedDirect(h_dsts, d_srcs, bytes_arr, num_bufs, eff_tok);
    }

    PinnedD2HDoubleRing *ring = AcquireD2HDoubleRing(device_id);
    if (ring == nullptr) {
        return CopyD2HBatchChunkedDirect(h_dsts, d_srcs, bytes_arr, num_bufs, eff_tok);
    }
    struct RingLeaseGuard {
        PinnedD2HDoubleRing *r = nullptr;
        ~RingLeaseGuard() { ReleaseD2HDoubleRing(r); }
    } ring_guard{ring};

    // Wait cooperatively on any pending half left behind by a previously cancelled transfer.
    for (uint32_t s = 0u; s < PinnedD2HDoubleRing::kNumHalves; ++s) {
        if (!ring->slot_pending[s]) continue;
        const int32_t wrc = tenzza::runtime::WaitEventCooperative(ring->events[s], eff_tok);
        if (wrc != TENZZA_PRIM_OK) return wrc;
        ring->slot_pending[s] = false;
    }

    // Order both non-blocking DMA streams after any pending default-stream producer work.
    if (HipFail(hipEventRecord(ring->fence_ev, nullptr)) ||
        HipFail(hipStreamWaitEvent(ring->streams[0], ring->fence_ev, 0u)) ||
        HipFail(hipStreamWaitEvent(ring->streams[1], ring->fence_ev, 0u))) {
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }

    auto drain_half = [&](uint32_t half) -> int32_t {
        const int32_t wrc = tenzza::runtime::WaitEventCooperative(ring->events[half], eff_tok);
        if (wrc != TENZZA_PRIM_OK) return wrc;
        ring->slot_pending[half] = false;
        const auto &slices = ring->slices[half];
        for (size_t k = 0u; k < slices.size(); ++k) {
            if (eff_tok != 0ULL && tenzza::runtime::IsCancelTokenTriggered(eff_tok)) {
                return TENZZA_PRIM_ERR_CANCELLED;
            }
            const PendingD2HSlice &sl = slices[k];
            std::memcpy(sl.h_dst, ring->pin[half] + sl.pin_off, sl.len);
        }
        ring->slices[half].clear();
        return TENZZA_PRIM_OK;
    };

    uint32_t cur_buf = 0u;
    uint64_t cur_off = 0ULL;
    uint32_t cur_half = 0u;
    uint32_t prev_half = 1u;
    bool prev_in_flight = false;

    while (cur_buf < num_bufs) {
        if (eff_tok != 0ULL && tenzza::runtime::IsCancelTokenTriggered(eff_tok)) {
            return TENZZA_PRIM_ERR_CANCELLED;
        }
        while (cur_buf < num_bufs && cur_off >= bytes_arr[cur_buf]) {
            ++cur_buf;
            cur_off = 0ULL;
        }
        if (cur_buf >= num_bufs) break;

        ring->slices[cur_half].clear();
        size_t filled = 0u;
        auto mark_cur_half_pending_if_launched = [&]() noexcept {
            if (filled > 0u) {
                if (hipEventRecord(ring->events[cur_half], ring->streams[cur_half]) == hipSuccess) {
                    ring->slot_pending[cur_half] = true;
                } else {
                    (void)hipGetLastError();
                    (void)hipStreamSynchronize(ring->streams[cur_half]);
                    (void)hipGetLastError();
                }
            }
        };
        while (cur_buf < num_bufs && filled < PinnedD2HDoubleRing::kChunkBytes) {
            if (eff_tok != 0ULL && tenzza::runtime::IsCancelTokenTriggered(eff_tok)) {
                mark_cur_half_pending_if_launched();
                return TENZZA_PRIM_ERR_CANCELLED;
            }
            const uint64_t total = bytes_arr[cur_buf];
            if (cur_off >= total) {
                ++cur_buf;
                cur_off = 0ULL;
                continue;
            }
            const size_t space = PinnedD2HDoubleRing::kChunkBytes - filled;
            const size_t take = static_cast<size_t>(
                std::min<uint64_t>(total - cur_off, static_cast<uint64_t>(space)));
            auto *dst = static_cast<uint8_t *>(h_dsts[cur_buf]) + cur_off;
            const auto *src = static_cast<const uint8_t *>(d_srcs[cur_buf]) + cur_off;

            if (HipFail(hipMemcpyAsync(ring->pin[cur_half] + filled, src, take,
                                       hipMemcpyDeviceToHost, ring->streams[cur_half]))) {
                mark_cur_half_pending_if_launched();
                return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
            }
            ring->slices[cur_half].push_back(PendingD2HSlice{dst, filled, take});
            filled += take;
            cur_off += static_cast<uint64_t>(take);
            if (cur_off >= total) {
                ++cur_buf;
                cur_off = 0ULL;
            }
        }
        if (filled == 0u) break;

        if (HipFail(hipEventRecord(ring->events[cur_half], ring->streams[cur_half]))) {
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        ring->slot_pending[cur_half] = true;

        // Overlap: while GPU DMAs into pin[cur_half], copy completed pin[prev_half] to pageable host.
        if (prev_in_flight) {
            const int32_t drc = drain_half(prev_half);
            if (drc != TENZZA_PRIM_OK) return drc;
            prev_in_flight = false;
        }
        prev_half = cur_half;
        prev_in_flight = true;
        cur_half = 1u - cur_half;
    }

    if (prev_in_flight) {
        const int32_t drc = drain_half(prev_half);
        if (drc != TENZZA_PRIM_OK) return drc;
    }
    return TENZZA_PRIM_OK;
}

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
    tenzza::runtime::GetGlobalDeviceVramStats(live_bytes_out, peak_bytes_out);
    return TENZZA_PRIM_OK;
}

extern "C" TENZZA_INTERNAL_EXPORT int32_t tenzza_device_wrap_host_uma(void *host_ptr,
                                                                      uint64_t bytes,
                                                                      int32_t device_id,
                                                                      void **d_ptr_out) {
    if (d_ptr_out != nullptr) *d_ptr_out = nullptr;
    if (host_ptr == nullptr || d_ptr_out == nullptr || bytes == 0ULL) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    (void)device_id;
    return TENZZA_PRIM_ERR_UNSUPPORTED;
}
