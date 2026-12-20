// SPDX-License-Identifier: Apache-2.0
// Pure-C11 Pure native GPU Tenzza Device Allocation Bridge, Pinned Staging Transfers &
// Base128 / Batch Readback Helpers.
// Routes device slab allocations & pool trimming through the per-device MemoryArbitrator.
// Portable across NVIDIA CUDA and AMD ROCm HIP (zero CUB/rocPRIM headers).

#include "runtime/device_context.hpp"
#include "runtime/primitives_internal.hpp"
#include "storage/column_store_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>

namespace {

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
    tenzza::runtime::TrimAllDevicePoolsToKeepBytes(static_cast<uint64_t>(keep_bytes));
}

extern "C" TENZZA_INTERNAL_EXPORT uint64_t tenzza_pool_idle_bytes(int32_t device_id) {
    if (device_id < 0) {
        uint64_t total = 0ULL;
        tenzza::runtime::ForEachDeviceContext([&](tenzza::runtime::DeviceContext &ctx) {
            total += ctx.Arbitrator().CachedIdleBytes();
        });
        return total;
    }
    if (tenzza::runtime::prim_core::ValidateDeviceFast(device_id, /*ensure_current=*/false) !=
        TENZZA_PRIM_OK) {
        return 0ULL;
    }
    return tenzza::runtime::GetDeviceContext(device_id).Arbitrator().CachedIdleBytes();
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
    const size_t nbytes = static_cast<size_t>(bytes);
    if (device_id == 0 && nbytes <= PinnedStagingPool::kSlotBytes &&
        !tenzza::runtime::GetDeviceContext(device_id).IsUnifiedMemory()) {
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
