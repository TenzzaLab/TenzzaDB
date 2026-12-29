// SPDX-License-Identifier: Apache-2.0
// Multi-stream ring implementation & C ABI exports (5 symbols).
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).

#include "pipeline/stream_ring.hpp"
#include "runtime/cancellation.hpp"
#include "runtime/primitives_internal.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tenzza::pipeline {
namespace {

constexpr size_t kMaxPooledEventsPerDevice = 128u;
constexpr size_t kMaxPooledStreamsPerDevice = 32u;

class ScopedDeviceGuard {
public:
    explicit ScopedDeviceGuard(int32_t target_dev) noexcept : prev_dev_(-1), switched_(false) {
        if (target_dev < 0) return;
        int cur = -1;
        if (hipGetDevice(&cur) == hipSuccess) {
            prev_dev_ = cur;
            if (cur != target_dev) {
                if (hipSetDevice(target_dev) == hipSuccess) {
                    switched_ = true;
                } else {
                    (void)hipGetLastError();
                }
            }
        } else {
            (void)hipGetLastError();
            if (hipSetDevice(target_dev) != hipSuccess) {
                (void)hipGetLastError();
            }
        }
    }

    ~ScopedDeviceGuard() noexcept {
        if (switched_ && prev_dev_ >= 0) {
            if (hipSetDevice(prev_dev_) != hipSuccess) {
                (void)hipGetLastError();
            }
        }
    }

    ScopedDeviceGuard(const ScopedDeviceGuard &) = delete;
    ScopedDeviceGuard &operator=(const ScopedDeviceGuard &) = delete;

private:
    int prev_dev_;
    bool switched_;
};

struct RingEventPool {
    std::mutex mu;
    std::unordered_map<int32_t, std::vector<hipEvent_t>> free_by_dev;
};

RingEventPool &GetRingEventPool() {
    static auto *pool = new RingEventPool();
    return *pool;
}

hipEvent_t AcquirePooledEvent(int32_t device_id) noexcept {
    {
        auto &pool = GetRingEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        auto it = pool.free_by_dev.find(device_id);
        if (it != pool.free_by_dev.end() && !it->second.empty()) {
            hipEvent_t ev = it->second.back();
            it->second.pop_back();
            return ev;
        }
    }
    hipEvent_t ev = nullptr;
    if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess || ev == nullptr) {
        (void)hipGetLastError();
        return nullptr;
    }
    return ev;
}

void ReleasePooledEvent(int32_t device_id, hipEvent_t ev) noexcept {
    if (ev == nullptr) return;
    if (hipEventQuery(ev) == hipSuccess) {
        auto &pool = GetRingEventPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        auto &bucket = pool.free_by_dev[device_id];
        if (bucket.size() < kMaxPooledEventsPerDevice) {
            bucket.push_back(ev);
            return;
        }
    } else {
        (void)hipGetLastError();
    }
    if (hipEventDestroy(ev) != hipSuccess) {
        (void)hipGetLastError();
    }
}

struct RingStreamPool {
    std::mutex mu;
    std::unordered_map<int32_t, std::vector<hipStream_t>> free_by_dev;
};

RingStreamPool &GetRingStreamPool() {
    static auto *pool = new RingStreamPool();
    return *pool;
}

hipStream_t AcquirePooledStream(int32_t device_id) noexcept {
    {
        auto &pool = GetRingStreamPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        auto it = pool.free_by_dev.find(device_id);
        if (it != pool.free_by_dev.end() && !it->second.empty()) {
            hipStream_t s = it->second.back();
            it->second.pop_back();
            return s;
        }
    }
    hipStream_t s = nullptr;
    if (hipStreamCreateWithFlags(&s, hipStreamNonBlocking) != hipSuccess || s == nullptr) {
        (void)hipGetLastError();
        return nullptr;
    }
    return s;
}

void ReleasePooledStream(int32_t device_id, hipStream_t s) noexcept {
    if (s == nullptr) return;
    hipError_t q = hipStreamQuery(s);
    if (q == hipErrorNotReady) {
        if (hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
        q = hipStreamSynchronize(s);
    }
    if (q == hipSuccess) {
        auto &pool = GetRingStreamPool();
        std::lock_guard<std::mutex> lk(pool.mu);
        auto &bucket = pool.free_by_dev[device_id];
        if (bucket.size() < kMaxPooledStreamsPerDevice) {
            bucket.push_back(s);
            return;
        }
    } else {
        (void)hipGetLastError();
    }
    if (hipStreamDestroy(s) != hipSuccess) {
        (void)hipGetLastError();
    }
}

struct StreamRingEntry {
    StreamRing ring;
    std::atomic<uint32_t> checked_out_mask{0u};
};

struct StreamRingRegistry {
    std::mutex mu;
    std::atomic<uint64_t> next_handle{1ULL};
    std::unordered_map<uint64_t, std::shared_ptr<StreamRingEntry>> rings;
};

StreamRingRegistry &GetStreamRingRegistry() {
    static auto *reg = new StreamRingRegistry();
    return *reg;
}

std::shared_ptr<StreamRingEntry> LookupRingEntry(uint64_t ring_handle) {
    if (ring_handle == 0ULL) return nullptr;
    auto &reg = GetStreamRingRegistry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.rings.find(ring_handle);
    if (it == reg.rings.end()) return nullptr;
    return it->second;
}

inline int32_t QueryStreamIdleOrNotReady(hipStream_t stream, bool &is_idle_out) noexcept {
    const hipError_t q = hipStreamQuery(stream);
    if (q == hipSuccess) {
        is_idle_out = true;
        return TENZZA_PRIM_OK;
    }
    if (q == hipErrorNotReady) {
        if (hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
        is_idle_out = false;
        return TENZZA_PRIM_OK;
    }
    (void)hipGetLastError();
    is_idle_out = false;
    return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
}

} // namespace

StreamRing::~StreamRing() noexcept {
    Reset();
}

int32_t StreamRing::Init(int32_t device_id, uint32_t num_streams) noexcept {
    Reset();
    if (num_streams < 1u || num_streams > kMaxStreams) {
        return TENZZA_PRIM_ERR_INVALID_ARG;
    }
    const int32_t dev_rc = runtime::prim_core::ValidateDeviceFast(device_id, /*ensure_current=*/false);
    if (dev_rc != TENZZA_PRIM_OK) return dev_rc;

    ScopedDeviceGuard dev_guard(device_id);
    device_id_ = device_id;
    num_streams_ = num_streams;

    for (uint32_t i = 0u; i < num_streams; ++i) {
        hipStream_t s = AcquirePooledStream(device_id);
        if (s == nullptr) {
            Reset();
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        hipEvent_t ev = AcquirePooledEvent(device_id);
        if (ev == nullptr) {
            ReleasePooledStream(device_id, s);
            Reset();
            return TENZZA_PRIM_ERR_DEVICE_ALLOC;
        }
        slots_[i].stream = s;
        slots_[i].done_event = ev;
        slots_[i].event_pending = false;
    }
    initialized_ = true;
    return TENZZA_PRIM_OK;
}

void StreamRing::Reset() noexcept {
    if (num_streams_ == 0u && !initialized_) return;
    ScopedDeviceGuard dev_guard(device_id_);
    for (uint32_t i = 0u; i < kMaxStreams; ++i) {
        if (slots_[i].stream != nullptr) {
            ReleasePooledStream(device_id_, slots_[i].stream);
            slots_[i].stream = nullptr;
        }
        if (slots_[i].done_event != nullptr) {
            ReleasePooledEvent(device_id_, slots_[i].done_event);
            slots_[i].done_event = nullptr;
        }
        slots_[i].event_pending = false;
    }
    num_streams_ = 0u;
    initialized_ = false;
}

int32_t StreamRing::FenceAfterDefaultStream() noexcept {
    if (!initialized_ || num_streams_ == 0u) return TENZZA_PRIM_ERR_INVALID_ARG;
    ScopedDeviceGuard dev_guard(device_id_);
    hipEvent_t fence = AcquirePooledEvent(device_id_);
    if (fence == nullptr) return TENZZA_PRIM_ERR_DEVICE_ALLOC;
    bool ok = (hipEventRecord(fence, nullptr) == hipSuccess);
    for (uint32_t i = 0u; ok && i < num_streams_; ++i) {
        if (hipStreamWaitEvent(slots_[i].stream, fence, 0u) != hipSuccess) {
            ok = false;
        }
    }
    if (!ok) {
        (void)hipGetLastError();
    }
    ReleasePooledEvent(device_id_, fence);
    return ok ? TENZZA_PRIM_OK : TENZZA_PRIM_ERR_KERNEL_LAUNCH;
}

int32_t StreamRing::RecordSlot(uint32_t slot) noexcept {
    if (!initialized_ || slot >= num_streams_) return TENZZA_PRIM_ERR_INVALID_ARG;
    ScopedDeviceGuard dev_guard(device_id_);
    if (hipEventRecord(slots_[slot].done_event, slots_[slot].stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    slots_[slot].event_pending = true;
    return TENZZA_PRIM_OK;
}

int32_t StreamRing::WaitSlot(uint32_t slot, uint64_t cancel_token_handle) noexcept {
    if (!initialized_ || slot >= num_streams_) return TENZZA_PRIM_ERR_INVALID_ARG;
    if (!slots_[slot].event_pending) {
        const uint64_t eff_tok = (cancel_token_handle != 0ULL)
                                     ? cancel_token_handle
                                     : runtime::GetActiveThreadCancelTokenHandle();
        if (eff_tok != 0ULL && runtime::IsCancelTokenTriggered(eff_tok)) {
            return TENZZA_PRIM_ERR_CANCELLED;
        }
        return TENZZA_PRIM_OK;
    }
    ScopedDeviceGuard dev_guard(device_id_);
    const int32_t rc = runtime::WaitEventCooperative(slots_[slot].done_event, cancel_token_handle);
    if (rc == TENZZA_PRIM_OK) {
        slots_[slot].event_pending = false;
    }
    return rc;
}

int32_t StreamRing::RecordAndWait(uint32_t slot, uint64_t cancel_token_handle) noexcept {
    if (!initialized_ || slot >= num_streams_) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t eff_tok = (cancel_token_handle != 0ULL)
                                 ? cancel_token_handle
                                 : runtime::GetActiveThreadCancelTokenHandle();
    if (eff_tok != 0ULL && runtime::IsCancelTokenTriggered(eff_tok)) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    ScopedDeviceGuard dev_guard(device_id_);
    bool is_idle = false;
    const int32_t qrc = QueryStreamIdleOrNotReady(slots_[slot].stream, is_idle);
    if (qrc != TENZZA_PRIM_OK) return qrc;
    if (is_idle) {
        slots_[slot].event_pending = false;
        return TENZZA_PRIM_OK;
    }
    if (hipEventRecord(slots_[slot].done_event, slots_[slot].stream) != hipSuccess) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
    }
    slots_[slot].event_pending = true;
    const int32_t rc = runtime::WaitEventCooperative(slots_[slot].done_event, eff_tok);
    if (rc == TENZZA_PRIM_OK) {
        slots_[slot].event_pending = false;
    }
    return rc;
}

int32_t StreamRing::SyncAll(uint64_t cancel_token_handle) noexcept {
    if (!initialized_) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t eff_tok = (cancel_token_handle != 0ULL)
                                 ? cancel_token_handle
                                 : runtime::GetActiveThreadCancelTokenHandle();
    if (eff_tok != 0ULL && runtime::IsCancelTokenTriggered(eff_tok)) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    ScopedDeviceGuard dev_guard(device_id_);
    uint32_t wait_mask = 0u;
    for (uint32_t i = 0u; i < num_streams_; ++i) {
        bool is_idle = false;
        const int32_t qrc = QueryStreamIdleOrNotReady(slots_[i].stream, is_idle);
        if (qrc != TENZZA_PRIM_OK) return qrc;
        if (is_idle) {
            slots_[i].event_pending = false;
            continue;
        }
        if (hipEventRecord(slots_[i].done_event, slots_[i].stream) != hipSuccess) {
            (void)hipGetLastError();
            return TENZZA_PRIM_ERR_KERNEL_LAUNCH;
        }
        slots_[i].event_pending = true;
        wait_mask |= (1u << i);
    }
    for (uint32_t i = 0u; i < num_streams_; ++i) {
        if ((wait_mask & (1u << i)) == 0u) continue;
        const int32_t rc = runtime::WaitEventCooperative(slots_[i].done_event, eff_tok);
        if (rc != TENZZA_PRIM_OK) return rc;
        slots_[i].event_pending = false;
    }
    return TENZZA_PRIM_OK;
}

} // namespace tenzza::pipeline

// ============================================================================
// Pure-C ABI Exports: StreamRing (5 symbols)
// ============================================================================

extern "C" {

TENZZA_INTERNAL_EXPORT int32_t tenzza_stream_ring_create(int32_t device_id,
                                                         uint32_t num_streams,
                                                         uint64_t *ring_handle_out) {
    using namespace tenzza::pipeline;
    if (ring_handle_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    *ring_handle_out = 0ULL;

    auto entry = std::make_shared<StreamRingEntry>();
    const int32_t rc = entry->ring.Init(device_id, num_streams);
    if (rc != TENZZA_PRIM_OK) return rc;

    auto &reg = GetStreamRingRegistry();
    uint64_t handle = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    if (handle == 0ULL) handle = reg.next_handle.fetch_add(1ULL, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.rings.emplace(handle, std::move(entry));
    }
    *ring_handle_out = handle;
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_stream_ring_get_stream(uint64_t ring_handle,
                                                             uint32_t slot,
                                                             TenzzaStream *stream_out) {
    using namespace tenzza::pipeline;
    if (stream_out == nullptr) return TENZZA_PRIM_ERR_INVALID_ARG;
    *stream_out = nullptr;
    auto entry = LookupRingEntry(ring_handle);
    if (!entry || slot >= entry->ring.NumStreams()) return TENZZA_PRIM_ERR_INVALID_ARG;
    // Publish slot checkout before returning the stream handle so any subsequent
    // SyncAll / RecordAndWait observes active slots without a race.
    entry->checked_out_mask.fetch_or(1u << slot, std::memory_order_release);
    *stream_out = static_cast<TenzzaStream>(entry->ring.Stream(slot));
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_stream_ring_record_and_wait(
    uint64_t ring_handle, uint32_t slot, uint64_t cancel_token_handle) {
    using namespace tenzza::pipeline;
    auto entry = LookupRingEntry(ring_handle);
    if (!entry || slot >= entry->ring.NumStreams()) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t eff_tok = (cancel_token_handle != 0ULL)
                                 ? cancel_token_handle
                                 : tenzza::runtime::GetActiveThreadCancelTokenHandle();
    if (eff_tok != 0ULL && tenzza::runtime::IsCancelTokenTriggered(eff_tok)) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    if ((entry->checked_out_mask.load(std::memory_order_acquire) & (1u << slot)) == 0u) {
        return TENZZA_PRIM_OK;
    }
    return entry->ring.RecordAndWait(slot, eff_tok);
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_stream_ring_sync_all(uint64_t ring_handle,
                                                           uint64_t cancel_token_handle) {
    using namespace tenzza::pipeline;
    auto entry = LookupRingEntry(ring_handle);
    if (!entry) return TENZZA_PRIM_ERR_INVALID_ARG;
    const uint64_t eff_tok = (cancel_token_handle != 0ULL)
                                 ? cancel_token_handle
                                 : tenzza::runtime::GetActiveThreadCancelTokenHandle();
    if (eff_tok != 0ULL && tenzza::runtime::IsCancelTokenTriggered(eff_tok)) {
        (void)hipGetLastError();
        return TENZZA_PRIM_ERR_CANCELLED;
    }
    const uint32_t mask = entry->checked_out_mask.load(std::memory_order_acquire);
    if (mask == 0u) return TENZZA_PRIM_OK;
    const uint32_t n = entry->ring.NumStreams();
    if (mask == ((1u << n) - 1u)) {
        return entry->ring.SyncAll(eff_tok);
    }
    ScopedDeviceGuard dev_guard(entry->ring.DeviceId());
    uint32_t wait_mask = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((mask & (1u << i)) == 0u) continue;
        bool is_idle = false;
        const int32_t qrc = QueryStreamIdleOrNotReady(entry->ring.Stream(i), is_idle);
        if (qrc != TENZZA_PRIM_OK) return qrc;
        if (is_idle) continue;
        const int32_t rrc = entry->ring.RecordSlot(i);
        if (rrc != TENZZA_PRIM_OK) return rrc;
        wait_mask |= (1u << i);
    }
    for (uint32_t i = 0u; i < n; ++i) {
        if ((wait_mask & (1u << i)) == 0u) continue;
        const int32_t rc = entry->ring.WaitSlot(i, eff_tok);
        if (rc != TENZZA_PRIM_OK) return rc;
    }
    return TENZZA_PRIM_OK;
}

TENZZA_INTERNAL_EXPORT int32_t tenzza_stream_ring_destroy(uint64_t ring_handle) {
    using namespace tenzza::pipeline;
    if (ring_handle == 0ULL) return TENZZA_PRIM_OK;
    auto &reg = GetStreamRingRegistry();
    std::shared_ptr<StreamRingEntry> entry;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.rings.find(ring_handle);
        if (it == reg.rings.end()) return TENZZA_PRIM_OK;
        entry = std::move(it->second);
        reg.rings.erase(it);
    }
    // Ring resources are released cleanly in ~StreamRing() when the last shared_ptr drops.
    entry.reset();
    return TENZZA_PRIM_OK;
}

} // extern "C"
