// SPDX-License-Identifier: Apache-2.0
// Multi-stream ring (2..3 non-blocking streams + pooled completion events) for
// overlapped AsyncIo/H2D -> Decode -> Compute -> Spill morsel execution with
// cooperative <2ms CancellationToken waits. Portable across CUDA and ROCm HIP.
#pragma once

#include "runtime/gpu_compat.hpp"
#include "tenzza_primitives_api.h"

#include <array>
#include <cstdint>

namespace tenzza::pipeline {

class StreamRing {
public:
    static constexpr uint32_t kMinOverlappedStreams = 2u;
    static constexpr uint32_t kMaxStreams = 3u;

    StreamRing() noexcept = default;
    ~StreamRing() noexcept;

    StreamRing(const StreamRing &) = delete;
    StreamRing &operator=(const StreamRing &) = delete;

    // Initializes num_streams (1..3) non-blocking streams and pooled events on device_id.
    int32_t Init(int32_t device_id, uint32_t num_streams) noexcept;

    // Releases streams and returns completed events to the per-device pool.
    void Reset() noexcept;

    bool IsInitialized() const noexcept { return initialized_; }
    int32_t DeviceId() const noexcept { return device_id_; }
    uint32_t NumStreams() const noexcept { return num_streams_; }

    hipStream_t Stream(uint32_t slot) const noexcept {
        return (initialized_ && slot < num_streams_) ? slots_[slot].stream : nullptr;
    }

    hipEvent_t Event(uint32_t slot) const noexcept {
        return (initialized_ && slot < num_streams_) ? slots_[slot].done_event : nullptr;
    }

    // Orders all ring streams after any pending legacy default-stream (stream 0) work.
    int32_t FenceAfterDefaultStream() noexcept;

    // Records slot's completion event on its stream without waiting (enables overlap).
    int32_t RecordSlot(uint32_t slot) noexcept;

    // Cooperatively waits for slot's previously recorded event (aborts <2ms on cancel).
    int32_t WaitSlot(uint32_t slot, uint64_t cancel_token_handle) noexcept;

    // Inserts a GPU-side dependency: dst_slot waits for src_slot's recorded event.
    int32_t WaitSlotOnStream(uint32_t dst_slot, uint32_t src_slot) noexcept;

    // Records completion event on slot and waits cooperatively.
    int32_t RecordAndWait(uint32_t slot, uint64_t cancel_token_handle) noexcept;

    // Records completion events on all slots and waits cooperatively on all of them.
    int32_t SyncAll(uint64_t cancel_token_handle) noexcept;

private:
    struct Slot {
        hipStream_t stream = nullptr;
        hipEvent_t done_event = nullptr;
        bool event_pending = false;
    };

    int32_t device_id_ = 0;
    uint32_t num_streams_ = 0u;
    bool initialized_ = false;
    std::array<Slot, kMaxStreams> slots_{};
};

} // namespace tenzza::pipeline
