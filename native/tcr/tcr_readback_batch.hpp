// SPDX-License-Identifier: Apache-2.0
// Included by tcr_primitives_core.hip after the scalar readback implementation.
#pragma once

extern "C" TQEX_TCR_INTERNAL_EXPORT int32_t tqex_tcr_memcpy_d2h_batch_v1(
    const TqexTcrD2HSpan *spans, uint32_t count, int32_t device_id) {
    using namespace tqex_tcr_core;
    if (!count) return TQEX_TCR_OK;
    if (!spans) return TQEX_TCR_ERR_INVALID_ARG;
    const int32_t rc = ValidateDevice(device_id);
    if (rc != TQEX_TCR_OK) return rc;
    for (uint32_t i = 0; i < count; ++i) {
        const auto &s = spans[i];
        if (s.bytes && (!s.host_dst || !s.device_src)) return TQEX_TCR_ERR_INVALID_ARG;
        if (s.bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
            return TQEX_TCR_ERR_OVERFLOW;
    }

    // Use one existing pinned slot at a time. Other devices, large individual
    // transfers and a busy pool retain the synchronous scalar contract.
    uint32_t first = 0;
    while (first < count) {
        uint32_t end = first;
        size_t bytes = 0;
        if (device_id == 0) {
            while (end < count && spans[end].bytes <= TcrPinnedStagingPool::kSlotBytes - bytes) {
                bytes += static_cast<size_t>(spans[end++].bytes);
            }
        }
        if (end == first) ++end;
        uint8_t *pinned = nullptr;
        hipEvent_t event = nullptr;
        const int slot = (end - first > 1u && bytes) ? AcquirePinnedStageSlot(&pinned, &event) : -1;
        if (slot < 0) {
            for (; first < end; ++first) {
                const auto &s = spans[first];
                const int32_t status = tqex_tcr_memcpy_d2h_v1(s.host_dst, s.device_src, s.bytes, device_id);
                if (status != TQEX_TCR_OK) return status;
            }
            continue;
        }

        size_t offset = 0;
        bool failed = false;
        for (uint32_t i = first; i < end; ++i) {
            const auto &s = spans[i];
            if (!s.bytes) continue;
            if (HipFail(hipMemcpyAsync(pinned + offset, s.device_src, static_cast<size_t>(s.bytes),
                                       hipMemcpyDeviceToHost, nullptr))) {
                failed = true;
                break;
            }
            offset += static_cast<size_t>(s.bytes);
        }
        // Even if a later enqueue fails, drain earlier writes before making
        // this slot available. Never publish an incomplete batch.
        if (HipFail(hipStreamSynchronize(nullptr))) failed = true;
        if (!failed) {
            offset = 0;
            for (uint32_t i = first; i < end; ++i) {
                const auto &s = spans[i];
                if (!s.bytes) continue;
                std::memcpy(s.host_dst, pinned + offset, static_cast<size_t>(s.bytes));
                offset += static_cast<size_t>(s.bytes);
            }
        }
        ReleasePinnedStageSlot(slot, false);
        if (failed) return TQEX_TCR_ERR_KERNEL_LAUNCH;
        first = end;
    }
    return TQEX_TCR_OK;
}
