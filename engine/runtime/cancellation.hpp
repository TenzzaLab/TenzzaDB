// SPDX-License-Identifier: Apache-2.0
// Cooperative GPU CancellationToken: Host std::atomic<bool> + zero-copy mapped device
// volatile uint32_t *d_abort_flag for <2ms abort at morsel boundaries & long-loop kernels.
// Portable across NVIDIA CUDA and AMD ROCm HIP (wave32/wave64 safe).
#pragma once

#include "runtime/gpu_compat.hpp"
#include "tenzza_primitives_api.h"

#include <atomic>
#include <cstdint>

namespace tenzza::runtime {

// Device-safe zero-copy uncached check of a mapped host abort flag.
// Safe to call when d_abort_flag == nullptr (returns false with zero memory traffic).
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ bool DeviceCancelFlagTripped(const volatile uint32_t *d_abort_flag) {
    if (d_abort_flag == nullptr) {
        return false;
    }
#if defined(__CUDA_ARCH__)
    // Global uncached volatile load sees pinned host-mapped write across PCIe without stale L1.
    uint32_t v = 0u;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(d_abort_flag));
    return v != 0u;
#else
    return (*d_abort_flag) != 0u;
#endif
}
#endif

// Host-side fast queries for the active thread-bound cancellation token.
uint64_t GetActiveThreadCancelTokenHandle() noexcept;
bool IsActiveThreadCancelled() noexcept;
const volatile uint32_t *GetActiveThreadCancelFlag() noexcept;
bool IsCancelTokenTriggered(uint64_t token_handle) noexcept;

// Cooperative host wait on a hipEvent_t polling cancellation every ~200us so aborted
// GPU waits unwind in <2ms and clear any sticky error state cleanly.
int32_t WaitEventCooperative(hipEvent_t ev, uint64_t token_handle) noexcept;

// Cooperative host wait on a hipStream_t using a pooled completion event.
int32_t WaitStreamCooperative(hipStream_t stream, uint64_t token_handle) noexcept;

// RAII thread binding helper for engine-internal callers.
class ScopedCancelTokenBind {
public:
    explicit ScopedCancelTokenBind(uint64_t token_handle) noexcept
        : prev_(GetActiveThreadCancelTokenHandle()) {
        (void)tenzza_cancel_token_bind_thread(token_handle);
    }
    ~ScopedCancelTokenBind() {
        (void)tenzza_cancel_token_bind_thread(prev_);
    }
    ScopedCancelTokenBind(const ScopedCancelTokenBind &) = delete;
    ScopedCancelTokenBind &operator=(const ScopedCancelTokenBind &) = delete;

private:
    uint64_t prev_;
};

} // namespace tenzza::runtime
