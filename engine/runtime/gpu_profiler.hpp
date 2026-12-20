// SPDX-License-Identifier: Apache-2.0
// Zero-overhead-when-off GPU Profiler runtime declarations (CUDA + ROCm HIP portable).
#pragma once

#include "tenzza_primitives_api.h"

#include <atomic>
#include <cstdint>

namespace tenzza {
namespace runtime {
namespace profiler {

// Process-wide relaxed atomic switch; 0 (default) incurs a single relaxed load and
// immediate return with zero mutex locks and zero GPU event allocations.
extern std::atomic<int32_t> g_profiler_enabled;

inline bool IsEnabledFast() noexcept {
    return g_profiler_enabled.load(std::memory_order_relaxed) != 0;
}

class ScopedGpuSpan {
public:
    ScopedGpuSpan(uint64_t handle, uint32_t node_id, TenzzaProfilerSpanKind kind,
                  TenzzaStream stream) noexcept
        : handle_(0ULL), stream_(stream), span_id_(0u), active_(false) {
        if (!IsEnabledFast() || handle == 0ULL) {
            return;
        }
        uint32_t sid = 0u;
        if (tenzza_profiler_begin_gpu_span(handle, node_id, static_cast<int32_t>(kind), stream,
                                           &sid) == TENZZA_OK &&
            sid != 0u) {
            handle_ = handle;
            span_id_ = sid;
            active_ = true;
        }
    }

    ~ScopedGpuSpan() noexcept {
        if (active_) {
            (void)tenzza_profiler_end_gpu_span(handle_, span_id_, stream_);
        }
    }

    ScopedGpuSpan(const ScopedGpuSpan &) = delete;
    ScopedGpuSpan &operator=(const ScopedGpuSpan &) = delete;

private:
    uint64_t handle_;
    TenzzaStream stream_;
    uint32_t span_id_;
    bool active_;
};

} // namespace profiler
} // namespace runtime
} // namespace tenzza
