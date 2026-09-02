#pragma once

#include <ATen/Parallel.h>

#include <mutex>

// ATen permits configuring the inter-op pool only once per process. Keep that
// one-time initialization shared by every native operator translation unit.
inline void TqexInitializeInteropThreadCapOnce() {
    constexpr int kMaxCpuThreads = 8;
    static std::once_flag interop_cap_once;
    std::call_once(interop_cap_once, []() {
        if (at::get_num_interop_threads() > kMaxCpuThreads) {
            at::set_num_interop_threads(kMaxCpuThreads);
        }
    });
}
