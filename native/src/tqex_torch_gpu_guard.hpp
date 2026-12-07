// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "tqex_gpu_compat.hpp"
#include <c10/core/Device.h>

#if defined(TQEX_GPU_BACKEND_ROCM)
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
namespace tqex_gpu {
using DeviceGuard = c10::cuda::CUDAGuard;
inline auto GetCurrentStream(c10::DeviceIndex device) {
    return c10::hip::getCurrentHIPStream(device);
}
} // namespace tqex_gpu
#else
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
namespace tqex_gpu {
using DeviceGuard = c10::cuda::CUDAGuard;
inline auto GetCurrentStream(c10::DeviceIndex device) {
    return c10::cuda::getCurrentCUDAStream(device);
}
} // namespace tqex_gpu
#endif
