// SPDX-License-Identifier: Apache-2.0
// Pure native GPU device count, availability & capability probe (CUDA + AMD ROCm HIP portable).
#include "tenzza_version.h"
#include "runtime/gpu_compat.hpp"
#include "runtime/gpu_device_profile.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
__global__ void TenzzaDeviceWriteProbeKernel(int64_t *value) { *value = 1; }
} // namespace

extern "C" int32_t tenzza_device_count(int32_t *count_out) {
    if (!count_out) return TENZZA_ERR_INVALID_ARG;
    int cnt = 0;
    if (hipGetDeviceCount(&cnt) != hipSuccess) {
        (void)hipGetLastError();
        return 1;
    }
    *count_out = static_cast<int32_t>(cnt);
    return 0;
}

extern "C" int32_t tenzza_device_available(int32_t device_id, char *error_buf, size_t error_cap) {
    static std::atomic<bool> dev0_verified{false};
    if (error_buf && error_cap) error_buf[0] = '\0';
    if (device_id == 0 && dev0_verified.load(std::memory_order_acquire)) {
        return 1;
    }
    int64_t *ptr = nullptr;
    int64_t value = 0;
    int count = 0;
    auto rc = hipGetDeviceCount(&count);
    if (rc == hipSuccess && (device_id < 0 || device_id >= count)) {
        if (error_buf && error_cap) {
            std::snprintf(error_buf, error_cap, "invalid device ordinal: %d", device_id);
        }
        return 0;
    }
    if (rc == hipSuccess) rc = hipSetDevice(device_id);
    if (rc == hipSuccess) rc = hipMalloc(&ptr, sizeof(value));
    if (rc == hipSuccess) rc = hipMemset(ptr, 0, sizeof(value));
    if (rc == hipSuccess) {
        TenzzaDeviceWriteProbeKernel<<<1, 1>>>(ptr);
        rc = hipGetLastError();
    }
    if (rc == hipSuccess) rc = hipMemcpy(&value, ptr, sizeof(value), hipMemcpyDeviceToHost);
    if (ptr) {
        auto freed = hipFree(ptr);
        if (rc == hipSuccess) rc = freed;
    }
    if (rc == hipSuccess && value == 1) {
        if (device_id == 0) {
            // Keep pinned staging slots and scratch arenas lazy on first cold query so
            // small cold queries allocate only the exact slot size they need (e.g. 8 MiB)
            // instead of paying synchronous multi-tens-of-ms hipHostMalloc upfront.
            // Explicit pre-warming remains available via tenzza_warmup_runtime().
            dev0_verified.store(true, std::memory_order_release);
        }
        return 1;
    }
    if (error_buf && error_cap) {
        std::snprintf(error_buf, error_cap, "%s",
                      rc != hipSuccess ? hipGetErrorString(rc) : "GPU probe mismatch");
    }
    return 0;
}

extern "C" int32_t tenzza_device_info(int32_t device_id, TenzzaDeviceInfo *info_out) {
    if (!info_out) return TENZZA_ERR_INVALID_ARG;
    std::memset(info_out, 0, sizeof(*info_out));
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        (void)hipGetLastError();
        return TENZZA_ERR_DEVICE;
    }
    if (device_id < 0 || device_id >= count) {
        return TENZZA_ERR_INVALID_ARG;
    }
    const auto &prof = tenzza::runtime::hw::GetGpuDeviceProfile(device_id);
    info_out->device_id = device_id;
#if defined(TENZZA_GPU_BACKEND_ROCM) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    info_out->backend_kind = TENZZA_BACKEND_ROCM;
#else
    info_out->backend_kind = TENZZA_BACKEND_CUDA;
#endif
    info_out->total_vram_bytes = prof.total_vram_bytes;
    info_out->l2_cache_bytes = prof.l2_cache_bytes;
    info_out->multiprocessor_count = prof.multiprocessor_count;
    info_out->warp_size = prof.warp_size;
    info_out->max_shared_mem_per_block = prof.max_shared_mem_per_block;

    int integrated = 0;
    if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, device_id) == hipSuccess) {
        info_out->unified_memory = (integrated != 0) ? 1u : 0u;
    } else {
        (void)hipGetLastError();
        info_out->unified_memory = 0u;
    }

    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device_id) == hipSuccess) {
        std::snprintf(info_out->name, sizeof(info_out->name), "%.*s", static_cast<int>(sizeof(info_out->name) - 1u), prop.name);
    } else {
        (void)hipGetLastError();
        std::snprintf(info_out->name, sizeof(info_out->name), "GPU %d", device_id);
    }
    return TENZZA_OK;
}
