#pragma once

#include "abi/column_bridge.hpp"
#include "abi/engine_loader.hpp"
#include "duckdb/common/exception.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace duckdb {
namespace tenzza {

class WindowMappedSpill {
    typedef int (*Release)(void *);
    void *host = nullptr;
    std::shared_ptr<void> handle;
    Release release = nullptr;
    uint64_t reserved = 0;
    static std::atomic<uint64_t> &Live() {
        static std::atomic<uint64_t> bytes(0);
        return bytes;
    }
public:
    WindowMappedSpill() = default;
    WindowMappedSpill(const WindowMappedSpill &) = delete;
    WindowMappedSpill &operator=(const WindowMappedSpill &) = delete;
    ~WindowMappedSpill() {
        if (host) release(host);
        if (reserved) Live().fetch_sub(reserved);
    }
    void Store(const DeviceBuffer &src, uint64_t offset, uint64_t bytes) {
        if (offset > reserved || bytes > reserved - offset) throw InternalException("Window spill overflow");
        src.CopyToHost(static_cast<uint8_t *>(host) + offset, bytes);
    }
    static DeviceBuffer View(const std::shared_ptr<WindowMappedSpill> &lease, int32_t device) {
        return DeviceBuffer::Borrow(lease->host, lease->reserved, device, lease);
    }
    static uint64_t CapBytes() {
#if defined(__linux__)
        const long pages = sysconf(_SC_PHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
        uint64_t cap = pages > 0 && page_size > 0 ? std::min<uint64_t>(16ULL << 30, uint64_t(pages) * page_size / 4) : 0;
        if (const char *value = std::getenv("TENZZA_HOST_SPILL_MAX_MB"))
            cap = std::min<uint64_t>(cap >> 20, std::strtoull(value, nullptr, 10)) << 20;
        return cap;
#else
        return 0;
#endif
    }
    static uint64_t BudgetBytes(int32_t device = 0) {
#if defined(__linux__)
        const auto &api = GetPrimitivesApi();
        TenzzaMemoryArbitratorStats stats{};
        if (!api.mem_arbitrator_stats || api.mem_arbitrator_stats(device, &stats)) return 0;
        const uint64_t cap = CapBytes(), live = Live().load();
        return (live < cap && stats.host_spill_live_bytes < cap - live) ? (cap - live - stats.host_spill_live_bytes) : 0;
#else
        (void)device;
        return 0;
#endif
    }
    static std::shared_ptr<WindowMappedSpill> Allocate(uint64_t bytes, int32_t device) {
#if defined(__linux__)
        const auto &api = GetPrimitivesApi();
        TenzzaMemoryArbitratorStats stats{};
        if (!api.mem_arbitrator_stats || api.mem_arbitrator_stats(device, &stats))
            throw OutOfMemoryException("Window spill requires memory accounting");
        const uint64_t cap = CapBytes();
        auto lease = std::make_shared<WindowMappedSpill>();
        uint64_t live = Live().load();
        do {
            if (live > cap || bytes > cap - live || stats.host_spill_live_bytes > cap - live - bytes)
                throw OutOfMemoryException("Window intermediate exceeds pinned spill limit");
        } while (!Live().compare_exchange_weak(live, live + bytes));
        lease->reserved = bytes;
        typedef int (*AllocateHost)(void **, size_t, unsigned);
        typedef int (*GetMapping)(void **, void *, unsigned);
        const int flags = RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD;
        AllocateHost alloc = nullptr;
        GetMapping map = nullptr;
        Release rel = nullptr;

        auto load_driver_syms = [&](void *h, bool is_hip) -> bool {
            if (!h) return false;
            void *raw_alloc = dlsym(h, is_hip ? "hipHostMalloc" : "cuMemHostAlloc");
            void *raw_map =
                dlsym(h, is_hip ? "hipHostGetDevicePointer" : "cuMemHostGetDevicePointer_v2");
            void *raw_rel = dlsym(h, is_hip ? "hipHostFree" : "cuMemFreeHost");
            if (!raw_alloc || !raw_map || !raw_rel) return false;
            std::memcpy(&alloc, &raw_alloc, sizeof(alloc));
            std::memcpy(&map, &raw_map, sizeof(map));
            std::memcpy(&rel, &raw_rel, sizeof(rel));
            return true;
        };

        // 1. Probe already-mapped AMD ROCm HIP runtime library (embedded & sidecar ROCm).
        //    Never attach dlclose() to the central singleton engine handle.
        static const char *const kHipLibs[] = {
            "libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5", "libamdhip64.so.7"
        };
        for (size_t i = 0; i < sizeof(kHipLibs) / sizeof(kHipLibs[0]); ++i) {
            void *hip_h = dlopen(kHipLibs[i], flags);
            if (!hip_h) continue;
            if (load_driver_syms(hip_h, true)) {
                lease->handle.reset(hip_h, dlclose);
                break;
            }
            dlclose(hip_h);
        }

        // 2. Sidecar non-owning fallback via central singleton engine handle (NEVER dlclose).
        if (!alloc) {
            AllocateHost h_alloc = ResolveEngineSymbolIfLoaded<AllocateHost>("hipHostMalloc");
            GetMapping h_map = ResolveEngineSymbolIfLoaded<GetMapping>("hipHostGetDevicePointer");
            Release h_rel = ResolveEngineSymbolIfLoaded<Release>("hipHostFree");
            if (h_alloc && h_map && h_rel) {
                alloc = h_alloc;
                map = h_map;
                rel = h_rel;
            }
        }

        // 3. Probe already-mapped NVIDIA CUDA driver library (embedded & sidecar CUDA).
        if (!alloc) {
            void *cuda_h = dlopen("libcuda.so.1", flags);
            if (cuda_h) {
                if (load_driver_syms(cuda_h, false)) {
                    lease->handle.reset(cuda_h, dlclose);
                } else {
                    dlclose(cuda_h);
                }
            }
        }

        if (!alloc || !map || !rel) {
            throw OutOfMemoryException("Window spill driver unavailable");
        }
        lease->release = rel;
        void *mapped = nullptr;
        if (alloc(&lease->host, bytes, 3u) ||
            map(&mapped, lease->host, 0u) || mapped != lease->host)
            throw OutOfMemoryException("Window spill requires unified mapped host memory");
        return lease;
#else
        (void)bytes; (void)device;
        throw OutOfMemoryException("Mapped window spill unavailable on this platform");
#endif
    }
};

}
}
