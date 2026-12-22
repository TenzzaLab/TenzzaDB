// SPDX-License-Identifier: Apache-2.0
// Lazy runtime dlsym loader & C++11 RAII wrappers for open lakehouse direct GPU I/O
// and GPU-native Parquet inner page decoding in libtenzza_engine (strict -std=c++11).

#include "abi/lakehouse_gpu_loader.hpp"

#include "abi/engine_loader.hpp"
#include "tenzza_primitives_api.h"

#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

typedef uint32_t (*AbiVersionFn)(void);

std::atomic<bool> g_lakehouse_gpu_loaded(false);

struct LakehouseLoaderState {
    std::mutex mu;
    bool initialized;
    void *handle;
    LakehouseGpuApiTable table;

    LakehouseLoaderState() : initialized(false), handle(nullptr) {}
};

LakehouseLoaderState &GetLakehouseLoaderState() {
    static LakehouseLoaderState state;
    return state;
}

#if !defined(_WIN32)
template <typename FnPtr>
FnPtr ResolveSym(void *handle, const char *name) {
    if (handle == nullptr || name == nullptr) {
        return nullptr;
    }
    void *raw = dlsym(handle, name);
    FnPtr out = nullptr;
    if (raw != nullptr) {
        std::memcpy(&out, &raw, sizeof(out));
    }
    return out;
}
#endif

bool SetFail(std::string *out, const std::string &msg) {
    if (out != nullptr) {
        *out = msg;
    }
    return false;
}

void LoadLakehouseGpuApiLocked(LakehouseLoaderState &state) {
    state.table = LakehouseGpuApiTable();
    state.initialized = true;
    g_lakehouse_gpu_loaded.store(false, std::memory_order_release);

#if !defined(_WIN32)
    const std::vector<std::string> candidates = BuildEngineLibraryCandidates(
        reinterpret_cast<const void *>(&GetLakehouseGpuApi), true);
    void *loaded = nullptr;
    std::string loaded_path;
    for (size_t i = 0u; i < candidates.size(); ++i) {
        void *h = dlopen(candidates[i].c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (h != nullptr) {
            loaded = h;
            loaded_path = candidates[i];
            break;
        }
    }
    if (loaded == nullptr) {
        return;
    }

    AbiVersionFn ver_fn = ResolveSym<AbiVersionFn>(loaded, "tenzza_prim_abi_version");
    const uint32_t abi_ver = (ver_fn != nullptr) ? ver_fn() : 0u;
    if (ver_fn != nullptr && abi_ver != TENZZA_PRIMITIVES_ABI_VERSION) {
        return;
    }

    state.handle = loaded;
    state.table.library_loaded = true;
    state.table.abi_version = abi_ver;
    state.table.library_path = loaded_path;
    g_lakehouse_gpu_loaded.store(true, std::memory_order_release);

    state.table.io_probe_transport = ResolveSym<TenzzaLakehouseIoProbeTransportFn>(
        loaded, "tenzza_lakehouse_io_probe_transport");
    state.table.io_read_batch = ResolveSym<TenzzaLakehouseIoReadBatchFn>(
        loaded, "tenzza_lakehouse_io_read_batch");
    state.table.io_release_fd = ResolveSym<TenzzaLakehouseIoReleaseFdFn>(
        loaded, "tenzza_lakehouse_io_release_fd");
    state.table.parquet_decode_page_batch = ResolveSym<TenzzaParquetDecodePageBatchFn>(
        loaded, "tenzza_parquet_decode_page_batch");
#endif
}

} // namespace

bool IsLakehouseGpuEngineLoadedNow() {
    return g_lakehouse_gpu_loaded.load(std::memory_order_acquire);
}

const LakehouseGpuApiTable &GetLakehouseGpuApi() {
    LakehouseLoaderState &state = GetLakehouseLoaderState();
    std::lock_guard<std::mutex> lock(state.mu);
    if (!state.initialized) {
        LoadLakehouseGpuApiLocked(state);
    }
    return state.table;
}

void ReloadLakehouseGpuApiForTesting() {
    LakehouseLoaderState &state = GetLakehouseLoaderState();
    std::lock_guard<std::mutex> lock(state.mu);
    LoadLakehouseGpuApiLocked(state);
}

IoTransportKind MapLakehouseTransportTier(int32_t tier) {
    switch (tier) {
    case TENZZA_IO_TRANSPORT_GDS_CUFILE:
        return IoTransportKind::GDS;
    case TENZZA_IO_TRANSPORT_IO_URING:
        return IoTransportKind::IO_URING;
    case TENZZA_IO_TRANSPORT_PREAD:
    default:
        return IoTransportKind::PREAD;
    }
}

bool LakehouseGpuProbeTransport(int32_t device_id, IoTransportKind &transport_out,
                                std::string *fail_reason) {
    transport_out = IoTransportKind::PREAD;
    if (device_id < 0) {
        return SetFail(fail_reason, "invalid negative GPU device_id for transport probe");
    }
    const LakehouseGpuApiTable &api = GetLakehouseGpuApi();
    if (!api.HasIoApi()) {
        return SetFail(fail_reason, "lakehouse GPU I/O symbols unavailable in libtenzza_engine");
    }
    const int32_t tier = api.io_probe_transport(device_id);
    if (tier < 0) {
        return SetFail(fail_reason,
                       "tenzza_lakehouse_io_probe_transport failed: " + std::to_string(tier));
    }
    transport_out = MapLakehouseTransportTier(tier);
    return true;
}

void LakehouseGpuReleaseFd(int32_t fd) {
    if (fd < 0 || !IsLakehouseGpuEngineLoadedNow()) {
        return;
    }
    const LakehouseGpuApiTable &api = GetLakehouseGpuApi();
    if (api.io_release_fd != nullptr) {
        api.io_release_fd(fd);
    }
}

ScopedLakehouseGpuFd::ScopedLakehouseGpuFd() : fd_(-1), owns_fd_(false) {}

ScopedLakehouseGpuFd::ScopedLakehouseGpuFd(int fd, bool owns_fd) : fd_(fd), owns_fd_(owns_fd) {}

ScopedLakehouseGpuFd::~ScopedLakehouseGpuFd() { Reset(-1, false); }

ScopedLakehouseGpuFd::ScopedLakehouseGpuFd(ScopedLakehouseGpuFd &&other) noexcept
    : fd_(other.fd_), owns_fd_(other.owns_fd_) {
    other.fd_ = -1;
    other.owns_fd_ = false;
}

ScopedLakehouseGpuFd &ScopedLakehouseGpuFd::operator=(ScopedLakehouseGpuFd &&other) noexcept {
    if (this != &other) {
        Reset(other.fd_, other.owns_fd_);
        other.fd_ = -1;
        other.owns_fd_ = false;
    }
    return *this;
}

void ScopedLakehouseGpuFd::Reset(int new_fd, bool owns_fd) {
    if (fd_ >= 0) {
        LakehouseGpuReleaseFd(static_cast<int32_t>(fd_));
#if !defined(_WIN32)
        if (owns_fd_) {
            (void)::close(fd_);
        }
#endif
    }
    fd_ = new_fd;
    owns_fd_ = owns_fd;
}

int ScopedLakehouseGpuFd::ReleaseOwnership() {
    const int out = fd_;
    fd_ = -1;
    owns_fd_ = false;
    return out;
}

bool LakehouseGpuReadBatch(const TenzzaLakehouseIoReadReq *reqs, uint32_t num_reqs,
                           TenzzaStream stream, int32_t device_id,
                           IoTransportKind *transport_used_out, std::string *fail_reason) {
    if (num_reqs == 0u) {
        return true;
    }
    if (reqs == nullptr || device_id < 0) {
        return SetFail(fail_reason, "invalid arguments to LakehouseGpuReadBatch");
    }
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (uint32_t i = 0u; i < num_reqs; ++i) {
        const TenzzaLakehouseIoReadReq &r = reqs[i];
        if (r.fd < 0 || r.flags != 0u || r.d_dst_buf == nullptr || r.byte_length == 0ULL ||
            r.file_offset > max_off || r.byte_length > max_off - r.file_offset) {
            return SetFail(fail_reason,
                           "invalid TenzzaLakehouseIoReadReq at index " + std::to_string(i));
        }
    }
    const LakehouseGpuApiTable &api = GetLakehouseGpuApi();
    if (!api.HasIoApi()) {
        return SetFail(fail_reason, "lakehouse GPU I/O API unavailable in libtenzza_engine");
    }
    int32_t tier = TENZZA_IO_TRANSPORT_PREAD;
    const int32_t rc = api.io_read_batch(reqs, num_reqs, stream, &tier, device_id);
    if (rc != TENZZA_OK) {
        return SetFail(fail_reason, "tenzza_lakehouse_io_read_batch failed: " + std::to_string(rc));
    }
    if (transport_used_out != nullptr) {
        *transport_used_out = MapLakehouseTransportTier(tier);
    }
    return true;
}

bool ParquetGpuDecodePageBatch(const TenzzaParquetPageDecodeReq *pages, uint32_t num_pages,
                               const TenzzaParquetColDecodeOut &col_out, TenzzaStream stream,
                               int32_t device_id, std::string *fail_reason, int32_t *status_out) {
    if (status_out != nullptr) {
        *status_out = TENZZA_OK;
    }
    if (device_id < 0) {
        if (status_out != nullptr) {
            *status_out = TENZZA_ERR_INVALID_ARG;
        }
        return SetFail(fail_reason, "invalid negative device_id for ParquetGpuDecodePageBatch");
    }
    if (num_pages > 0u && pages == nullptr) {
        if (status_out != nullptr) {
            *status_out = TENZZA_ERR_INVALID_ARG;
        }
        return SetFail(fail_reason, "null pages array in ParquetGpuDecodePageBatch");
    }
    const LakehouseGpuApiTable &api = GetLakehouseGpuApi();
    if (!api.HasParquetDecodeApi()) {
        if (status_out != nullptr) {
            *status_out = TENZZA_ERR_UNSUPPORTED;
        }
        return SetFail(fail_reason, "tenzza_parquet_decode_page_batch unavailable in engine");
    }
    const int32_t rc =
        api.parquet_decode_page_batch(pages, num_pages, &col_out, stream, device_id);
    if (status_out != nullptr) {
        *status_out = rc;
    }
    if (rc != TENZZA_OK) {
        return SetFail(fail_reason,
                       "tenzza_parquet_decode_page_batch failed: " + std::to_string(rc));
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
