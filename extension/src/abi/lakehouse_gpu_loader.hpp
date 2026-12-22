// SPDX-License-Identifier: Apache-2.0
// Lazy runtime dlsym loader & C++11 RAII wrappers for open lakehouse direct GPU I/O
// (GDS -> io_uring -> pread) and GPU-native Parquet inner page decoding in libtenzza_engine.
// Strict -std=c++11; ZERO libcufile link dependency; ZERO vendor GPU headers.
#pragma once

#include "storage/compressed_storage_source.hpp"
#include "tenzza_storage_api.h"

#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

typedef int32_t (*TenzzaLakehouseIoProbeTransportFn)(int32_t);
typedef int32_t (*TenzzaLakehouseIoReadBatchFn)(const TenzzaLakehouseIoReadReq *, uint32_t,
                                                TenzzaStream, int32_t *, int32_t);
typedef void (*TenzzaLakehouseIoReleaseFdFn)(int32_t);
typedef int32_t (*TenzzaParquetDecodePageBatchFn)(const TenzzaParquetPageDecodeReq *, uint32_t,
                                                  const TenzzaParquetColDecodeOut *, TenzzaStream,
                                                  int32_t);

struct LakehouseGpuApiTable {
    bool library_loaded;
    uint32_t abi_version;
    std::string library_path;

    TenzzaLakehouseIoProbeTransportFn io_probe_transport;
    TenzzaLakehouseIoReadBatchFn io_read_batch;
    TenzzaLakehouseIoReleaseFdFn io_release_fd;
    TenzzaParquetDecodePageBatchFn parquet_decode_page_batch;

    LakehouseGpuApiTable()
        : library_loaded(false),
          abi_version(0u),
          io_probe_transport(nullptr),
          io_read_batch(nullptr),
          io_release_fd(nullptr),
          parquet_decode_page_batch(nullptr) {}

    bool HasIoApi() const {
        return library_loaded && io_probe_transport != nullptr && io_read_batch != nullptr;
    }

    bool HasParquetDecodeApi() const {
        return library_loaded && parquet_decode_page_batch != nullptr;
    }

    bool HasAll() const { return HasIoApi() && HasParquetDecodeApi(); }
};

// Lock-free atomic check: true iff libtenzza_engine was already loaded via this loader.
// NEVER triggers dlopen.
bool IsLakehouseGpuEngineLoadedNow();

// Lazily resolves lakehouse GPU I/O & Parquet decode symbols from libtenzza_engine.{so,dylib}.
const LakehouseGpuApiTable &GetLakehouseGpuApi();

// Resets and re-probes the lazy dlsym cache (for unit tests).
void ReloadLakehouseGpuApiForTesting();

// Maps C ABI TenzzaLakehouseIoTransport integer to extension IoTransportKind.
IoTransportKind MapLakehouseTransportTier(int32_t tier);

// Probes active lakehouse GPU storage transport (gds / io_uring / pread) for `device_id`.
bool LakehouseGpuProbeTransport(int32_t device_id, IoTransportKind &transport_out,
                                std::string *fail_reason = nullptr);

// Releases cached GDS cuFileHandle_t state associated with a POSIX fd before close(fd).
void LakehouseGpuReleaseFd(int32_t fd);

// RAII scope guard releasing GDS handle cache entries for a POSIX fd (and optionally closing it).
class ScopedLakehouseGpuFd {
public:
    ScopedLakehouseGpuFd();
    ScopedLakehouseGpuFd(int fd, bool owns_fd);
    ~ScopedLakehouseGpuFd();

    ScopedLakehouseGpuFd(ScopedLakehouseGpuFd &&other) noexcept;
    ScopedLakehouseGpuFd &operator=(ScopedLakehouseGpuFd &&other) noexcept;

    ScopedLakehouseGpuFd(const ScopedLakehouseGpuFd &) = delete;
    ScopedLakehouseGpuFd &operator=(const ScopedLakehouseGpuFd &) = delete;

    int Get() const { return fd_; }
    bool Valid() const { return fd_ >= 0; }
    void Reset(int new_fd = -1, bool owns_fd = false);
    int ReleaseOwnership();

private:
    int fd_;
    bool owns_fd_;
};

// Executes a direct storage-to-GPU batch read via tenzza_lakehouse_io_read_batch.
bool LakehouseGpuReadBatch(const TenzzaLakehouseIoReadReq *reqs, uint32_t num_reqs,
                           TenzzaStream stream, int32_t device_id,
                           IoTransportKind *transport_used_out = nullptr,
                           std::string *fail_reason = nullptr);

// Decodes a batch of uncompressed VRAM Parquet pages for one column directly into GPU buffers.
bool ParquetGpuDecodePageBatch(const TenzzaParquetPageDecodeReq *pages, uint32_t num_pages,
                               const TenzzaParquetColDecodeOut &col_out, TenzzaStream stream,
                               int32_t device_id, std::string *fail_reason = nullptr,
                               int32_t *status_out = nullptr);

} // namespace tenzza
} // namespace duckdb
