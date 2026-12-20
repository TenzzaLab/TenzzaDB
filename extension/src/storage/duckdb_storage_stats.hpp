// SPDX-License-Identifier: Apache-2.0
// Read-only diagnostic surface `tenzza_storage_stats()` (exact 9 columns, strict -std=c++11)
// and runtime pre-warm scalar function `tenzza_warmup()`.
#pragma once

#include "duckdb/main/connection.hpp"
#include <cstdint>
#include <string>

namespace duckdb {
namespace tenzza {

struct TenzzaStorageStatsState;

struct StorageStatsSnapshot {
    int64_t rg_pruned = 0;
    int64_t rg_loaded = 0;
    std::string col_layout;
    int64_t compressed_segs_loaded = 0;
    int64_t rg_scan_fallback_count = 0;
    int64_t eviction_count = 0;
    int64_t resident_bytes = 0;
    std::string storage_backend = "duckdb";
    std::string io_transport = "pread";
};

void ResetStorageStats();

void AddStorageRgPruned(int64_t delta);
void AddStorageRgLoaded(int64_t delta);
void SetStorageColLayout(int32_t col_layout_enum);
void SetStorageColLayoutName(const char *layout_name);
void AddStorageCompressedSegsLoaded(int64_t delta);
void AddStorageRgScanFallback(int64_t delta);
void SetStorageBackend(const char *backend_name);
void SetStorageIoTransport(const char *transport_name);

const char *ColLayoutToName(int32_t col_layout_enum);

StorageStatsSnapshot GetStorageStatsSnapshot();
StorageStatsSnapshot GetStorageStatsSnapshotForState(const TenzzaStorageStatsState *state);

void RegisterTenzzaStorageStatsFunction(const Connection &connection);
void RegisterTenzzaWarmupFunction(const Connection &connection);

} // namespace tenzza
} // namespace duckdb
