// SPDX-License-Identifier: Apache-2.0
// Read-only diagnostic surface `tqex_storage_stats()` (7 columns, strict -std=c++11).
// Leaves the existing 72-column `tqex_hook_status()` schema completely untouched.
#pragma once

#include "duckdb/main/connection.hpp"
#include <cstdint>
#include <string>

namespace duckdb {
namespace tqex {

struct StorageStatsSnapshot {
    int64_t rg_pruned = 0;
    int64_t rg_loaded = 0;
    std::string col_layout;
    int64_t compressed_segs_loaded = 0;
    int64_t rg_scan_fallback_count = 0;
    int64_t eviction_count = 0;
    int64_t resident_bytes = 0;
};

// Resets per-query counters (rg_pruned, rg_loaded, col_layout, compressed_segs_loaded,
// rg_scan_fallback_count). Process-wide GPU eviction_count & resident_bytes are read live.
void ResetStorageStats();

void AddStorageRgPruned(int64_t delta);
void AddStorageRgLoaded(int64_t delta);
void SetStorageColLayout(int32_t col_layout_enum);
void SetStorageColLayoutName(const char *layout_name);
void AddStorageCompressedSegsLoaded(int64_t delta);
void AddStorageRgScanFallback(int64_t delta);

const char *ColLayoutToName(int32_t col_layout_enum);

StorageStatsSnapshot GetStorageStatsSnapshot();

void RegisterTqexStorageStatsFunction(const Connection &connection);

} // namespace tqex
} // namespace duckdb
