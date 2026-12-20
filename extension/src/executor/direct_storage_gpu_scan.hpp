// SPDX-License-Identifier: Apache-2.0
// Direct Parquet / Vortex GPU-assisted scan bridge wiring StorageSourceFactory,
// ZoneMap row-group pruning, and gpu_codec.hip (tenzza_codec_decompress_batch)
// into live SQL execution without touching libtenzza_engine.so (strict -std=c++11).
#pragma once

#include "storage/compressed_storage_source.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstdint>
#include <string>

namespace duckdb {

class ClientContext;

namespace tenzza {

struct DirectStorageScanSpec {
    string function_name;
    unique_ptr<FunctionData> bind_data;
    vector<ColumnIndex> column_ids;
    vector<idx_t> projection_ids;
    vector<LogicalType> returned_types;
    vector<LogicalType> output_types;
    vector<string> names;
    unique_ptr<TableFilterSet> table_filters;
    StorageBackendKind expected_backend;

    DirectStorageScanSpec() : expected_backend(StorageBackendKind::DUCKDB) {}
};

struct DirectStorageScanTelemetry {
    StorageBackendKind backend;
    IoTransportKind transport;
    uint64_t rg_pruned;
    uint64_t rg_loaded;
    uint64_t compressed_segs_loaded;
    uint64_t gpu_decompressed_pages;
    uint64_t rows_emitted;
    bool used_gpu_codec;

    DirectStorageScanTelemetry()
        : backend(StorageBackendKind::DUCKDB),
          transport(IoTransportKind::PREAD),
          rg_pruned(0),
          rg_loaded(0),
          compressed_segs_loaded(0),
          gpu_decompressed_pages(0),
          rows_emitted(0),
          used_gpu_codec(false) {}
};

// Returns true iff `get` is a supported local Parquet or Vortex scan function
// (`parquet_scan`, `read_parquet`, `read_vortex`, `vortex_scan`).
bool IsDirectExternalStorageGet(const LogicalGet &get);

// Clones the minimal scan descriptor from a LogicalGet so execution can run after
// the LogicalOperator tree is released by DuckDB.
bool CaptureDirectStorageScanSpec(const LogicalGet &get, DirectStorageScanSpec &out,
                                  std::string &fail_reason);

// Probes whether the external Parquet/Vortex source is directly openable by
// StorageSourceFactory (fail-closed on remote FS, encrypted Parquet, nested types, etc.).
bool CanOpenDirectExternalStorage(ClientContext &context, const LogicalGet &get,
                                  StorageBackendKind &backend_out, std::string &fail_reason);

// Scans a Parquet or Vortex table directly through StorageSourceFactory + ZoneMap pruning +
// gpu_codec.hip (`tenzza_codec_decompress_batch`) into `out_collection`, recording live
// storage metrics into ScopedStorageStatsContext.
bool ScanDirectExternalStorage(ClientContext &context, const DirectStorageScanSpec &spec,
                               ColumnDataCollection &out_collection,
                               DirectStorageScanTelemetry &telemetry_out,
                               std::string &fail_reason);

} // namespace tenzza
} // namespace duckdb
