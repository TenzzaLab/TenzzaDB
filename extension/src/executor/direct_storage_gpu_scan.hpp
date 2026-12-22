// SPDX-License-Identifier: Apache-2.0
// Direct Parquet / Vortex / Iceberg GPU-assisted & zero-bounce GPU-resident scan bridge
// wiring StorageSourceFactory, ZoneMap/Bloom/PageIndex pruning, lakehouse direct GPU I/O,
// gpu_codec.hip (tenzza_codec_decompress_batch), and parquet_gpu_decode.hip into live SQL
// execution (strict -std=c++11).
#pragma once

#include "storage/compressed_storage_source.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace duckdb {

class ClientContext;

namespace tenzza {

struct DeviceTable;
struct ExecNode;
struct ExecRuntimeState;
class ParquetDirectAdapter;
class ParquetMultiFileAdapter;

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
    bool used_gpu_resident_decode;

    DirectStorageScanTelemetry()
        : backend(StorageBackendKind::DUCKDB),
          transport(IoTransportKind::PREAD),
          rg_pruned(0),
          rg_loaded(0),
          compressed_segs_loaded(0),
          gpu_decompressed_pages(0),
          rows_emitted(0),
          used_gpu_codec(false),
          used_gpu_resident_decode(false) {}
};

// Concrete opened direct storage adapter bundle (zero duplicate file opens).
struct OpenedDirectStorageSource {
    StorageBackendKind backend;
    std::shared_ptr<ParquetDirectAdapter> parquet_single;
    std::shared_ptr<ParquetMultiFileAdapter> parquet_multi;
    unique_ptr<CompressedStorageSource> owned_source;
    CompressedStorageSource *source;
    int64_t manifest_files_pruned;

    OpenedDirectStorageSource()
        : backend(StorageBackendKind::DUCKDB), source(nullptr), manifest_files_pruned(0) {}
};

// Returns true iff `get` is a supported local Parquet, Vortex, or Iceberg scan function
// (`parquet_scan`, `read_parquet`, `read_vortex`, `vortex_scan`, `read_iceberg`, `iceberg_scan`).
bool IsDirectExternalStorageGet(const LogicalGet &get);

// Clones the minimal scan descriptor from a LogicalGet so execution can run after
// the LogicalOperator tree is released by DuckDB.
bool CaptureDirectStorageScanSpec(const LogicalGet &get, DirectStorageScanSpec &out,
                                  std::string &fail_reason);

// Probes whether the external Parquet/Vortex/Iceberg source is directly openable by
// StorageSourceFactory (fail-closed on remote FS, encrypted Parquet, Iceberg deletes, nested types).
bool CanOpenDirectExternalStorage(ClientContext &context, const LogicalGet &get,
                                  StorageBackendKind &backend_out, std::string &fail_reason);

// Opens the concrete direct storage adapter (ParquetDirectAdapter, ParquetMultiFileAdapter,
// local Iceberg ParquetMultiFileAdapter, or VortexDirectAdapter) once with fail-closed validation.
bool OpenDirectStorageAdapters(ClientContext &context, const DirectStorageScanSpec &spec,
                               OpenedDirectStorageSource &out, std::string &fail_reason);

// Sound metadata-only ZoneMap evaluation: returns true = KEEP block, false = PRUNE block.
bool EvalDirectTableFilterOnBlockStats(const TableFilter &tf, const StorageBlockStats &st,
                                       const LogicalType &col_type);

// Sound Split-Block Bloom / Hive / All-Null equality check over Parquet/Iceberg block:
// returns true = KEEP block, false = PRUNE block.
bool EvalDirectParquetBloomOnTableFilter(const OpenedDirectStorageSource &opened, uint32_t blk,
                                         uint32_t phys_col, const TableFilter &tf,
                                         const LogicalType &col_type);

// Extracts sound column-level TableFilters from a parent FILTER node's expressions and merges
// them into `scan_node.direct_storage.table_filters` for ZoneMap/Bloom/Filter-First pruning
// (particularly for table functions without filter_pushdown such as read_vortex / read_iceberg).
void PushFilterExpressionsToDirectStorageScan(ExecNode &scan_node,
                                              const vector<unique_ptr<Expression>> &expressions);

// End-to-end zero-bounce GPU-resident scan for local Parquet & delete-free local Iceberg:
// Disk -> VRAM (tenzza_lakehouse_io_read_batch) -> GPU D2D Decompress -> GPU Inner Decode
// (tenzza_parquet_decode_page_batch) -> DeviceTable (including VARCHAR_DICT_TRANSIENT &
// Filter-First two-phase RG skipping). Returns false cleanly to fall back to
// ScanDirectExternalStorage + UploadCollectionToTable for non-GPU-native encodings/backends.
bool ScanDirectExternalStorageToDeviceTable(ExecRuntimeState &state, const ExecNode &scan_node,
                                            DeviceTable &out_table,
                                            DirectStorageScanTelemetry *telemetry_out = nullptr,
                                            std::string *fail_reason = nullptr);

// Scans a Parquet, Iceberg, or Vortex table directly through StorageSourceFactory + ZoneMap/Bloom
// pruning + gpu_codec.hip (`tenzza_codec_decompress_batch`) into `out_collection`, recording live
// storage metrics into ScopedStorageStatsContext.
bool ScanDirectExternalStorage(ClientContext &context, const DirectStorageScanSpec &spec,
                               ColumnDataCollection &out_collection,
                               DirectStorageScanTelemetry &telemetry_out,
                               std::string &fail_reason);

} // namespace tenzza
} // namespace duckdb
