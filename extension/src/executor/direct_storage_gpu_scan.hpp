// SPDX-License-Identifier: Apache-2.0
// Direct Parquet / Vortex / Iceberg GPU-assisted & zero-bounce GPU-resident scan bridge
// wiring StorageSourceFactory, ZoneMap/Bloom/PageIndex pruning, lakehouse direct GPU I/O,
// gpu_codec.hip (tenzza_codec_decompress_batch), and parquet_gpu_decode.hip into live SQL
// execution (strict -std=c++11).
#pragma once

#include "plan/exec_ir.hpp"
#include "storage/compressed_storage_source.hpp"
#include "storage/direct_storage_plan_capture.hpp"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace duckdb {

class ClientContext;

namespace tenzza {

struct DeviceTable;
struct ExecRuntimeState;
class ParquetDirectAdapter;
class ParquetMultiFileAdapter;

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
