// SPDX-License-Identifier: Apache-2.0
// Executor-side zero-bounce GPU-resident direct storage scan bridge.
// Storage-owned adapters, telemetry, ZoneMap/Bloom pruning, and direct external scan live in
// `storage/direct_storage_scan.hpp` ([OWNER:STORAGE_IO]); this header forwards them and declares
// the GPU-resident DeviceTable scan entry point (strict -std=c++11).
#pragma once

#include "storage/direct_storage_scan.hpp"

#include <string>

namespace duckdb {
namespace tenzza {

struct DeviceTable;
struct ExecRuntimeState;

// End-to-end zero-bounce GPU-resident scan for local Parquet & delete-free local Iceberg:
// Disk -> VRAM (tenzza_lakehouse_io_read_batch) -> GPU D2D Decompress -> GPU Inner Decode
// (tenzza_parquet_decode_page_batch) -> DeviceTable (including VARCHAR_DICT_TRANSIENT &
// Filter-First two-phase RG skipping). Returns false cleanly to fall back to
// ScanDirectExternalStorage + UploadCollectionToTable for non-GPU-native encodings/backends.
bool ScanDirectExternalStorageToDeviceTable(ExecRuntimeState &state, const ExecNode &scan_node,
                                            DeviceTable &out_table,
                                            DirectStorageScanTelemetry *telemetry_out = nullptr,
                                            std::string *fail_reason = nullptr);

} // namespace tenzza
} // namespace duckdb
