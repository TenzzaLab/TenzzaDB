// SPDX-License-Identifier: Apache-2.0
// Lakehouse storage I/O helpers (GPU direct batch read + zero-bounce host AsyncIoTransport VFS)
// and Iceberg local Parquet plan resolution for StorageSourceFactory.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "tenzza_storage_api.h"
#include "duckdb/common/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {
class Connection;
struct FunctionData;
namespace tenzza {

// GPU-destination direct batch read (strictly for VRAM device buffers via tenzza_lakehouse_io_read_batch).
const char *ReadStorageRangesToGpu(const TenzzaLakehouseIoReadReq *ranges, uint32_t count,
                                   TenzzaStream stream = nullptr, int32_t device_id = 0);

void RegisterLakehouseFileSystem(const Connection &con);

struct LakehouseFileState;

class LakehouseParquetFile {
public:
    explicit LakehouseParquetFile(const std::string &path);
    ~LakehouseParquetFile();
    LakehouseParquetFile(const LakehouseParquetFile &) = delete;
    LakehouseParquetFile &operator=(const LakehouseParquetFile &) = delete;

    std::string Path() const;
    const char *Transport() const;

private:
    std::string token;
    std::shared_ptr<LakehouseFileState> state;
};

struct IcebergResolvedLocalPlan {
    std::vector<std::string> data_file_paths;
    std::vector<std::string> column_names;
    std::vector<LogicalType> column_types;
    bool has_deletes;
    int64_t files_pruned;

    IcebergResolvedLocalPlan() : has_deletes(false), files_pruned(0) {}
};

// Resolves a bound read_iceberg() TableFunctionData into its manifest-pruned local Parquet data
// files for native StorageSourceFactory / ParquetMultiFileAdapter dispatch.
bool TryResolveIcebergLocalParquetFiles(const FunctionData *bind_data,
                                        IcebergResolvedLocalPlan &out,
                                        std::string *fail_reason = nullptr);

} // namespace tenzza
} // namespace duckdb
