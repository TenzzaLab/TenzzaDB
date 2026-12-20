// SPDX-License-Identifier: Apache-2.0
// Unified fail-closed factory dispatching DuckDB LogicalGet scan operators and local file paths
// to DuckDBSegmentAdapter, ParquetDirectAdapter, or VortexDirectAdapter.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/compressed_storage_source.hpp"
#include "duckdb/common/unique_ptr.hpp"

#include <string>

namespace duckdb {

class ClientContext;
class LogicalGet;

namespace tenzza {

class StorageSourceFactory {
public:
    // Maps recognized table scan functions to their StorageBackendKind:
    //   seq_scan                  -> StorageBackendKind::DUCKDB
    //   parquet_scan/read_parquet -> StorageBackendKind::PARQUET
    //   read_vortex               -> StorageBackendKind::VORTEX
    // Defaults to StorageBackendKind::DUCKDB for unrecognized table functions;
    // call TryClassifyLogicalGet() when fail-closed classification is required.
    static StorageBackendKind ClassifyLogicalGet(const LogicalGet &get);

    // Strict fail-closed classifier for LogicalGet. Returns false and populates fail_reason
    // for unsupported table functions.
    static bool TryClassifyLogicalGet(const LogicalGet &get, StorageBackendKind &kind_out,
                                      std::string *fail_reason = nullptr);

    // Strict fail-closed classifier for a local file path:
    //   *.parquet -> StorageBackendKind::PARQUET
    //   *.vortex  -> StorageBackendKind::VORTEX
    // Rejects empty paths, remote URI schemes, glob patterns, and unknown extensions.
    static bool TryClassifyFilePath(const std::string &path, StorageBackendKind &kind_out,
                                    std::string *fail_reason = nullptr);

    // Creates a CompressedStorageSource for a DuckDB LogicalGet scan operator.
    // Fails closed (returns nullptr and sets fail_reason) on unsupported functions,
    // remote URIs, multi-file scans, virtual columns, hive partitioning, union_by_name,
    // encrypted Parquet, sampling, file filters, or writable/in-memory DuckDB tables.
    static unique_ptr<CompressedStorageSource> CreateForLogicalGet(
        ClientContext &ctx, const LogicalGet &get, std::string *fail_reason = nullptr);

    // Creates a CompressedStorageSource directly from a local .parquet or .vortex file path.
    // Fails closed on remote URLs, glob patterns, unknown extensions, or invalid files.
    static unique_ptr<CompressedStorageSource> CreateFromFilePath(
        ClientContext &ctx, const std::string &path, std::string *fail_reason = nullptr);
};

} // namespace tenzza
} // namespace duckdb
