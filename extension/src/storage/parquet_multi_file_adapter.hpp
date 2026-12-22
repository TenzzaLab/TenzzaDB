// SPDX-License-Identifier: Apache-2.0
// Multi-file local Parquet compressed storage adapter supporting:
//   - Unified virtual block space 0..sum(file_blocks)-1 across local Parquet files
//   - Local hive_partitioning (exposing path-derived key=val/ columns as CONSTANT chunks + exact ZoneMaps)
//   - Local union_by_name (mapping logical column names to per-file physical indices and synthesizing
//     ALL_NULL constant blocks for missing columns)
//   - Local Iceberg manifest-pruned Parquet backing via StorageBackendKind::ICEBERG
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/compressed_storage_source.hpp"
#include "storage/parquet_direct_adapter.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/value.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {

struct MultiFileBindData;

namespace tenzza {

// Extracts Hive partition `key=val` pairs from directory components of `file_path`
// (excluding the leaf filename). Handles URL-escaped `%XX` sequences.
std::map<std::string, std::string> ParseHivePartitionsFromLocalPath(const std::string &file_path);

enum class MultiFileColumnSourceKind : uint8_t {
    PHYSICAL = 0,
    HIVE_CONSTANT = 1,
    SYNTHETIC_ALL_NULL = 2,
};

struct MultiFileColumnMapping {
    MultiFileColumnSourceKind kind;
    uint32_t phys_col_idx;
    Value hive_value;

    MultiFileColumnMapping()
        : kind(MultiFileColumnSourceKind::SYNTHETIC_ALL_NULL), phys_col_idx(0u) {}
};

class ParquetMultiFileAdapter : public CompressedStorageSource {
public:
    // Opens one or more local Parquet files with explicit logical schema and options.
    // Fails closed on remote URIs, encrypted Parquet, INT96, nested columns, unsupported codecs,
    // or missing columns when `union_by_name == false`.
    static std::shared_ptr<ParquetMultiFileAdapter> OpenWithSchema(
        const std::vector<std::string> &local_file_paths,
        const std::vector<std::string> &logical_names,
        const std::vector<LogicalType> &logical_types,
        const std::vector<bool> &is_hive_column,
        bool hive_partitioning,
        bool union_by_name,
        const std::vector<idx_t> &projected_col_ids = std::vector<idx_t>(),
        std::shared_ptr<AsyncIoTransport> transport = std::shared_ptr<AsyncIoTransport>(),
        StorageBackendKind backend_kind = StorageBackendKind::PARQUET,
        std::string *fail_reason = nullptr);

    // Convenience opener directly from DuckDB's MultiFileBindData (used by StorageSourceFactory).
    static std::shared_ptr<ParquetMultiFileAdapter> OpenFromMultiFileBindData(
        const MultiFileBindData &bind_data,
        const std::vector<std::string> &local_file_paths,
        const std::vector<idx_t> &projected_col_ids,
        std::shared_ptr<AsyncIoTransport> transport = std::shared_ptr<AsyncIoTransport>(),
        std::string *fail_reason = nullptr);

    // Programmatic opener inferring unified logical schema across files (with optional
    // hive_partitioning and union_by_name).
    static std::shared_ptr<ParquetMultiFileAdapter> OpenFiles(
        const std::vector<std::string> &local_file_paths,
        bool hive_partitioning = false,
        bool union_by_name = false,
        std::shared_ptr<AsyncIoTransport> transport = std::shared_ptr<AsyncIoTransport>(),
        std::string *fail_reason = nullptr);

    ~ParquetMultiFileAdapter() override;

    StorageBackendKind BackendKind() const override { return backend_kind_; }
    IoTransportKind TransportKind() const override;
    uint64_t GetTableIdentityHash() const override { return table_identity_hash_; }
    uint64_t GetTotalRowCount() const override { return total_row_count_; }
    uint32_t GetColumnCount() const override {
        return static_cast<uint32_t>(logical_names_.size());
    }
    uint32_t GetBlockCount() const override { return static_cast<uint32_t>(blocks_.size()); }

    bool GetBlockStats(uint32_t block_idx, uint32_t col_idx,
                       StorageBlockStats &out) const override;

    bool GetColumnBlockCodec(uint32_t block_idx, uint32_t col_idx,
                             TenzzaBlockCodecKind &codec_out,
                             std::string *fail_reason = nullptr) const override;

    bool PinCompressedSegment(uint32_t block_idx, uint32_t col_idx,
                              std::vector<StorageChunkView> &out_chunks,
                              std::string *fail_reason = nullptr) const override;

    bool PinCompressedSegmentsBatch(
        const std::vector<std::pair<uint32_t, uint32_t> > &block_col_pairs,
        std::vector<std::vector<StorageChunkView> > &out_per_pair,
        std::string *fail_reason = nullptr) const override;

    // Bloom / Hive / All-Null equality skip check over global (block_idx, logical_col_idx).
    bool MayContainEqualityValue(uint32_t block_idx, uint32_t col_idx,
                                 const Value &val, const LogicalType &col_type) const;

    // Accessors for downstream direct GPU scanners and diagnostics.
    size_t GetFileCount() const { return files_.size(); }
    std::shared_ptr<ParquetDirectAdapter> GetFileAdapter(size_t file_idx) const;
    bool ResolveBlockToFileRowGroup(uint32_t block_idx, size_t &file_idx_out,
                                    uint32_t &local_rg_out) const;
    bool GetBlockFileRowOrigin(uint32_t block_idx, size_t &file_idx_out,
                               uint64_t &local_row_start_out) const;
    bool GetColumnMapping(size_t file_idx, uint32_t logical_col_idx,
                          MultiFileColumnMapping &out) const;
    const std::vector<std::string> &LogicalColumnNames() const { return logical_names_; }
    const std::vector<LogicalType> &LogicalColumnTypes() const { return logical_types_; }

private:
    struct VirtualBlock {
        size_t file_idx;
        uint32_t local_rg_idx;
        uint64_t global_row_start;
        uint64_t local_row_start;
        uint32_t row_count;

        VirtualBlock()
            : file_idx(0u),
              local_rg_idx(0u),
              global_row_start(0ULL),
              local_row_start(0ULL),
              row_count(0u) {}
    };

    ParquetMultiFileAdapter();
    ParquetMultiFileAdapter(const ParquetMultiFileAdapter &) = delete;
    ParquetMultiFileAdapter &operator=(const ParquetMultiFileAdapter &) = delete;

    void BuildSyntheticChunk(const VirtualBlock &blk, uint32_t logical_col,
                             const MultiFileColumnMapping &mapping,
                             StorageChunkView &out_chunk) const;

    StorageBackendKind backend_kind_;
    uint64_t table_identity_hash_;
    uint64_t total_row_count_;
    std::vector<std::string> logical_names_;
    std::vector<LogicalType> logical_types_;
    std::vector<std::shared_ptr<ParquetDirectAdapter> > files_;
    std::vector<std::vector<MultiFileColumnMapping> > file_col_maps_;
    std::vector<VirtualBlock> blocks_;
};

} // namespace tenzza
} // namespace duckdb
