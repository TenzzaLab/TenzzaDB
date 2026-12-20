// SPDX-License-Identifier: Apache-2.0
// Read-only DuckDB 1.3.0 compressed storage adapter implementing CompressedStorageSource.
// Preserves Run 2's zero-copy DirectReadOnlyFileView POSIX mmap fast path with automatic
// fail-closed fallback to BufferManager::Pin.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/compressed_storage_source.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duckdb {

class ClientContext;
class DuckTableEntry;

namespace tenzza {

class DuckDBSegmentAdapter : public CompressedStorageSource {
public:
    static std::shared_ptr<DuckDBSegmentAdapter> Create(
        ClientContext &ctx, DuckTableEntry &dt, std::string *fail_reason = nullptr);

    ~DuckDBSegmentAdapter() override;

    StorageBackendKind BackendKind() const override { return StorageBackendKind::DUCKDB; }
    IoTransportKind TransportKind() const override { return IoTransportKind::PREAD; }
    uint64_t GetTableIdentityHash() const override { return table_identity_hash_; }
    uint64_t GetTotalRowCount() const override { return total_row_count_; }
    uint32_t GetColumnCount() const override { return col_count_; }
    uint32_t GetBlockCount() const override { return block_count_; }

    // Metadata-only RowGroup statistics probe (performs zero data block pins).
    bool GetBlockStats(uint32_t rg_idx, uint32_t col_idx,
                       StorageBlockStats &out) const override;

    // Pins persistent segments in RowGroup `rg_idx`, column `col_idx` via DirectReadOnlyFileView
    // (or BufferManager::Pin fallback), normalizing Constant / RLE / BitPacking / LocalDict /
    // FSST / Uncompressed into StorageChunkView. Fails closed on ALP, ALPRD, ROARING validity,
    // >4 KB overflow VARCHAR, or transient segments.
    bool PinCompressedSegment(uint32_t rg_idx, uint32_t col_idx,
                              std::vector<StorageChunkView> &out_chunks,
                              std::string *fail_reason = nullptr) const override;

    bool SupportsDirectGpuCompressed() const override;

    // Returns true iff zero-copy POSIX mmap DirectReadOnlyFileView is active for this database.
    bool HasDirectFileView() const;

    // Returns true iff `chunk` was served via DirectReadOnlyFileView with zero BufferManager pins.
    static bool WasServedByDirectFileView(const StorageChunkView &chunk);

private:
    struct Impl;

    DuckDBSegmentAdapter();
    DuckDBSegmentAdapter(const DuckDBSegmentAdapter &) = delete;
    DuckDBSegmentAdapter &operator=(const DuckDBSegmentAdapter &) = delete;

    uint64_t table_identity_hash_;
    uint64_t total_row_count_;
    uint32_t col_count_;
    uint32_t block_count_;
    std::unique_ptr<Impl> impl_;
};

} // namespace tenzza
} // namespace duckdb
