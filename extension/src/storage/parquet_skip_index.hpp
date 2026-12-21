// SPDX-License-Identifier: Apache-2.0
// Lazy-loaded, cached Parquet Split-Block Bloom Filter and Page Index (ColumnIndex / OffsetIndex)
// skipping & selective page pinning.
// Strict -std=c++11; uses DuckDB's in-tree Parquet Thrift headers/symbols with zero patches.
#pragma once

#include "storage/compressed_storage_source.hpp"
#include "storage/parquet_direct_adapter.hpp"
#include "duckdb/common/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {

class TableFilter;
class Value;

namespace tenzza {

struct ParquetCachedBloomFilter;
struct ParquetCachedPageIndex;

// Half-open [row_start, row_end) row interval relative to the start of a Parquet RowGroup.
struct ParquetRowRange {
    uint64_t row_start;
    uint64_t row_end;

    ParquetRowRange() : row_start(0ULL), row_end(0ULL) {}
    ParquetRowRange(uint64_t s, uint64_t e) : row_start(s), row_end(e) {}
};

struct ParquetPagePruneResult {
    bool used_page_index;
    uint32_t total_pages;
    uint32_t surviving_pages;
    std::vector<uint32_t> surviving_page_indices;
    std::vector<ParquetRowRange> surviving_row_ranges;

    ParquetPagePruneResult()
        : used_page_index(false), total_pages(0u), surviving_pages(0u) {}
};

// Lazy-loads (and caches in ParquetCachedMetadata) the Split-Block Bloom Filter for (rg_idx, col_idx).
// Fails open (present == false) when absent, compressed, or non-BLOCK/non-XXHASH.
std::shared_ptr<const ParquetCachedBloomFilter> LoadParquetBloomFilter(
    const ParquetDirectAdapter &adapter, uint32_t rg_idx, uint32_t col_idx);

// Batch-prefetches uncached Split-Block Bloom Filters using coalesced AsyncIoTransport reads.
void PrefetchParquetBloomFilters(
    const ParquetDirectAdapter &adapter,
    const std::vector<std::pair<uint32_t, uint32_t> > &rg_col_pairs);

// Sound Bloom equality probe: returns false ONLY when a valid Parquet Split-Block XXH64 Bloom
// filter definitively proves `val` is absent from (rg_idx, col_idx); returns true (fail-open)
// whenever the value may exist or when no compatible bloom filter is present.
bool ParquetBloomMayContainValue(const ParquetDirectAdapter &adapter, uint32_t rg_idx,
                                 uint32_t col_idx, const Value &val,
                                 const LogicalType &col_type);

// Lazy-loads (and caches in ParquetCachedMetadata) ColumnIndex and OffsetIndex for (rg_idx, col_idx).
std::shared_ptr<const ParquetCachedPageIndex> LoadParquetPageIndex(
    const ParquetDirectAdapter &adapter, uint32_t rg_idx, uint32_t col_idx);

// Batch-prefetches uncached Page Index (ColumnIndex + OffsetIndex) entries in a single ReadBatch.
void PrefetchParquetPageIndices(
    const ParquetDirectAdapter &adapter,
    const std::vector<std::pair<uint32_t, uint32_t> > &rg_col_pairs);

// Evaluates a DuckDB TableFilter against the Parquet ColumnIndex + OffsetIndex of (rg_idx, col_idx).
// When ColumnIndex or OffsetIndex is absent, sets `out.used_page_index = false` and populates
// a single full-RowGroup range [0, rg.num_rows) (fail-open).
bool PrunePagesForRowGroup(const ParquetDirectAdapter &adapter, uint32_t rg_idx, uint32_t col_idx,
                           const TableFilter &filter, const LogicalType &col_type,
                           ParquetPagePruneResult &out, std::string *fail_reason = nullptr);

// Intersects two sorted, non-overlapping RowGroup-relative row range lists.
std::vector<ParquetRowRange> IntersectParquetRowRanges(
    const std::vector<ParquetRowRange> &lhs, const std::vector<ParquetRowRange> &rhs);

// Pins ONLY the dictionary page (if present) + data pages overlapping `required_row_ranges` via
// OffsetIndex and a single coalesced ReadBatch. Falls back to full PinCompressedSegment when
// OffsetIndex is absent or when > 60% of pages survive.
bool PinParquetSelectedPages(const ParquetDirectAdapter &adapter, uint32_t rg_idx, uint32_t col_idx,
                             const std::vector<ParquetRowRange> &required_row_ranges,
                             std::vector<StorageChunkView> &out_chunks,
                             bool *used_selective_io_out = nullptr,
                             std::string *fail_reason = nullptr);

} // namespace tenzza
} // namespace duckdb
