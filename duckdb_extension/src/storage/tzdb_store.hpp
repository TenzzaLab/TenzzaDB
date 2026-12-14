// SPDX-License-Identifier: Apache-2.0
// Durable `.tzdb` v1 columnar storage container, fast O_DIRECT / io_uring / multi-thread
// column chunk reader, point-row fetcher, companion-file registry, and GPU-accelerated
// streaming parallel writer & atomic append.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/compressed_storage_source.hpp"
#include "tqex_gpu_tzdb_c_api.h"
#include "tqex_tzdb_format.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/parser/column_list.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <list>
#include <unordered_map>
#include <vector>

namespace duckdb {

class ClientContext;
class DuckTableEntry;

namespace tqex {

// ============================================================================
// Type, Codec & Formatting Helpers
// ============================================================================

bool LogicalTypeToTzdbSchema(const std::string &col_name, const LogicalType &lt,
                             TzdbColSchema &out, std::string &err);
LogicalType TzdbSchemaToLogicalType(const TzdbColSchema &schema);
const char *TzdbLogicalTypeName(uint8_t logical_type);
std::string TzdbSchemaLogicalTypeString(const TzdbColSchema &schema);
const char *TzdbInnerCodecName(uint8_t inner_codec);
const char *TzdbOuterCodecName(uint8_t outer_codec);
bool ParseTzdbOuterCodecPref(const std::string &spec, uint32_t &out_pref, std::string &err);
const char *TzdbOuterCodecPrefName(uint32_t outer_codec_pref);
bool IsTzdbFixedSigned(uint8_t logical_type);
bool IsTzdbFixedFloating(uint8_t logical_type);

// CPU chunk decoders (preferring libtqex_rocm_fast.so symbols via NativeAggregateBackend::TzdbCodecAPI(),
// with built-in zero-dependency fallback when the shared library is not loaded).
bool DecompressTzdbOuterCpu(uint8_t outer_codec, const uint8_t *src, uint32_t src_bytes,
                            uint8_t *dst, uint32_t expected_uncompressed_bytes, std::string &err);

bool DecodeTzdbFixedChunkCpu(const TzdbChunkDesc &chunk, const TzdbColSchema &schema,
                             const uint8_t *src_bytes, void *dst_values, uint64_t *dst_valid_bits,
                             std::string &err);

bool DecodeTzdbVarcharChunkCpu(const TzdbChunkDesc &chunk, const uint8_t *src_bytes,
                               std::vector<uint32_t> &dst_offsets,
                               std::vector<uint8_t> &dst_bytes,
                               std::vector<uint64_t> &dst_valid_bits, std::string &err);

void WriteTzdbFixedSliceToVector(const TzdbColSchema &schema, const uint8_t *values,
                                 const uint64_t *valid_bits, uint32_t src_offset, idx_t count,
                                 Vector &vec);

void WriteTzdbVarcharSliceToVector(const uint32_t *offsets, const uint8_t *bytes,
                                   const uint64_t *valid_bits, uint32_t src_offset, idx_t count,
                                   Vector &vec);

// ============================================================================
// TzdbTableHandle: Immutable Thread-Safe Handle to an Opened `.tzdb` File
// ============================================================================

class TzdbTableHandle {
public:
    ~TzdbTableHandle();

    TzdbTableHandle(const TzdbTableHandle &) = delete;
    TzdbTableHandle &operator=(const TzdbTableHandle &) = delete;

    // Cold open performing ONLY 2 pread() calls (4 KiB superblock + compact footer) and
    // zero table data reads.
    static std::shared_ptr<TzdbTableHandle> Open(const std::string &path, std::string &err);

    const std::string &path() const { return path_; }
    uint32_t num_cols() const { return sb_.num_cols; }
    uint32_t num_stripes() const { return sb_.num_stripes; }
    uint32_t rg_count() const { return total_rgs_; }
    uint64_t total_rows() const { return sb_.total_rows; }
    uint64_t file_size() const { return file_size_; }
    uint64_t table_hash() const { return table_hash_; }

    const TzdbSuperblock &superblock() const { return sb_; }
    const std::vector<TzdbColSchema> &col_schemas() const { return col_schemas_; }
    const TzdbColSchema &col_schema(uint32_t col_idx) const { return col_schemas_[col_idx]; }
    const std::vector<LogicalType> &duckdb_types() const { return duckdb_types_; }
    const std::vector<std::string> &col_names() const { return col_names_; }
    const std::vector<TzdbStripeDesc> &stripes() const { return stripes_; }

    const TzdbChunkDesc &chunk(uint32_t col_idx, uint32_t rg_idx) const {
        return chunks_by_col_rg_[static_cast<size_t>(col_idx) * static_cast<size_t>(total_rgs_) +
                                 static_cast<size_t>(rg_idx)];
    }

    bool has_agg_stats() const { return !agg_stats_by_col_rg_.empty(); }
    const TzdbRgAggStats &agg_stats(uint32_t col_idx, uint32_t rg_idx) const {
        return agg_stats_by_col_rg_[static_cast<size_t>(col_idx) * static_cast<size_t>(total_rgs_) +
                                    static_cast<size_t>(rg_idx)];
    }
    bool ColumnHasRefChunks(uint32_t col_idx) const {
        return col_idx < col_has_ref_chunks_.size() && col_has_ref_chunks_[col_idx] != 0u;
    }

    void FillGpuFixedChunkDesc(uint32_t col_idx, uint32_t rg_idx,
                               TzdbFixedDecodeChunkDesc &out_desc, bool sparse_local = false) const;
    void FillGpuVarcharChunkDesc(uint32_t col_idx, uint32_t rg_idx,
                                 TzdbVarcharDecodeChunkDesc &out_desc) const;

    bool DecodeFixedRgCpu(uint32_t col_idx, uint32_t rg_idx, void *dst_values,
                          uint64_t *dst_valid_bits, std::string &err) const;
    bool DecodeVarcharRgCpu(uint32_t col_idx, uint32_t rg_idx,
                            std::vector<uint32_t> &dst_offsets, std::vector<uint8_t> &dst_bytes,
                            std::vector<uint64_t> &dst_valid_bits, std::string &err) const;

    uint64_t row_start(uint32_t rg_idx) const { return rg_row_starts_[rg_idx]; }
    uint32_t row_count(uint32_t rg_idx) const { return rg_row_counts_[rg_idx]; }
    uint32_t stripe_of_rg(uint32_t rg_idx) const { return rg_stripe_idx_[rg_idx]; }
    const std::vector<uint64_t> &rg_row_starts() const { return rg_row_starts_; }
    const std::vector<uint32_t> &rg_row_counts() const { return rg_row_counts_; }

    int fd_buffered() const { return fd_buffered_; }
    int fd_direct() const { return fd_direct_; }
    IoTransportKind transport_kind() const;

    bool FindColumnIndex(const std::string &name, uint32_t &out_col_idx) const;
    bool MatchesDuckSchema(const ColumnList &cols) const;

    // Reads compressed chunks for column `col_idx` across the requested RG IDs (or all RGs
    // 0..rg_count()-1 when `rg_ids == nullptr`). Adjacent chunks are coalesced into 4 KiB-aligned
    // O_DIRECT reads dispatched via io_uring or a 16-thread pread pool.
    // `out_offsets[i]` gives the byte offset of the i-th requested RG inside `out_buf`.
    bool ReadColumnChunks(uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
                          std::vector<uint8_t> &out_buf, std::vector<uint64_t> &out_offsets,
                          std::string &err) const;

    // Exact aligned buffer capacity required by ReadColumnContiguousInto() for the given RGs
    // (or all RGs when `rg_ids == nullptr`).
    size_t EstimateColumnContiguousBytes(uint32_t col_idx, const uint32_t *rg_ids = nullptr,
                                         uint32_t num_rgs = 0u) const;

    // Zero-extra-memcpy reader directly into a caller-allocated 4 KiB-aligned / pinned buffer.
    // Populates `out_rg_offsets[i]` with each requested RG's byte offset relative to `aligned_dst`.
    bool ReadColumnContiguousInto(uint32_t col_idx, void *aligned_dst, size_t dst_cap,
                                  uint64_t &out_base_offset, size_t &out_total_bytes,
                                  std::vector<uint64_t> &out_rg_offsets, std::string &err,
                                  const uint32_t *rg_ids = nullptr, uint32_t num_rgs = 0u) const;

    // Convenience overload reading all RGs of column `col_idx` directly into `aligned_dst`.
    bool ReadColumnContiguousInto(uint32_t col_idx, void *aligned_dst, size_t dst_cap,
                                  uint64_t &out_base_offset, size_t &out_total_bytes,
                                  std::string &err) const;

    // Wave-pipelined reader filling a 4 KiB-aligned `hipHostMalloc` pinned buffer for RG range
    // `[rg_begin, rg_end)`. When outer chunks use GPU-supported codecs, reads directly into
    // `dst_pinned_4k` via O_DIRECT/io_uring (zero extra host memcpy). When chunks use Zstd without
    // GPU Zstd support, reads compressed bytes and decompresses 64 KiB frames in parallel across
    // host CPU cores straight into `dst_pinned_4k` (setting out_outer_codecs[k] = TQEX_CODEC_NONE).
    bool ReadColumnWaveIntoPinned(uint32_t col_idx, uint32_t rg_begin, uint32_t rg_end,
                                  uint8_t *dst_pinned_4k, size_t dst_cap,
                                  std::vector<uint64_t> &out_offsets,
                                  std::vector<uint8_t> &out_outer_codecs,
                                  std::vector<uint32_t> &out_comp_bytes,
                                  size_t &out_bytes_written, std::string &err) const;

    // Reads requested RG chunks and prepares them for GPU upload (parallel CPU outer decode for
    // Zstd chunks when GPU Zstd is unavailable; raw pass-through otherwise).
    bool ReadColumnChunksForGpu(uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
                                std::vector<uint8_t> &out_buf, std::vector<uint64_t> &out_offsets,
                                std::vector<uint8_t> &out_outer_codecs,
                                std::vector<uint32_t> &out_comp_bytes, std::string &err) const;

    // Fast point-row materialization for top-K / LIMIT row-ID lookups: reads and decodes only
    // the minimal set of touched RGs for the requested columns into `out_chunk`.
    bool FetchRowsByIds(const std::vector<uint32_t> &row_ids,
                        const std::vector<uint32_t> &col_ids, DataChunk &out_chunk,
                        std::string &err) const;

    bool FetchRowsByIds64(const std::vector<uint64_t> &row_ids,
                          const std::vector<uint32_t> &col_ids, DataChunk &out_chunk,
                          std::string &err) const;

private:
    TzdbTableHandle();

    const std::shared_ptr<AsyncIoTransport> &EnsureTransport() const;
    bool ExecuteAlignedReadSpans(const std::vector<uint64_t> &file_offsets,
                                 const std::vector<uint64_t> &byte_lengths,
                                 const std::vector<void *> &dst_ptrs, bool dst_4k_aligned,
                                 std::string &err) const;

    std::string path_;
    int fd_buffered_;
    int fd_direct_;
    mutable std::atomic<bool> direct_disabled_;

    uint64_t file_size_;
    uint64_t stat_dev_;
    uint64_t stat_ino_;
    int64_t stat_mtime_sec_;
    int64_t stat_mtime_nsec_;
    uint64_t table_hash_;

    TzdbSuperblock sb_;
    uint32_t total_rgs_;
    std::vector<TzdbColSchema> col_schemas_;
    std::vector<LogicalType> duckdb_types_;
    std::vector<std::string> col_names_;
    std::vector<TzdbStripeDesc> stripes_;
    std::vector<TzdbChunkDesc> chunks_by_col_rg_;
    std::vector<TzdbRgAggStats> agg_stats_by_col_rg_;
    std::vector<uint8_t> col_has_ref_chunks_;
    std::vector<uint64_t> rg_row_starts_;
    std::vector<uint32_t> rg_row_counts_;
    std::vector<uint32_t> rg_stripe_idx_;

    mutable std::mutex transport_mu_;
    mutable std::shared_ptr<AsyncIoTransport> transport_;

    // Bounded storage-level inner-chunk page cache (<= 64 MiB) for point lookups (FetchRowsByIds).
    struct PointChunkCacheEntry {
        uint64_t key;
        std::shared_ptr<const std::vector<uint8_t>> inner_bytes;
    };
    mutable std::mutex point_cache_mu_;
    mutable std::list<PointChunkCacheEntry> point_cache_lru_;
    mutable std::unordered_map<uint64_t, std::list<PointChunkCacheEntry>::iterator> point_cache_map_;
    mutable size_t point_cache_bytes_ = 0u;
    std::shared_ptr<const std::vector<uint8_t>> GetOrLoadInnerChunkCached(
        uint32_t col_idx, uint32_t rg_idx, std::string &err) const;
};

// ============================================================================
// TzdbRegistry: Thread-Safe Handle Cache, Companion Discovery & Format Switch
// ============================================================================

class TzdbRegistry {
public:
    static TzdbRegistry &Instance();

    // Returns false when TQEX_STORAGE_FORMAT=duckdb explicitly disables `.tzdb` discovery.
    static bool IsTzdbDiscoveryEnabled(ClientContext *ctx = nullptr);

    std::shared_ptr<TzdbTableHandle> OpenOrGet(const std::string &tzdb_path, std::string &err);
    void Invalidate(const std::string &tzdb_path);
    void InvalidateAll();

    void RegisterTablePath(const std::string &db_path, const std::string &table_name,
                           const std::string &tzdb_path);
    void UnregisterTablePath(const std::string &db_path, const std::string &table_name);
    void ClearNegativeCache();

    // Resolves a companion `.tzdb` handle for `dt` with fail-closed schema validation and
    // zero-syscall negative caching when no `.tzdb` exists.
    std::shared_ptr<TzdbTableHandle> FindForDuckTable(ClientContext &ctx, DuckTableEntry &dt);
    std::shared_ptr<TzdbTableHandle> FindForDuckTable(DuckTableEntry &dt);

private:
    std::shared_ptr<TzdbTableHandle> FindForDuckTableImpl(ClientContext *ctx, DuckTableEntry &dt);
    TzdbRegistry() {}
    TzdbRegistry(const TzdbRegistry &) = delete;
    TzdbRegistry &operator=(const TzdbRegistry &) = delete;

    struct CachedHandleEntry {
        uint64_t dev;
        uint64_t ino;
        uint64_t size;
        int64_t mtime_sec;
        int64_t mtime_nsec;
        std::shared_ptr<TzdbTableHandle> handle;

        CachedHandleEntry() : dev(0), ino(0), size(0), mtime_sec(0), mtime_nsec(0) {}
    };

    std::mutex mu_;
    std::unordered_map<std::string, CachedHandleEntry> handles_;
    std::unordered_map<std::string, std::string> explicit_table_paths_;
    std::unordered_map<std::string, std::string> discovered_table_paths_;
    std::unordered_set<std::string> negative_table_cache_;
};

// ============================================================================
// Streaming GPU-Accelerated `.tzdb` Writer & Durable Atomic Append
// ============================================================================

struct TzdbWriteStats {
    uint64_t rows_written;
    uint64_t total_rows;
    uint64_t file_bytes;
    uint32_t num_stripes;
    uint32_t num_rgs;
    double elapsed_sec;

    TzdbWriteStats()
        : rows_written(0),
          total_rows(0),
          file_bytes(0),
          num_stripes(0),
          num_rgs(0),
          elapsed_sec(0.0) {}
};

// Parallel multi-thread `.tzdb` writer backing DuckDB CopyFunction("tenzza").
struct TzdbParallelWriteOptions {
    std::string file_path;
    std::vector<std::string> col_names;
    std::vector<LogicalType> col_types;
    uint32_t outer_codec_pref;
    uint32_t rg_target_rows;
    bool append;

    TzdbParallelWriteOptions()
        : outer_codec_pref(TQEX_TZDB_OUTER_PREF_AUTO),
          rg_target_rows(122880u),
          append(false) {}
};

// Per-worker-thread incremental RG accumulator (zero DataChunk cloning; O(1) constant / all-NULL
// deferred-materialization fast-path; preserves vector capacities across RG flushes).
class TzdbLocalRgBuffer {
public:
    TzdbLocalRgBuffer();
    ~TzdbLocalRgBuffer();

    TzdbLocalRgBuffer(const TzdbLocalRgBuffer &) = delete;
    TzdbLocalRgBuffer &operator=(const TzdbLocalRgBuffer &) = delete;

    void Init(const std::vector<TzdbColSchema> &schemas, uint32_t rg_target_rows);
    void AppendChunk(DataChunk &chunk);
    bool ShouldFlush() const;
    uint32_t buffered_rows() const { return buffered_rows_; }
    void ResetKeepingCapacity();

private:
    friend class TzdbParallelWriter;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    uint32_t buffered_rows_;
    uint32_t rg_target_rows_;
};

// Thread-safe coordinator for parallel `.tzdb` encoding, stripe flushing, and atomic commit.
class TzdbParallelWriter {
public:
    TzdbParallelWriter();
    ~TzdbParallelWriter();

    TzdbParallelWriter(const TzdbParallelWriter &) = delete;
    TzdbParallelWriter &operator=(const TzdbParallelWriter &) = delete;

    bool Open(const TzdbParallelWriteOptions &opts, std::string &err);
    const std::vector<TzdbColSchema> &col_schemas() const;
    uint32_t rg_target_rows() const;

    bool FlushLocalRg(TzdbLocalRgBuffer &local, std::string &err);
    bool Finalize(TzdbWriteStats &out_stats, uint64_t *out_footer_bytes, std::string &err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

bool WriteQueryToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                      const std::string &table_name, const std::string &source_sql,
                      uint32_t outer_codec_pref, uint64_t &out_rows, uint64_t &out_bytes,
                      std::string &err, TzdbWriteStats *out_stats = nullptr);

bool AppendQueryToTzdb(ClientContext &ctx, const std::string &tzdb_path,
                       const std::string &source_sql, uint32_t outer_codec_pref,
                       uint64_t &out_rows_appended, uint64_t &out_total_bytes, std::string &err,
                       TzdbWriteStats *out_stats = nullptr);

// Opens `.tzdb` superblock + footer metadata for companion tables in the current catalog.
// Strictly metadata-only: reads 0 data rows, loads 0 row groups, and allocates 0 GPU VRAM.
uint32_t PreopenCompanionTzdbMetadata(ClientContext &ctx);

} // namespace tqex
} // namespace duckdb
