// SPDX-License-Identifier: Apache-2.0
// Durable `.tzdb` v1 columnar storage container, fast O_DIRECT / io_uring / multi-thread
// column chunk reader, point-row fetcher, companion-file registry, and GPU-accelerated
// streaming parallel writer & atomic append.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/compressed_storage_source.hpp"
#include "tenzza_primitives_api.h"
#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/selection_vector.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/parser/column_list.hpp"
#include "duckdb/storage/statistics/base_statistics.hpp"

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
class ColumnDataCollection;
class DuckTableEntry;

namespace tenzza {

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

// CPU chunk decoders (preferring libtenzza_engine.so symbols via NativeEngineBackend::TzdbCodecAPI(),
// with built-in zero-dependency fallback when the shared library is not loaded).
bool DecompressTzdbOuterCpu(uint8_t outer_codec, const uint8_t *src, uint32_t src_bytes,
                            uint8_t *dst, uint32_t expected_uncompressed_bytes, std::string &err,
                            bool allow_parallel_blocks = true);

bool DecodeTzdbFixedChunkCpu(const TzdbChunkDesc &chunk, const TzdbColSchema &schema,
                             const uint8_t *src_bytes, void *dst_values, uint64_t *dst_valid_bits,
                             std::string &err, bool allow_parallel_blocks = true,
                             std::vector<uint8_t> *scratch_inner = nullptr);

bool DecodeTzdbVarcharChunkCpu(const TzdbChunkDesc &chunk, const uint8_t *src_bytes,
                               std::vector<uint32_t> &dst_offsets,
                               std::vector<uint8_t> &dst_bytes,
                               std::vector<uint64_t> &dst_valid_bits, std::string &err,
                               bool allow_parallel_blocks = true,
                               size_t *out_total_bytes = nullptr,
                               std::vector<uint8_t> *scratch_inner = nullptr);

// Per-RG dictionary-encoded VARCHAR representation decoded directly into a DuckDB VARCHAR
// dictionary Vector + per-row `sel_t` codes (code 0 == NULL sentinel).
struct TzdbVarcharDictRgDecoded {
    uint32_t row_count;
    uint32_t dict_entries;
    bool has_null;
    unique_ptr<Vector> dict_vec;
    std::vector<sel_t> codes;
    std::vector<uint32_t> dict_ends_scratch;

    TzdbVarcharDictRgDecoded() : row_count(0u), dict_entries(0u), has_null(false) {}
};

// Decodes dictionary-encoded VARCHAR chunks (`TZDB_INNER_VARCHAR_DICT_SUBSTREAM` and
// `TZDB_INNER_VARCHAR_SORTED_FC_DICT`) directly into a DuckDB dictionary Vector + row codes,
// eliminating flat string expansion and per-row StringVector::AddString calls.
// Sets `out_used_dict = false` (returning true) for non-dictionary inner codecs.
bool DecodeTzdbVarcharDictChunkCpu(const TzdbChunkDesc &chunk, const uint8_t *src_bytes,
                                   TzdbVarcharDictRgDecoded &out_dict, bool &out_used_dict,
                                   std::string &err, bool allow_parallel_blocks = true,
                                   std::vector<uint8_t> *scratch_inner = nullptr);

void WriteTzdbFixedSliceToVector(const TzdbColSchema &schema, const uint8_t *values,
                                 const uint64_t *valid_bits, uint32_t src_offset, idx_t count,
                                 Vector &vec);

void WriteTzdbVarcharSliceToVector(const uint32_t *offsets, const uint8_t *bytes,
                                   const uint64_t *valid_bits, uint32_t src_offset, idx_t count,
                                   Vector &vec);

// Per-RG compact VARCHAR length + dictionary code representation returned by
// ReadVarcharDictLensAndCodesForRgs (reads substream 0 + substream 2, skipping dict_bytes).
struct TzdbVarcharRgLenCodes {
    uint32_t rg_idx;
    uint32_t row_count;
    uint32_t dict_entries; // Includes entry 0 (NULL sentinel, length 0)
    uint32_t empty_code;   // Dictionary code of "" or TZDB_NO_EMPTY_CODE
    uint8_t has_null;      // 1 if any row may hold code 0 (NULL)
    uint8_t code_bytes;    // 1, 2, or 3
    uint8_t all_ascii;     // 1 if RG metadata guarantees all non-null bytes < 0x80
    uint8_t reserved;
    // dict_lens[code] is the exact UTF-8 byte length of dictionary entry `code` (dict_lens[0] == 0).
    std::vector<uint32_t> dict_lens;
    // Row dictionary codes in [0..dict_entries-1]; code 0 == NULL.
    std::vector<uint32_t> codes;
    // Optional LSB-first validity bitmask (empty when all rows are valid).
    std::vector<uint64_t> valid_bits;

    TzdbVarcharRgLenCodes()
        : rg_idx(0u),
          row_count(0u),
          dict_entries(0u),
          empty_code(TZDB_NO_EMPTY_CODE),
          has_null(0u),
          code_bytes(1u),
          all_ascii(0u),
          reserved(0u) {}
};

// Returns true when optional per-RG aggregate stats are opted in via environment
// (`TENZZA_TZDB_EMIT_AGG_STATS=1`); always false by default.
bool TzdbDefaultEmitAggStats();

// Returns true when optional per-RG Split-Block Bloom & Trigram skip indexes are opted in
// via environment (`TENZZA_TZDB_EMIT_SKIP_INDEX=1`); always false by default.
bool TzdbDefaultEmitSkipIndex();

// Returns true when `.tzdb` vNext per-RG Sub-Page index metadata should be emitted.
// Defaults to true unless explicitly disabled via `TENZZA_TZDB_EMIT_SUBPAGE_INDEX=0`.
bool TzdbDefaultEmitSubPageIndex();

struct TzdbColSkipIndexLoaded;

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
    int64_t mtime_sec() const { return stat_mtime_sec_; }
    int64_t mtime_nsec() const { return stat_mtime_nsec_; }
    uint64_t table_hash() const { return table_hash_; }

    const TzdbSuperblock &superblock() const { return sb_; }
    const std::vector<TzdbColSchema> &col_schemas() const { return col_schemas_; }
    const TzdbColSchema &col_schema(uint32_t col_idx) const { return col_schemas_[col_idx]; }
    const std::vector<LogicalType> &duckdb_types() const { return duckdb_types_; }
    const std::vector<std::string> &col_names() const { return col_names_; }
    const std::vector<TzdbStripeDesc> &stripes() const { return stripes_; }

    const TzdbChunkDesc &chunk(uint32_t col_idx, uint32_t rg_idx) const {
        if (col_idx >= sb_.num_cols ||
            col_chunks_loaded_[col_idx].load(std::memory_order_acquire) == 0u) {
            EnsureColumnChunksLoadedOrThrow(col_idx);
        }
        return col_chunks_[col_idx][rg_idx];
    }

    bool has_agg_stats() const { return has_agg_stats_; }
    const TzdbRgAggStats &agg_stats(uint32_t col_idx, uint32_t rg_idx) const {
        if (!has_agg_stats_ || col_idx >= sb_.num_cols ||
            col_agg_loaded_[col_idx].load(std::memory_order_acquire) == 0u) {
            EnsureColumnAggStatsLoadedOrThrow(col_idx);
        }
        return col_agg_stats_[col_idx][rg_idx];
    }

    // Optional per-RG Split-Block Bloom & Trigram skip-index metadata (lazy-loaded per column
    // under col_load_mus_ with zero Open()-time I/O overhead; 100% backward compatible).
    bool has_skip_index() const { return has_skip_index_; }
    bool HasSkipIndexForCol(uint32_t col_idx) const;

    // Optional `.tzdb` vNext per-RG Sub-Page directory (lazy-loaded per column under
    // col_load_mus_ with zero Open()-time I/O overhead). ResolveSubPageEntry works on both
    // vNext (has_subpage_index()==true) and legacy v1/v2 files.
    bool has_subpage_index() const { return has_subpage_index_; }
    bool has_subpage_stats() const { return has_subpage_stats_; }
    bool ReadSubPageStats(uint32_t col_idx, uint32_t rg_idx,
                          TzdbSubPageStatsEntry out_stats[TZDB_SUBPAGES_PER_RG],
                          std::string &err) const;
    bool ReadSubPageResets(uint32_t col_idx, uint32_t rg_idx,
                           TzdbSubPageResetEntry out_resets[TZDB_SUBPAGES_PER_RG],
                           bool &out_has_resets, std::string &err) const;
    const TzdbRgSubPageEntry &subpage_entry(uint32_t col_idx, uint32_t rg_idx) const {
        if (!has_subpage_index_ || col_idx >= sb_.num_cols ||
            col_subpages_loaded_[col_idx].load(std::memory_order_acquire) == 0u) {
            EnsureColumnSubPagesLoadedOrThrow(col_idx);
        }
        return col_subpages_[col_idx][rg_idx];
    }
    bool ResolveSubPageEntry(uint32_t col_idx, uint32_t rg_idx, TzdbRgSubPageEntry &out_entry,
                             std::string &err) const;
    int fd(bool prefer_direct = true) const {
        return (prefer_direct && fd_direct_ >= 0 &&
                !direct_disabled_.load(std::memory_order_relaxed))
                   ? fd_direct_
                   : fd_buffered_;
    }
    bool ResolveGpuSchedColChunkMetas(const std::vector<uint32_t> &col_indices,
                                      std::vector<TenzzaGpuSchedColChunkMeta> &out_metas,
                                      std::string &err, bool prefer_direct_fd = true) const;
    bool MayContainBloomFixed(uint32_t col_idx, uint32_t rg_idx, const void *val_bytes,
                              size_t len) const;
    bool MayContainBloomStr(uint32_t col_idx, uint32_t rg_idx, const uint8_t *ptr,
                            size_t len) const;
    bool MayContainTrigram(uint32_t col_idx, uint32_t rg_idx, const uint8_t *needle, size_t len,
                           bool case_insensitive) const;
    bool ColumnHasRefChunks(uint32_t col_idx) const {
        return col_idx < col_has_ref_chunks_.size() && col_has_ref_chunks_[col_idx] != 0u;
    }

    // Total on-disk compressed bytes of column `col_idx` across all RGs (O(1)).
    uint64_t ColumnCompressedBytes(uint32_t col_idx) const {
        return col_idx < col_compressed_bytes_.size() ? col_compressed_bytes_[col_idx] : 0ULL;
    }

    // Returns true if RG metadata proves all non-null VARCHAR bytes in (col_idx, rg_idx) are
    // 7-bit ASCII (so UTF-8 character count == byte length).
    bool IsVarcharRgAllAscii(uint32_t col_idx, uint32_t rg_idx) const {
        return (chunk(col_idx, rg_idx).zone_map.reserved[0] & TZDB_ZM_FLAG_ALL_ASCII) != 0u;
    }

    // Returns true if every RG in VARCHAR column `col_idx` is proven 7-bit ASCII.
    bool IsVarcharColumnAllAscii(uint32_t col_idx) const;

    void FillGpuFixedChunkDesc(uint32_t col_idx, uint32_t rg_idx,
                               TzdbFixedDecodeChunkDesc &out_desc, bool sparse_local = false) const;
    void FillGpuVarcharChunkDesc(uint32_t col_idx, uint32_t rg_idx,
                                 TzdbVarcharDecodeChunkDesc &out_desc) const;

    bool DecodeFixedRgCpu(uint32_t col_idx, uint32_t rg_idx, void *dst_values,
                          uint64_t *dst_valid_bits, std::string &err,
                          bool prefer_direct = true, bool allow_parallel_blocks = true) const;
    bool DecodeVarcharRgCpu(uint32_t col_idx, uint32_t rg_idx,
                            std::vector<uint32_t> &dst_offsets, std::vector<uint8_t> &dst_bytes,
                            std::vector<uint64_t> &dst_valid_bits, std::string &err,
                            bool prefer_direct = true, bool allow_parallel_blocks = true) const;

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
    // 0..rg_count()-1 when `rg_ids == nullptr`). When `prefer_direct == true`, adjacent chunks are
    // coalesced into 4 KiB-aligned O_DIRECT reads via io_uring or a 16-thread pread pool; when
    // `prefer_direct == false`, reads through `fd_buffered_` to leverage the OS page cache.
    // `out_offsets[i]` gives the byte offset of the i-th requested RG inside `out_buf`.
    bool ReadColumnChunks(uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
                          std::vector<uint8_t> &out_buf, std::vector<uint64_t> &out_offsets,
                          std::string &err, bool prefer_direct = true) const;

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
    // host CPU cores straight into `dst_pinned_4k` (setting out_outer_codecs[k] = TENZZA_CODEC_NONE).
    bool ReadColumnWaveIntoPinned(uint32_t col_idx, uint32_t rg_begin, uint32_t rg_end,
                                  uint8_t *dst_pinned_4k, size_t dst_cap,
                                  std::vector<uint64_t> &out_offsets,
                                  std::vector<uint8_t> &out_outer_codecs,
                                  std::vector<uint32_t> &out_comp_bytes,
                                  size_t &out_bytes_written, std::string &err) const;

    // Filter-First two-phase wave reader: skips NVMe reads for pruned RGs where
    // `active_rgs_or_null != nullptr && !(*active_rgs_or_null)[rg]`, leaving their output
    // slots zeroed while preserving exact wave slot alignment.
    bool ReadColumnWaveIntoPinnedFiltered(uint32_t col_idx, uint32_t rg_begin, uint32_t rg_end,
                                          const std::vector<bool> *active_rgs_or_null,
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

    // Filter-First two-phase chunk reader: skips NVMe reads for pruned RGs where
    // `active_rgs_or_null != nullptr && !(*active_rgs_or_null)[rg]`, leaving their slots empty
    // (`out_comp_bytes[rg] == 0`) while keeping full `rg_count()` indexing.
    bool ReadColumnChunksForGpuFiltered(uint32_t col_idx,
                                        const std::vector<bool> *active_rgs_or_null,
                                        std::vector<uint8_t> &out_buf,
                                        std::vector<uint64_t> &out_offsets,
                                        std::vector<uint8_t> &out_outer_codecs,
                                        std::vector<uint32_t> &out_comp_bytes,
                                        std::string &err) const;

    // Special column-index sentinels accepted by ReadRowsByRowIds() to populate virtual columns
    // directly without touching disk chunks.
    enum : uint32_t {
        kRowIdColSentinel = 0xFFFFFFFFu,
        kEmptyColSentinel = 0xFFFFFFFEu
    };

    // Fast point-row materialization for top-K / LIMIT row-ID lookups: reads and decodes only
    // the minimal set of touched RGs for the requested columns into `out_chunk`.
    bool FetchRowsByIds(const std::vector<uint32_t> &row_ids,
                        const std::vector<uint32_t> &col_ids, DataChunk &out_chunk,
                        std::string &err) const;

    bool FetchRowsByIds64(const std::vector<uint64_t> &row_ids,
                          const std::vector<uint32_t> &col_ids, DataChunk &out_chunk,
                          std::string &err) const;

    // General random-access point-row reader into a DuckDB ColumnDataCollection.
    // Reads and decodes each touched (column, row-group) at most once using buffered page-cache
    // I/O (`prefer_direct=false`, `allow_parallel_blocks=false`), handles arbitrary (unsorted or
    // duplicate) 0-based `row_ids`, preserves exact input order, and emits `kRowIdColSentinel` /
    // `kEmptyColSentinel` columns directly without disk I/O.
    bool ReadRowsByRowIds(const std::vector<uint32_t> &col_indices,
                          const std::vector<LogicalType> &col_types,
                          const std::vector<uint64_t> &row_ids,
                          ColumnDataCollection &out_collection,
                          std::string &error_out) const;

    // Substream-only VARCHAR dictionary reader for ungrouped COUNT(DISTINCT varchar_col):
    // reads ONLY substream 0 + substream 1 (dict_ends + dict_bytes), skipping `codes` completely,
    // and returns all per-RG referenced non-null unique dictionary strings in forward order.
    // Sets `out_used_dict_only = false` cleanly (returning true) if any requested RG uses a
    // non-dictionary codec or exceeds 32-bit offset limits so the caller can fall back.
    bool ReadVarcharDictEntriesCpu(uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
                                   std::vector<uint32_t> &out_offsets,
                                   std::vector<uint8_t> &out_bytes,
                                   uint64_t &out_non_null_rows, bool &out_used_dict_only,
                                   std::string &err,
                                   uint64_t *out_disk_bytes_read = nullptr) const;

    // Substream-only VARCHAR length + dictionary code reader: reads ONLY substream 0 (dict_ends)
    // and substream 2 (codes), skipping 100% of substream 1 (dict_bytes, ~80% of compressed bytes).
    // Returns per-RG (dict_lens[], codes[], valid_bits[]) with exact UTF-8 byte lengths.
    // Sets `out_used_substream_only = false` cleanly (returning true) if any RG cannot be served
    // via substreams alone.
    bool ReadVarcharDictLensAndCodesForRgs(uint32_t col_idx, const uint32_t *rg_ids,
                                           uint32_t num_rgs,
                                           std::vector<TzdbVarcharRgLenCodes> &out_rgs,
                                           bool &out_used_substream_only, std::string &err,
                                           uint64_t *out_disk_bytes_read = nullptr,
                                           bool utf8_char_lengths = false) const;

    // Flat per-row UTF-8 byte-length reader built on ReadVarcharDictLensAndCodesForRgs (skips
    // dict_bytes completely). `out_valid_bits` is empty when all returned rows are valid.
    bool ReadVarcharLengthsOnlyCpu(uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
                                   std::vector<uint32_t> &out_lengths,
                                   std::vector<uint64_t> &out_valid_bits,
                                   bool &out_used_len_only, std::string &err,
                                   uint64_t *out_disk_bytes_read = nullptr) const;

    // Extracts a complete superset of non-null integer values across requested RGs. For RLE RGs
    // (TZDB_INNER_RLE), reads only run values without expanding runs; for CONSTANT/ALL_NULL RGs,
    // resolves from metadata with zero I/O; for non-RLE RGs in mixed columns, seamlessly extracts
    // dict/raw values so `out_vals` always covers all distinct non-null values.
    bool ReadFixedRleUniqueValuesCpu(uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
                                     std::vector<int64_t> &out_vals, bool &out_all_rle,
                                     std::string &err) const;

private:
    friend class TzdbParallelWriter;
    TzdbTableHandle();

    bool EnsureColumnChunksLoaded(uint32_t col_idx, std::string &err) const;
    void EnsureColumnChunksLoadedOrThrow(uint32_t col_idx) const;
    bool EnsureColumnAggStatsLoaded(uint32_t col_idx, std::string &err) const;
    void EnsureColumnAggStatsLoadedOrThrow(uint32_t col_idx) const;
    bool EnsureColumnSkipIndexLoaded(uint32_t col_idx, std::string &err) const;
    bool EnsureColumnSubPagesLoaded(uint32_t col_idx, std::string &err) const;
    void EnsureColumnSubPagesLoadedOrThrow(uint32_t col_idx) const;
    bool EnsureColumnSubPageStatsLoaded(uint32_t col_idx, std::string &err) const;
    bool MaterializeRefColumnWave(uint32_t col_idx, const uint32_t *rg_ids, uint32_t num_rgs,
                                  std::vector<std::vector<uint8_t>> &out_mat_chunks,
                                  std::string &err) const;

    const std::shared_ptr<AsyncIoTransport> &EnsureTransport() const;
    bool ExecuteAlignedReadSpans(const std::vector<uint64_t> &file_offsets,
                                 const std::vector<uint64_t> &byte_lengths,
                                 const std::vector<void *> &dst_ptrs, bool dst_4k_aligned,
                                 std::string &err, bool prefer_direct = true) const;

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
    bool has_agg_stats_;
    bool has_skip_index_;
    bool has_subpage_index_;
    bool has_subpage_stats_;
    bool is_col_indexed_;
    std::vector<TzdbColSchema> col_schemas_;
    std::vector<LogicalType> duckdb_types_;
    std::vector<std::string> col_names_;
    std::vector<TzdbStripeDesc> stripes_;
    std::vector<TzdbColFooterEntry> col_footer_entries_;
    std::vector<TzdbColSkipIndexEntry> col_skip_entries_;
    std::vector<TzdbSubPageColDirEntry> col_subpage_dirs_;
    std::vector<TzdbSubPageStatsColDirEntry> col_sp_stats_dirs_;

    // Per-column lazy metadata storage. Outer vectors are sized once in Open() and never
    // reallocated; each inner vector is populated once under its striped mutex and published via
    // release-store on col_*_loaded_[col_idx], guaranteeing permanent reference stability and
    // lock-free reads thereafter.
    enum : size_t { kColLoadLockStripes = 32u };
    mutable std::mutex col_load_mus_[kColLoadLockStripes];
    mutable std::unique_ptr<std::atomic<uint8_t>[]> col_chunks_loaded_;
    mutable std::unique_ptr<std::atomic<uint8_t>[]> col_agg_loaded_;
    mutable std::unique_ptr<std::atomic<uint8_t>[]> col_skip_loaded_;
    mutable std::unique_ptr<std::atomic<uint8_t>[]> col_subpages_loaded_;
    mutable std::unique_ptr<std::atomic<uint8_t>[]> col_sp_stats_loaded_;
    mutable std::vector<std::vector<TzdbChunkDesc>> col_chunks_;
    mutable std::vector<std::vector<TzdbRgAggStats>> col_agg_stats_;
    mutable std::vector<std::shared_ptr<TzdbColSkipIndexLoaded>> col_skip_data_;
    mutable std::vector<std::vector<TzdbRgSubPageEntry>> col_subpages_;
    mutable std::vector<std::vector<TzdbSubPageStatsEntry>> col_sp_stats_;
    mutable std::vector<std::vector<TzdbSubPageResetEntry>> col_sp_resets_;

    std::vector<uint8_t> col_has_ref_chunks_;
    std::vector<uint64_t> col_compressed_bytes_;
    std::vector<uint64_t> rg_row_starts_;
    std::vector<uint32_t> rg_row_counts_;
    std::vector<uint32_t> rg_stripe_idx_;

    mutable std::atomic<bool> transport_inited_;
    mutable std::mutex transport_mu_;
    mutable std::shared_ptr<AsyncIoTransport> transport_;

    // Bounded storage-level inner-chunk page cache for point lookups (FetchRowsByIds /
    // ReadRowsByRowIds).
    struct PointChunkCacheEntry {
        uint64_t key;
        std::shared_ptr<const std::vector<uint8_t>> inner_bytes;
    };
    struct GatheredPointCol {
        bool is_varchar;
        std::vector<uint8_t> fixed_vals;
        std::vector<uint32_t> str_offs;
        std::vector<uint8_t> str_bytes;
        std::vector<uint64_t> valid_bits;

        GatheredPointCol() : is_varchar(false) {}
    };
    mutable std::mutex point_cache_mu_;
    mutable std::list<PointChunkCacheEntry> point_cache_lru_;
    mutable std::unordered_map<uint64_t, std::list<PointChunkCacheEntry>::iterator> point_cache_map_;
    mutable size_t point_cache_bytes_ = 0u;
    std::shared_ptr<const std::vector<uint8_t>> GetOrLoadInnerChunkCached(
        uint32_t col_idx, uint32_t rg_idx, std::string &err) const;
    bool GatherPointRowsForUniqueCols(const std::vector<uint32_t> &unique_cols,
                                      const std::vector<uint64_t> &row_ids,
                                      std::vector<GatheredPointCol> &gathered_out,
                                      std::string &err) const;
};

// Builds column-level DuckDB BaseStatistics by aggregating per-RG `.tzdb` ZoneMaps for `col_idx`
// (min/max bounds, NULL/non-NULL flags, distinct count, and VARCHAR ASCII/unicode metadata).
unique_ptr<BaseStatistics> BuildTzdbColumnStatistics(const TzdbTableHandle &handle,
                                                     uint32_t col_idx);

// ============================================================================
// TzdbRegistry: Thread-Safe Handle Cache, Companion Discovery & Format Switch
// ============================================================================

class TzdbRegistry {
public:
    static TzdbRegistry &Instance();

    // Returns false when TENZZA_STORAGE_FORMAT=duckdb explicitly disables `.tzdb` discovery.
    static bool IsTzdbDiscoveryEnabled(ClientContext *ctx = nullptr);

    std::shared_ptr<TzdbTableHandle> OpenOrGet(const std::string &tzdb_path, std::string &err);
    void Invalidate(const std::string &tzdb_path);
    void InvalidateAll();
    std::vector<uint64_t> InvalidateTable(const std::string &db_path,
                                          const std::string &table_name);
    std::vector<uint64_t> InvalidateDatabase(const std::string &db_path);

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
    std::unordered_map<std::string, uint64_t> table_hashes_;
    std::unordered_set<std::string> negative_table_cache_;
    std::unordered_set<std::string> invalidated_tables_;
    std::unordered_set<std::string> invalidated_dbs_;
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
    bool emit_agg_stats;
    bool emit_skip_index;
    bool emit_subpage_index;

    TzdbParallelWriteOptions()
        : outer_codec_pref(TENZZA_TZDB_OUTER_PREF_AUTO),
          rg_target_rows(122880u),
          append(false),
          emit_agg_stats(false),
          emit_skip_index(false),
          emit_subpage_index(TzdbDefaultEmitSubPageIndex()) {}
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

// Filter-First two-phase `.tzdb` GPU column upload helpers: skip NVMe reads for pruned RGs
// (`active_rgs_or_null != nullptr && !(*active_rgs_or_null)[rg]`) while preserving exact
// row-index offsets across all RGs. Callers supply a distinct `filtered_key` when
// `active_rgs_or_null != nullptr` so pruned loads never alias whole-column cache entries.
bool EnsureGpuTzdbFixedCompColumnFiltered(const TzdbTableHandle &tz,
                                          const TenzzaColKey &filtered_key, uint32_t cidx,
                                          const std::vector<bool> *active_rgs_or_null,
                                          const TenzzaColumnStoreAPI *store);
bool EnsureGpuTzdbVarcharNativeCompColumnFiltered(const TzdbTableHandle &tz,
                                                  const TenzzaColKey &filtered_key, uint32_t cidx,
                                                  const std::vector<bool> *active_rgs_or_null,
                                                  const TenzzaColumnStoreAPI *store);

} // namespace tenzza
} // namespace duckdb
