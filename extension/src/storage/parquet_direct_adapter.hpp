// SPDX-License-Identifier: Apache-2.0
// Zero-Arrow, fail-closed direct Parquet compressed storage adapter.
// Parses Parquet Thrift metadata in-process using DuckDB's in-tree Parquet/Thrift symbols
// and reads column chunk byte ranges via AsyncIoTransport (with optional O_DIRECT and
// cross-column range coalescing) without CPU page decompression.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/compressed_storage_source.hpp"
#include "duckdb/common/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {

struct MultiFileBindData;
class Value;

namespace tenzza {

struct ParquetCachedMetadata;
struct ParquetRowRange;

enum class ParquetPhysicalType : uint8_t {
    BOOLEAN = 0,
    INT32 = 1,
    INT64 = 2,
    INT96 = 3,
    FLOAT = 4,
    DOUBLE = 5,
    BYTE_ARRAY = 6,
    FIXED_LEN_BYTE_ARRAY = 7,
    UNKNOWN = 255,
};

struct ParquetColumnInfo {
    uint32_t col_idx;
    std::string name;
    ParquetPhysicalType physical_type;
    int32_t type_length;
    uint8_t value_width_bytes;
    bool is_signed;
    bool is_floating;
    bool is_varchar;
    bool is_decimal;
    int32_t decimal_precision;
    int32_t decimal_scale;
    uint8_t max_def_level;
    uint8_t max_rep_level;
    bool is_nested;

    ParquetColumnInfo()
        : col_idx(0u),
          physical_type(ParquetPhysicalType::UNKNOWN),
          type_length(0),
          value_width_bytes(0u),
          is_signed(true),
          is_floating(false),
          is_varchar(false),
          is_decimal(false),
          decimal_precision(0),
          decimal_scale(0),
          max_def_level(0u),
          max_rep_level(0u),
          is_nested(false) {}
};

// Dictionary page attachment metadata kept alive by StorageChunkView::pin_handle.
struct ParquetDictionaryPageView {
    bool present;
    TenzzaBlockCodecKind outer_codec;
    uint32_t num_values;
    const uint8_t *data_ptr;
    uint64_t compressed_bytes;
    uint64_t uncompressed_bytes;
    uint64_t file_offset;
    ParquetPhysicalType physical_type;
    int32_t type_length;

    ParquetDictionaryPageView()
        : present(false),
          outer_codec(TENZZA_CODEC_NONE),
          num_values(0u),
          data_ptr(nullptr),
          compressed_bytes(0ULL),
          uncompressed_bytes(0ULL),
          file_offset(0ULL),
          physical_type(ParquetPhysicalType::UNKNOWN),
          type_length(0) {}
};

// File byte span descriptor for zero-bounce direct GPU reads of one RowGroup column chunk.
struct ParquetRowGroupColumnSpan {
    uint64_t file_offset;
    uint64_t byte_length;
    uint64_t dict_page_offset;
    bool has_dict_page;
    uint64_t data_page_offset;
    TenzzaBlockCodecKind outer_codec;
    uint64_t row_start;
    uint32_t row_count;

    ParquetRowGroupColumnSpan()
        : file_offset(0ULL),
          byte_length(0ULL),
          dict_page_offset(0ULL),
          has_dict_page(false),
          data_page_offset(0ULL),
          outer_codec(TENZZA_CODEC_NONE),
          row_start(0ULL),
          row_count(0u) {}
};

// Fail-closed bind eligibility descriptor for direct Parquet scans.
struct ParquetEligibilityRequest {
    std::vector<std::string> file_paths;
    bool hive_partitioning;
    bool union_by_name;
    bool has_filename_column;
    bool has_file_row_number_column;
    bool encrypted;
    std::vector<std::string> projected_column_names;
    std::vector<LogicalType> projected_column_types;

    ParquetEligibilityRequest()
        : hive_partitioning(false),
          union_by_name(false),
          has_filename_column(false),
          has_file_row_number_column(false),
          encrypted(false) {}
};

// Returns true iff `path` uses a remote/unsupported URI scheme (s3://, http://, https://,
// gs://, hf://, abfs://, r2://, gcs://, etc.) or is empty.
bool IsRemoteOrUnsupportedParquetPath(const std::string &path,
                                      std::string *reason_out = nullptr);

// Fail-closed bind-time eligibility check over explicit options, file paths, and projected types.
// Allows local multi-file scans, local hive_partitioning, and local union_by_name while keeping
// strict fail-closed guards for remote URIs, encrypted Parquet, virtual columns, and nested types.
bool ParquetBindEligibilityCheck(const ParquetEligibilityRequest &req,
                                 std::string *reason_out = nullptr);

// Fail-closed bind-time eligibility check directly over DuckDB's MultiFileBindData.
bool ParquetBindEligibilityCheck(const MultiFileBindData &bind_data,
                                 const std::vector<idx_t> &projected_col_ids,
                                 std::string *reason_out = nullptr);

// Direct zero-decompression Parquet adapter implementing CompressedStorageSource.
class ParquetDirectAdapter : public CompressedStorageSource {
public:
    static std::shared_ptr<ParquetDirectAdapter> Open(
        const std::string &file_path,
        std::shared_ptr<AsyncIoTransport> transport = std::shared_ptr<AsyncIoTransport>(),
        std::string *fail_reason = nullptr);

    ~ParquetDirectAdapter() override;

    StorageBackendKind BackendKind() const override { return StorageBackendKind::PARQUET; }
    IoTransportKind TransportKind() const override;
    uint64_t GetTableIdentityHash() const override { return table_identity_hash_; }
    uint64_t GetTotalRowCount() const override { return total_row_count_; }
    uint32_t GetColumnCount() const override;
    uint32_t GetBlockCount() const override;

    // Metadata-only ZoneMap / statistics probe directly from Parquet footer (0 data page reads).
    bool GetBlockStats(uint32_t rg_idx, uint32_t col_idx,
                       StorageBlockStats &out) const override;

    // Reads one RowGroup column chunk via AsyncIoTransport into a pinned host buffer and parses
    // Thrift PageHeaders without decompressing page payloads.
    bool PinCompressedSegment(uint32_t rg_idx, uint32_t col_idx,
                              std::vector<StorageChunkView> &out_chunks,
                              std::string *fail_reason = nullptr) const override;

    // Cross-column range-coalesced batch pin: sorts requested (offset, length) spans, coalesces
    // adjacent spans with gap < 128 KiB into up to 8 MiB bulk AsyncIoTransport::ReadBatch reads,
    // and slices out each column chunk's page headers cleanly with zero extra data copies.
    bool PinCompressedSegmentsBatch(
        const std::vector<std::pair<uint32_t, uint32_t> > &block_col_pairs,
        std::vector<std::vector<StorageChunkView> > &out_per_pair,
        std::string *fail_reason = nullptr) const override;

    // Metadata-only column eligibility check (rejects nested types, INT96, unsupported codecs,
    // and invalid BYTE_STREAM_SPLIT physical types).
    bool IsColumnEligible(uint32_t col_idx, std::string *fail_reason = nullptr) const;

    // Metadata-only outer block codec lookup from Parquet footer (0 data page reads).
    bool GetColumnBlockCodec(uint32_t rg_idx, uint32_t col_idx,
                             TenzzaBlockCodecKind &codec_out,
                             std::string *fail_reason = nullptr) const override;

    const std::string &FilePath() const { return file_path_; }
    uint64_t FileSizeBytes() const { return file_size_; }
    double FooterParseMilliseconds() const { return footer_parse_ms_; }
    bool WasMetadataCacheHit() const { return metadata_cache_hit_; }
    bool IsDirectIoEnabled() const { return direct_fd_ >= 0; }

    // Direct zero-bounce I/O accessors for GPU storage consumers.
    int GetFileDescriptor() const { return (direct_fd_ >= 0) ? direct_fd_ : fd_; }
    int GetBufferedFileDescriptor() const { return fd_; }
    const ParquetColumnInfo *GetColumnInfo(uint32_t col_idx) const;
    bool GetRowGroupFileSpan(uint32_t rg_idx, uint32_t col_idx,
                             ParquetRowGroupColumnSpan &out,
                             std::string *fail_reason = nullptr) const;

    // Convenience wrappers over ParquetSkipIndex using the adapter's cached metadata & transport.
    bool MayContainEqualityValue(uint32_t rg_idx, uint32_t col_idx,
                                 const Value &val, const LogicalType &col_type) const;
    bool PinCompressedSegmentSelectedPages(
        uint32_t rg_idx, uint32_t col_idx,
        const std::vector<ParquetRowRange> &required_row_ranges,
        std::vector<StorageChunkView> &out_chunks,
        bool *used_selective_io_out = nullptr,
        std::string *fail_reason = nullptr) const;

    // Internal shared metadata & aligned-I/O accessors used by parquet_skip_index.cpp.
    std::shared_ptr<const ParquetCachedMetadata> GetCachedMetadata() const;
    bool ReadFileSpansCoalesced(const std::vector<std::pair<uint64_t, uint64_t> > &spans,
                                std::vector<std::vector<uint8_t> > &out_buffers,
                                std::string *fail_reason = nullptr) const;
    bool ParseSelectedPageBuffers(uint32_t rg_idx, uint32_t col_idx,
                                  const std::vector<uint8_t> *dict_raw, uint64_t dict_file_off,
                                  const std::vector<std::vector<uint8_t> > &page_raws,
                                  const std::vector<uint64_t> &page_file_offs,
                                  const std::vector<uint64_t> &page_first_rows,
                                  std::vector<StorageChunkView> &out_chunks,
                                  std::string *fail_reason = nullptr) const;

    // Inspects dictionary page attachment on a StorageChunkView returned by PinCompressedSegment.
    static bool GetDictionaryPageForChunk(const StorageChunkView &chunk,
                                          ParquetDictionaryPageView &out);

private:
    struct Impl;

    ParquetDirectAdapter();
    ParquetDirectAdapter(const ParquetDirectAdapter &) = delete;
    ParquetDirectAdapter &operator=(const ParquetDirectAdapter &) = delete;

    std::string file_path_;
    int fd_;
    int direct_fd_;
    uint64_t file_size_;
    uint64_t table_identity_hash_;
    uint64_t total_row_count_;
    double footer_parse_ms_;
    bool metadata_cache_hit_;
    std::shared_ptr<AsyncIoTransport> transport_;
    std::unique_ptr<Impl> impl_;
};

// Decodes Parquet RLE/bit-packed definition levels into per-row 0/1 validity flags.
bool DecodeParquetDefLevelsRle(const uint8_t *src, size_t len, uint8_t bit_width,
                               uint8_t max_def_level, uint32_t num_values,
                               std::vector<uint8_t> &valid_out,
                               std::string *error_out = nullptr);

// CPU fallback decoder for Parquet BYTE_STREAM_SPLIT payloads of fixed-width elements
// (4B FLOAT/INT32, 8B DOUBLE/INT64, or N-byte FIXED_LEN_BYTE_ARRAY).
bool DecodeParquetByteStreamSplit(const uint8_t *src, size_t src_len, uint32_t num_values,
                                  uint32_t elem_width_bytes, std::vector<uint8_t> &dst_out,
                                  std::string *error_out = nullptr);

// Test helper: decodes an uncompressed Parquet StorageChunkView (PLAIN, PARQUET_RLE_DICT,
// PARQUET_DELTA_BP, or PARQUET_BYTE_STREAM_SPLIT) including definition-level validity so unit
// tests can assert exact parity against DuckDB SQL output.
bool DecodeUncompressedParquetPageForTest(const StorageChunkView &chunk,
                                          std::vector<int64_t> *out_i64,
                                          std::vector<std::string> *out_str,
                                          std::vector<uint8_t> *out_valid,
                                          std::string *error_out = nullptr);

} // namespace tenzza
} // namespace duckdb
