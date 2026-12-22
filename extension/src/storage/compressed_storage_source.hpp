// SPDX-License-Identifier: Apache-2.0
// Pluggable zero-decompression storage adapter & async I/O transport contracts.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "tenzza_storage_api.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

enum class StorageBackendKind : uint8_t {
    DUCKDB = 0,
    PARQUET = 1,
    VORTEX = 2,
    ICEBERG = 3,
};

enum class IoTransportKind : uint8_t {
    PREAD = 0,
    IO_URING = 1,
    GDS = 2,
};

inline const char *StorageBackendKindToName(StorageBackendKind kind) {
    switch (kind) {
    case StorageBackendKind::DUCKDB:
        return "duckdb";
    case StorageBackendKind::PARQUET:
        return "parquet";
    case StorageBackendKind::VORTEX:
        return "vortex";
    case StorageBackendKind::ICEBERG:
        return "iceberg";
    default:
        return "duckdb";
    }
}

inline const char *IoTransportKindToName(IoTransportKind kind) {
    switch (kind) {
    case IoTransportKind::GDS:
        return "gds";
    case IoTransportKind::IO_URING:
        return "io_uring";
    case IoTransportKind::PREAD:
    default:
        return "pread";
    }
}

enum class StorageEncodingTag : uint8_t {
    CONSTANT = 0,
    RLE = 1,
    BITPACKING_FOR = 2,
    BITPACKING_DELTA_FOR = 3,
    BITPACKING_CONST_DELTA = 4,
    LOCAL_DICT = 5,
    FSST = 6,
    UNCOMPRESSED_FIXED = 7,
    UNCOMPRESSED_VARCHAR_BACKWARDS = 8,
    UNCOMPRESSED_VARCHAR_FORWARD = 9,
    PARQUET_RLE_DICT = 10,
    PARQUET_DELTA_BP = 11,
    PARQUET_BYTE_STREAM_SPLIT = 12,
    PARQUET_DELTA_LEN_BA = 13,
    UNSUPPORTED_FAIL_CLOSED = 255,
};

enum class StorageValidityEncoding : uint8_t {
    ALL_VALID = 0,
    ALL_NULL = 1,
    BITMASK_LSB = 2,
    PARQUET_DEF_LEVELS_RLE = 3,
};

struct StorageBlockStats {
    uint64_t row_start;
    uint32_t row_count;
    bool has_min_max;
    int64_t min_i64;
    int64_t max_i64;
    double min_f64;
    double max_f64;
    bool is_floating;
    bool has_null;
    bool all_null;
    bool committed_exact;

    StorageBlockStats()
        : row_start(0),
          row_count(0),
          has_min_max(false),
          min_i64(0),
          max_i64(0),
          min_f64(0.0),
          max_f64(0.0),
          is_floating(false),
          has_null(true),
          all_null(false),
          committed_exact(false) {}
};

// RAII base handle keeping pinned storage blocks, mmap views, or host staging buffers alive
// for the lifetime of a StorageChunkView.
struct StoragePinGuard {
    virtual ~StoragePinGuard() {}
};

// Format-agnostic validity descriptor (DuckDB LSB bitmask or Parquet RLE/bitpacked def-levels).
struct StorageValidityView {
    StorageValidityEncoding encoding;
    const uint64_t *bitmask_words;
    uint32_t bitmask_bytes;
    const uint8_t *def_levels_ptr;
    uint32_t def_levels_bytes;
    uint8_t max_def_level;
    uint8_t bit_width;

    StorageValidityView()
        : encoding(StorageValidityEncoding::ALL_VALID),
          bitmask_words(nullptr),
          bitmask_bytes(0),
          def_levels_ptr(nullptr),
          def_levels_bytes(0),
          max_def_level(1),
          bit_width(0) {}
};

// Normalized zero-decompression segment/page view returned by CompressedStorageSource.
struct StorageChunkView {
    uint64_t row_start;
    uint32_t row_count;
    StorageEncodingTag encoding;
    TenzzaBlockCodecKind outer_codec;

    uint8_t value_width_bytes;
    bool is_signed;
    bool is_floating;
    bool seg_has_null;
    int64_t const_i64;

    uint8_t bit_width;
    uint8_t has_symtable;
    uint32_t entry_count;
    uint32_t empty_code;
    uint32_t aux_off;

    const uint8_t *data_ptr;
    uint64_t data_bytes;
    uint64_t uncompressed_bytes;

    // Optional file byte range for direct async I/O / GDS transfers.
    uint64_t file_offset;
    uint64_t file_bytes;

    // Optional VARCHAR dictionary/offset index & byte pool views.
    const uint32_t *idx_ptr;
    uint32_t idx_count;
    const uint8_t *bytes_ptr;
    uint32_t bytes_len;

    // Optional FSST 256-entry symbol metadata views.
    const uint64_t *fsst_sym_table;
    const uint8_t *fsst_sym_len;
    const uint8_t *fsst_sym_utf8_len;
    const uint64_t *fsst_sym_has_nl;

    StorageValidityView validity;
    std::shared_ptr<StoragePinGuard> pin_handle;
    std::string fail_reason;

    StorageChunkView()
        : row_start(0),
          row_count(0),
          encoding(StorageEncodingTag::UNSUPPORTED_FAIL_CLOSED),
          outer_codec(TENZZA_CODEC_NONE),
          value_width_bytes(0),
          is_signed(true),
          is_floating(false),
          seg_has_null(true),
          const_i64(0),
          bit_width(0),
          has_symtable(0),
          entry_count(0),
          empty_code(0xFFFFFFFFu),
          aux_off(0),
          data_ptr(nullptr),
          data_bytes(0),
          uncompressed_bytes(0),
          file_offset(0),
          file_bytes(0),
          idx_ptr(nullptr),
          idx_count(0),
          bytes_ptr(nullptr),
          bytes_len(0),
          fsst_sym_table(nullptr),
          fsst_sym_len(nullptr),
          fsst_sym_utf8_len(nullptr),
          fsst_sym_has_nl(nullptr) {}
};

struct IoReadRequest {
    int fd;
    uint64_t file_offset;
    uint64_t byte_length;
    void *dst_buffer;
    bool dst_is_device;

    IoReadRequest()
        : fd(-1), file_offset(0), byte_length(0), dst_buffer(nullptr), dst_is_device(false) {}
};

// Runtime-probed asynchronous file I/O transport (native GDS -> io_uring -> POSIX pread pool).
class AsyncIoTransport {
public:
    virtual ~AsyncIoTransport() {}

    virtual IoTransportKind Kind() const = 0;
    virtual const char *KindName() const = 0;

    virtual bool ReadBatch(const std::vector<IoReadRequest> &requests,
                           std::string *error_out = nullptr) = 0;

    virtual bool ReadRange(int fd, uint64_t file_offset, uint64_t byte_length, void *dst_buffer,
                           bool dst_is_device = false, std::string *error_out = nullptr) {
        IoReadRequest req;
        req.fd = fd;
        req.file_offset = file_offset;
        req.byte_length = byte_length;
        req.dst_buffer = dst_buffer;
        req.dst_is_device = dst_is_device;
        std::vector<IoReadRequest> batch;
        batch.push_back(req);
        return ReadBatch(batch, error_out);
    }
};

// Probes the fastest safe transport for `sample_path` (gds -> io_uring -> pread).
std::shared_ptr<AsyncIoTransport> CreateBestAsyncIoTransport(
    const std::string &sample_path = std::string());

// Unified read-only compressed storage adapter interface implemented by DuckDB 1.3.0,
// Parquet, and Vortex storage adapters.
class CompressedStorageSource {
public:
    virtual ~CompressedStorageSource() {}

    virtual StorageBackendKind BackendKind() const = 0;
    virtual IoTransportKind TransportKind() const = 0;
    virtual uint64_t GetTableIdentityHash() const = 0;
    virtual uint64_t GetTotalRowCount() const = 0;
    virtual uint32_t GetColumnCount() const = 0;
    virtual uint32_t GetBlockCount() const = 0;

    // Metadata-only ZoneMap / statistics probe (must perform zero data-block reads or pins).
    virtual bool GetBlockStats(uint32_t block_idx, uint32_t col_idx,
                               StorageBlockStats &out) const = 0;

    // Metadata-only outer block codec probe (must perform zero data-block reads or pins).
    virtual bool GetColumnBlockCodec(uint32_t block_idx, uint32_t col_idx,
                                     TenzzaBlockCodecKind &codec_out,
                                     std::string *fail_reason = nullptr) const {
        (void)block_idx;
        (void)col_idx;
        (void)fail_reason;
        codec_out = TENZZA_CODEC_NONE;
        return true;
    }

    // Pins one block/row-group column into normalized compressed segment/page views.
    // Returns false and populates `fail_reason` (or marks chunk UNSUPPORTED_FAIL_CLOSED) when
    // an unsupported encoding/codec/overflow requires fail-closed fallback.
    virtual bool PinCompressedSegment(uint32_t block_idx, uint32_t col_idx,
                                      std::vector<StorageChunkView> &out_chunks,
                                      std::string *fail_reason = nullptr) const = 0;

    // Optional coalesced batch pin across multiple (block_idx, col_idx) pairs.
    // Default implementation delegates sequentially to PinCompressedSegment.
    virtual bool PinCompressedSegmentsBatch(
        const std::vector<std::pair<uint32_t, uint32_t>> &block_col_pairs,
        std::vector<std::vector<StorageChunkView>> &out_per_pair,
        std::string *fail_reason = nullptr) const {
        out_per_pair.clear();
        out_per_pair.resize(block_col_pairs.size());
        for (size_t i = 0; i < block_col_pairs.size(); ++i) {
            if (!PinCompressedSegment(block_col_pairs[i].first, block_col_pairs[i].second,
                                      out_per_pair[i], fail_reason)) {
                return false;
            }
        }
        return true;
    }

    virtual bool SupportsDirectGpuCompressed() const { return true; }
};

} // namespace tenzza
} // namespace duckdb
