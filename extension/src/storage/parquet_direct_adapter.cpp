// SPDX-License-Identifier: Apache-2.0
// Zero-Arrow, fail-closed direct Parquet compressed storage adapter.
// Supports LocalFileMetadataCache reuse, optional O_DIRECT (4 KiB aligned with automatic
// buffered fallback), cross-column range-coalesced PinCompressedSegmentsBatch, BYTE_STREAM_SPLIT,
// local multi-file/hive_partitioning/union_by_name eligibility, and selective page pinning.
// Strict -std=c++11; uses DuckDB's in-tree Parquet Thrift headers/symbols with zero patches.

#include "storage/parquet_direct_adapter.hpp"

#include "compat/duckdb_host_cast.hpp"
#include "storage/local_file_metadata_cache.hpp"
#include "storage/parquet_skip_index.hpp"

#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "parquet_reader.hpp"
#include "parquet_types.h"
#include "thrift/protocol/TCompactProtocol.h"
#include "thrift/transport/TVirtualTransport.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/vfs.h>
#endif

namespace duckdb {
namespace tenzza {

namespace {

static const char kParquetMagic[4] = {'P', 'A', 'R', '1'};
static const char kParquetEncryptedMagic[4] = {'P', 'A', 'R', 'E'};
static const uint64_t kMaxFooterBytes = 256ULL * 1024ULL * 1024ULL;
static const uint64_t kInitialTailReadBytes = 64ULL * 1024ULL;
static const uint64_t kDirectIoMinFileBytes = 1024ULL * 1024ULL; // 1 MiB
static const uint64_t kDirectIoAlignment = 4096ULL;
static const uint64_t kCoalesceGapBytes = 128ULL * 1024ULL;      // 128 KiB
static const uint64_t kMaxCoalescedSpanBytes = 8ULL * 1024ULL * 1024ULL; // 8 MiB

static bool Fail(std::string *out, const std::string &msg) {
    if (out) { *out = msg; }
    return false;
}

static bool FailChunks(std::vector<StorageChunkView> &chunks, std::string *out,
                       const std::string &msg) {
    chunks.clear();
    return Fail(out, msg);
}

// Zero-copy, header-only Thrift read transport over a raw byte slice.
class ReadSliceTransport
    : public apache::thrift::transport::TVirtualTransport<ReadSliceTransport> {
public:
    ReadSliceTransport(const uint8_t *data, uint32_t len) : data_(data), len_(len), pos_(0u) {}
    bool isOpen() const override { return true; }
    bool peek() override { return pos_ < len_; }

    uint32_t read(uint8_t *buf, uint32_t len) {
        const uint32_t avail = len_ - pos_;
        const uint32_t take = (len < avail) ? len : avail;
        if (take > 0u) {
            std::memcpy(buf, data_ + pos_, take);
            pos_ += take;
        }
        return take;
    }

    uint32_t readAll(uint8_t *buf, uint32_t len) {
        if (len > len_ - pos_) {
            throw std::runtime_error("unexpected EOF while decoding Parquet Thrift metadata");
        }
        if (len > 0u) {
            std::memcpy(buf, data_ + pos_, len);
            pos_ += len;
        }
        return len;
    }

    uint32_t Position() const { return pos_; }

private:
    const uint8_t *data_;
    uint32_t len_;
    uint32_t pos_;
};

static std::string ToLowerStr(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    }
    return out;
}

static bool StartsWithInsensitive(const std::string &s, const char *prefix) {
    const size_t n = std::strlen(prefix);
    if (s.size() < n) { return false; }
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

static bool EnvAllowsDirectIo(const char *env_name) {
    const char *raw = std::getenv(env_name);
    if (!raw || raw[0] == '\0') {
        return true;
    }
    const std::string low = ToLowerStr(std::string(raw));
    return !(low == "0" || low == "false" || low == "off" || low == "no");
}

static int TryOpenDirectFd(const std::string &path, uint64_t file_size) {
#if defined(__linux__) && defined(O_DIRECT)
    if (file_size < kDirectIoMinFileBytes || !EnvAllowsDirectIo("TENZZA_PARQUET_DIRECT_IO")) {
        return -1;
    }
    struct statfs sfs;
    if (::statfs(path.c_str(), &sfs) != 0) {
        return -1;
    }
    const uint64_t fs_type = static_cast<uint64_t>(sfs.f_type);
    static const uint64_t kTmpfsMagic = 0x01021994ULL;
    static const uint64_t kRamfsMagic = 0x858458f6ULL;
    static const uint64_t kOverlayfsMagic = 0x794c7630ULL;
    static const uint64_t kV9fsMagic = 0x01021997ULL;
    static const uint64_t kFuseMagic = 0x65735546ULL;
    if (fs_type == kTmpfsMagic || fs_type == kRamfsMagic ||
        fs_type == kOverlayfsMagic || fs_type == kV9fsMagic || fs_type == kFuseMagic) {
        return -1;
    }
    int flags = O_RDONLY | O_DIRECT;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int dfd = ::open(path.c_str(), flags);
    if (dfd < 0) {
        return -1;
    }
    void *probe = nullptr;
    if (::posix_memalign(&probe, kDirectIoAlignment, kDirectIoAlignment) != 0 || !probe) {
        ::close(dfd);
        return -1;
    }
    const ssize_t n = ::pread(dfd, probe, kDirectIoAlignment, 0);
    std::free(probe);
    if (n != static_cast<ssize_t>(kDirectIoAlignment)) {
        ::close(dfd);
        return -1;
    }
    return dfd;
#else
    (void)path;
    (void)file_size;
    return -1;
#endif
}

struct AlignedIoBuffer {
    uint8_t *data;
    size_t capacity;

    AlignedIoBuffer() : data(nullptr), capacity(0u) {}
    ~AlignedIoBuffer() { Reset(); }

    void Reset() {
        if (data) {
            std::free(data);
            data = nullptr;
        }
        capacity = 0u;
    }

    bool Allocate(size_t bytes, bool align_4k) {
        Reset();
        if (bytes == 0u) {
            return true;
        }
        if (align_4k) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
            const size_t padded =
                (bytes + static_cast<size_t>(kDirectIoAlignment - 1ULL)) &
                ~static_cast<size_t>(kDirectIoAlignment - 1ULL);
            void *raw = nullptr;
            if (::posix_memalign(&raw, static_cast<size_t>(kDirectIoAlignment), padded) != 0 ||
                !raw) {
                return false;
            }
            data = static_cast<uint8_t *>(raw);
            capacity = padded;
            return true;
#endif
        }
        data = static_cast<uint8_t *>(std::malloc(bytes));
        if (!data) {
            return false;
        }
        capacity = bytes;
        return true;
    }

private:
    AlignedIoBuffer(const AlignedIoBuffer &) = delete;
    AlignedIoBuffer &operator=(const AlignedIoBuffer &) = delete;
};

struct CoalescedSpanSlice {
    std::shared_ptr<AlignedIoBuffer> buf;
    size_t offset_in_buf;
    size_t length;

    CoalescedSpanSlice() : offset_in_buf(0u), length(0u) {}
};

static bool ReadSpansCoalescedBuffers(int buffered_fd, int direct_fd, uint64_t file_size,
                                      const std::shared_ptr<AsyncIoTransport> &transport,
                                      const std::vector<std::pair<uint64_t, uint64_t> > &spans,
                                      std::vector<CoalescedSpanSlice> &out_slices,
                                      std::string *fail_reason) {
    out_slices.clear();
    out_slices.resize(spans.size());
    if (spans.empty()) {
        return true;
    }
    if (!transport) {
        return Fail(fail_reason, "missing AsyncIoTransport");
    }

    struct IndexedSpan {
        size_t orig_idx;
        uint64_t off;
        uint64_t len;
    };
    std::vector<IndexedSpan> sorted;
    sorted.reserve(spans.size());
    for (size_t i = 0u; i < spans.size(); ++i) {
        const uint64_t off = spans[i].first;
        const uint64_t len = spans[i].second;
        if (len == 0ULL) {
            continue;
        }
        if (off > file_size || len > file_size - off) {
            return Fail(fail_reason, "Parquet I/O span exceeds file bounds");
        }
        IndexedSpan is;
        is.orig_idx = i;
        is.off = off;
        is.len = len;
        sorted.push_back(is);
    }
    if (sorted.empty()) {
        return true;
    }

    std::sort(sorted.begin(), sorted.end(),
              [](const IndexedSpan &a, const IndexedSpan &b) {
                  return (a.off != b.off) ? (a.off < b.off) : (a.len < b.len);
              });

    struct CoalescedGroup {
        uint64_t start;
        uint64_t end;
        uint64_t read_off;
        uint64_t read_len;
        bool use_direct;
        size_t first_sorted_idx;
        size_t end_sorted_idx;
        std::shared_ptr<AlignedIoBuffer> buf;
    };

    std::vector<CoalescedGroup> groups;
    const uint64_t direct_safe_limit = file_size & ~(kDirectIoAlignment - 1ULL);

    size_t idx = 0u;
    while (idx < sorted.size()) {
        CoalescedGroup g;
        g.start = sorted[idx].off;
        g.end = sorted[idx].off + sorted[idx].len;
        g.first_sorted_idx = idx;
        ++idx;
        while (idx < sorted.size()) {
            const uint64_t next_off = sorted[idx].off;
            const uint64_t next_end = next_off + sorted[idx].len;
            const uint64_t merged_end = std::max(g.end, next_end);
            const bool gap_ok = (next_off <= g.end) || (next_off - g.end < kCoalesceGapBytes);
            const bool size_ok = (merged_end - g.start) <= kMaxCoalescedSpanBytes;
            if (!gap_ok || !size_ok) {
                break;
            }
            g.end = merged_end;
            ++idx;
        }
        g.end_sorted_idx = idx;

        const uint64_t aligned_start = g.start & ~(kDirectIoAlignment - 1ULL);
        const uint64_t aligned_end =
            (g.end + (kDirectIoAlignment - 1ULL)) & ~(kDirectIoAlignment - 1ULL);
        g.use_direct = (direct_fd >= 0) && (aligned_end <= direct_safe_limit);
        if (g.use_direct) {
            g.read_off = aligned_start;
            g.read_len = aligned_end - aligned_start;
        } else {
            g.read_off = g.start;
            g.read_len = g.end - g.start;
        }
        g.buf.reset(new AlignedIoBuffer());
        if (!g.buf->Allocate(static_cast<size_t>(g.read_len), g.use_direct)) {
            return Fail(fail_reason, "failed to allocate coalesced Parquet I/O buffer");
        }
        groups.push_back(g);
    }

    std::vector<IoReadRequest> reqs(groups.size());
    bool any_direct = false;
    for (size_t gi = 0u; gi < groups.size(); ++gi) {
        reqs[gi].fd = groups[gi].use_direct ? direct_fd : buffered_fd;
        reqs[gi].file_offset = groups[gi].read_off;
        reqs[gi].byte_length = groups[gi].read_len;
        reqs[gi].dst_buffer = groups[gi].buf->data;
        reqs[gi].dst_is_device = false;
        if (groups[gi].use_direct) {
            any_direct = true;
        }
    }

    std::string io_err;
    if (!transport->ReadBatch(reqs, &io_err)) {
        if (any_direct && buffered_fd >= 0) {
            // Seamless buffered fallback if O_DIRECT fails at runtime on a filesystem quirk.
            for (size_t gi = 0u; gi < groups.size(); ++gi) {
                reqs[gi].fd = buffered_fd;
            }
            io_err.clear();
            if (!transport->ReadBatch(reqs, &io_err)) {
                return Fail(fail_reason, "async I/O batch read failed for Parquet: " + io_err);
            }
        } else {
            return Fail(fail_reason, "async I/O batch read failed for Parquet: " + io_err);
        }
    }

    for (size_t gi = 0u; gi < groups.size(); ++gi) {
        const CoalescedGroup &g = groups[gi];
        for (size_t si = g.first_sorted_idx; si < g.end_sorted_idx; ++si) {
            const IndexedSpan &sp = sorted[si];
            CoalescedSpanSlice &sl = out_slices[sp.orig_idx];
            sl.buf = g.buf;
            sl.offset_in_buf = static_cast<size_t>(sp.off - g.read_off);
            sl.length = static_cast<size_t>(sp.len);
        }
    }
    return true;
}

static bool IsNestedLogicalType(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::LIST:
    case LogicalTypeId::STRUCT:
    case LogicalTypeId::MAP:
    case LogicalTypeId::ARRAY:
    case LogicalTypeId::UNION:
        return true;
    default:
        return type.IsNested();
    }
}

static uint8_t BitWidthForMaxLevel(uint8_t max_level) {
    uint8_t width = 0u;
    for (uint32_t v = static_cast<uint32_t>(max_level); v > 0u; v >>= 1u) { ++width; }
    return width;
}

static uint64_t Fnv1a64Update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static bool MapParquetCodec(duckdb_parquet::CompressionCodec::type codec,
                            TenzzaBlockCodecKind &out_codec, std::string *fail_reason) {
    switch (codec) {
    case duckdb_parquet::CompressionCodec::UNCOMPRESSED: out_codec = TENZZA_CODEC_NONE; return true;
    case duckdb_parquet::CompressionCodec::SNAPPY:       out_codec = TENZZA_CODEC_SNAPPY; return true;
    case duckdb_parquet::CompressionCodec::LZ4_RAW:      out_codec = TENZZA_CODEC_LZ4_RAW; return true;
    case duckdb_parquet::CompressionCodec::ZSTD:         out_codec = TENZZA_CODEC_ZSTD; return true;
    case duckdb_parquet::CompressionCodec::GZIP:         out_codec = TENZZA_CODEC_GZIP; return true;
    case duckdb_parquet::CompressionCodec::BROTLI:       return Fail(fail_reason, "unsupported parquet outer codec: BROTLI");
    case duckdb_parquet::CompressionCodec::LZO:          return Fail(fail_reason, "unsupported parquet outer codec: LZO");
    case duckdb_parquet::CompressionCodec::LZ4:          return Fail(fail_reason, "unsupported parquet outer codec: deprecated LZ4 framing");
    default:                                             return Fail(fail_reason, "unsupported parquet outer codec");
    }
}

static ParquetPhysicalType MapPhysicalType(duckdb_parquet::Type::type t) {
    switch (t) {
    case duckdb_parquet::Type::BOOLEAN:              return ParquetPhysicalType::BOOLEAN;
    case duckdb_parquet::Type::INT32:                return ParquetPhysicalType::INT32;
    case duckdb_parquet::Type::INT64:                return ParquetPhysicalType::INT64;
    case duckdb_parquet::Type::INT96:                return ParquetPhysicalType::INT96;
    case duckdb_parquet::Type::FLOAT:                return ParquetPhysicalType::FLOAT;
    case duckdb_parquet::Type::DOUBLE:               return ParquetPhysicalType::DOUBLE;
    case duckdb_parquet::Type::BYTE_ARRAY:           return ParquetPhysicalType::BYTE_ARRAY;
    case duckdb_parquet::Type::FIXED_LEN_BYTE_ARRAY: return ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY;
    default:                                         return ParquetPhysicalType::UNKNOWN;
    }
}

static bool IsByteStreamSplitAllowedForColumn(const ParquetColumnInfo &col) {
    switch (col.physical_type) {
    case ParquetPhysicalType::INT32:
    case ParquetPhysicalType::INT64:
    case ParquetPhysicalType::FLOAT:
    case ParquetPhysicalType::DOUBLE:
        return true;
    case ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY:
        return col.type_length > 0;
    default:
        return false;
    }
}

static bool DecodeBigEndianSignedInt64(const uint8_t *bytes, size_t len, int64_t &out) {
    if (!bytes || len == 0u) { return false; }
    const bool neg = (bytes[0] & 0x80u) != 0u;
    if (len > 8u) {
        const uint8_t sign_byte = neg ? 0xFFu : 0x00u;
        for (size_t i = 0; i < len - 8u; ++i) {
            if (bytes[i] != sign_byte) { return false; }
        }
        if (((bytes[len - 8u] & 0x80u) != 0u) != neg) { return false; }
    }
    uint64_t acc = neg ? ~uint64_t(0) : uint64_t(0);
    const size_t start = (len > 8u) ? (len - 8u) : 0u;
    for (size_t i = start; i < len; ++i) {
        acc = (acc << 8u) | static_cast<uint64_t>(bytes[i]);
    }
    std::memcpy(&out, &acc, sizeof(int64_t));
    return true;
}

static bool ReadUleb128(const uint8_t *src, size_t len, size_t &pos, uint64_t &out) {
    uint64_t result = 0ULL;
    for (unsigned shift = 0u; pos < len && shift < 64u; shift += 7u) {
        const uint8_t b = src[pos++];
        result |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0u) {
            out = result;
            return true;
        }
    }
    return false;
}

static bool ReadZigZagSleb128(const uint8_t *src, size_t len, size_t &pos, int64_t &out) {
    uint64_t u = 0ULL;
    if (!ReadUleb128(src, len, pos, u)) { return false; }
    const uint64_t decoded = (u >> 1u) ^ (~(u & 1ULL) + 1ULL);
    std::memcpy(&out, &decoded, sizeof(int64_t));
    return true;
}

static bool DecodeRleBitPackedStream(const uint8_t *src, size_t len, uint8_t bit_width,
                                     uint32_t num_values, std::vector<uint32_t> &out,
                                     std::string *error_out) {
    out.clear();
    out.reserve(num_values);
    if (num_values == 0u) { return true; }
    if (bit_width > 32u) { return Fail(error_out, "RLE/bitpacked bit_width exceeds 32"); }
    if (!src && len > 0u) { return Fail(error_out, "null RLE/bitpacked input buffer"); }

    size_t pos = 0u;
    const uint32_t byte_width = (static_cast<uint32_t>(bit_width) + 7u) / 8u;
    const uint64_t value_mask =
        (bit_width == 32u) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);

    while (out.size() < num_values) {
        if (pos >= len) { return Fail(error_out, "truncated Parquet RLE/bitpacked stream"); }
        uint64_t header = 0ULL;
        if (!ReadUleb128(src, len, pos, header)) {
            return Fail(error_out, "invalid varint header in Parquet RLE/bitpacked stream");
        }
        if ((header & 1ULL) == 0ULL) {
            const uint64_t run_len = header >> 1u;
            if (pos + byte_width > len) {
                return Fail(error_out, "truncated RLE run value in Parquet stream");
            }
            uint32_t val = 0u;
            for (uint32_t b = 0u; b < byte_width; ++b) {
                val |= static_cast<uint32_t>(src[pos++]) << (b * 8u);
            }
            val = static_cast<uint32_t>(static_cast<uint64_t>(val) & value_mask);
            const size_t take = static_cast<size_t>(
                std::min<uint64_t>(run_len, static_cast<uint64_t>(num_values - out.size())));
            out.insert(out.end(), take, val);
        } else {
            const uint64_t num_groups = header >> 1u;
            const uint64_t total_vals = num_groups * 8ULL;
            const uint64_t packed_bytes = num_groups * static_cast<uint64_t>(bit_width);
            if (pos + packed_bytes > len) {
                return Fail(error_out, "truncated bit-packed run in Parquet stream");
            }
            const uint8_t *run_ptr = src + pos;
            pos += static_cast<size_t>(packed_bytes);
            const uint64_t emit =
                std::min<uint64_t>(total_vals, static_cast<uint64_t>(num_values - out.size()));
            if (bit_width == 0u) {
                out.insert(out.end(), static_cast<size_t>(emit), 0u);
            } else {
                uint64_t bit_pos = 0ULL;
                for (uint64_t k = 0ULL; k < emit; ++k) {
                    const size_t byte_idx = static_cast<size_t>(bit_pos >> 3u);
                    const unsigned bit_off = static_cast<unsigned>(bit_pos & 7u);
                    uint64_t word = 0ULL;
                    const size_t avail =
                        std::min<size_t>(8u, static_cast<size_t>(packed_bytes) - byte_idx);
                    std::memcpy(&word, run_ptr + byte_idx, avail);
                    out.push_back(static_cast<uint32_t>((word >> bit_off) & value_mask));
                    bit_pos += bit_width;
                }
            }
        }
    }
    return true;
}

static bool DecodeDeltaBinaryPacked(const uint8_t *src, size_t len, uint32_t expected_values,
                                    std::vector<int64_t> &out, std::string *error_out,
                                    size_t *bytes_consumed_out = nullptr) {
    out.clear();
    out.reserve(expected_values);
    if (expected_values == 0u) { return true; }
    if (!src || len == 0u) { return Fail(error_out, "empty DELTA_BINARY_PACKED payload"); }

    size_t pos = 0u;
    uint64_t block_size = 0ULL, miniblock_count = 0ULL, total_count = 0ULL;
    int64_t first_val = 0;
    if (!ReadUleb128(src, len, pos, block_size) || !ReadUleb128(src, len, pos, miniblock_count) ||
        !ReadUleb128(src, len, pos, total_count) || !ReadZigZagSleb128(src, len, pos, first_val)) {
        return Fail(error_out, "invalid DELTA_BINARY_PACKED header");
    }
    if (miniblock_count == 0ULL || block_size == 0ULL || (block_size % miniblock_count) != 0ULL) {
        return Fail(error_out, "invalid DELTA_BINARY_PACKED block geometry");
    }
    if (total_count < expected_values) {
        return Fail(error_out, "DELTA_BINARY_PACKED total_value_count smaller than expected");
    }
    const uint64_t vals_per_mini = block_size / miniblock_count;
    if ((vals_per_mini % 8ULL) != 0ULL) {
        return Fail(error_out, "DELTA_BINARY_PACKED miniblock size must be a multiple of 8");
    }

    uint64_t cur_u = static_cast<uint64_t>(first_val);
    out.push_back(first_val);

    while (out.size() < expected_values) {
        int64_t min_delta = 0;
        if (!ReadZigZagSleb128(src, len, pos, min_delta)) {
            return Fail(error_out, "truncated DELTA_BINARY_PACKED min_delta");
        }
        if (pos + miniblock_count > len) {
            return Fail(error_out, "truncated DELTA_BINARY_PACKED bit-width array");
        }
        const uint8_t *widths = src + pos;
        pos += static_cast<size_t>(miniblock_count);

        for (uint64_t mb = 0ULL; mb < miniblock_count && out.size() < expected_values; ++mb) {
            const uint8_t bw = widths[mb];
            if (bw > 64u) { return Fail(error_out, "DELTA_BINARY_PACKED bit width > 64"); }
            const uint64_t mb_bytes = (vals_per_mini * static_cast<uint64_t>(bw)) / 8ULL;
            if (pos + mb_bytes > len) {
                return Fail(error_out, "truncated DELTA_BINARY_PACKED miniblock data");
            }
            const uint8_t *mb_ptr = src + pos;
            pos += static_cast<size_t>(mb_bytes);

            const uint64_t mask = (bw == 64u) ? ~uint64_t(0) : ((1ULL << bw) - 1ULL);
            uint64_t bit_pos = 0ULL;
            for (uint64_t i = 0ULL; i < vals_per_mini && out.size() < expected_values; ++i) {
                uint64_t udelta = 0ULL;
                if (bw > 0u) {
                    const size_t byte_idx = static_cast<size_t>(bit_pos >> 3u);
                    const unsigned bit_off = static_cast<unsigned>(bit_pos & 7u);
                    uint64_t lo = 0ULL;
                    const size_t n_lo =
                        std::min<size_t>(8u, static_cast<size_t>(mb_bytes) - byte_idx);
                    std::memcpy(&lo, mb_ptr + byte_idx, n_lo);
                    udelta = lo >> bit_off;
                    if (bit_off + bw > 64u && byte_idx + 8u < mb_bytes) {
                        udelta |= static_cast<uint64_t>(mb_ptr[byte_idx + 8u]) << (64u - bit_off);
                    }
                    udelta &= mask;
                    bit_pos += bw;
                }
                cur_u += static_cast<uint64_t>(min_delta) + udelta;
                int64_t signed_val = 0;
                std::memcpy(&signed_val, &cur_u, sizeof(int64_t));
                out.push_back(signed_val);
            }
        }
    }
    if (bytes_consumed_out) { *bytes_consumed_out = pos; }
    return true;
}

struct ParquetBufferPinGuard : public StoragePinGuard {
    std::shared_ptr<AlignedIoBuffer> coalesced_buf;
    std::vector<uint8_t> dict_owned_bytes;
    std::vector<std::vector<uint8_t> > owned_page_buffers;
    ParquetDictionaryPageView dict_view;
    ParquetPhysicalType physical_type;
    int32_t type_length;
    bool is_signed;
    bool is_floating;
    bool is_decimal;

    ParquetBufferPinGuard()
        : physical_type(ParquetPhysicalType::UNKNOWN),
          type_length(0),
          is_signed(true),
          is_floating(false),
          is_decimal(false) {}
};

static bool WalkSchemaTree(const duckdb::vector<duckdb_parquet::SchemaElement> &schema,
                           size_t &idx, uint32_t depth, uint8_t cur_def, uint8_t cur_rep,
                           bool ancestor_nested, const std::string &prefix,
                           std::vector<ParquetColumnInfo> &leaves) {
    if (idx >= schema.size()) { return false; }
    const duckdb_parquet::SchemaElement &elem = schema[idx++];

    uint8_t next_def = cur_def;
    uint8_t next_rep = cur_rep;
    if (depth > 0u && elem.__isset.repetition_type) {
        if (elem.repetition_type != duckdb_parquet::FieldRepetitionType::REQUIRED) { ++next_def; }
        if (elem.repetition_type == duckdb_parquet::FieldRepetitionType::REPEATED) { ++next_rep; }
    }

    const std::string full_name =
        (depth == 0u) ? std::string() : (prefix.empty() ? elem.name : (prefix + "." + elem.name));
    const bool is_group = (depth == 0u) || (elem.__isset.num_children && elem.num_children > 0);
    if (is_group) {
        const int32_t n_children = elem.__isset.num_children ? elem.num_children : 0;
        if (n_children < 0) { return false; }
        bool child_nested = ancestor_nested || (depth >= 1u) || (next_rep > 0u);
        if (elem.__isset.converted_type &&
            (elem.converted_type == duckdb_parquet::ConvertedType::LIST ||
             elem.converted_type == duckdb_parquet::ConvertedType::MAP ||
             elem.converted_type == duckdb_parquet::ConvertedType::MAP_KEY_VALUE)) {
            child_nested = true;
        }
        if (elem.__isset.logicalType &&
            (elem.logicalType.__isset.LIST || elem.logicalType.__isset.MAP)) {
            child_nested = true;
        }
        for (int32_t c = 0; c < n_children; ++c) {
            if (!WalkSchemaTree(schema, idx, depth + 1u, next_def, next_rep, child_nested,
                                full_name, leaves)) {
                return false;
            }
        }
        return true;
    }

    ParquetColumnInfo col;
    col.col_idx = static_cast<uint32_t>(leaves.size());
    col.name = full_name;
    col.physical_type =
        elem.__isset.type ? MapPhysicalType(elem.type) : ParquetPhysicalType::UNKNOWN;
    col.type_length = elem.__isset.type_length ? elem.type_length : 0;
    col.max_def_level = next_def;
    col.max_rep_level = next_rep;
    col.is_nested = ancestor_nested || (depth > 1u) || (next_rep > 0u);
    col.is_floating = (col.physical_type == ParquetPhysicalType::FLOAT ||
                       col.physical_type == ParquetPhysicalType::DOUBLE);
    col.is_decimal =
        (elem.__isset.logicalType && elem.logicalType.__isset.DECIMAL) ||
        (elem.__isset.converted_type &&
         elem.converted_type == duckdb_parquet::ConvertedType::DECIMAL);
    if (elem.__isset.logicalType && elem.logicalType.__isset.DECIMAL) {
        col.decimal_precision = elem.logicalType.DECIMAL.precision;
        col.decimal_scale = elem.logicalType.DECIMAL.scale;
    } else if (col.is_decimal) {
        col.decimal_precision = elem.__isset.precision ? elem.precision : 0;
        col.decimal_scale = elem.__isset.scale ? elem.scale : 0;
    }
    col.is_varchar = (col.physical_type == ParquetPhysicalType::BYTE_ARRAY && !col.is_decimal);
    col.is_signed = true;
    if (elem.__isset.logicalType && elem.logicalType.__isset.INTEGER) {
        col.is_signed = elem.logicalType.INTEGER.isSigned;
    } else if (elem.__isset.converted_type) {
        const duckdb_parquet::ConvertedType::type ct = elem.converted_type;
        if (ct == duckdb_parquet::ConvertedType::UINT_8 ||
            ct == duckdb_parquet::ConvertedType::UINT_16 ||
            ct == duckdb_parquet::ConvertedType::UINT_32 ||
            ct == duckdb_parquet::ConvertedType::UINT_64) {
            col.is_signed = false;
        }
    }

    switch (col.physical_type) {
    case ParquetPhysicalType::BOOLEAN: col.value_width_bytes = 1u; col.is_signed = false; break;
    case ParquetPhysicalType::INT32:
    case ParquetPhysicalType::FLOAT:   col.value_width_bytes = 4u; break;
    case ParquetPhysicalType::INT64:
    case ParquetPhysicalType::DOUBLE:  col.value_width_bytes = 8u; break;
    case ParquetPhysicalType::INT96:   col.value_width_bytes = 12u; break;
    case ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY:
        col.value_width_bytes = (col.type_length > 0 && col.type_length <= 255)
                                    ? static_cast<uint8_t>(col.type_length)
                                    : 0u;
        break;
    default: col.value_width_bytes = 0u; break;
    }
    leaves.push_back(col);
    return true;
}

static bool ExtractMinMaxFromStatBytes(const ParquetColumnInfo &col, const std::string &min_bytes,
                                       const std::string &max_bytes, StorageBlockStats &out) {
    if (min_bytes.empty() || max_bytes.empty()) { return false; }
    const uint8_t *mn_p = reinterpret_cast<const uint8_t *>(min_bytes.data());
    const uint8_t *mx_p = reinterpret_cast<const uint8_t *>(max_bytes.data());
    const size_t mn_n = min_bytes.size();
    const size_t mx_n = max_bytes.size();

    if (col.is_decimal &&
        (col.physical_type == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY ||
         col.physical_type == ParquetPhysicalType::BYTE_ARRAY)) {
        int64_t mn = 0, mx = 0;
        if (!DecodeBigEndianSignedInt64(mn_p, mn_n, mn) ||
            !DecodeBigEndianSignedInt64(mx_p, mx_n, mx) || mn > mx) {
            return false;
        }
        out.is_floating = false;
        out.min_i64 = mn;
        out.max_i64 = mx;
        out.has_min_max = true;
        return true;
    }

    switch (col.physical_type) {
    case ParquetPhysicalType::BOOLEAN: {
        if (mn_n != 1u || mx_n != 1u) { return false; }
        const int64_t mn = (mn_p[0] != 0u) ? 1 : 0;
        const int64_t mx = (mx_p[0] != 0u) ? 1 : 0;
        if (mn > mx) { return false; }
        out.is_floating = false; out.min_i64 = mn; out.max_i64 = mx; out.has_min_max = true;
        return true;
    }
    case ParquetPhysicalType::INT32: {
        if (mn_n != 4u || mx_n != 4u) { return false; }
        if (col.is_signed) {
            int32_t mn = 0, mx = 0;
            std::memcpy(&mn, mn_p, 4u); std::memcpy(&mx, mx_p, 4u);
            if (mn > mx) { return false; }
            out.min_i64 = static_cast<int64_t>(mn); out.max_i64 = static_cast<int64_t>(mx);
        } else {
            uint32_t mn = 0u, mx = 0u;
            std::memcpy(&mn, mn_p, 4u); std::memcpy(&mx, mx_p, 4u);
            if (mn > mx) { return false; }
            out.min_i64 = static_cast<int64_t>(mn); out.max_i64 = static_cast<int64_t>(mx);
        }
        out.is_floating = false; out.has_min_max = true;
        return true;
    }
    case ParquetPhysicalType::INT64: {
        if (mn_n != 8u || mx_n != 8u) { return false; }
        if (col.is_signed) {
            int64_t mn = 0, mx = 0;
            std::memcpy(&mn, mn_p, 8u); std::memcpy(&mx, mx_p, 8u);
            if (mn > mx) { return false; }
            out.min_i64 = mn; out.max_i64 = mx;
        } else {
            uint64_t mn = 0ULL, mx = 0ULL;
            std::memcpy(&mn, mn_p, 8u); std::memcpy(&mx, mx_p, 8u);
            const uint64_t lim = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
            if (mn > mx || mn > lim || mx > lim) { return false; }
            out.min_i64 = static_cast<int64_t>(mn); out.max_i64 = static_cast<int64_t>(mx);
        }
        out.is_floating = false; out.has_min_max = true;
        return true;
    }
    case ParquetPhysicalType::FLOAT: {
        if (mn_n != 4u || mx_n != 4u) { return false; }
        float mn = 0.0f, mx = 0.0f;
        std::memcpy(&mn, mn_p, 4u); std::memcpy(&mx, mx_p, 4u);
        if (std::isnan(mn) || std::isnan(mx) || mn > mx) { return false; }
        out.is_floating = true;
        out.min_f64 = static_cast<double>(mn); out.max_f64 = static_cast<double>(mx);
        out.has_min_max = true;
        return true;
    }
    case ParquetPhysicalType::DOUBLE: {
        if (mn_n != 8u || mx_n != 8u) { return false; }
        double mn = 0.0, mx = 0.0;
        std::memcpy(&mn, mn_p, 8u); std::memcpy(&mx, mx_p, 8u);
        if (std::isnan(mn) || std::isnan(mx) || mn > mx) { return false; }
        out.is_floating = true; out.min_f64 = mn; out.max_f64 = mx; out.has_min_max = true;
        return true;
    }
    default:
        return false;
    }
}

static bool PopulateDataPageChunkView(const duckdb_parquet::PageHeader &page_hdr,
                                      const uint8_t *payload_ptr, uint64_t payload_file_off,
                                      uint64_t comp_sz, uint64_t uncomp_sz,
                                      TenzzaBlockCodecKind chunk_codec,
                                      const ParquetColumnInfo &col,
                                      const duckdb_parquet::ColumnMetaData &cmd,
                                      int64_t rg_num_rows, uint64_t row_start,
                                      const std::shared_ptr<ParquetBufferPinGuard> &guard,
                                      StorageChunkView &chunk, std::string *fail_reason) {
    const bool is_v2 = (page_hdr.type == duckdb_parquet::PageType::DATA_PAGE_V2);
    if ((is_v2 && !page_hdr.__isset.data_page_header_v2) ||
        (!is_v2 && !page_hdr.__isset.data_page_header)) {
        return Fail(fail_reason, "missing DataPageHeader");
    }
    const int32_t page_num_values =
        is_v2 ? page_hdr.data_page_header_v2.num_values : page_hdr.data_page_header.num_values;
    const duckdb_parquet::Encoding::type page_enc =
        is_v2 ? page_hdr.data_page_header_v2.encoding : page_hdr.data_page_header.encoding;
    if (page_num_values < 0) {
        return Fail(fail_reason, "negative DataPage num_values");
    }

    const bool chunk_has_null_count = cmd.__isset.statistics && cmd.statistics.__isset.null_count;
    const int64_t chunk_null_count = chunk_has_null_count ? cmd.statistics.null_count : -1;
    const uint8_t def_bit_width = BitWidthForMaxLevel(col.max_def_level);

    chunk = StorageChunkView();
    chunk.row_start = row_start;
    chunk.row_count = static_cast<uint32_t>(page_num_values);
    chunk.value_width_bytes = col.value_width_bytes;
    chunk.is_signed = col.is_signed;
    chunk.is_floating = col.is_floating;

    switch (page_enc) {
    case duckdb_parquet::Encoding::PLAIN:
        chunk.encoding = col.is_varchar ? StorageEncodingTag::UNCOMPRESSED_VARCHAR_FORWARD
                                        : StorageEncodingTag::UNCOMPRESSED_FIXED;
        break;
    case duckdb_parquet::Encoding::RLE_DICTIONARY:
    case duckdb_parquet::Encoding::PLAIN_DICTIONARY:
        if (!guard->dict_view.present) {
            return Fail(fail_reason, "RLE_DICTIONARY without DICTIONARY_PAGE");
        }
        chunk.encoding = StorageEncodingTag::PARQUET_RLE_DICT;
        chunk.entry_count = guard->dict_view.num_values;
        chunk.bytes_ptr = guard->dict_view.data_ptr;
        chunk.bytes_len = static_cast<uint32_t>(std::min<uint64_t>(
            guard->dict_view.compressed_bytes, std::numeric_limits<uint32_t>::max()));
        chunk.aux_off = static_cast<uint32_t>(std::min<uint64_t>(
            guard->dict_view.uncompressed_bytes, std::numeric_limits<uint32_t>::max()));
        chunk.has_symtable = 1u;
        break;
    case duckdb_parquet::Encoding::DELTA_BINARY_PACKED:
        chunk.encoding = StorageEncodingTag::PARQUET_DELTA_BP;
        break;
    case duckdb_parquet::Encoding::DELTA_LENGTH_BYTE_ARRAY:
        if (!col.is_varchar) {
            return Fail(fail_reason, "DELTA_LENGTH_BYTE_ARRAY only supported on BYTE_ARRAY");
        }
        chunk.encoding = StorageEncodingTag::PARQUET_DELTA_LEN_BA;
        break;
    case duckdb_parquet::Encoding::RLE:
        if (col.physical_type == ParquetPhysicalType::BOOLEAN) {
            chunk.encoding = StorageEncodingTag::RLE;
            break;
        }
        return Fail(fail_reason, "unsupported RLE on non-BOOLEAN column");
    case duckdb_parquet::Encoding::BYTE_STREAM_SPLIT:
        if (!IsByteStreamSplitAllowedForColumn(col)) {
            return Fail(fail_reason,
                        "unsupported BYTE_STREAM_SPLIT physical type on column: " + col.name);
        }
        chunk.encoding = StorageEncodingTag::PARQUET_BYTE_STREAM_SPLIT;
        break;
    default:
        return Fail(fail_reason, "unsupported Parquet DataPage encoding");
    }

    chunk.validity.max_def_level = col.max_def_level;
    chunk.validity.bit_width = def_bit_width;

    if (is_v2) {
        const duckdb_parquet::DataPageHeaderV2 &v2 = page_hdr.data_page_header_v2;
        if (v2.repetition_levels_byte_length < 0 || v2.definition_levels_byte_length < 0 ||
            v2.num_nulls < 0) {
            return Fail(fail_reason, "invalid DataPageHeaderV2 lengths");
        }
        const uint64_t rep_len = static_cast<uint64_t>(v2.repetition_levels_byte_length);
        const uint64_t def_len = static_cast<uint64_t>(v2.definition_levels_byte_length);
        const uint64_t levels_len = rep_len + def_len;
        if (levels_len > comp_sz || levels_len > uncomp_sz) {
            return Fail(fail_reason, "DataPageHeaderV2 levels exceed page");
        }
        const bool v2_compressed =
            (!v2.__isset.is_compressed || v2.is_compressed) && (chunk_codec != TENZZA_CODEC_NONE);
        chunk.outer_codec = v2_compressed ? chunk_codec : TENZZA_CODEC_NONE;
        chunk.data_ptr = payload_ptr + levels_len;
        chunk.data_bytes = comp_sz - levels_len;
        chunk.uncompressed_bytes = uncomp_sz - levels_len;
        chunk.file_offset = payload_file_off + levels_len;
        chunk.file_bytes = chunk.data_bytes;

        if (col.max_def_level == 0u || v2.num_nulls == 0 ||
            (chunk_has_null_count && chunk_null_count == 0)) {
            chunk.validity.encoding = StorageValidityEncoding::ALL_VALID;
            chunk.seg_has_null = false;
        } else if (v2.num_nulls >= page_num_values) {
            chunk.validity.encoding = StorageValidityEncoding::ALL_NULL;
            chunk.seg_has_null = true;
        } else {
            chunk.validity.encoding = StorageValidityEncoding::PARQUET_DEF_LEVELS_RLE;
            chunk.validity.def_levels_ptr = (def_len > 0ULL) ? (payload_ptr + rep_len) : nullptr;
            chunk.validity.def_levels_bytes = static_cast<uint32_t>(def_len);
            chunk.seg_has_null = true;
        }
    } else {
        const duckdb_parquet::DataPageHeader &v1 = page_hdr.data_page_header;
        if (col.max_def_level > 0u &&
            v1.definition_level_encoding != duckdb_parquet::Encoding::RLE) {
            return Fail(fail_reason, "unsupported V1 def_level encoding");
        }
        const bool page_has_null_count =
            v1.__isset.statistics && v1.statistics.__isset.null_count;
        const int64_t page_null_count = page_has_null_count ? v1.statistics.null_count : -1;
        const bool known_no_null = col.max_def_level == 0u ||
                                   (chunk_has_null_count && chunk_null_count == 0) ||
                                   (page_has_null_count && page_null_count == 0);
        const bool known_all_null = (page_has_null_count && page_null_count >= page_num_values) ||
                                    (chunk_has_null_count && chunk_null_count >= rg_num_rows);

        chunk.outer_codec = chunk_codec;
        if (chunk_codec == TENZZA_CODEC_NONE) {
            if (comp_sz != uncomp_sz) {
                return Fail(fail_reason, "uncompressed V1 page size mismatch");
            }
            uint64_t data_rel = 0ULL;
            const uint8_t *def_ptr = nullptr;
            uint32_t def_len = 0u;
            if (col.max_def_level > 0u) {
                if (uncomp_sz < 4ULL) {
                    return Fail(fail_reason, "truncated V1 def_level len");
                }
                std::memcpy(&def_len, payload_ptr, sizeof(uint32_t));
                if (4ULL + static_cast<uint64_t>(def_len) > uncomp_sz) {
                    return Fail(fail_reason, "V1 def_levels exceed page");
                }
                def_ptr = payload_ptr + 4u;
                data_rel = 4ULL + static_cast<uint64_t>(def_len);
            }
            chunk.data_ptr = payload_ptr + data_rel;
            chunk.data_bytes = uncomp_sz - data_rel;
            chunk.uncompressed_bytes = chunk.data_bytes;
            chunk.file_offset = payload_file_off + data_rel;
            chunk.file_bytes = chunk.data_bytes;

            if (known_no_null) {
                chunk.validity.encoding = StorageValidityEncoding::ALL_VALID;
                chunk.seg_has_null = false;
            } else if (known_all_null) {
                chunk.validity.encoding = StorageValidityEncoding::ALL_NULL;
                chunk.seg_has_null = true;
            } else {
                chunk.validity.encoding = StorageValidityEncoding::PARQUET_DEF_LEVELS_RLE;
                chunk.validity.def_levels_ptr = def_ptr;
                chunk.validity.def_levels_bytes = def_len;
                chunk.seg_has_null = true;
            }
        } else {
            chunk.data_ptr = payload_ptr;
            chunk.data_bytes = comp_sz;
            chunk.uncompressed_bytes = uncomp_sz;
            chunk.file_offset = payload_file_off;
            chunk.file_bytes = comp_sz;
            if (known_no_null) {
                chunk.validity.encoding = StorageValidityEncoding::ALL_VALID;
                chunk.seg_has_null = false;
            } else if (known_all_null) {
                chunk.validity.encoding = StorageValidityEncoding::ALL_NULL;
                chunk.seg_has_null = true;
            } else {
                chunk.validity.encoding = StorageValidityEncoding::PARQUET_DEF_LEVELS_RLE;
                chunk.seg_has_null = true;
            }
        }
    }

    if (chunk.outer_codec == TENZZA_CODEC_NONE &&
        chunk.encoding == StorageEncodingTag::PARQUET_RLE_DICT &&
        chunk.data_ptr != nullptr && chunk.data_bytes >= 1ULL) {
        chunk.bit_width = chunk.data_ptr[0];
    }

    chunk.pin_handle = guard;
    return true;
}

static bool ParseColumnChunkPages(const ParquetCachedMetadata &cached, uint32_t rg_idx,
                                  uint32_t col_idx, const uint8_t *base, uint64_t chunk_off,
                                  uint64_t chunk_len, TenzzaBlockCodecKind chunk_codec,
                                  const std::shared_ptr<ParquetBufferPinGuard> &guard,
                                  std::vector<StorageChunkView> &out_chunks,
                                  std::string *fail_reason) {
    out_chunks.clear();
    const duckdb_parquet::RowGroup &rg = cached.file_meta.row_groups[rg_idx];
    const duckdb_parquet::ColumnChunk &cc = rg.columns[col_idx];
    const duckdb_parquet::ColumnMetaData &cmd = cc.meta_data;
    const ParquetColumnInfo &col = cached.columns[col_idx];

    uint64_t pos = 0ULL;
    uint64_t rows_seen = 0ULL;
    const uint64_t target_rows = static_cast<uint64_t>(rg.num_rows);
    const uint64_t rg_row_start = cached.row_group_row_starts[rg_idx];

    while (pos < chunk_len && rows_seen < target_rows) {
        const uint32_t avail_u32 = static_cast<uint32_t>(std::min<uint64_t>(
            chunk_len - pos, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
        duckdb_parquet::PageHeader page_hdr;
        uint64_t hdr_bytes = 0ULL;
        try {
            std::shared_ptr<ReadSliceTransport> slice(new ReadSliceTransport(base + pos, avail_u32));
            apache::thrift::protocol::TCompactProtocolT<ReadSliceTransport> proto(slice);
            page_hdr.read(&proto);
            hdr_bytes = static_cast<uint64_t>(slice->Position());
        } catch (const std::exception &ex) {
            return FailChunks(out_chunks, fail_reason,
                              std::string("failed to parse Parquet PageHeader: ") + ex.what());
        }

        if (hdr_bytes == 0ULL || page_hdr.compressed_page_size < 0 ||
            page_hdr.uncompressed_page_size < 0) {
            return FailChunks(out_chunks, fail_reason, "invalid Parquet PageHeader sizes");
        }
        const uint64_t payload_off = pos + hdr_bytes;
        const uint64_t comp_sz = static_cast<uint64_t>(page_hdr.compressed_page_size);
        const uint64_t uncomp_sz = static_cast<uint64_t>(page_hdr.uncompressed_page_size);
        if (payload_off > chunk_len || comp_sz > chunk_len - payload_off) {
            return FailChunks(out_chunks, fail_reason, "Parquet page payload exceeds ColumnChunk");
        }
        const uint8_t *payload_ptr = base + payload_off;

        if (page_hdr.type == duckdb_parquet::PageType::DICTIONARY_PAGE) {
            if (!page_hdr.__isset.dictionary_page_header ||
                page_hdr.dictionary_page_header.num_values < 0) {
                return FailChunks(out_chunks, fail_reason, "invalid DICTIONARY_PAGE header");
            }
            guard->dict_view.present = true;
            guard->dict_view.outer_codec = chunk_codec;
            guard->dict_view.num_values =
                static_cast<uint32_t>(page_hdr.dictionary_page_header.num_values);
            guard->dict_view.data_ptr = payload_ptr;
            guard->dict_view.compressed_bytes = comp_sz;
            guard->dict_view.uncompressed_bytes = uncomp_sz;
            guard->dict_view.file_offset = chunk_off + payload_off;
            guard->dict_view.physical_type = col.physical_type;
            guard->dict_view.type_length = col.type_length;

            pos = payload_off + comp_sz;
            if (cmd.data_page_offset > static_cast<int64_t>(chunk_off + pos)) {
                const uint64_t data_rel = static_cast<uint64_t>(cmd.data_page_offset) - chunk_off;
                if (data_rel <= chunk_len) { pos = data_rel; }
            }
            continue;
        }
        if (page_hdr.type == duckdb_parquet::PageType::INDEX_PAGE) {
            pos = payload_off + comp_sz;
            continue;
        }
        if (page_hdr.type != duckdb_parquet::PageType::DATA_PAGE &&
            page_hdr.type != duckdb_parquet::PageType::DATA_PAGE_V2) {
            return FailChunks(out_chunks, fail_reason, "unsupported Parquet PageType");
        }

        StorageChunkView chunk;
        if (!PopulateDataPageChunkView(page_hdr, payload_ptr, chunk_off + payload_off, comp_sz,
                                       uncomp_sz, chunk_codec, col, cmd, rg.num_rows,
                                       rg_row_start + rows_seen, guard, chunk, fail_reason)) {
            out_chunks.clear();
            return false;
        }
        if (rows_seen + static_cast<uint64_t>(chunk.row_count) > target_rows) {
            return FailChunks(out_chunks, fail_reason, "DataPage num_values exceeds RowGroup rows");
        }
        out_chunks.push_back(chunk);
        rows_seen += static_cast<uint64_t>(chunk.row_count);
        pos = payload_off + comp_sz;
    }

    if (rows_seen != target_rows) {
        return FailChunks(out_chunks, fail_reason, "ColumnChunk did not cover RowGroup rows");
    }
    return true;
}

} // namespace

// ============================================================================
// Fail-Closed Eligibility Inspectors
// ============================================================================

bool IsRemoteOrUnsupportedParquetPath(const std::string &path, std::string *reason_out) {
    if (path.empty()) {
        if (reason_out) { *reason_out = "empty parquet file path"; }
        return true;
    }
    static const char *const kRemoteSchemes[] = {
        "s3://", "s3a://", "s3n://", "http://", "https://", "gs://", "hf://", "abfs://",
        "abfss://", "r2://", "gcs://", "az://", "ftp://", "sftp://", "hdfs://", "webhdfs://",
        "oss://", "cos://",
    };
    for (size_t i = 0; i < sizeof(kRemoteSchemes) / sizeof(kRemoteSchemes[0]); ++i) {
        if (StartsWithInsensitive(path, kRemoteSchemes[i])) {
            if (reason_out) {
                *reason_out = std::string("remote parquet URI is ineligible: ") + kRemoteSchemes[i];
            }
            return true;
        }
    }
    const size_t scheme_pos = path.find("://");
    if (scheme_pos != std::string::npos) {
        const std::string scheme = ToLowerStr(path.substr(0u, scheme_pos));
        if (scheme != "file") {
            if (reason_out) {
                *reason_out = "unsupported URI scheme for direct parquet storage: " + scheme;
            }
            return true;
        }
    }
    return false;
}

bool ParquetBindEligibilityCheck(const ParquetEligibilityRequest &req, std::string *reason_out) {
    if (req.file_paths.empty()) { return Fail(reason_out, "no parquet files provided"); }
    for (size_t i = 0; i < req.file_paths.size(); ++i) {
        if (IsRemoteOrUnsupportedParquetPath(req.file_paths[i], reason_out)) { return false; }
    }
    // Note: local hive_partitioning and local union_by_name are supported via
    // ParquetMultiFileAdapter; all true fail-closed guards remain strictly enforced below.
    if (req.has_filename_column) { return Fail(reason_out, "virtual column filename is ineligible"); }
    if (req.has_file_row_number_column) {
        return Fail(reason_out, "virtual column file_row_number is ineligible");
    }
    if (req.encrypted) { return Fail(reason_out, "encrypted parquet is ineligible"); }
    for (size_t i = 0; i < req.projected_column_names.size(); ++i) {
        const std::string low = ToLowerStr(req.projected_column_names[i]);
        if (low == "filename" || low == "file_row_number") {
            return Fail(reason_out, "virtual column projected: " + req.projected_column_names[i]);
        }
    }
    for (size_t i = 0; i < req.projected_column_types.size(); ++i) {
        if (IsNestedLogicalType(req.projected_column_types[i])) {
            return Fail(reason_out,
                        "nested projected column type is ineligible: " +
                            req.projected_column_types[i].ToString());
        }
    }
    return true;
}

bool ParquetBindEligibilityCheck(const MultiFileBindData &bind_data,
                                 const std::vector<idx_t> &projected_col_ids,
                                 std::string *reason_out) {
    ParquetEligibilityRequest req;
    req.hive_partitioning = bind_data.file_options.hive_partitioning ||
                            !bind_data.reader_bind.hive_partitioning_indexes.empty();
    req.union_by_name = bind_data.file_options.union_by_name || !bind_data.union_readers.empty();
    req.has_filename_column =
        bind_data.file_options.filename ||
        (bind_data.reader_bind.filename_idx.IsValid() &&
         bind_data.reader_bind.filename_idx.GetIndex() < VIRTUAL_COLUMN_START);

    if (bind_data.initial_reader) {
        const ParquetReader *pr = TryAsParquetReader(bind_data.initial_reader.get());
        if (pr) {
            if (pr->parquet_options.encryption_config != nullptr) { req.encrypted = true; }
            if (pr->parquet_options.file_row_number) { req.has_file_row_number_column = true; }
        }
    }
    if (!bind_data.file_list) { return Fail(reason_out, "missing MultiFileList in MultiFileBindData"); }

    const vector<OpenFileInfo> all_files = bind_data.file_list->GetAllFiles();
    for (idx_t i = 0; i < all_files.size(); ++i) { req.file_paths.push_back(all_files[i].path); }

    std::vector<idx_t> cols_to_check = projected_col_ids;
    if (cols_to_check.empty()) {
        for (idx_t c = 0; c < bind_data.types.size(); ++c) { cols_to_check.push_back(c); }
    }
    const std::string filename_col_low = ToLowerStr(bind_data.file_options.filename_column);

    for (size_t i = 0; i < cols_to_check.size(); ++i) {
        const idx_t cid = cols_to_check[i];
        if (bind_data.virtual_columns.find(cid) != bind_data.virtual_columns.end() ||
            cid >= bind_data.types.size()) {
            return Fail(reason_out, "virtual column projected in MultiFileBindData");
        }
        if (cid < bind_data.names.size()) {
            const std::string low = ToLowerStr(bind_data.names[cid]);
            if (low == "file_row_number" || (req.has_filename_column && low == filename_col_low)) {
                return Fail(reason_out, "virtual column projected: " + bind_data.names[cid]);
            }
        }
        if (cid < bind_data.columns.size() && !bind_data.columns[cid].identifier.IsNull() &&
            bind_data.columns[cid].identifier.type().id() == LogicalTypeId::INTEGER) {
            const int32_t fid = bind_data.columns[cid].identifier.GetValue<int32_t>();
            if (fid == MultiFileReader::ORDINAL_FIELD_ID ||
                fid == MultiFileReader::FILENAME_FIELD_ID) {
                return Fail(reason_out, "virtual MultiFileReader field projected");
            }
        }
        req.projected_column_types.push_back(bind_data.types[cid]);
    }
    return ParquetBindEligibilityCheck(req, reason_out);
}

// ============================================================================
// ParquetDirectAdapter Implementation
// ============================================================================

struct ParquetDirectAdapter::Impl {
    std::shared_ptr<const ParquetCachedMetadata> meta;
};

ParquetDirectAdapter::ParquetDirectAdapter()
    : fd_(-1),
      direct_fd_(-1),
      file_size_(0ULL),
      table_identity_hash_(0ULL),
      total_row_count_(0ULL),
      footer_parse_ms_(0.0),
      metadata_cache_hit_(false),
      impl_(new Impl()) {}

ParquetDirectAdapter::~ParquetDirectAdapter() {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (direct_fd_ >= 0) { ::close(direct_fd_); direct_fd_ = -1; }
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
}

IoTransportKind ParquetDirectAdapter::TransportKind() const {
    return transport_ ? transport_->Kind() : IoTransportKind::PREAD;
}

uint32_t ParquetDirectAdapter::GetColumnCount() const {
    return (impl_ && impl_->meta) ? static_cast<uint32_t>(impl_->meta->columns.size()) : 0u;
}

uint32_t ParquetDirectAdapter::GetBlockCount() const {
    return (impl_ && impl_->meta)
               ? static_cast<uint32_t>(impl_->meta->row_group_row_starts.size())
               : 0u;
}

const ParquetColumnInfo *ParquetDirectAdapter::GetColumnInfo(uint32_t col_idx) const {
    if (!impl_ || !impl_->meta || col_idx >= impl_->meta->columns.size()) {
        return nullptr;
    }
    return &impl_->meta->columns[col_idx];
}

std::shared_ptr<const ParquetCachedMetadata> ParquetDirectAdapter::GetCachedMetadata() const {
    return impl_ ? impl_->meta : std::shared_ptr<const ParquetCachedMetadata>();
}

std::shared_ptr<ParquetDirectAdapter> ParquetDirectAdapter::Open(
    const std::string &file_path, std::shared_ptr<AsyncIoTransport> transport,
    std::string *fail_reason) {
    typedef std::shared_ptr<ParquetDirectAdapter> Ptr;
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (IsRemoteOrUnsupportedParquetPath(file_path, fail_reason)) { return Ptr(); }
    std::string local_path = file_path;
    if (StartsWithInsensitive(local_path, "file://localhost/")) {
        local_path = local_path.substr(16u);
    } else if (StartsWithInsensitive(local_path, "file://")) {
        local_path = local_path.substr(7u);
    }

    const auto t0 = std::chrono::steady_clock::now();
    int open_flags = O_RDONLY;
#ifdef O_CLOEXEC
    open_flags |= O_CLOEXEC;
#endif
    const int fd = ::open(local_path.c_str(), open_flags);
    if (fd < 0) {
        Fail(fail_reason, "failed to open parquet file: " + local_path);
        return Ptr();
    }
    struct stat st;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 12) {
        ::close(fd);
        Fail(fail_reason, "parquet file is not a valid regular file (>= 12 bytes)");
        return Ptr();
    }

    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    const int direct_fd = TryOpenDirectFd(local_path, file_size);
    std::shared_ptr<AsyncIoTransport> io =
        transport ? transport : CreateBestAsyncIoTransport(local_path);

    const FileMetaCacheKey cache_key = MakeFileMetaCacheKeyFromStat(st, StorageBackendKind::PARQUET);
    std::shared_ptr<const ParquetCachedMetadata> cached =
        LocalFileMetadataCache::Instance().LookupParquet(cache_key);
    if (cached) {
        Ptr adapter(new ParquetDirectAdapter());
        adapter->file_path_ = local_path;
        adapter->fd_ = fd;
        adapter->direct_fd_ = direct_fd;
        adapter->file_size_ = file_size;
        adapter->table_identity_hash_ = cached->table_identity_hash;
        adapter->total_row_count_ = cached->total_row_count;
        adapter->metadata_cache_hit_ = true;
        adapter->transport_ = io;
        adapter->impl_->meta = cached;
        const auto t1 = std::chrono::steady_clock::now();
        adapter->footer_parse_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return adapter;
    }

    uint8_t head_magic[4];
    const uint64_t tail_len = std::min<uint64_t>(file_size, kInitialTailReadBytes);
    const uint64_t tail_off = file_size - tail_len;
    std::vector<uint8_t> tail_buf(static_cast<size_t>(tail_len));

    std::vector<IoReadRequest> probe_reqs(2u);
    probe_reqs[0].fd = fd; probe_reqs[0].file_offset = 0ULL; probe_reqs[0].byte_length = 4ULL;
    probe_reqs[0].dst_buffer = head_magic;
    probe_reqs[1].fd = fd; probe_reqs[1].file_offset = tail_off; probe_reqs[1].byte_length = tail_len;
    probe_reqs[1].dst_buffer = tail_buf.data();

    std::string io_err;
    if (!io->ReadBatch(probe_reqs, &io_err)) {
        if (direct_fd >= 0) { ::close(direct_fd); }
        ::close(fd);
        Fail(fail_reason, "failed to read parquet header/footer: " + io_err);
        return Ptr();
    }

    const uint8_t *tail_magic = tail_buf.data() + (tail_len - 4ULL);
    if (std::memcmp(head_magic, kParquetEncryptedMagic, 4u) == 0 ||
        std::memcmp(tail_magic, kParquetEncryptedMagic, 4u) == 0) {
        if (direct_fd >= 0) { ::close(direct_fd); }
        ::close(fd);
        Fail(fail_reason, "encrypted parquet file (PARE magic) is unsupported");
        return Ptr();
    }
    if (std::memcmp(head_magic, kParquetMagic, 4u) != 0 ||
        std::memcmp(tail_magic, kParquetMagic, 4u) != 0) {
        if (direct_fd >= 0) { ::close(direct_fd); }
        ::close(fd);
        Fail(fail_reason, "invalid parquet magic (expected PAR1)");
        return Ptr();
    }

    uint32_t footer_len = 0u;
    std::memcpy(&footer_len, tail_buf.data() + (tail_len - 8ULL), sizeof(uint32_t));
    if (footer_len == 0u || static_cast<uint64_t>(footer_len) > kMaxFooterBytes ||
        4ULL + static_cast<uint64_t>(footer_len) + 8ULL > file_size) {
        if (direct_fd >= 0) { ::close(direct_fd); }
        ::close(fd);
        Fail(fail_reason, "invalid parquet footer length");
        return Ptr();
    }

    std::vector<uint8_t> full_footer_buf;
    const uint8_t *footer_ptr = nullptr;
    if (static_cast<uint64_t>(footer_len) + 8ULL <= tail_len) {
        footer_ptr = tail_buf.data() + (tail_len - 8ULL - static_cast<uint64_t>(footer_len));
    } else {
        full_footer_buf.resize(static_cast<size_t>(footer_len));
        const uint64_t footer_off = file_size - 8ULL - static_cast<uint64_t>(footer_len);
        if (!io->ReadRange(fd, footer_off, static_cast<uint64_t>(footer_len),
                           full_footer_buf.data(), false, &io_err)) {
            if (direct_fd >= 0) { ::close(direct_fd); }
            ::close(fd);
            Fail(fail_reason, "failed to read full parquet footer: " + io_err);
            return Ptr();
        }
        footer_ptr = full_footer_buf.data();
    }

    std::shared_ptr<ParquetCachedMetadata> meta(new ParquetCachedMetadata());
    try {
        std::shared_ptr<ReadSliceTransport> slice(new ReadSliceTransport(footer_ptr, footer_len));
        apache::thrift::protocol::TCompactProtocolT<ReadSliceTransport> proto(slice);
        meta->file_meta.read(&proto);
    } catch (const std::exception &ex) {
        if (direct_fd >= 0) { ::close(direct_fd); }
        ::close(fd);
        Fail(fail_reason, std::string("failed to decode Parquet Thrift FileMetaData: ") + ex.what());
        return Ptr();
    }

    const duckdb_parquet::FileMetaData &fm = meta->file_meta;
    if ((fm.__isset.footer_signing_key_metadata && !fm.footer_signing_key_metadata.empty()) ||
        fm.__isset.encryption_algorithm) {
        if (direct_fd >= 0) { ::close(direct_fd); }
        ::close(fd);
        Fail(fail_reason, "encrypted parquet footer metadata is unsupported");
        return Ptr();
    }
    for (size_t rg = 0; rg < fm.row_groups.size(); ++rg) {
        for (size_t c = 0; c < fm.row_groups[rg].columns.size(); ++c) {
            if (fm.row_groups[rg].columns[c].__isset.crypto_metadata ||
                fm.row_groups[rg].columns[c].__isset.encrypted_column_metadata) {
                if (direct_fd >= 0) { ::close(direct_fd); }
                ::close(fd);
                Fail(fail_reason, "encrypted parquet column chunk is unsupported");
                return Ptr();
            }
        }
    }
    if (fm.schema.empty()) {
        if (direct_fd >= 0) { ::close(direct_fd); }
        ::close(fd);
        Fail(fail_reason, "parquet FileMetaData has empty schema");
        return Ptr();
    }
    size_t schema_idx = 0u;
    if (!WalkSchemaTree(fm.schema, schema_idx, 0u, 0u, 0u, false, std::string(), meta->columns)) {
        if (direct_fd >= 0) { ::close(direct_fd); }
        ::close(fd);
        Fail(fail_reason, "malformed parquet schema tree");
        return Ptr();
    }

    uint64_t row_cursor = 0ULL;
    meta->row_group_row_starts.reserve(fm.row_groups.size());
    for (size_t rg = 0; rg < fm.row_groups.size(); ++rg) {
        if (fm.row_groups[rg].num_rows < 0) {
            if (direct_fd >= 0) { ::close(direct_fd); }
            ::close(fd);
            Fail(fail_reason, "negative row_group.num_rows in parquet footer");
            return Ptr();
        }
        meta->row_group_row_starts.push_back(row_cursor);
        row_cursor += static_cast<uint64_t>(fm.row_groups[rg].num_rows);
    }
    meta->total_row_count = row_cursor;

    uint64_t h = 14695981039346656037ULL;
    h = Fnv1a64Update(h, local_path.data(), local_path.size());
    h = Fnv1a64Update(h, &cache_key.dev, sizeof(cache_key.dev));
    h = Fnv1a64Update(h, &cache_key.ino, sizeof(cache_key.ino));
    h = Fnv1a64Update(h, &cache_key.size, sizeof(cache_key.size));
    h = Fnv1a64Update(h, &cache_key.mtime_sec, sizeof(cache_key.mtime_sec));
    h = Fnv1a64Update(h, &cache_key.mtime_nsec, sizeof(cache_key.mtime_nsec));
    h = Fnv1a64Update(h, &row_cursor, sizeof(row_cursor));
    meta->table_identity_hash = h;

    meta->estimated_bytes =
        sizeof(ParquetCachedMetadata) + static_cast<size_t>(footer_len) * 4u +
        meta->columns.size() * sizeof(ParquetColumnInfo) +
        meta->row_group_row_starts.size() * sizeof(uint64_t);

    LocalFileMetadataCache::Instance().InsertParquet(cache_key, meta);

    Ptr adapter(new ParquetDirectAdapter());
    adapter->file_path_ = local_path;
    adapter->fd_ = fd;
    adapter->direct_fd_ = direct_fd;
    adapter->file_size_ = file_size;
    adapter->table_identity_hash_ = meta->table_identity_hash;
    adapter->total_row_count_ = meta->total_row_count;
    adapter->metadata_cache_hit_ = false;
    adapter->transport_ = io;
    adapter->impl_->meta = meta;

    const auto t1 = std::chrono::steady_clock::now();
    adapter->footer_parse_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return adapter;
#else
    (void)file_path; (void)transport;
    Fail(fail_reason, "ParquetDirectAdapter requires POSIX file I/O");
    return Ptr();
#endif
}

bool ParquetDirectAdapter::IsColumnEligible(uint32_t col_idx, std::string *fail_reason) const {
    if (!impl_ || !impl_->meta || col_idx >= impl_->meta->columns.size()) {
        return Fail(fail_reason, "parquet column index out of range");
    }
    const ParquetColumnInfo &col = impl_->meta->columns[col_idx];
    if (col.is_nested || col.max_rep_level > 0u) {
        return Fail(fail_reason, "nested parquet column is ineligible: " + col.name);
    }
    if (col.physical_type == ParquetPhysicalType::INT96) {
        return Fail(fail_reason, "unsupported INT96 physical type on column: " + col.name);
    }
    const duckdb_parquet::FileMetaData &meta = impl_->meta->file_meta;
    for (size_t rg = 0; rg < meta.row_groups.size(); ++rg) {
        if (col_idx >= meta.row_groups[rg].columns.size()) { continue; }
        const duckdb_parquet::ColumnChunk &cc = meta.row_groups[rg].columns[col_idx];
        if (!cc.__isset.meta_data) { return Fail(fail_reason, "missing ColumnMetaData"); }
        TenzzaBlockCodecKind codec = TENZZA_CODEC_NONE;
        if (!MapParquetCodec(cc.meta_data.codec, codec, fail_reason)) { return false; }
        for (size_t e = 0; e < cc.meta_data.encodings.size(); ++e) {
            if (cc.meta_data.encodings[e] == duckdb_parquet::Encoding::BYTE_STREAM_SPLIT &&
                !IsByteStreamSplitAllowedForColumn(col)) {
                return Fail(fail_reason,
                            "unsupported BYTE_STREAM_SPLIT physical type on column: " + col.name);
            }
        }
    }
    return true;
}

bool ParquetDirectAdapter::GetBlockStats(uint32_t rg_idx, uint32_t col_idx,
                                         StorageBlockStats &out) const {
    out = StorageBlockStats();
    if (!impl_ || !impl_->meta) { return false; }
    const duckdb_parquet::FileMetaData &meta = impl_->meta->file_meta;
    if (rg_idx >= meta.row_groups.size() || col_idx >= impl_->meta->columns.size()) { return false; }
    const duckdb_parquet::RowGroup &rg = meta.row_groups[rg_idx];
    if (col_idx >= rg.columns.size()) { return false; }

    const ParquetColumnInfo &col = impl_->meta->columns[col_idx];
    const duckdb_parquet::ColumnChunk &cc = rg.columns[col_idx];
    out.row_start = impl_->meta->row_group_row_starts[rg_idx];
    out.row_count = static_cast<uint32_t>(rg.num_rows);
    out.is_floating = col.is_floating;
    out.committed_exact = true;
    out.has_null = (col.max_def_level > 0u);
    out.all_null = false;

    if (!cc.__isset.meta_data || !cc.meta_data.__isset.statistics) { return true; }
    const duckdb_parquet::Statistics &stats = cc.meta_data.statistics;
    if (col.max_def_level > 0u && stats.__isset.null_count) {
        out.has_null = (stats.null_count > 0);
        out.all_null = (rg.num_rows > 0 && stats.null_count >= rg.num_rows);
    }
    if (out.all_null || col.physical_type == ParquetPhysicalType::INT96 || col.is_nested) {
        return true;
    }
    if (stats.__isset.min_value && stats.__isset.max_value) {
        ExtractMinMaxFromStatBytes(col, stats.min_value, stats.max_value, out);
    } else if (stats.__isset.min && stats.__isset.max &&
               (col.is_signed || col.is_floating || col.is_decimal ||
                col.physical_type == ParquetPhysicalType::BOOLEAN)) {
        ExtractMinMaxFromStatBytes(col, stats.min, stats.max, out);
    }
    return true;
}

bool ParquetDirectAdapter::GetColumnBlockCodec(uint32_t rg_idx, uint32_t col_idx,
                                               TenzzaBlockCodecKind &codec_out,
                                               std::string *fail_reason) const {
    codec_out = TENZZA_CODEC_NONE;
    if (!impl_ || !impl_->meta) { return Fail(fail_reason, "adapter not open"); }
    const duckdb_parquet::FileMetaData &meta = impl_->meta->file_meta;
    if (rg_idx >= meta.row_groups.size() || col_idx >= impl_->meta->columns.size() ||
        col_idx >= meta.row_groups[rg_idx].columns.size()) {
        return Fail(fail_reason, "parquet RowGroup or column index out of range");
    }
    const duckdb_parquet::ColumnChunk &cc = meta.row_groups[rg_idx].columns[col_idx];
    if (!cc.__isset.meta_data) {
        return Fail(fail_reason, "missing ColumnMetaData");
    }
    return MapParquetCodec(cc.meta_data.codec, codec_out, fail_reason);
}

bool ParquetDirectAdapter::GetRowGroupFileSpan(uint32_t rg_idx, uint32_t col_idx,
                                               ParquetRowGroupColumnSpan &out,
                                               std::string *fail_reason) const {
    out = ParquetRowGroupColumnSpan();
    if (!impl_ || !impl_->meta) { return Fail(fail_reason, "adapter not open"); }
    const duckdb_parquet::FileMetaData &meta = impl_->meta->file_meta;
    if (rg_idx >= meta.row_groups.size() || col_idx >= impl_->meta->columns.size() ||
        col_idx >= meta.row_groups[rg_idx].columns.size()) {
        return Fail(fail_reason, "parquet RowGroup or column index out of range");
    }
    const duckdb_parquet::RowGroup &rg = meta.row_groups[rg_idx];
    const duckdb_parquet::ColumnChunk &cc = rg.columns[col_idx];
    if (cc.__isset.file_path && !cc.file_path.empty()) {
        return Fail(fail_reason, "external parquet ColumnChunk file_path is unsupported");
    }
    if (cc.__isset.crypto_metadata || cc.__isset.encrypted_column_metadata) {
        return Fail(fail_reason, "encrypted parquet ColumnChunk is unsupported");
    }
    if (!cc.__isset.meta_data) {
        return Fail(fail_reason, "missing ColumnMetaData");
    }
    const duckdb_parquet::ColumnMetaData &cmd = cc.meta_data;
    TenzzaBlockCodecKind codec = TENZZA_CODEC_NONE;
    if (!MapParquetCodec(cmd.codec, codec, fail_reason)) {
        return false;
    }

    int64_t chunk_start = cmd.data_page_offset;
    bool has_dict = false;
    uint64_t dict_off = 0ULL;
    if (cmd.__isset.dictionary_page_offset && cmd.dictionary_page_offset >= 4 &&
        cmd.dictionary_page_offset < chunk_start) {
        chunk_start = cmd.dictionary_page_offset;
        has_dict = true;
        dict_off = static_cast<uint64_t>(cmd.dictionary_page_offset);
    }
    if (rg.num_rows == 0) {
        out.outer_codec = codec;
        out.row_start = impl_->meta->row_group_row_starts[rg_idx];
        out.row_count = 0u;
        return true;
    }
    if (chunk_start < 4 || cmd.total_compressed_size <= 0) {
        return Fail(fail_reason, "invalid parquet ColumnChunk offset or compressed size");
    }
    const uint64_t off = static_cast<uint64_t>(chunk_start);
    const uint64_t len = static_cast<uint64_t>(cmd.total_compressed_size);
    if (off > file_size_ - 8ULL || len > (file_size_ - 8ULL) - off) {
        return Fail(fail_reason, "parquet ColumnChunk byte range exceeds file size");
    }

    out.file_offset = off;
    out.byte_length = len;
    out.dict_page_offset = dict_off;
    out.has_dict_page = has_dict;
    out.data_page_offset = static_cast<uint64_t>(cmd.data_page_offset);
    out.outer_codec = codec;
    out.row_start = impl_->meta->row_group_row_starts[rg_idx];
    out.row_count = static_cast<uint32_t>(rg.num_rows);
    return true;
}

bool ParquetDirectAdapter::PinCompressedSegment(uint32_t rg_idx, uint32_t col_idx,
                                                std::vector<StorageChunkView> &out_chunks,
                                                std::string *fail_reason) const {
    out_chunks.clear();
    std::vector<std::pair<uint32_t, uint32_t> > single;
    single.push_back(std::make_pair(rg_idx, col_idx));
    std::vector<std::vector<StorageChunkView> > per_pair;
    if (!PinCompressedSegmentsBatch(single, per_pair, fail_reason)) {
        return false;
    }
    if (!per_pair.empty()) {
        out_chunks.swap(per_pair[0]);
    }
    return true;
}

bool ParquetDirectAdapter::PinCompressedSegmentsBatch(
    const std::vector<std::pair<uint32_t, uint32_t> > &block_col_pairs,
    std::vector<std::vector<StorageChunkView> > &out_per_pair,
    std::string *fail_reason) const {
    out_per_pair.clear();
    out_per_pair.resize(block_col_pairs.size());
    if (block_col_pairs.empty()) {
        return true;
    }
    if (!impl_ || !impl_->meta) {
        return Fail(fail_reason, "ParquetDirectAdapter is not open");
    }
    const ParquetCachedMetadata &cached = *impl_->meta;

    struct ValidatedPair {
        size_t pair_idx;
        uint32_t rg_idx;
        uint32_t col_idx;
        ParquetRowGroupColumnSpan span;
    };
    std::vector<ValidatedPair> active;
    std::vector<std::pair<uint64_t, uint64_t> > io_spans;
    active.reserve(block_col_pairs.size());
    io_spans.reserve(block_col_pairs.size());

    for (size_t i = 0u; i < block_col_pairs.size(); ++i) {
        const uint32_t rg_idx = block_col_pairs[i].first;
        const uint32_t col_idx = block_col_pairs[i].second;
        if (rg_idx >= cached.file_meta.row_groups.size() || col_idx >= cached.columns.size() ||
            col_idx >= cached.file_meta.row_groups[rg_idx].columns.size()) {
            out_per_pair.clear();
            return Fail(fail_reason, "parquet RowGroup or column index out of range");
        }
        const ParquetColumnInfo &col = cached.columns[col_idx];
        if (col.is_nested || col.max_rep_level > 0u) {
            out_per_pair.clear();
            return Fail(fail_reason, "nested parquet column is unsupported: " + col.name);
        }
        if (col.physical_type == ParquetPhysicalType::INT96) {
            out_per_pair.clear();
            return Fail(fail_reason, "INT96 physical type is unsupported: " + col.name);
        }
        const duckdb_parquet::ColumnChunk &cc = cached.file_meta.row_groups[rg_idx].columns[col_idx];
        if (!cc.__isset.meta_data) {
            out_per_pair.clear();
            return Fail(fail_reason, "missing ColumnMetaData");
        }
        for (size_t e = 0u; e < cc.meta_data.encodings.size(); ++e) {
            if (cc.meta_data.encodings[e] == duckdb_parquet::Encoding::BYTE_STREAM_SPLIT &&
                !IsByteStreamSplitAllowedForColumn(col)) {
                out_per_pair.clear();
                return Fail(fail_reason,
                            "unsupported BYTE_STREAM_SPLIT physical type on column: " + col.name);
            }
        }

        ParquetRowGroupColumnSpan span;
        if (!GetRowGroupFileSpan(rg_idx, col_idx, span, fail_reason)) {
            out_per_pair.clear();
            return false;
        }
        if (span.row_count == 0u || span.byte_length == 0ULL) {
            continue;
        }
        ValidatedPair vp;
        vp.pair_idx = i;
        vp.rg_idx = rg_idx;
        vp.col_idx = col_idx;
        vp.span = span;
        active.push_back(vp);
        io_spans.push_back(std::make_pair(span.file_offset, span.byte_length));
    }

    if (active.empty()) {
        return true;
    }

    std::vector<CoalescedSpanSlice> slices;
    if (!ReadSpansCoalescedBuffers(fd_, direct_fd_, file_size_, transport_, io_spans, slices,
                                   fail_reason)) {
        out_per_pair.clear();
        return false;
    }

    for (size_t i = 0u; i < active.size(); ++i) {
        const ValidatedPair &vp = active[i];
        const CoalescedSpanSlice &sl = slices[i];
        const ParquetColumnInfo &col = cached.columns[vp.col_idx];
        std::shared_ptr<ParquetBufferPinGuard> guard(new ParquetBufferPinGuard());
        guard->coalesced_buf = sl.buf;
        guard->physical_type = col.physical_type;
        guard->type_length = col.type_length;
        guard->is_signed = col.is_signed;
        guard->is_floating = col.is_floating;
        guard->is_decimal = col.is_decimal;

        const uint8_t *base = sl.buf->data + sl.offset_in_buf;
        if (!ParseColumnChunkPages(cached, vp.rg_idx, vp.col_idx, base, vp.span.file_offset,
                                   vp.span.byte_length, vp.span.outer_codec, guard,
                                   out_per_pair[vp.pair_idx], fail_reason)) {
            out_per_pair.clear();
            return false;
        }
    }
    return true;
}

bool ParquetDirectAdapter::MayContainEqualityValue(uint32_t rg_idx, uint32_t col_idx,
                                                   const Value &val,
                                                   const LogicalType &col_type) const {
    return ParquetBloomMayContainValue(*this, rg_idx, col_idx, val, col_type);
}

bool ParquetDirectAdapter::PinCompressedSegmentSelectedPages(
    uint32_t rg_idx, uint32_t col_idx,
    const std::vector<ParquetRowRange> &required_row_ranges,
    std::vector<StorageChunkView> &out_chunks,
    bool *used_selective_io_out, std::string *fail_reason) const {
    return PinParquetSelectedPages(*this, rg_idx, col_idx, required_row_ranges, out_chunks,
                                   used_selective_io_out, fail_reason);
}

bool ParquetDirectAdapter::ReadFileSpansCoalesced(
    const std::vector<std::pair<uint64_t, uint64_t> > &spans,
    std::vector<std::vector<uint8_t> > &out_buffers,
    std::string *fail_reason) const {
    out_buffers.clear();
    out_buffers.resize(spans.size());
    std::vector<CoalescedSpanSlice> slices;
    if (!ReadSpansCoalescedBuffers(fd_, direct_fd_, file_size_, transport_, spans, slices,
                                   fail_reason)) {
        out_buffers.clear();
        return false;
    }
    for (size_t i = 0u; i < slices.size(); ++i) {
        if (slices[i].length > 0u && slices[i].buf && slices[i].buf->data) {
            const uint8_t *p = slices[i].buf->data + slices[i].offset_in_buf;
            out_buffers[i].assign(p, p + slices[i].length);
        }
    }
    return true;
}

bool ParquetDirectAdapter::ParseSelectedPageBuffers(
    uint32_t rg_idx, uint32_t col_idx, const std::vector<uint8_t> *dict_raw,
    uint64_t dict_file_off, const std::vector<std::vector<uint8_t> > &page_raws,
    const std::vector<uint64_t> &page_file_offs, const std::vector<uint64_t> &page_first_rows,
    std::vector<StorageChunkView> &out_chunks, std::string *fail_reason) const {
    out_chunks.clear();
    if (!impl_ || !impl_->meta) { return Fail(fail_reason, "adapter not open"); }
    const ParquetCachedMetadata &cached = *impl_->meta;
    if (rg_idx >= cached.file_meta.row_groups.size() || col_idx >= cached.columns.size() ||
        col_idx >= cached.file_meta.row_groups[rg_idx].columns.size()) {
        return Fail(fail_reason, "parquet RowGroup or column index out of range");
    }
    if (page_raws.size() != page_file_offs.size() || page_raws.size() != page_first_rows.size()) {
        return Fail(fail_reason, "mismatched selected page metadata arrays");
    }
    const ParquetColumnInfo &col = cached.columns[col_idx];
    if (col.is_nested || col.max_rep_level > 0u) {
        return Fail(fail_reason, "nested parquet column is unsupported: " + col.name);
    }
    if (col.physical_type == ParquetPhysicalType::INT96) {
        return Fail(fail_reason, "INT96 physical type is unsupported: " + col.name);
    }
    const duckdb_parquet::RowGroup &rg = cached.file_meta.row_groups[rg_idx];
    const duckdb_parquet::ColumnChunk &cc = rg.columns[col_idx];
    if (!cc.__isset.meta_data) { return Fail(fail_reason, "missing ColumnMetaData"); }
    const duckdb_parquet::ColumnMetaData &cmd = cc.meta_data;
    TenzzaBlockCodecKind chunk_codec = TENZZA_CODEC_NONE;
    if (!MapParquetCodec(cmd.codec, chunk_codec, fail_reason)) { return false; }

    std::shared_ptr<ParquetBufferPinGuard> guard(new ParquetBufferPinGuard());
    guard->physical_type = col.physical_type;
    guard->type_length = col.type_length;
    guard->is_signed = col.is_signed;
    guard->is_floating = col.is_floating;
    guard->is_decimal = col.is_decimal;

    if (dict_raw && !dict_raw->empty()) {
        guard->dict_owned_bytes = *dict_raw;
        duckdb_parquet::PageHeader d_hdr;
        uint64_t hdr_bytes = 0ULL;
        try {
            const uint32_t avail_u32 = static_cast<uint32_t>(std::min<size_t>(
                guard->dict_owned_bytes.size(),
                static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
            std::shared_ptr<ReadSliceTransport> slice(
                new ReadSliceTransport(guard->dict_owned_bytes.data(), avail_u32));
            apache::thrift::protocol::TCompactProtocolT<ReadSliceTransport> proto(slice);
            d_hdr.read(&proto);
            hdr_bytes = static_cast<uint64_t>(slice->Position());
        } catch (const std::exception &ex) {
            return Fail(fail_reason,
                        std::string("failed to parse selected DICTIONARY_PAGE: ") + ex.what());
        }
        if (d_hdr.type == duckdb_parquet::PageType::DICTIONARY_PAGE &&
            d_hdr.__isset.dictionary_page_header && d_hdr.dictionary_page_header.num_values >= 0 &&
            d_hdr.compressed_page_size >= 0 && d_hdr.uncompressed_page_size >= 0 &&
            hdr_bytes + static_cast<uint64_t>(d_hdr.compressed_page_size) <=
                guard->dict_owned_bytes.size()) {
            guard->dict_view.present = true;
            guard->dict_view.outer_codec = chunk_codec;
            guard->dict_view.num_values =
                static_cast<uint32_t>(d_hdr.dictionary_page_header.num_values);
            guard->dict_view.data_ptr = guard->dict_owned_bytes.data() + hdr_bytes;
            guard->dict_view.compressed_bytes = static_cast<uint64_t>(d_hdr.compressed_page_size);
            guard->dict_view.uncompressed_bytes =
                static_cast<uint64_t>(d_hdr.uncompressed_page_size);
            guard->dict_view.file_offset = dict_file_off + hdr_bytes;
            guard->dict_view.physical_type = col.physical_type;
            guard->dict_view.type_length = col.type_length;
        }
    }

    guard->owned_page_buffers = page_raws;
    const uint64_t rg_row_start = cached.row_group_row_starts[rg_idx];

    for (size_t i = 0u; i < guard->owned_page_buffers.size(); ++i) {
        const std::vector<uint8_t> &pb = guard->owned_page_buffers[i];
        if (pb.empty()) {
            return FailChunks(out_chunks, fail_reason, "empty selected Parquet page buffer");
        }
        duckdb_parquet::PageHeader page_hdr;
        uint64_t hdr_bytes = 0ULL;
        try {
            const uint32_t avail_u32 = static_cast<uint32_t>(std::min<size_t>(
                pb.size(), static_cast<size_t>(std::numeric_limits<uint32_t>::max())));
            std::shared_ptr<ReadSliceTransport> slice(new ReadSliceTransport(pb.data(), avail_u32));
            apache::thrift::protocol::TCompactProtocolT<ReadSliceTransport> proto(slice);
            page_hdr.read(&proto);
            hdr_bytes = static_cast<uint64_t>(slice->Position());
        } catch (const std::exception &ex) {
            return FailChunks(out_chunks, fail_reason,
                              std::string("failed to parse selected PageHeader: ") + ex.what());
        }
        if (page_hdr.type != duckdb_parquet::PageType::DATA_PAGE &&
            page_hdr.type != duckdb_parquet::PageType::DATA_PAGE_V2) {
            return FailChunks(out_chunks, fail_reason, "selected OffsetIndex entry is not DataPage");
        }
        if (hdr_bytes == 0ULL || page_hdr.compressed_page_size < 0 ||
            page_hdr.uncompressed_page_size < 0 ||
            hdr_bytes + static_cast<uint64_t>(page_hdr.compressed_page_size) > pb.size()) {
            return FailChunks(out_chunks, fail_reason, "selected Parquet page exceeds buffer");
        }
        StorageChunkView chunk;
        if (!PopulateDataPageChunkView(
                page_hdr, pb.data() + hdr_bytes, page_file_offs[i] + hdr_bytes,
                static_cast<uint64_t>(page_hdr.compressed_page_size),
                static_cast<uint64_t>(page_hdr.uncompressed_page_size), chunk_codec, col, cmd,
                rg.num_rows, rg_row_start + page_first_rows[i], guard, chunk, fail_reason)) {
            out_chunks.clear();
            return false;
        }
        out_chunks.push_back(chunk);
    }
    return true;
}

bool ParquetDirectAdapter::GetDictionaryPageForChunk(const StorageChunkView &chunk,
                                                     ParquetDictionaryPageView &out) {
    out = ParquetDictionaryPageView();
    if (!chunk.pin_handle) { return false; }
    const ParquetBufferPinGuard *guard =
        dynamic_cast<const ParquetBufferPinGuard *>(chunk.pin_handle.get());
    if (!guard || !guard->dict_view.present) { return false; }
    out = guard->dict_view;
    return true;
}

// ============================================================================
// Public Definition-Level, BYTE_STREAM_SPLIT & Uncompressed Page Helpers
// ============================================================================

bool DecodeParquetDefLevelsRle(const uint8_t *src, size_t len, uint8_t bit_width,
                               uint8_t max_def_level, uint32_t num_values,
                               std::vector<uint8_t> &valid_out, std::string *error_out) {
    valid_out.clear();
    if (num_values == 0u) { return true; }
    if (max_def_level == 0u) { valid_out.assign(num_values, 1u); return true; }
    std::vector<uint32_t> levels;
    if (!DecodeRleBitPackedStream(src, len, bit_width, num_values, levels, error_out)) {
        return false;
    }
    valid_out.resize(num_values);
    for (uint32_t i = 0u; i < num_values; ++i) {
        valid_out[i] = (levels[i] == static_cast<uint32_t>(max_def_level)) ? 1u : 0u;
    }
    return true;
}

bool DecodeParquetByteStreamSplit(const uint8_t *src, size_t src_len, uint32_t num_values,
                                  uint32_t elem_width_bytes, std::vector<uint8_t> &dst_out,
                                  std::string *error_out) {
    dst_out.clear();
    if (elem_width_bytes == 0u) {
        return Fail(error_out, "BYTE_STREAM_SPLIT requires elem_width_bytes > 0");
    }
    if (num_values == 0u) {
        return true;
    }
    const uint64_t need =
        static_cast<uint64_t>(num_values) * static_cast<uint64_t>(elem_width_bytes);
    if (!src || need > static_cast<uint64_t>(src_len)) {
        return Fail(error_out, "truncated BYTE_STREAM_SPLIT payload");
    }
    dst_out.resize(static_cast<size_t>(need));
    const size_t n = static_cast<size_t>(num_values);
    const size_t w = static_cast<size_t>(elem_width_bytes);
    for (size_t b = 0u; b < w; ++b) {
        const uint8_t *stream = src + b * n;
        for (size_t i = 0u; i < n; ++i) {
            dst_out[i * w + b] = stream[i];
        }
    }
    return true;
}

static bool DecodePlainFixedValues(const uint8_t *ptr, size_t len, uint32_t count,
                                   ParquetPhysicalType pt, int32_t type_len, bool is_signed,
                                   bool is_decimal, std::vector<int64_t> &vals_out,
                                   std::string *error_out) {
    vals_out.clear();
    vals_out.reserve(count);
    if (count == 0u) { return true; }
    if (!ptr) { return Fail(error_out, "null PLAIN data buffer"); }

    switch (pt) {
    case ParquetPhysicalType::INT32:
        if (static_cast<size_t>(count) * 4u > len) { return Fail(error_out, "truncated INT32"); }
        for (uint32_t i = 0u; i < count; ++i) {
            if (is_signed) {
                int32_t v = 0; std::memcpy(&v, ptr + i * 4u, 4u);
                vals_out.push_back(static_cast<int64_t>(v));
            } else {
                uint32_t v = 0u; std::memcpy(&v, ptr + i * 4u, 4u);
                vals_out.push_back(static_cast<int64_t>(v));
            }
        }
        return true;
    case ParquetPhysicalType::INT64:
        if (static_cast<size_t>(count) * 8u > len) { return Fail(error_out, "truncated INT64"); }
        for (uint32_t i = 0u; i < count; ++i) {
            int64_t v = 0; std::memcpy(&v, ptr + i * 8u, 8u);
            vals_out.push_back(v);
        }
        return true;
    case ParquetPhysicalType::FLOAT:
        if (static_cast<size_t>(count) * 4u > len) { return Fail(error_out, "truncated FLOAT"); }
        for (uint32_t i = 0u; i < count; ++i) {
            uint32_t bits = 0u; std::memcpy(&bits, ptr + i * 4u, 4u);
            vals_out.push_back(static_cast<int64_t>(bits));
        }
        return true;
    case ParquetPhysicalType::DOUBLE:
        if (static_cast<size_t>(count) * 8u > len) { return Fail(error_out, "truncated DOUBLE"); }
        for (uint32_t i = 0u; i < count; ++i) {
            int64_t bits = 0; std::memcpy(&bits, ptr + i * 8u, 8u);
            vals_out.push_back(bits);
        }
        return true;
    case ParquetPhysicalType::BOOLEAN:
        if ((static_cast<size_t>(count) + 7u) / 8u > len) { return Fail(error_out, "truncated BOOL"); }
        for (uint32_t i = 0u; i < count; ++i) {
            vals_out.push_back(static_cast<int64_t>((ptr[i >> 3u] >> (i & 7u)) & 1u));
        }
        return true;
    case ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY:
        if (!is_decimal || type_len <= 0 ||
            static_cast<size_t>(count) * static_cast<size_t>(type_len) > len) {
            return Fail(error_out, "unsupported or truncated FIXED_LEN_BYTE_ARRAY payload");
        }
        for (uint32_t i = 0u; i < count; ++i) {
            int64_t v = 0;
            if (!DecodeBigEndianSignedInt64(ptr + static_cast<size_t>(i) * type_len,
                                            static_cast<size_t>(type_len), v)) {
                return Fail(error_out, "decimal value overflows int64_t");
            }
            vals_out.push_back(v);
        }
        return true;
    default:
        return Fail(error_out, "unsupported physical type in DecodePlainFixedValues");
    }
}

static bool DecodePlainByteArrays(const uint8_t *ptr, size_t len, uint32_t count,
                                  std::vector<std::string> &vals_out, std::string *error_out) {
    vals_out.clear();
    vals_out.reserve(count);
    size_t pos = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (pos + 4u > len) { return Fail(error_out, "truncated PLAIN BYTE_ARRAY length"); }
        uint32_t slen = 0u;
        std::memcpy(&slen, ptr + pos, 4u);
        pos += 4u;
        if (pos + slen > len) { return Fail(error_out, "truncated PLAIN BYTE_ARRAY bytes"); }
        vals_out.push_back(std::string(reinterpret_cast<const char *>(ptr + pos), slen));
        pos += slen;
    }
    return true;
}

template <class T>
static void ScatterValidValues(const std::vector<uint8_t> &valid, const std::vector<T> &dense,
                               std::vector<T> *out) {
    if (!out) { return; }
    out->assign(valid.size(), T());
    size_t d = 0u;
    for (size_t i = 0; i < valid.size(); ++i) {
        if (valid[i] != 0u) { (*out)[i] = dense[d++]; }
    }
}

bool DecodeUncompressedParquetPageForTest(const StorageChunkView &chunk,
                                          std::vector<int64_t> *out_i64,
                                          std::vector<std::string> *out_str,
                                          std::vector<uint8_t> *out_valid,
                                          std::string *error_out) {
    if (chunk.outer_codec != TENZZA_CODEC_NONE) {
        return Fail(error_out, "DecodeUncompressedParquetPageForTest requires outer_codec == NONE");
    }
    const ParquetBufferPinGuard *guard =
        chunk.pin_handle ? dynamic_cast<const ParquetBufferPinGuard *>(chunk.pin_handle.get())
                         : nullptr;
    if (!guard) { return Fail(error_out, "StorageChunkView is not backed by ParquetDirectAdapter"); }

    std::vector<uint8_t> valid;
    if (chunk.validity.encoding == StorageValidityEncoding::ALL_VALID) {
        valid.assign(chunk.row_count, 1u);
    } else if (chunk.validity.encoding == StorageValidityEncoding::ALL_NULL) {
        valid.assign(chunk.row_count, 0u);
    } else if (chunk.validity.encoding == StorageValidityEncoding::PARQUET_DEF_LEVELS_RLE) {
        if (!DecodeParquetDefLevelsRle(chunk.validity.def_levels_ptr,
                                       chunk.validity.def_levels_bytes, chunk.validity.bit_width,
                                       chunk.validity.max_def_level, chunk.row_count, valid,
                                       error_out)) {
            return false;
        }
    } else {
        return Fail(error_out, "unsupported StorageValidityEncoding");
    }

    uint32_t non_null = 0u;
    for (uint32_t i = 0u; i < chunk.row_count; ++i) { if (valid[i] != 0u) { ++non_null; } }
    if (out_valid) { *out_valid = valid; }

    const ParquetPhysicalType pt = guard->physical_type;
    const bool is_str = (pt == ParquetPhysicalType::BYTE_ARRAY && !guard->is_decimal);

    if (chunk.encoding == StorageEncodingTag::UNCOMPRESSED_FIXED) {
        std::vector<int64_t> dense;
        if (!DecodePlainFixedValues(chunk.data_ptr, static_cast<size_t>(chunk.data_bytes), non_null,
                                    pt, guard->type_length, guard->is_signed, guard->is_decimal,
                                    dense, error_out)) {
            return false;
        }
        ScatterValidValues(valid, dense, out_i64);
        return true;
    }
    if (chunk.encoding == StorageEncodingTag::PARQUET_BYTE_STREAM_SPLIT) {
        uint32_t width = chunk.value_width_bytes;
        if (pt == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY && guard->type_length > 0) {
            width = static_cast<uint32_t>(guard->type_length);
        }
        std::vector<uint8_t> interleaved;
        if (!DecodeParquetByteStreamSplit(chunk.data_ptr, static_cast<size_t>(chunk.data_bytes),
                                          non_null, width, interleaved, error_out)) {
            return false;
        }
        std::vector<int64_t> dense;
        if (!DecodePlainFixedValues(interleaved.data(), interleaved.size(), non_null, pt,
                                    guard->type_length, guard->is_signed, guard->is_decimal, dense,
                                    error_out)) {
            return false;
        }
        ScatterValidValues(valid, dense, out_i64);
        return true;
    }
    if (chunk.encoding == StorageEncodingTag::UNCOMPRESSED_VARCHAR_FORWARD) {
        std::vector<std::string> dense;
        if (!DecodePlainByteArrays(chunk.data_ptr, static_cast<size_t>(chunk.data_bytes), non_null,
                                   dense, error_out)) {
            return false;
        }
        ScatterValidValues(valid, dense, out_str);
        return true;
    }
    if (chunk.encoding == StorageEncodingTag::PARQUET_DELTA_BP) {
        std::vector<int64_t> dense;
        if (!DecodeDeltaBinaryPacked(chunk.data_ptr, static_cast<size_t>(chunk.data_bytes),
                                     non_null, dense, error_out)) {
            return false;
        }
        ScatterValidValues(valid, dense, out_i64);
        return true;
    }
    if (chunk.encoding == StorageEncodingTag::PARQUET_DELTA_LEN_BA) {
        std::vector<int64_t> lens;
        size_t consumed = 0u;
        if (!DecodeDeltaBinaryPacked(chunk.data_ptr, static_cast<size_t>(chunk.data_bytes),
                                     non_null, lens, error_out, &consumed)) {
            return false;
        }
        std::vector<std::string> dense(non_null);
        size_t pos = consumed;
        const size_t total = static_cast<size_t>(chunk.data_bytes);
        for (uint32_t d = 0u; d < non_null; ++d) {
            if (lens[d] < 0 || static_cast<uint64_t>(lens[d]) > total - pos) {
                return Fail(error_out, "DELTA_LENGTH_BYTE_ARRAY string length OOB");
            }
            const size_t sl = static_cast<size_t>(lens[d]);
            dense[d].assign(reinterpret_cast<const char *>(chunk.data_ptr + pos), sl);
            pos += sl;
        }
        ScatterValidValues(valid, dense, out_str);
        return true;
    }
    if (chunk.encoding == StorageEncodingTag::PARQUET_RLE_DICT) {
        if (!guard->dict_view.present || guard->dict_view.outer_codec != TENZZA_CODEC_NONE) {
            return Fail(error_out, "uncompressed dictionary page required");
        }
        std::vector<uint32_t> indices;
        if (non_null > 0u) {
            if (!chunk.data_ptr || chunk.data_bytes < 1ULL) {
                return Fail(error_out, "missing RLE_DICTIONARY bit-width byte");
            }
            if (!DecodeRleBitPackedStream(chunk.data_ptr + 1u,
                                          static_cast<size_t>(chunk.data_bytes - 1ULL),
                                          chunk.data_ptr[0], non_null, indices, error_out)) {
                return false;
            }
        }
        if (is_str) {
            std::vector<std::string> dict_vals;
            if (!DecodePlainByteArrays(guard->dict_view.data_ptr,
                                       static_cast<size_t>(guard->dict_view.uncompressed_bytes),
                                       guard->dict_view.num_values, dict_vals, error_out)) {
                return false;
            }
            std::vector<std::string> dense(non_null);
            for (uint32_t d = 0u; d < non_null; ++d) {
                if (indices[d] >= dict_vals.size()) { return Fail(error_out, "dict index OOB"); }
                dense[d] = dict_vals[indices[d]];
            }
            ScatterValidValues(valid, dense, out_str);
            return true;
        }
        std::vector<int64_t> dict_vals;
        if (!DecodePlainFixedValues(guard->dict_view.data_ptr,
                                    static_cast<size_t>(guard->dict_view.uncompressed_bytes),
                                    guard->dict_view.num_values, pt, guard->type_length,
                                    guard->is_signed, guard->is_decimal, dict_vals, error_out)) {
            return false;
        }
        std::vector<int64_t> dense(non_null);
        for (uint32_t d = 0u; d < non_null; ++d) {
            if (indices[d] >= dict_vals.size()) { return Fail(error_out, "dict index OOB"); }
            dense[d] = dict_vals[indices[d]];
        }
        ScatterValidValues(valid, dense, out_i64);
        return true;
    }
    return Fail(error_out, "unsupported StorageEncodingTag in Parquet test decoder");
}

} // namespace tenzza
} // namespace duckdb
