// SPDX-License-Identifier: Apache-2.0
// Direct zero-copy Vortex VTXF storage adapter implementing CompressedStorageSource
// plus strict CPU decode helpers for read_vortex(path) and CPU fallback execution.
// Uses AsyncIoTransport (with optional O_DIRECT & coalesced batch reads),
// LocalFileMetadataCache, and vortex.zoned / vortex.stats ZoneMap extraction.
// Strict -std=c++11; zero external library dependencies; zero third_party/duckdb patches.
#pragma once

#include "storage/compressed_storage_source.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

struct VortexCachedMetadata;

enum class VortexTypeKind : uint8_t {
    NULL_TYPE = 1,
    BOOL = 2,
    PRIMITIVE = 3,
    UTF8 = 5,
    BINARY = 6,
    STRUCT = 7,
    UNSUPPORTED = 255,
};

enum class VortexPType : uint8_t {
    U8 = 0,
    U16 = 1,
    U32 = 2,
    U64 = 3,
    I8 = 4,
    I16 = 5,
    I32 = 6,
    I64 = 7,
    F16 = 8,
    F32 = 9,
    F64 = 10,
    INVALID = 255,
};

inline uint8_t VortexPTypeWidthBytes(VortexPType pt) {
    switch (pt) {
    case VortexPType::U8:
    case VortexPType::I8:
        return 1u;
    case VortexPType::U16:
    case VortexPType::I16:
    case VortexPType::F16:
        return 2u;
    case VortexPType::U32:
    case VortexPType::I32:
    case VortexPType::F32:
        return 4u;
    case VortexPType::U64:
    case VortexPType::I64:
    case VortexPType::F64:
        return 8u;
    default:
        return 0u;
    }
}

inline bool VortexPTypeIsUnsignedInt(VortexPType pt) {
    return pt == VortexPType::U8 || pt == VortexPType::U16 ||
           pt == VortexPType::U32 || pt == VortexPType::U64;
}

inline bool VortexPTypeIsSignedInt(VortexPType pt) {
    return pt == VortexPType::I8 || pt == VortexPType::I16 ||
           pt == VortexPType::I32 || pt == VortexPType::I64;
}

inline bool VortexPTypeIsInt(VortexPType pt) {
    return VortexPTypeIsUnsignedInt(pt) || VortexPTypeIsSignedInt(pt);
}

inline bool VortexPTypeIsFloat(VortexPType pt) {
    return pt == VortexPType::F32 || pt == VortexPType::F64;
}

inline bool VortexByteToPType(uint64_t v, VortexPType &out) {
    if (v > static_cast<uint64_t>(VortexPType::F64)) {
        return false;
    }
    out = static_cast<VortexPType>(v);
    return true;
}

inline VortexPType VortexSignedToUnsignedPType(VortexPType pt) {
    switch (pt) {
    case VortexPType::I8:
        return VortexPType::U8;
    case VortexPType::I16:
        return VortexPType::U16;
    case VortexPType::I32:
        return VortexPType::U32;
    case VortexPType::I64:
        return VortexPType::U64;
    default:
        return VortexPType::INVALID;
    }
}

inline int64_t VortexSignExtendBits(uint64_t raw, uint8_t wb) {
    if (wb == 1u) return static_cast<int8_t>(static_cast<uint8_t>(raw));
    if (wb == 2u) return static_cast<int16_t>(static_cast<uint16_t>(raw));
    if (wb == 4u) return static_cast<int32_t>(static_cast<uint32_t>(raw));
    int64_t v = 0;
    std::memcpy(&v, &raw, sizeof(v));
    return v;
}

inline uint64_t VortexMaskWidthBits(uint64_t raw, uint8_t wb) {
    if (wb == 1u) return raw & 0xFFULL;
    if (wb == 2u) return raw & 0xFFFFULL;
    if (wb == 4u) return raw & 0xFFFFFFFFULL;
    return raw;
}

struct VortexColumnSchema {
    std::string name;
    VortexTypeKind kind;
    VortexPType ptype;
    bool nullable;

    VortexColumnSchema()
        : kind(VortexTypeKind::UNSUPPORTED), ptype(VortexPType::INVALID), nullable(true) {}
};

struct VortexSegmentSpec {
    uint64_t offset;
    uint32_t length;
    uint8_t alignment_exponent;

    VortexSegmentSpec() : offset(0), length(0), alignment_exponent(0) {}
};

struct VortexLayoutNode {
    std::string encoding;
    uint64_t row_count;
    std::vector<uint8_t> metadata;
    std::vector<uint32_t> segments;
    std::vector<VortexLayoutNode> children;

    VortexLayoutNode() : row_count(0) {}
};

struct VortexBlockLayout {
    uint64_t row_start;
    uint64_t row_count;
    std::vector<VortexLayoutNode> col_layouts;
    std::vector<StorageBlockStats> col_stats;

    VortexBlockLayout() : row_start(0), row_count(0) {}
};

// Materialized CPU column block returned by VortexDirectAdapter::DecodeColumnBlock().
struct VortexDecodedColumn {
    VortexTypeKind kind;
    VortexPType ptype;
    uint64_t row_count;
    // Empty => ALL_VALID. Non-empty => size == row_count (1 = valid, 0 = NULL).
    std::vector<uint8_t> validity;
    std::vector<uint8_t> bool_values;
    std::vector<uint64_t> u64_values;
    std::vector<int64_t> i64_values;
    std::vector<float> f32_values;
    std::vector<double> f64_values;
    std::vector<uint32_t> str_offsets;
    std::vector<uint8_t> str_bytes;

    VortexDecodedColumn()
        : kind(VortexTypeKind::UNSUPPORTED), ptype(VortexPType::INVALID), row_count(0) {}

    bool IsValid(uint64_t idx) const {
        return validity.empty() || (idx < validity.size() && validity[idx] != 0u);
    }

    void EnsureValidity() {
        if (validity.empty()) validity.assign(static_cast<size_t>(row_count), 1u);
    }

    void InitEmpty(VortexTypeKind k, VortexPType pt, uint64_t rows) {
        *this = VortexDecodedColumn();
        kind = k;
        ptype = pt;
        row_count = rows;
        const size_t n = static_cast<size_t>(rows);
        if (k == VortexTypeKind::BOOL) bool_values.assign(n, 0u);
        else if (k == VortexTypeKind::PRIMITIVE) {
            if (VortexPTypeIsUnsignedInt(pt)) u64_values.assign(n, 0u);
            else if (VortexPTypeIsSignedInt(pt)) i64_values.assign(n, 0);
            else if (pt == VortexPType::F32) f32_values.assign(n, 0.0f);
            else if (pt == VortexPType::F64) f64_values.assign(n, 0.0);
        } else if (k == VortexTypeKind::UTF8 || k == VortexTypeKind::BINARY) {
            str_offsets.assign(n + 1u, 0u);
        }
    }

    void CopyFixedFrom(const VortexDecodedColumn &src, size_t si, size_t di) {
        if (kind == VortexTypeKind::BOOL) bool_values[di] = src.bool_values[si];
        else if (kind == VortexTypeKind::PRIMITIVE) {
            if (VortexPTypeIsUnsignedInt(ptype)) u64_values[di] = src.u64_values[si];
            else if (VortexPTypeIsSignedInt(ptype)) i64_values[di] = src.i64_values[si];
            else if (ptype == VortexPType::F32) f32_values[di] = src.f32_values[si];
            else if (ptype == VortexPType::F64) f64_values[di] = src.f64_values[si];
        }
    }

    bool ReadIntIndex(size_t pos, uint64_t &out) const {
        if (pos >= row_count || !IsValid(pos)) return false;
        if (VortexPTypeIsUnsignedInt(ptype)) {
            out = u64_values[pos];
            return true;
        }
        if (VortexPTypeIsSignedInt(ptype) && i64_values[pos] >= 0) {
            out = static_cast<uint64_t>(i64_values[pos]);
            return true;
        }
        return false;
    }

    bool AppendStrFrom(const VortexDecodedColumn &src, size_t si) {
        const uint32_t s = src.str_offsets[si];
        const uint32_t e = src.str_offsets[si + 1u];
        if (e > s) {
            if (str_bytes.size() + (e - s) > 0xFFFFFFFFULL) return false;
            str_bytes.insert(str_bytes.end(), src.str_bytes.begin() + s, src.str_bytes.begin() + e);
        }
        return true;
    }

    bool ApplyValidity(const VortexDecodedColumn &vcol) {
        if (vcol.kind != VortexTypeKind::BOOL || vcol.row_count != row_count) return false;
        EnsureValidity();
        for (size_t i = 0; i < static_cast<size_t>(row_count); ++i) {
            const uint8_t ok = (vcol.IsValid(i) && vcol.bool_values[i] != 0u) ? 1u : 0u;
            validity[i] = static_cast<uint8_t>(validity[i] & ok);
        }
        return true;
    }

    bool AppendColumn(const VortexDecodedColumn &src) {
        if (row_count == 0u && kind == VortexTypeKind::UNSUPPORTED) {
            *this = src;
            return true;
        }
        if (kind != src.kind || ptype != src.ptype) return false;
        if (!validity.empty() || !src.validity.empty()) {
            EnsureValidity();
            if (!src.validity.empty()) {
                validity.insert(validity.end(), src.validity.begin(), src.validity.end());
            } else {
                validity.insert(validity.end(), static_cast<size_t>(src.row_count), 1u);
            }
        }
        if (kind == VortexTypeKind::BOOL) {
            bool_values.insert(bool_values.end(), src.bool_values.begin(), src.bool_values.end());
        } else if (kind == VortexTypeKind::PRIMITIVE) {
            if (VortexPTypeIsUnsignedInt(ptype)) {
                u64_values.insert(u64_values.end(), src.u64_values.begin(), src.u64_values.end());
            } else if (VortexPTypeIsSignedInt(ptype)) {
                i64_values.insert(i64_values.end(), src.i64_values.begin(), src.i64_values.end());
            } else if (ptype == VortexPType::F32) {
                f32_values.insert(f32_values.end(), src.f32_values.begin(), src.f32_values.end());
            } else if (ptype == VortexPType::F64) {
                f64_values.insert(f64_values.end(), src.f64_values.begin(), src.f64_values.end());
            }
        } else if (kind == VortexTypeKind::UTF8 || kind == VortexTypeKind::BINARY) {
            const uint64_t base_off = static_cast<uint64_t>(str_bytes.size());
            if (base_off + src.str_bytes.size() > 0xFFFFFFFFULL) return false;
            str_bytes.insert(str_bytes.end(), src.str_bytes.begin(), src.str_bytes.end());
            for (size_t i = 1; i < src.str_offsets.size(); ++i) {
                str_offsets.push_back(static_cast<uint32_t>(base_off + src.str_offsets[i]));
            }
        }
        row_count += src.row_count;
        return true;
    }
};

class VortexDirectAdapter : public CompressedStorageSource {
public:
    VortexDirectAdapter();
    ~VortexDirectAdapter() override;

    // Opens `path`, validates VTXF v1 magic/EOF, parses Postscript, Footer, DType struct schema,
    // Layout tree, and vortex.zoned / vortex.stats ZoneMaps (with LocalFileMetadataCache reuse).
    // Fails closed with an `UNSUPPORTED_VORTEX_LAYOUT: ...` message on invalid magic, future
    // footer version, truncated/corrupt FlatBuffers, or unsupported nested layouts.
    bool Open(const std::string &path, std::string *error_out = nullptr);
    bool Open(const std::string &path, std::shared_ptr<AsyncIoTransport> transport,
              std::string *error_out = nullptr);

    void Close();

    bool IsOpen() const { return fd_ >= 0 && is_open_; }
    bool WasMetadataCacheHit() const { return metadata_cache_hit_; }
    bool IsDirectIoEnabled() const { return direct_fd_ >= 0; }
    int GetFileDescriptor() const { return (direct_fd_ >= 0) ? direct_fd_ : fd_; }
    const std::string &Path() const { return path_; }
    uint16_t FormatVersion() const;
    const std::vector<VortexColumnSchema> &Columns() const;
    const std::vector<std::string> &ArraySpecs() const;
    const std::vector<std::string> &LayoutSpecs() const;
    const std::vector<VortexSegmentSpec> &SegmentSpecs() const;

    // CompressedStorageSource interface
    StorageBackendKind BackendKind() const override { return StorageBackendKind::VORTEX; }
    IoTransportKind TransportKind() const override;
    uint64_t GetTableIdentityHash() const override;
    uint64_t GetTotalRowCount() const override;
    uint32_t GetColumnCount() const override;
    uint32_t GetBlockCount() const override;

    bool GetBlockStats(uint32_t block_idx, uint32_t col_idx,
                       StorageBlockStats &out) const override;

    bool PinCompressedSegment(uint32_t block_idx, uint32_t col_idx,
                              std::vector<StorageChunkView> &out_chunks,
                              std::string *fail_reason = nullptr) const override;

    bool PinCompressedSegmentsBatch(
        const std::vector<std::pair<uint32_t, uint32_t> > &block_col_pairs,
        std::vector<std::vector<StorageChunkView> > &out_per_pair,
        std::string *fail_reason = nullptr) const override;

    // Decodes one block of column `col_idx` into flat CPU arrays for read_vortex() and CPU fallback.
    bool DecodeColumnBlock(uint32_t block_idx, uint32_t col_idx, VortexDecodedColumn &out,
                           std::string *error_out = nullptr) const;

    // Coalesced batch decode of multiple columns for a single block (1 AsyncIoTransport::ReadBatch).
    bool DecodeBlockColumnsBatch(uint32_t block_idx, const std::vector<uint32_t> &col_indices,
                                 std::vector<VortexDecodedColumn> &out_cols,
                                 std::string *error_out = nullptr) const;

    // Returns row start and row count of block `block_idx`.
    bool GetBlockRange(uint32_t block_idx, uint64_t &row_start, uint64_t &row_count) const;

private:
    bool ReadFileRange(uint64_t offset, size_t length, std::vector<uint8_t> &out,
                       std::string *error_out) const;
    bool ReadFileSpansCoalesced(const std::vector<std::pair<uint64_t, uint64_t> > &spans,
                                std::vector<std::vector<uint8_t> > &out_buffers,
                                std::string *error_out) const;
    bool ReadSegmentBytes(uint32_t seg_idx, std::vector<uint8_t> &out,
                          std::string *error_out) const;
    bool ReadSegmentsCoalesced(const std::vector<uint32_t> &seg_indices,
                               std::vector<std::vector<uint8_t> > &out_buffers,
                               std::string *error_out) const;

    int fd_;
    int direct_fd_;
    bool is_open_;
    bool metadata_cache_hit_;
    std::string path_;
    uint64_t file_size_;
    std::shared_ptr<AsyncIoTransport> transport_;
    std::shared_ptr<const VortexCachedMetadata> meta_;
};

} // namespace tenzza
} // namespace duckdb
