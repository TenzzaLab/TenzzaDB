// SPDX-License-Identifier: Apache-2.0
// Isolated DuckDB 1.3.0 persistent fixed-width segment reader (Constant/RLE/BitPacking/Uncompressed).
// Strict -std=c++11; zero patches to third_party/duckdb; fail-closed on unsupported encodings.
#pragma once

#ifdef TENZZA_PACKED_VARCHAR_130

#include "storage/duckdb_segment_file_view.hpp"

namespace duckdb {
namespace tenzza {

namespace detail {

template <class T>
struct FixedPhysicalTypeTrait;

template <>
struct FixedPhysicalTypeTrait<int8_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::INT8; }
    static inline uint8_t Width() { return 1u; }
    static inline uint8_t IsSigned() { return 1u; }
    static inline int64_t ToInt64BitCast(int8_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(int8_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<int16_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::INT16; }
    static inline uint8_t Width() { return 2u; }
    static inline uint8_t IsSigned() { return 1u; }
    static inline int64_t ToInt64BitCast(int16_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(int16_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<int32_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::INT32; }
    static inline uint8_t Width() { return 4u; }
    static inline uint8_t IsSigned() { return 1u; }
    static inline int64_t ToInt64BitCast(int32_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(int32_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<int64_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::INT64; }
    static inline uint8_t Width() { return 8u; }
    static inline uint8_t IsSigned() { return 1u; }
    static inline int64_t ToInt64BitCast(int64_t v) { return v; }
    static inline bool ToInt64Ordered(int64_t v, int64_t &out) {
        out = v;
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<uint8_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::UINT8; }
    static inline uint8_t Width() { return 1u; }
    static inline uint8_t IsSigned() { return 0u; }
    static inline int64_t ToInt64BitCast(uint8_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(uint8_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<uint16_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::UINT16; }
    static inline uint8_t Width() { return 2u; }
    static inline uint8_t IsSigned() { return 0u; }
    static inline int64_t ToInt64BitCast(uint16_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(uint16_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<uint32_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::UINT32; }
    static inline uint8_t Width() { return 4u; }
    static inline uint8_t IsSigned() { return 0u; }
    static inline int64_t ToInt64BitCast(uint32_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(uint32_t v, int64_t &out) {
        out = static_cast<int64_t>(v);
        return true;
    }
};

template <>
struct FixedPhysicalTypeTrait<uint64_t> {
    static inline PhysicalType ExpectedPhysicalType() { return PhysicalType::UINT64; }
    static inline uint8_t Width() { return 8u; }
    static inline uint8_t IsSigned() { return 0u; }
    static inline int64_t ToInt64BitCast(uint64_t v) { return static_cast<int64_t>(v); }
    static inline bool ToInt64Ordered(uint64_t v, int64_t &out) {
        if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(v);
        return true;
    }
};

} // namespace detail

// Resolves a DuckDB LogicalType to fixed integer width (1, 2, 4, 8) and signedness (1 or 0).
// Returns false for unsupported types (FLOAT/DOUBLE/HUGEINT/BOOLEAN/VARCHAR/nested).
inline bool ResolveFixedLogicalType(const LogicalType &type, uint8_t &src_width_out,
                                    uint8_t &is_signed_out) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
        src_width_out = 1u;
        is_signed_out = 1u;
        return true;
    case LogicalTypeId::SMALLINT:
        src_width_out = 2u;
        is_signed_out = 1u;
        return true;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE:
        src_width_out = 4u;
        is_signed_out = 1u;
        return true;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIME:
        src_width_out = 8u;
        is_signed_out = 1u;
        return true;
    case LogicalTypeId::UTINYINT:
        src_width_out = 1u;
        is_signed_out = 0u;
        return true;
    case LogicalTypeId::USMALLINT:
        src_width_out = 2u;
        is_signed_out = 0u;
        return true;
    case LogicalTypeId::UINTEGER:
        src_width_out = 4u;
        is_signed_out = 0u;
        return true;
    case LogicalTypeId::UBIGINT:
        src_width_out = 8u;
        is_signed_out = 0u;
        return true;
    case LogicalTypeId::DECIMAL:
        switch (type.InternalType()) {
        case PhysicalType::INT16:
            src_width_out = 2u;
            is_signed_out = 1u;
            return true;
        case PhysicalType::INT32:
            src_width_out = 4u;
            is_signed_out = 1u;
            return true;
        case PhysicalType::INT64:
            src_width_out = 8u;
            is_signed_out = 1u;
            return true;
        default:
            return false;
        }
    default:
        return false;
    }
}

// ============================================================================
// Fixed-Width Persistent Segment Reader (Constant / RLE / BitPacking / Uncompressed)
// ============================================================================

struct FixedCompSegmentBatch {
    std::vector<TenzzaFixedCompSegInput> segs;
    SegmentPinOwner owner;
    uint64_t total_rows;
    uint8_t src_width;
    uint8_t is_signed;
    bool has_null;

    FixedCompSegmentBatch() : total_rows(0), src_width(0), is_signed(1), has_null(false) {}

    void Clear() {
        segs.clear();
        owner.Clear();
        total_rows = 0;
        src_width = 0;
        is_signed = 1;
        has_null = false;
    }

    // Moves all segments and owned pins from `src` into `*this` without invalidating pointers.
    void AppendFrom(FixedCompSegmentBatch &src) {
        if (src.segs.empty()) {
            return;
        }
        segs.insert(segs.end(), src.segs.begin(), src.segs.end());
        owner.AppendFrom(src.owner);
        total_rows += src.total_rows;
        if (src_width == 0u) {
            src_width = src.src_width;
            is_signed = src.is_signed;
        }
        has_null = has_null || src.has_null;
        src.Clear();
    }
};

// Reads a single persistent fixed-width segment into `TenzzaFixedCompSegInput`.
// Supports: COMPRESSION_CONSTANT, COMPRESSION_RLE, COMPRESSION_BITPACKING, COMPRESSION_UNCOMPRESSED.
// Fails closed cleanly (returns false) on ALP, ALPRD, ZSTD, CHIMP, PATAS, ROARING, or transient.
template <class T>
inline bool ReadPersistentFixedSegment(ColumnSegment *seg, uint64_t row_start_out,
                                       const BaseStatistics *rg_stats, ColumnScanState &col_scan,
                                       SegmentPinOwner &owner,
                                       TenzzaFixedCompSegInput &out) {
    typedef typename std::make_unsigned<T>::type T_U;
    typedef detail::FixedPhysicalTypeTrait<T> Trait;

    if (!seg || seg->segment_type != ColumnSegmentType::PERSISTENT) {
        return false;
    }
    if (seg->type.InternalType() != Trait::ExpectedPhysicalType() ||
        seg->type_size != sizeof(T)) {
        return false;
    }
    const idx_t seg_count = seg->count.load();
    if (seg_count == 0 || seg_count > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }

    std::memset(&out, 0, sizeof(out));
    out.row_start = row_start_out;
    out.row_count = static_cast<uint32_t>(seg_count);
    out.src_width = Trait::Width();
    out.is_signed = Trait::IsSigned();

    const BaseStatistics &sstats = seg->stats.statistics;
    bool has_valid_minmax = false;
    T seg_min = T(0);
    T seg_max = T(0);
    if (sstats.CanHaveNoNull() && NumericStats::HasMinMax(sstats)) {
        seg_min = NumericStats::GetMin<T>(sstats);
        seg_max = NumericStats::GetMax<T>(sstats);
        if (seg_min <= seg_max) {
            has_valid_minmax = true;
            int64_t mn64 = 0;
            int64_t mx64 = 0;
            if (Trait::ToInt64Ordered(seg_min, mn64) && Trait::ToInt64Ordered(seg_max, mx64)) {
                out.min_val = mn64;
                out.max_val = mx64;
                out.has_minmax = 1;
            }
        }
    }

    const CompressionType ct = seg->GetCompressionFunction().type;

    if (ct == CompressionType::COMPRESSION_CONSTANT) {
        // seg->block == nullptr is valid for COMPRESSION_CONSTANT.
        if (!sstats.CanHaveNoNull()) {
            out.encoding = TENZZA_FIXED_SEG_CONST_ALL_NULL;
            out.seg_has_null = 1u;
            out.valid_kind = static_cast<uint8_t>(TENZZA_VALID_ALL_NULL);
            out.valid_bytes = 0u;
            out.valid_bits_ptr = nullptr;
            out.payload_ptr = nullptr;
            out.payload_bytes = 0u;
            out.has_minmax = 0;
            out.min_val = 0;
            out.max_val = 0;
            return true;
        }
        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }
        if (vview.valid_kind == static_cast<uint8_t>(TENZZA_VALID_ALL_NULL)) {
            out.encoding = TENZZA_FIXED_SEG_CONST_ALL_NULL;
            out.seg_has_null = 1u;
            out.valid_kind = vview.valid_kind;
            out.valid_bytes = 0u;
            out.valid_bits_ptr = nullptr;
            out.payload_ptr = nullptr;
            out.payload_bytes = 0u;
            out.has_minmax = 0;
            out.min_val = 0;
            out.max_val = 0;
            return true;
        }
        if (!has_valid_minmax) {
            return false;
        }
        out.encoding = TENZZA_FIXED_SEG_CONST_VAL;
        out.const_val = Trait::ToInt64BitCast(seg_min);
        out.seg_has_null =
            (vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID)) ? 1u
                                                                                             : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.payload_ptr = nullptr;
        out.payload_bytes = 0u;
        return true;
    }

    if (ct == CompressionType::COMPRESSION_RLE) {
        if (!seg->block) {
            return false;
        }
        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        if (seg_size < 8u ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        uint64_t rle_count_offset = 0;
        std::memcpy(&rle_count_offset, base, sizeof(uint64_t));
        if (rle_count_offset < 8u || rle_count_offset > static_cast<uint64_t>(seg_size)) {
            return false;
        }
        const uint64_t max_by_vals = (rle_count_offset - 8u) / sizeof(T);
        const uint64_t max_by_cnts =
            (static_cast<uint64_t>(seg_size) - rle_count_offset) / sizeof(uint16_t);
        const uint64_t max_entries = std::min<uint64_t>(max_by_vals, max_by_cnts);

        // Sum uint16_t run lengths until cumulative sum == seg_count.
        // Guards trailing run_lengths[k] == 0 (emitted on exact multiples of 65535) and
        // never assumes adjacent runs hold distinct values (>65535 runs split across entries).
        uint64_t sum = 0;
        uint32_t exact_entries = 0;
        for (uint64_t k = 0; k < max_entries; ++k) {
            uint16_t rl = 0;
            std::memcpy(&rl, base + rle_count_offset + k * sizeof(uint16_t), sizeof(uint16_t));
            if (rl == 0u) {
                if (sum == static_cast<uint64_t>(seg_count)) {
                    break;
                }
                return false;
            }
            sum += static_cast<uint64_t>(rl);
            if (sum > static_cast<uint64_t>(seg_count)) {
                return false;
            }
            exact_entries = static_cast<uint32_t>(k + 1u);
            if (sum == static_cast<uint64_t>(seg_count)) {
                break;
            }
        }
        if (sum != static_cast<uint64_t>(seg_count) || exact_entries == 0u) {
            return false;
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(seg_size));
        }
        out.encoding = TENZZA_FIXED_SEG_RLE;
        // Critical NULL invariant: RLE absorbs SQL NULLs into last_seen_count; gate GPU
        // run-weight shortcuts strictly on !seg_has_null.
        out.seg_has_null =
            (sstats.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.payload_ptr = base;
        out.payload_bytes = static_cast<uint32_t>(seg_size);
        out.aux_off = static_cast<uint32_t>(rle_count_offset);
        out.entry_count = exact_entries;
        return true;
    }

    if (ct == CompressionType::COMPRESSION_BITPACKING) {
        static const idx_t kBpMetaGroupSize =
            (STANDARD_VECTOR_SIZE > 512 ? STANDARD_VECTOR_SIZE : 2048);
        if (kBpMetaGroupSize != 2048u || !seg->block) {
            return false;
        }
        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        if (seg_size < 8u ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        uint64_t meta_end_off = 0;
        std::memcpy(&meta_end_off, base, sizeof(uint64_t));
        if (meta_end_off < 8u || meta_end_off > static_cast<uint64_t>(seg_size)) {
            return false;
        }
        const uint64_t num_groups = (static_cast<uint64_t>(seg_count) + 2047u) / 2048u;
        if (num_groups == 0u ||
            num_groups > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
            meta_end_off < 8u + num_groups * 4u) {
            return false;
        }
        const uint64_t meta_start_off = meta_end_off - num_groups * 4u;

        // Validate every downwards metadata word and per-group payload bounds.
        for (uint64_t g = 0; g < num_groups; ++g) {
            uint32_t enc = 0;
            std::memcpy(&enc, base + meta_end_off - (g + 1u) * 4u, sizeof(uint32_t));
            const uint8_t mode = static_cast<uint8_t>(enc >> 24u);
            const uint64_t off = static_cast<uint64_t>(enc & 0x00FFFFFFu);
            if (off < 8u || off > meta_start_off) {
                return false;
            }
            const uint64_t group_rows =
                std::min<uint64_t>(2048u, static_cast<uint64_t>(seg_count) - g * 2048u);
            if (mode == TENZZA_BP_CONSTANT) {
                if (sizeof(T) > meta_start_off - off) {
                    return false;
                }
            } else if (mode == TENZZA_BP_CONSTANT_DELTA) {
                if (2u * sizeof(T) > meta_start_off - off) {
                    return false;
                }
            } else if (mode == TENZZA_BP_FOR ||
                       mode == TENZZA_BP_DELTA_FOR) {
                const uint64_t hdr_bytes = (mode == TENZZA_BP_FOR)
                                               ? (2u * sizeof(T))
                                               : (3u * sizeof(T));
                if (hdr_bytes > meta_start_off - off) {
                    return false;
                }
                T raw_width = T(0);
                std::memcpy(&raw_width, base + off + sizeof(T), sizeof(T));
                const uint64_t width_u = static_cast<uint64_t>(static_cast<T_U>(raw_width));
                if (width_u > sizeof(T) * 8u) {
                    return false;
                }
                const uint64_t rounded_rows = (group_rows + 31u) & ~uint64_t(31u);
                const uint64_t bp_bytes = (rounded_rows * width_u) / 8u;
                if (bp_bytes > meta_start_off - off - hdr_bytes) {
                    return false;
                }
            } else {
                return false;
            }
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(seg_size));
        }
        out.encoding = TENZZA_FIXED_SEG_BITPACKING;
        out.seg_has_null =
            (vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID)) ? 1u
                                                                                             : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.payload_ptr = base;
        out.payload_bytes = static_cast<uint32_t>(seg_size);
        out.aux_off = static_cast<uint32_t>(meta_end_off);
        out.entry_count = static_cast<uint32_t>(num_groups);
        return true;
    }

    if (ct == CompressionType::COMPRESSION_UNCOMPRESSED) {
        if (!seg->block) {
            return false;
        }
        detail::ResolvedSegmentBlock blk;
        if (!detail::ResolveSegmentBlockData(seg, owner, blk)) {
            return false;
        }
        const idx_t offset = seg->GetBlockOffset();
        const idx_t block_size = seg->GetBlockManager().GetBlockSize();
        if (offset >= block_size) {
            return false;
        }
        const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
        const uint64_t raw_bytes = static_cast<uint64_t>(seg_count) * sizeof(T);
        if (raw_bytes > static_cast<uint64_t>(seg_size) ||
            raw_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(raw_bytes));
        }
        out.encoding = TENZZA_FIXED_SEG_UNCOMPRESSED;
        out.seg_has_null =
            (vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID)) ? 1u
                                                                                             : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.payload_ptr = base;
        out.payload_bytes = static_cast<uint32_t>(raw_bytes);
        out.aux_off = 0u;
        out.entry_count = 0u;
        return true;
    }

    // Fail closed cleanly on ALP, ALPRD, ZSTD, CHIMP, PATAS, ROARING, PFOR_DELTA, etc.
    return false;
}

// Reads all persistent fixed-width segments belonging to a single RowGroup.
// `row_base_offset` is typically `rg->start` for full-column uploads or `0` for sparse RG slices.
// On failure, rolls back `out` cleanly to its prior state and returns false.
template <class T>
inline bool ReadPersistentFixedRowGroupSegments(RowGroup *rg, idx_t col_primary_idx,
                                                ColumnScanState &col_scan,
                                                uint64_t row_base_offset,
                                                FixedCompSegmentBatch &out) {
    typedef detail::FixedPhysicalTypeTrait<T> Trait;
    if (!rg) {
        return false;
    }
    const idx_t rg_count = rg->count.load();
    if (rg->GetCommittedRowCount() != rg_count) {
        return false;
    }
    if (rg_count == 0) {
        if (out.src_width == 0u) {
            out.src_width = Trait::Width();
            out.is_signed = Trait::IsSigned();
        }
        return true;
    }
    if (!col_scan.current) {
        return false;
    }

    const size_t orig_segs = out.segs.size();
    const size_t orig_pins = out.owner.pins.size();
    const size_t orig_valid = out.owner.owned_valid_words.size();
    const size_t orig_u32 = out.owner.owned_u32_bufs.size();
    const uint64_t orig_total = out.total_rows;
    const uint8_t orig_width = out.src_width;
    const uint8_t orig_signed = out.is_signed;
    const bool orig_has_null = out.has_null;

    auto rollback = [&]() {
        out.segs.resize(orig_segs);
        while (out.owner.pins.size() > orig_pins) {
            out.owner.pins.pop_back();
        }
        while (out.owner.owned_valid_words.size() > orig_valid) {
            out.owner.owned_valid_words.pop_back();
        }
        while (out.owner.owned_u32_bufs.size() > orig_u32) {
            out.owner.owned_u32_bufs.pop_back();
        }
        out.total_rows = orig_total;
        out.src_width = orig_width;
        out.is_signed = orig_signed;
        out.has_null = orig_has_null;
    };

    if (!out.owner.direct_view_resolved) {
        AttachDirectReadOnlyFileView(rg->GetCollection().GetAttached(), out.owner);
    }
    if (!out.owner.rg_already_prefetched && out.owner.direct_view && out.owner.direct_block_manager) {
        detail::PrefetchColumnScanSegments(col_scan, out.owner.direct_view.get(),
                                           out.owner.direct_block_manager);
    }

    unique_ptr<BaseStatistics> rg_stats = rg->GetStatistics(col_primary_idx);
    const idx_t rg_start = rg->start;
    idx_t rg_rows_read = 0;

    for (ColumnSegment *seg = col_scan.current; seg;
         seg = col_scan.segment_tree ? col_scan.segment_tree->GetNextSegment(seg) : nullptr) {
        const idx_t scount = seg->count.load();
        if (scount == 0) {
            continue;
        }
        if (seg->start != rg_start + rg_rows_read || rg_rows_read + scount > rg_count) {
            rollback();
            return false;
        }
        TenzzaFixedCompSegInput seg_in;
        if (!ReadPersistentFixedSegment<T>(seg, row_base_offset + rg_rows_read, rg_stats.get(),
                                           col_scan, out.owner, seg_in)) {
            rollback();
            return false;
        }
        out.segs.push_back(seg_in);
        rg_rows_read += scount;
        if (seg_in.seg_has_null != 0u) {
            out.has_null = true;
        }
    }

    if (rg_rows_read != rg_count) {
        rollback();
        return false;
    }
    out.total_rows += static_cast<uint64_t>(rg_rows_read);
    out.src_width = Trait::Width();
    out.is_signed = Trait::IsSigned();
    return true;
}

// Non-templated LogicalType dispatcher for ReadPersistentFixedRowGroupSegments.
inline bool ReadPersistentFixedRowGroupSegments(RowGroup *rg, idx_t col_primary_idx,
                                                const LogicalType &col_type,
                                                ColumnScanState &col_scan,
                                                uint64_t row_base_offset,
                                                FixedCompSegmentBatch &out) {
    uint8_t src_w = 0u;
    uint8_t is_signed = 1u;
    if (!ResolveFixedLogicalType(col_type, src_w, is_signed)) {
        return false;
    }
    if (is_signed) {
        if (src_w == 1u) {
            return ReadPersistentFixedRowGroupSegments<int8_t>(rg, col_primary_idx, col_scan,
                                                               row_base_offset, out);
        }
        if (src_w == 2u) {
            return ReadPersistentFixedRowGroupSegments<int16_t>(rg, col_primary_idx, col_scan,
                                                                row_base_offset, out);
        }
        if (src_w == 4u) {
            return ReadPersistentFixedRowGroupSegments<int32_t>(rg, col_primary_idx, col_scan,
                                                                row_base_offset, out);
        }
        return ReadPersistentFixedRowGroupSegments<int64_t>(rg, col_primary_idx, col_scan,
                                                            row_base_offset, out);
    } else {
        if (src_w == 1u) {
            return ReadPersistentFixedRowGroupSegments<uint8_t>(rg, col_primary_idx, col_scan,
                                                                row_base_offset, out);
        }
        if (src_w == 2u) {
            return ReadPersistentFixedRowGroupSegments<uint16_t>(rg, col_primary_idx, col_scan,
                                                                 row_base_offset, out);
        }
        if (src_w == 4u) {
            return ReadPersistentFixedRowGroupSegments<uint32_t>(rg, col_primary_idx, col_scan,
                                                                 row_base_offset, out);
        }
        return ReadPersistentFixedRowGroupSegments<uint64_t>(rg, col_primary_idx, col_scan,
                                                             row_base_offset, out);
    }
}

// Reads all persistent fixed-width segments for a single column across an entire table,
// parallelizing across contiguous RowGroup ranges when num_rgs >= 16 while keeping the main
// thread's TableScanState / checkpoint_lock alive for the entire duration.
template <class T>
inline bool ReadPersistentFixedColumnSegmentsParallel(ClientContext &ctx, DuckTableEntry &dt,
                                                      StorageIndex col_idx,
                                                      FixedCompSegmentBatch &out,
                                                      size_t max_threads) {
    out.Clear();
    if (!IsReadOnlyCheckpointedTableForSegments(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0) {
        return false;
    }
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    vector<StorageIndex> col_ids;
    col_ids.push_back(col_idx);
    TableScanState st;
    dt.GetStorage().InitializeScan(ctx, tx, st, col_ids, nullptr);
    RowGroup *rg0 = st.table_state.row_group;
    if (!rg0) {
        return false;
    }
    RowGroupCollection &coll = rg0->GetCollection();
    const idx_t col_primary = col_idx.GetPrimaryIndex();

    std::vector<RowGroup *> rgs;
    for (int64_t rg_idx = 0;; ++rg_idx) {
        RowGroup *rg = coll.GetRowGroup(rg_idx);
        if (!rg) {
            break;
        }
        const idx_t rg_count = rg->count.load();
        if (rg->GetCommittedRowCount() != rg_count) {
            return false;
        }
        if (rg_count > 0) {
            rgs.push_back(rg);
        }
    }
    if (rgs.empty()) {
        return false;
    }

    BlockManager *direct_bm = nullptr;
    std::shared_ptr<DirectReadOnlyFileView> direct_view =
        DirectReadOnlyFileView::AcquireForAttached(dt.ParentCatalog().GetAttached(), &direct_bm);

    const size_t num_rgs = rgs.size();
    const size_t num_threads = storage_workers::ForSegments(ctx, num_rgs, max_threads);

    // A single reader on a large mapped column still uses the look-ahead loop.
    if (num_threads == 1u && !(direct_view && direct_bm && num_rgs >= 4u)) {
        out.owner.direct_view = direct_view;
        out.owner.direct_block_manager = direct_bm;
        out.owner.direct_view_resolved = true;
        out.segs.reserve(num_rgs * 2u);
        try {
            for (size_t i = 0; i < num_rgs; ++i) {
                RowGroup *rg = rgs[i];
                const idx_t rg_count = rg->count.load();
                if (!RowGroupCollection::InitializeScanInRowGroup(st.table_state, coll, *rg, 0,
                                                                  rg->start + rg_count)) {
                    out.Clear();
                    return false;
                }
                if (!ReadPersistentFixedRowGroupSegments<T>(
                        rg, col_primary, st.table_state.column_scans[0],
                        static_cast<uint64_t>(rg->start), out)) {
                    out.Clear();
                    return false;
                }
            }
        } catch (...) {
            out.Clear();
            return false;
        }
        if (out.total_rows != total_rows) {
            out.Clear();
            return false;
        }
        return true;
    }

    std::deque<FixedCompSegmentBatch> worker_batches(num_threads);
    for (size_t t = 0; t < num_threads; ++t) {
        worker_batches[t].owner.direct_view = direct_view;
        worker_batches[t].owner.direct_block_manager = direct_bm;
        worker_batches[t].owner.direct_view_resolved = true;
    }
    std::atomic<bool> failed(false);

    auto worker_fn = [&](size_t t) {
        try {
            const size_t rg_begin = (num_rgs * t) / num_threads;
            const size_t rg_end = (num_rgs * (t + 1u)) / num_threads;
            if (rg_begin >= rg_end) {
                return;
            }
            FixedCompSegmentBatch &wbatch = worker_batches[t];
            wbatch.segs.reserve((rg_end - rg_begin) * 2u);

            vector<StorageIndex> local_col_ids;
            local_col_ids.push_back(col_idx);
            TableScanState local_st;
            local_st.Initialize(std::move(local_col_ids), ctx, nullptr);

            const bool use_prefetch = (direct_view && direct_bm != nullptr);
            static const size_t kPrefetchAhead = 16u;
            size_t prefetched_until = rg_begin;
            if (use_prefetch) {
                const size_t init_end = std::min<size_t>(rg_end, rg_begin + kPrefetchAhead);
                for (; prefetched_until < init_end; ++prefetched_until) {
                    if (failed.load(std::memory_order_relaxed)) {
                        return;
                    }
                    RowGroup *prg = rgs[prefetched_until];
                    const idx_t pcnt = prg->count.load();
                    if (RowGroupCollection::InitializeScanInRowGroup(local_st.table_state, coll,
                                                                     *prg, 0, prg->start + pcnt)) {
                        detail::PrefetchColumnScanSegments(local_st.table_state.column_scans[0],
                                                           direct_view.get(), direct_bm);
                    }
                }
            }

            for (size_t i = rg_begin; i < rg_end; ++i) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                if (use_prefetch && prefetched_until < rg_end &&
                    prefetched_until < i + kPrefetchAhead) {
                    RowGroup *prg = rgs[prefetched_until];
                    const idx_t pcnt = prg->count.load();
                    if (RowGroupCollection::InitializeScanInRowGroup(local_st.table_state, coll,
                                                                     *prg, 0, prg->start + pcnt)) {
                        detail::PrefetchColumnScanSegments(local_st.table_state.column_scans[0],
                                                           direct_view.get(), direct_bm);
                    }
                    ++prefetched_until;
                }
                RowGroup *rg = rgs[i];
                const idx_t rg_count = rg->count.load();
                if (!RowGroupCollection::InitializeScanInRowGroup(local_st.table_state, coll, *rg,
                                                                  0, rg->start + rg_count)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                wbatch.owner.rg_already_prefetched = use_prefetch;
                if (!ReadPersistentFixedRowGroupSegments<T>(
                        rg, col_primary, local_st.table_state.column_scans[0],
                        static_cast<uint64_t>(rg->start), wbatch)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    if (!storage_workers::Run(num_threads, failed, worker_fn)) {
        out.Clear();
        return false;
    }

    size_t total_segs = 0u;
    for (size_t t = 0; t < num_threads; ++t) {
        total_segs += worker_batches[t].segs.size();
    }
    out.segs.reserve(total_segs);
    for (size_t t = 0; t < num_threads; ++t) {
        out.AppendFrom(worker_batches[t]);
    }
    if (out.total_rows != total_rows) {
        out.Clear();
        return false;
    }
    return true;
}

template <class T>
inline bool ReadPersistentFixedColumnSegments(ClientContext &ctx, DuckTableEntry &dt,
                                              StorageIndex col_idx,
                                              FixedCompSegmentBatch &out) {
    return ReadPersistentFixedColumnSegmentsParallel<T>(ctx, dt, col_idx, out, storage_workers::SessionLimit(ctx));
}

inline bool ReadPersistentFixedColumnSegmentsParallel(ClientContext &ctx, DuckTableEntry &dt,
                                                      StorageIndex col_idx,
                                                      const LogicalType &col_type,
                                                      FixedCompSegmentBatch &out,
                                                      size_t max_threads) {
    uint8_t src_w = 0u;
    uint8_t is_signed = 1u;
    if (!ResolveFixedLogicalType(col_type, src_w, is_signed)) {
        return false;
    }
    if (is_signed) {
        if (src_w == 1u) {
            return ReadPersistentFixedColumnSegmentsParallel<int8_t>(ctx, dt, col_idx, out,
                                                                     max_threads);
        }
        if (src_w == 2u) {
            return ReadPersistentFixedColumnSegmentsParallel<int16_t>(ctx, dt, col_idx, out,
                                                                      max_threads);
        }
        if (src_w == 4u) {
            return ReadPersistentFixedColumnSegmentsParallel<int32_t>(ctx, dt, col_idx, out,
                                                                      max_threads);
        }
        return ReadPersistentFixedColumnSegmentsParallel<int64_t>(ctx, dt, col_idx, out,
                                                                  max_threads);
    } else {
        if (src_w == 1u) {
            return ReadPersistentFixedColumnSegmentsParallel<uint8_t>(ctx, dt, col_idx, out,
                                                                      max_threads);
        }
        if (src_w == 2u) {
            return ReadPersistentFixedColumnSegmentsParallel<uint16_t>(ctx, dt, col_idx, out,
                                                                       max_threads);
        }
        if (src_w == 4u) {
            return ReadPersistentFixedColumnSegmentsParallel<uint32_t>(ctx, dt, col_idx, out,
                                                                       max_threads);
        }
        return ReadPersistentFixedColumnSegmentsParallel<uint64_t>(ctx, dt, col_idx, out,
                                                                   max_threads);
    }
}

inline bool ReadPersistentFixedColumnSegments(ClientContext &ctx, DuckTableEntry &dt,
                                              StorageIndex col_idx, const LogicalType &col_type,
                                              FixedCompSegmentBatch &out) {
    return ReadPersistentFixedColumnSegmentsParallel(ctx, dt, col_idx, col_type, out, storage_workers::SessionLimit(ctx));
}

// Convenience helper for sparse-RG loading: initializes a scan in a specific RowGroup of `coll`
// and extracts its persistent fixed segments (relative to RG start when `rg_relative` is true).
inline bool ReadPersistentFixedRowGroupByIdx(ClientContext &ctx, RowGroupCollection &coll,
                                             uint32_t rg_idx, StorageIndex col_idx,
                                             const LogicalType &col_type, bool rg_relative,
                                             FixedCompSegmentBatch &out) {
    out.Clear();
    RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(rg_idx));
    if (!rg) {
        return false;
    }
    const idx_t rg_count = rg->count.load();
    if (rg->GetCommittedRowCount() != rg_count) {
        return false;
    }
    if (rg_count == 0) {
        return ResolveFixedLogicalType(col_type, out.src_width, out.is_signed);
    }
    AttachDirectReadOnlyFileView(coll.GetAttached(), out.owner);
    vector<StorageIndex> col_ids;
    col_ids.push_back(col_idx);
    TableScanState st;
    st.Initialize(col_ids, ctx, nullptr);
    if (!RowGroupCollection::InitializeScanInRowGroup(st.table_state, coll, *rg, 0,
                                                      rg->start + rg_count)) {
        return false;
    }
    const uint64_t row_base = rg_relative ? 0ULL : static_cast<uint64_t>(rg->start);
    return ReadPersistentFixedRowGroupSegments(rg, col_idx.GetPrimaryIndex(), col_type,
                                               st.table_state.column_scans[0], row_base, out);
}

} // namespace tenzza
} // namespace duckdb

#endif // TENZZA_PACKED_VARCHAR_130
