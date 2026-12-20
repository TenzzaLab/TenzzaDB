// SPDX-License-Identifier: Apache-2.0
// Isolated DuckDB 1.3.0 persistent VARCHAR segment reader (LocalDict/FSST/Uncompressed).
// Strict -std=c++11; zero patches to third_party/duckdb; fail-closed on unsupported encodings.
#pragma once

#ifdef TENZZA_PACKED_VARCHAR_130

#include "storage/duckdb_segment_file_view.hpp"

namespace duckdb {
namespace tenzza {

// Self-contained, bounds-checked FSST symbol table importer (exact match to duckdb_fsst_import).
// Simultaneously populates:
//   - sym_out[256]:      little-endian symbol bytes
//   - len_out[256]:      byte length per symbol
//   - utf8_len_out[256]: (optional) count of non-continuation UTF-8 bytes ((b & 0xC0u) != 0x80u)
//   - has_nl_out[4]:     (optional) 256-bit mask with bit c set iff symbol c contains '\n'
// Returns serialized symbol-table byte length (>0) on success, or 0 if no symbol table / invalid.
inline size_t ImportFsstDecoder(const uint8_t *buf, size_t max_bytes,
                                uint64_t sym_out[256], uint8_t len_out[256],
                                uint8_t utf8_len_out[256] = nullptr,
                                uint64_t has_nl_out[4] = nullptr) {
    static const uint64_t kFsstVersion = 20190218ULL;
    if (!buf || max_bytes < 17u) {
        return 0u;
    }
    uint64_t version = 0;
    std::memcpy(&version, buf, 8u);
    if ((version >> 32u) != kFsstVersion) {
        return 0u;
    }
    const uint8_t zero_term = buf[8] & 1u;
    uint8_t len_histo[8];
    std::memcpy(len_histo, buf + 9, 8u);

    std::memset(sym_out, 0, 256u * sizeof(uint64_t));
    std::memset(len_out, 0, 256u);
    if (utf8_len_out) {
        std::memset(utf8_len_out, 0, 256u);
    }
    if (has_nl_out) {
        std::memset(has_nl_out, 0, 4u * sizeof(uint64_t));
    }

    // Code 0 represents NUL ('\0') when zero_term == 1 (1 byte, 1 UTF-8 codepoint, not '\n').
    // When zero_term == 0, code 0 is overwritten by the first decoded symbol below.
    len_out[0] = 1u;
    sym_out[0] = 0ULL;
    if (utf8_len_out) {
        utf8_len_out[0] = 1u;
    }

    uint32_t code = zero_term;
    if (zero_term) {
        if (len_histo[0] == 0u) {
            return 0u;
        }
        len_histo[0]--;
    }
    size_t pos = 17u;
    for (uint32_t l = 1u; l <= 8u; ++l) {
        const uint32_t count = len_histo[l & 7u];
        const uint8_t slen = static_cast<uint8_t>((l & 7u) + 1u);
        for (uint32_t i = 0; i < count; ++i, ++code) {
            if (code >= 255u || pos + slen > max_bytes) {
                return 0u;
            }
            len_out[code] = slen;
            uint64_t sym = 0;
            uint8_t u8_cnt = 0;
            bool has_nl = false;
            for (uint32_t j = 0; j < slen; ++j) {
                const uint8_t b = buf[pos++];
                sym |= static_cast<uint64_t>(b) << (j << 3u);
                if ((b & 0xC0u) != 0x80u) {
                    ++u8_cnt;
                }
                if (b == static_cast<uint8_t>('\n')) {
                    has_nl = true;
                }
            }
            sym_out[code] = sym;
            if (utf8_len_out) {
                utf8_len_out[code] = u8_cnt;
            }
            if (has_nl_out && has_nl) {
                has_nl_out[code >> 6u] |= (uint64_t(1) << (code & 63u));
            }
        }
    }
    return pos;
}

// ============================================================================
// VARCHAR Persistent Segment Reader (LocalDict / FSST / Uncompressed In-Block)
// ============================================================================

struct FsstSegmentSymTables {
    uint64_t sym_table[256];
    uint8_t sym_len[256];
    uint8_t sym_utf8_len[256];
    uint64_t sym_has_nl[4];
};

// Pointer-stable slab allocator for FSST symbol tables: amortizes per-segment heap allocations
// across 64-entry slabs while preserving all raw pointers across AppendFrom and rollback.
struct FsstSymTableSlab {
    static const size_t kCapacity = 64u;
    FsstSegmentSymTables entries[kCapacity];
    size_t used;
    FsstSymTableSlab() : used(0u) {}
};

struct FsstSymTablePool {
    std::vector<std::unique_ptr<FsstSymTableSlab> > slabs;

    struct Bookmark {
        size_t slab_count;
        size_t last_used;
    };

    void Clear() { slabs.clear(); }

    Bookmark Save() const {
        Bookmark bm;
        bm.slab_count = slabs.size();
        bm.last_used = slabs.empty() ? 0u : slabs.back()->used;
        return bm;
    }

    void Restore(const Bookmark &bm) {
        if (slabs.size() > bm.slab_count) {
            slabs.resize(bm.slab_count);
        }
        if (!slabs.empty()) {
            slabs.back()->used = bm.last_used;
        }
    }

    FsstSegmentSymTables *Alloc() {
        if (slabs.empty() || slabs.back()->used >= FsstSymTableSlab::kCapacity) {
            slabs.push_back(std::unique_ptr<FsstSymTableSlab>(new FsstSymTableSlab()));
        }
        FsstSymTableSlab *slab = slabs.back().get();
        return &slab->entries[slab->used++];
    }

    void PopLast() {
        if (!slabs.empty() && slabs.back()->used > 0u) {
            --slabs.back()->used;
        }
    }

    void AppendFrom(FsstSymTablePool &src) {
        if (src.slabs.empty()) {
            return;
        }
        slabs.reserve(slabs.size() + src.slabs.size());
        for (size_t i = 0; i < src.slabs.size(); ++i) {
            slabs.push_back(std::move(src.slabs[i]));
        }
        src.slabs.clear();
    }
};

struct VarcharNativeSegmentBatch {
    std::vector<TenzzaVarcharNativeSegInput> segs;
    SegmentPinOwner owner;
    // Pointer-stable slab-allocated symbol tables so AppendFrom preserves all raw pointers.
    FsstSymTablePool fsst_syms;
    // Owned flat buffers for per-segment >4 KB overflow fallback materialization.
    std::deque<std::vector<uint32_t> > owned_flat_ends;
    std::deque<std::vector<uint8_t> > owned_flat_bytes;
    uint64_t total_rows;
    bool has_null;
    uint64_t fallback_segments;

    VarcharNativeSegmentBatch() : total_rows(0), has_null(false), fallback_segments(0) {}

    void Clear() {
        segs.clear();
        owner.Clear();
        fsst_syms.Clear();
        owned_flat_ends.clear();
        owned_flat_bytes.clear();
        total_rows = 0;
        has_null = false;
        fallback_segments = 0;
    }

    void AppendFrom(VarcharNativeSegmentBatch &src) {
        if (src.segs.empty()) {
            return;
        }
        segs.insert(segs.end(), src.segs.begin(), src.segs.end());
        owner.AppendFrom(src.owner);
        fsst_syms.AppendFrom(src.fsst_syms);
        for (size_t i = 0; i < src.owned_flat_ends.size(); ++i) {
            owned_flat_ends.push_back(std::move(src.owned_flat_ends[i]));
        }
        src.owned_flat_ends.clear();
        for (size_t i = 0; i < src.owned_flat_bytes.size(); ++i) {
            owned_flat_bytes.push_back(std::move(src.owned_flat_bytes[i]));
        }
        src.owned_flat_bytes.clear();
        total_rows += src.total_rows;
        has_null = has_null || src.has_null;
        fallback_segments += src.fallback_segments;
        src.Clear();
    }
};

// Reads a single persistent VARCHAR segment into `TenzzaVarcharNativeSegInput`.
// Supports:
//   - COMPRESSION_DICTIONARY (LocalDict): raw bitpacked codes (ZERO CPU UnPackBuffer), idx_buf,
//     backwards byte pool [base + dict_end - dict_size .. base + dict_end), empty_code, validity.
//   - COMPRESSION_FSST: handles header->dict_size == 0 uncompacted blocks, has_symtable == false,
//     raw bitpacked compressed lengths (ZERO CPU UnPackBuffer), sym_table[256], sym_len[256],
//     sym_utf8_len[256], sym_has_nl[4], validity.
//   - COMPRESSION_DICT_FSST: handles all 3 modes (DICTIONARY=0, DICT_FSST=1, FSST_ONLY=2)
//     for storage_compatibility_version='latest' via TENZZA_VNATIVE_SEG_DICT_FSST (GPU-promoted).
//   - COMPRESSION_UNCOMPRESSED: null-checks seg->GetSegmentState(), checks on_disk_blocks.empty(),
//     scans offsets[0..seg->count-1] for negative overflow markers (< 0) -> fails closed per-segment,
//     confirms backwards layout (base + dict_end - offsets[i]) for TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK.
// Fails closed cleanly (returns false) on ZSTD, transient, or overflow segments.
inline bool ReadPersistentVarcharSegment(
    ColumnSegment *seg, uint64_t row_start_out, const BaseStatistics *rg_stats,
    ColumnScanState &col_scan, SegmentPinOwner &owner, FsstSymTablePool &fsst_syms,
    TenzzaVarcharNativeSegInput &out) {
    if (!seg || !seg->block || seg->segment_type != ColumnSegmentType::PERSISTENT ||
        seg->type.InternalType() != PhysicalType::VARCHAR) {
        return false;
    }
    const idx_t seg_count = seg->count.load();
    if (seg_count == 0 || seg_count > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }

    std::memset(&out, 0, sizeof(out));
    out.row_start = row_start_out;
    out.row_count = static_cast<uint32_t>(seg_count);
    out.empty_code = 0xFFFFFFFFu;

    const CompressionType ct = seg->GetCompressionFunction().type;

    if (ct == CompressionType::COMPRESSION_DICTIONARY) {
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
        if (seg_size < 20u ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        uint32_t dict_size = 0;
        uint32_t dict_end = 0;
        uint32_t idx_off = 0;
        uint32_t entries = 0;
        uint32_t bits = 0;
        std::memcpy(&dict_size, base, 4u);
        std::memcpy(&dict_end, base + 4u, 4u);
        std::memcpy(&idx_off, base + 8u, 4u);
        std::memcpy(&entries, base + 12u, 4u);
        std::memcpy(&bits, base + 16u, 4u);
        if (bits > 32u || dict_end > seg_size || dict_size > dict_end || entries == 0u) {
            return false;
        }
        const bitpacking_width_t width = static_cast<bitpacking_width_t>(bits);
        const uint64_t packed_sz =
            static_cast<uint64_t>(BitpackingPrimitives::GetRequiredSize(seg_count, width));
        if (static_cast<uint64_t>(idx_off) != 20ULL + packed_sz ||
            idx_off > dict_end - dict_size || entries > (dict_end - dict_size - idx_off) / 4u) {
            return false;
        }

        const uint32_t *idx_ptr = nullptr;
        const uint8_t *idx_raw = base + idx_off;
        bool copied_idx = false;
        if ((reinterpret_cast<uintptr_t>(idx_raw) & 3u) == 0u) {
            idx_ptr = reinterpret_cast<const uint32_t *>(idx_raw);
        } else {
            owner.owned_u32_bufs.push_back(std::vector<uint32_t>(static_cast<size_t>(entries)));
            std::memcpy(owner.owned_u32_bufs.back().data(), idx_raw,
                        static_cast<size_t>(entries) * sizeof(uint32_t));
            idx_ptr = owner.owned_u32_bufs.back().data();
            copied_idx = true;
        }

        if (idx_ptr[0] != 0u) {
            if (copied_idx) {
                owner.owned_u32_bufs.pop_back();
            }
            return false;
        }
        uint32_t empty_code = 0xFFFFFFFFu;
        uint32_t prev = 0u;
        for (uint32_t i = 1u; i < entries; ++i) {
            const uint32_t at = idx_ptr[i];
            if (at < prev || at > dict_size) {
                if (copied_idx) {
                    owner.owned_u32_bufs.pop_back();
                }
                return false;
            }
            if (at == prev) {
                if (empty_code != 0xFFFFFFFFu) {
                    if (copied_idx) {
                        owner.owned_u32_bufs.pop_back();
                    }
                    return false;
                }
                empty_code = i;
            }
            prev = at;
        }
        if (prev != dict_size) {
            if (copied_idx) {
                owner.owned_u32_bufs.pop_back();
            }
            return false;
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            if (copied_idx) {
                owner.owned_u32_bufs.pop_back();
            }
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(dict_end));
        }
        out.encoding = TENZZA_VNATIVE_SEG_LOCAL_DICT;
        out.bit_width = static_cast<uint8_t>(bits);
        out.has_symtable = 0u;
        out.seg_has_null =
            (seg->stats.statistics.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.num_entries = entries;
        out.empty_code = empty_code;
        out.packed_bytes = static_cast<uint32_t>(packed_sz);
        out.packed_ptr = (packed_sz > 0u) ? (base + 20u) : nullptr;
        out.idx_count = entries;
        out.idx_ptr = idx_ptr;
        out.bytes_len = dict_size;
        out.bytes_ptr = (dict_size > 0u) ? (base + dict_end - dict_size) : nullptr;
        return true;
    }

    if (ct == CompressionType::COMPRESSION_FSST) {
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
        if (seg_size < 16u ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        // Note: DuckDB FSSTCompressionState::Finalize leaves header->dict_size == 0 on uncompacted
        // full blocks while dict_end == block_size; the backwards compressed payload always sits in
        // [base + sym_off + sym_bytes .. base + dict_end) in both compacted and uncompacted blocks.
        uint32_t dict_end = 0;
        uint32_t bits = 0;
        uint32_t sym_off = 0;
        std::memcpy(&dict_end, base + 4u, 4u);
        std::memcpy(&bits, base + 8u, 4u);
        std::memcpy(&sym_off, base + 12u, 4u);
        if (bits > 32u || dict_end > seg_size) {
            return false;
        }
        const bitpacking_width_t width = static_cast<bitpacking_width_t>(bits);
        const uint64_t packed_sz =
            static_cast<uint64_t>(BitpackingPrimitives::GetRequiredSize(seg_count, width));
        if (static_cast<uint64_t>(sym_off) != 16ULL + packed_sz || sym_off > dict_end) {
            return false;
        }

        bool has_symtable = false;
        const uint8_t *payload_ptr = nullptr;
        uint32_t payload_len = 0u;
        FsstSegmentSymTables *syms = nullptr;
        const size_t sym_avail = static_cast<size_t>(dict_end - sym_off);
        if (sym_avail >= 17u) {
            syms = fsst_syms.Alloc();
            const size_t sym_bytes =
                ImportFsstDecoder(base + sym_off, sym_avail, syms->sym_table, syms->sym_len,
                                  syms->sym_utf8_len, syms->sym_has_nl);
            if (sym_bytes > 0u) {
                const uint64_t payload_off =
                    static_cast<uint64_t>(sym_off) + static_cast<uint64_t>(sym_bytes);
                if (payload_off > static_cast<uint64_t>(dict_end)) {
                    fsst_syms.PopLast();
                    return false;
                }
                has_symtable = true;
                payload_len = static_cast<uint32_t>(static_cast<uint64_t>(dict_end) - payload_off);
                payload_ptr = (payload_len > 0u) ? (base + payload_off) : nullptr;
            } else {
                fsst_syms.PopLast();
                syms = nullptr;
            }
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            if (has_symtable) {
                fsst_syms.PopLast();
            }
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(dict_end));
        }
        out.encoding = TENZZA_VNATIVE_SEG_FSST;
        out.bit_width = static_cast<uint8_t>(bits);
        out.has_symtable = has_symtable ? 1u : 0u;
        out.seg_has_null =
            (seg->stats.statistics.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.num_entries = 0u;
        out.empty_code = 0xFFFFFFFFu;
        out.packed_bytes = static_cast<uint32_t>(packed_sz);
        out.packed_ptr = (packed_sz > 0u) ? (base + 16u) : nullptr;
        out.idx_count = 0u;
        out.idx_ptr = nullptr;
        out.bytes_len = payload_len;
        out.bytes_ptr = payload_ptr;
        if (has_symtable && syms) {
            out.fsst_sym_table = syms->sym_table;
            out.fsst_sym_len = syms->sym_len;
            out.fsst_sym_utf8_len = syms->sym_utf8_len;
            out.fsst_sym_has_nl = syms->sym_has_nl;
        }
        return true;
    }

    if (ct == CompressionType::COMPRESSION_DICT_FSST) {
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
        static const size_t kHdrSize = sizeof(dict_fsst::dict_fsst_compression_header_t);
        if (seg_size < static_cast<idx_t>(kHdrSize) ||
            seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        const uint8_t *base = blk.block_data + offset;
        dict_fsst::dict_fsst_compression_header_t hdr;
        std::memcpy(&hdr, base, kHdrSize);

        const uint8_t mode_u8 = static_cast<uint8_t>(hdr.mode);
        if (mode_u8 >= static_cast<uint8_t>(dict_fsst::DictFSSTMode::COUNT) ||
            hdr.dict_count == 0u || hdr.string_lengths_width > 32u ||
            hdr.dictionary_indices_width > 32u) {
            return false;
        }
        if (hdr.mode == dict_fsst::DictFSSTMode::FSST_ONLY) {
            if (static_cast<uint64_t>(hdr.dict_count) != static_cast<uint64_t>(seg_count) + 1ULL ||
                hdr.dictionary_indices_width != 0u) {
                return false;
            }
        }

        const bitpacking_width_t len_width = static_cast<bitpacking_width_t>(hdr.string_lengths_width);
        const bitpacking_width_t idx_width =
            static_cast<bitpacking_width_t>(hdr.dictionary_indices_width);
        const uint64_t len_space =
            static_cast<uint64_t>(BitpackingPrimitives::GetRequiredSize(hdr.dict_count, len_width));
        const uint64_t idx_space =
            static_cast<uint64_t>(BitpackingPrimitives::GetRequiredSize(seg_count, idx_width));

        const uint64_t seg_size_u64 = static_cast<uint64_t>(seg_size);
        const uint64_t dict_dest = static_cast<uint64_t>(
            AlignValue<idx_t>(dict_fsst::DictFSSTCompression::DICTIONARY_HEADER_SIZE));
        if (dict_dest > seg_size_u64 || hdr.dict_size > seg_size_u64 - dict_dest) {
            return false;
        }
        const uint64_t sym_dest =
            static_cast<uint64_t>(AlignValue<idx_t>(static_cast<idx_t>(dict_dest + hdr.dict_size)));
        if (sym_dest > seg_size_u64 || hdr.symbol_table_size > seg_size_u64 - sym_dest) {
            return false;
        }
        const uint64_t len_dest = static_cast<uint64_t>(
            AlignValue<idx_t>(static_cast<idx_t>(sym_dest + hdr.symbol_table_size)));
        if (len_dest > seg_size_u64 || len_space > seg_size_u64 - len_dest) {
            return false;
        }
        const uint64_t idx_dest =
            static_cast<uint64_t>(AlignValue<idx_t>(static_cast<idx_t>(len_dest + len_space)));
        if (idx_dest > seg_size_u64 || idx_space > seg_size_u64 - idx_dest) {
            return false;
        }
        const uint64_t total_space = idx_dest + idx_space;

        const size_t unpack_elems = static_cast<size_t>(
            AlignValue<uint32_t, BitpackingPrimitives::BITPACKING_ALGORITHM_GROUP_SIZE>(
                hdr.dict_count));
        owner.owned_u32_bufs.push_back(std::vector<uint32_t>(unpack_elems, 0u));
        uint32_t *ends_ptr = owner.owned_u32_bufs.back().data();
        BitpackingPrimitives::UnPackBuffer<uint32_t>(
            reinterpret_cast<data_ptr_t>(ends_ptr), const_cast<data_ptr_t>(base + len_dest),
            hdr.dict_count, len_width);
        if (ends_ptr[0] != 0u) {
            owner.owned_u32_bufs.pop_back();
            return false;
        }

        uint32_t empty_code = 0xFFFFFFFFu;
        bool dup_empty = false;
        uint32_t running = 0u;
        for (uint32_t i = 1u; i < hdr.dict_count; ++i) {
            const uint32_t slen = ends_ptr[i];
            if (slen > hdr.dict_size - running) {
                owner.owned_u32_bufs.pop_back();
                return false;
            }
            if (slen == 0u && hdr.mode != dict_fsst::DictFSSTMode::FSST_ONLY) {
                if (empty_code == 0xFFFFFFFFu && !dup_empty) {
                    empty_code = i;
                } else {
                    empty_code = 0xFFFFFFFFu;
                    dup_empty = true;
                }
            }
            running += slen;
            ends_ptr[i] = running;
        }
        if (running != hdr.dict_size) {
            owner.owned_u32_bufs.pop_back();
            return false;
        }

        FsstSegmentSymTables *syms = nullptr;
        const bool is_fsst_mode = (hdr.mode == dict_fsst::DictFSSTMode::DICT_FSST ||
                                   hdr.mode == dict_fsst::DictFSSTMode::FSST_ONLY);
        if (is_fsst_mode) {
            if (hdr.symbol_table_size > 0u) {
                syms = fsst_syms.Alloc();
                const size_t sym_bytes = ImportFsstDecoder(
                    base + sym_dest, static_cast<size_t>(hdr.symbol_table_size), syms->sym_table,
                    syms->sym_len, syms->sym_utf8_len, syms->sym_has_nl);
                if (sym_bytes == 0u) {
                    fsst_syms.PopLast();
                    owner.owned_u32_bufs.pop_back();
                    return false;
                }
            } else if (hdr.dict_size > 0u) {
                owner.owned_u32_bufs.pop_back();
                return false;
            }
        }

        ValiditySegmentView vview;
        const bool allow_empty_val = (hdr.mode != dict_fsst::DictFSSTMode::FSST_ONLY);
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview, allow_empty_val)) {
            if (syms) {
                fsst_syms.PopLast();
            }
            owner.owned_u32_bufs.pop_back();
            return false;
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(total_space));
        }
        out.encoding = TENZZA_VNATIVE_SEG_DICT_FSST;
        out.bit_width = (hdr.mode == dict_fsst::DictFSSTMode::FSST_ONLY)
                            ? 0u
                            : hdr.dictionary_indices_width;
        out.has_symtable = mode_u8;
        out.seg_has_null =
            (seg->stats.statistics.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.num_entries = hdr.dict_count;
        out.empty_code = empty_code;
        out.packed_bytes =
            (hdr.mode == dict_fsst::DictFSSTMode::FSST_ONLY) ? 0u : static_cast<uint32_t>(idx_space);
        out.packed_ptr = (out.packed_bytes > 0u) ? (base + idx_dest) : nullptr;
        out.idx_count = hdr.dict_count;
        out.idx_ptr = ends_ptr;
        out.bytes_len = hdr.dict_size;
        out.bytes_ptr = (hdr.dict_size > 0u) ? (base + dict_dest) : nullptr;
        if (syms) {
            out.fsst_sym_table = syms->sym_table;
            out.fsst_sym_len = syms->sym_len;
            out.fsst_sym_utf8_len = syms->sym_utf8_len;
            out.fsst_sym_has_nl = syms->sym_has_nl;
        }
        return true;
    }

    if (ct == CompressionType::COMPRESSION_UNCOMPRESSED) {
        // Mandatory null-check on seg->GetSegmentState() before Cast<UncompressedStringSegmentState>().
        optional_ptr<CompressedSegmentState> seg_state = seg->GetSegmentState();
        if (seg_state) {
            const auto &ustr_state = seg_state->Cast<UncompressedStringSegmentState>();
            if (!ustr_state.on_disk_blocks.empty()) {
                // External >4 KB overflow blocks present: fail closed per-segment.
                return false;
            }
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
        uint32_t dict_size = 0;
        uint32_t dict_end = 0;
        std::memcpy(&dict_size, base, 4u);
        std::memcpy(&dict_end, base + 4u, 4u);
        if (dict_end > seg_size || dict_size > dict_end) {
            return false;
        }
        const uint64_t offsets_end = 8ULL + static_cast<uint64_t>(seg_count) * sizeof(int32_t);
        if (offsets_end > static_cast<uint64_t>(dict_end - dict_size)) {
            return false;
        }

        // Scan offsets[0..seg_count-1]: reject any negative offset (>4 KB overflow marker)
        // and verify monotonic backwards offsets in [0 .. dict_size].
        const uint8_t *offsets_raw = base + 8u;
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(offsets_raw) & 3u) == 0u);
        uint32_t prev = 0u;
        for (idx_t i = 0; i < seg_count; ++i) {
            int32_t cur = 0;
            if (aligned4) {
                cur = reinterpret_cast<const int32_t *>(offsets_raw)[i];
            } else {
                std::memcpy(&cur, offsets_raw + i * sizeof(int32_t), sizeof(int32_t));
            }
            if (cur < 0) {
                // External >4 KB overflow marker: fail closed per-segment.
                return false;
            }
            const uint32_t cur_u = static_cast<uint32_t>(cur);
            if (cur_u < prev || cur_u > dict_size) {
                return false;
            }
            prev = cur_u;
        }

        ValiditySegmentView vview;
        if (!ReadValiditySegmentView(seg, rg_stats, col_scan, owner, vview)) {
            return false;
        }

        const uint32_t *idx_ptr = nullptr;
        if (aligned4) {
            idx_ptr = reinterpret_cast<const uint32_t *>(offsets_raw);
        } else {
            owner.owned_u32_bufs.push_back(std::vector<uint32_t>(static_cast<size_t>(seg_count)));
            std::memcpy(owner.owned_u32_bufs.back().data(), offsets_raw,
                        static_cast<size_t>(seg_count) * sizeof(uint32_t));
            idx_ptr = owner.owned_u32_bufs.back().data();
        }

        blk.CommitTo(owner);
        if (blk.used_direct) {
            DirectReadOnlyFileView::PrefaultRange(base, static_cast<size_t>(dict_end));
        }
        out.encoding = TENZZA_VNATIVE_SEG_UNCOMPRESSED_INBLOCK;
        out.bit_width = 0u;
        out.has_symtable = 0u;
        out.seg_has_null =
            (seg->stats.statistics.CanHaveNull() ||
             vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID))
                ? 1u
                : 0u;
        out.valid_kind = vview.valid_kind;
        out.valid_bytes = vview.valid_bytes;
        out.valid_bits_ptr = vview.valid_bits_ptr;
        out.num_entries = 0u;
        out.empty_code = 0xFFFFFFFFu;
        out.packed_bytes = 0u;
        out.packed_ptr = nullptr;
        out.idx_count = static_cast<uint32_t>(seg_count);
        out.idx_ptr = idx_ptr;
        // Backwards layout: row i with offset offsets[i] lives at
        //   bytes_ptr + bytes_len - offsets[i] == base + dict_end - offsets[i].
        out.bytes_len = dict_size;
        out.bytes_ptr = (dict_size > 0u) ? (base + dict_end - dict_size) : nullptr;
        return true;
    }

    // Fail closed on COMPRESSION_ZSTD or any other unsupported encoding.
    return false;
}

// Per-segment fallback for COMPRESSION_UNCOMPRESSED VARCHAR segments containing external (>4 KB)
// overflow strings. Materializes ONLY that single segment into TENZZA_VNATIVE_SEG_FALLBACK_FLAT
// without discarding fast compressed segments in other segments or RowGroups.
inline bool MaterializeUncompressedOverflowVarcharSegmentFlat(ColumnSegment *seg,
                                                              uint64_t row_start_out,
                                                              const BaseStatistics *rg_stats,
                                                              ColumnScanState &col_scan,
                                                              VarcharNativeSegmentBatch &out) {
    if (!seg || !seg->block || seg->segment_type != ColumnSegmentType::PERSISTENT ||
        seg->type.InternalType() != PhysicalType::VARCHAR ||
        seg->GetCompressionFunction().type != CompressionType::COMPRESSION_UNCOMPRESSED) {
        return false;
    }
    const idx_t seg_count = seg->count.load();
    if (seg_count == 0 || seg_count > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }

    BufferHandle pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
    const idx_t offset = seg->GetBlockOffset();
    const idx_t block_size = seg->GetBlockManager().GetBlockSize();
    if (offset >= block_size) {
        return false;
    }
    const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
    if (seg_size < 8u || seg_size > static_cast<idx_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    const uint8_t *base = pin.Ptr() + offset;
    uint32_t dict_size = 0;
    uint32_t dict_end = 0;
    std::memcpy(&dict_size, base, 4u);
    std::memcpy(&dict_end, base + 4u, 4u);
    if (dict_end > seg_size || dict_size > dict_end) {
        return false;
    }
    const uint64_t offsets_end = 8ULL + static_cast<uint64_t>(seg_count) * sizeof(int32_t);
    if (offsets_end > static_cast<uint64_t>(dict_end - dict_size)) {
        return false;
    }

    const size_t orig_pins = out.owner.pins.size();
    const size_t orig_valid = out.owner.owned_valid_words.size();
    auto rollback_owner = [&]() {
        while (out.owner.pins.size() > orig_pins) {
            out.owner.pins.pop_back();
        }
        while (out.owner.owned_valid_words.size() > orig_valid) {
            out.owner.owned_valid_words.pop_back();
        }
    };

    ValiditySegmentView vview;
    if (!ReadValiditySegmentView(seg, rg_stats, col_scan, out.owner, vview)) {
        rollback_owner();
        return false;
    }

    std::vector<uint32_t> ends(static_cast<size_t>(seg_count) + 1u, 0u);
    std::vector<uint8_t> bytes;
    bytes.reserve(static_cast<size_t>(dict_size));

    const uint8_t *offsets_raw = base + 8u;
    uint32_t prev_abs = 0u;
    for (idx_t i = 0; i < seg_count; ++i) {
        int32_t cur_off = 0;
        std::memcpy(&cur_off, offsets_raw + i * sizeof(int32_t), sizeof(int32_t));
        if (cur_off == std::numeric_limits<int32_t>::min()) {
            rollback_owner();
            return false;
        }
        const uint32_t cur_abs =
            static_cast<uint32_t>(cur_off < 0 ? -cur_off : cur_off);
        if (cur_abs < prev_abs || cur_abs > dict_size) {
            rollback_owner();
            return false;
        }
        const uint32_t raw_len = cur_abs - prev_abs;
        prev_abs = cur_abs;

        if (!vview.RowIsValid(i)) {
            ends[static_cast<size_t>(i) + 1u] = static_cast<uint32_t>(bytes.size());
            continue;
        }

        if (cur_off >= 0) {
            if (bytes.size() + raw_len >
                static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                rollback_owner();
                return false;
            }
            if (raw_len > 0u) {
                const uint8_t *src = base + dict_end - cur_abs;
                bytes.insert(bytes.end(), src, src + raw_len);
            }
        } else {
            if (cur_abs < UncompressedStringStorage::BIG_STRING_MARKER_SIZE) {
                rollback_owner();
                return false;
            }
            Vector tmp_vec(LogicalType::VARCHAR, 1u);
            const string_t fetched = UncompressedStringStorage::FetchStringFromDict(
                *seg, dict_end, tmp_vec, const_cast<data_ptr_t>(base), cur_off, raw_len);
            const idx_t slen = fetched.GetSize();
            if (bytes.size() + static_cast<size_t>(slen) >
                static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                rollback_owner();
                return false;
            }
            if (slen > 0) {
                const uint8_t *src = reinterpret_cast<const uint8_t *>(fetched.GetData());
                bytes.insert(bytes.end(), src, src + slen);
            }
        }
        ends[static_cast<size_t>(i) + 1u] = static_cast<uint32_t>(bytes.size());
    }

    out.owned_flat_ends.push_back(std::move(ends));
    out.owned_flat_bytes.push_back(std::move(bytes));

    TenzzaVarcharNativeSegInput seg_in;
    std::memset(&seg_in, 0, sizeof(seg_in));
    seg_in.row_start = row_start_out;
    seg_in.row_count = static_cast<uint32_t>(seg_count);
    seg_in.encoding = TENZZA_VNATIVE_SEG_FALLBACK_FLAT;
    seg_in.bit_width = 0u;
    seg_in.has_symtable = 0u;
    seg_in.seg_has_null =
        (seg->stats.statistics.CanHaveNull() ||
         vview.valid_kind != static_cast<uint8_t>(TENZZA_VALID_ALL_VALID))
            ? 1u
            : 0u;
    seg_in.valid_kind = vview.valid_kind;
    seg_in.valid_bytes = vview.valid_bytes;
    seg_in.valid_bits_ptr = vview.valid_bits_ptr;
    seg_in.num_entries = 0u;
    seg_in.empty_code = 0xFFFFFFFFu;
    seg_in.idx_count = static_cast<uint32_t>(seg_count + 1u);
    seg_in.idx_ptr = out.owned_flat_ends.back().data();
    seg_in.bytes_len = static_cast<uint32_t>(out.owned_flat_bytes.back().size());
    seg_in.bytes_ptr =
        out.owned_flat_bytes.back().empty() ? nullptr : out.owned_flat_bytes.back().data();

    out.segs.push_back(seg_in);
    out.fallback_segments += 1u;
    if (seg_in.seg_has_null != 0u) {
        out.has_null = true;
    }
    return true;
}

// Reads all persistent VARCHAR segments belonging to a single RowGroup.
// When `allow_overflow_seg_fallback` is true, COMPRESSION_UNCOMPRESSED segments with >4 KB
// overflow strings fail closed PER-SEGMENT via MaterializeUncompressedOverflowVarcharSegmentFlat
// (incrementing `out.fallback_segments`) instead of dropping fast compressed segments.
inline bool ReadPersistentVarcharRowGroupSegments(RowGroup *rg, idx_t col_primary_idx,
                                                  ColumnScanState &col_scan,
                                                  uint64_t row_base_offset,
                                                  VarcharNativeSegmentBatch &out,
                                                  bool allow_overflow_seg_fallback = true) {
    if (!rg) {
        return false;
    }
    const idx_t rg_count = rg->count.load();
    if (rg->GetCommittedRowCount() != rg_count) {
        return false;
    }
    if (rg_count == 0) {
        return true;
    }
    if (!col_scan.current) {
        return false;
    }

    const size_t orig_segs = out.segs.size();
    const size_t orig_pins = out.owner.pins.size();
    const size_t orig_valid = out.owner.owned_valid_words.size();
    const size_t orig_u32 = out.owner.owned_u32_bufs.size();
    const FsstSymTablePool::Bookmark orig_fsst = out.fsst_syms.Save();
    const size_t orig_flat_ends = out.owned_flat_ends.size();
    const size_t orig_flat_bytes = out.owned_flat_bytes.size();
    const uint64_t orig_total = out.total_rows;
    const bool orig_has_null = out.has_null;
    const uint64_t orig_fb = out.fallback_segments;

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
        out.fsst_syms.Restore(orig_fsst);
        while (out.owned_flat_ends.size() > orig_flat_ends) {
            out.owned_flat_ends.pop_back();
        }
        while (out.owned_flat_bytes.size() > orig_flat_bytes) {
            out.owned_flat_bytes.pop_back();
        }
        out.total_rows = orig_total;
        out.has_null = orig_has_null;
        out.fallback_segments = orig_fb;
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
        TenzzaVarcharNativeSegInput seg_in;
        if (ReadPersistentVarcharSegment(seg, row_base_offset + rg_rows_read, rg_stats.get(),
                                         col_scan, out.owner, out.fsst_syms, seg_in)) {
            out.segs.push_back(seg_in);
            if (seg_in.seg_has_null != 0u) {
                out.has_null = true;
            }
        } else if (allow_overflow_seg_fallback &&
                   seg->segment_type == ColumnSegmentType::PERSISTENT &&
                   seg->GetCompressionFunction().type ==
                       CompressionType::COMPRESSION_UNCOMPRESSED &&
                   MaterializeUncompressedOverflowVarcharSegmentFlat(
                       seg, row_base_offset + rg_rows_read, rg_stats.get(), col_scan, out)) {
            // Per-segment fallback succeeded; out.fallback_segments incremented.
        } else {
            rollback();
            return false;
        }
        rg_rows_read += scount;
    }

    if (rg_rows_read != rg_count) {
        rollback();
        return false;
    }
    out.total_rows += static_cast<uint64_t>(rg_rows_read);
    return true;
}

inline bool ReadPersistentVarcharColumnSegmentsParallel(ClientContext &ctx, DuckTableEntry &dt,
                                                        StorageIndex col_idx,
                                                        VarcharNativeSegmentBatch &out,
                                                        bool allow_overflow_seg_fallback,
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
        out.segs.reserve(num_rgs * 8u);
        try {
            for (size_t i = 0; i < num_rgs; ++i) {
                RowGroup *rg = rgs[i];
                const idx_t rg_count = rg->count.load();
                if (!RowGroupCollection::InitializeScanInRowGroup(st.table_state, coll, *rg, 0,
                                                                  rg->start + rg_count)) {
                    out.Clear();
                    return false;
                }
                if (!ReadPersistentVarcharRowGroupSegments(
                        rg, col_primary, st.table_state.column_scans[0],
                        static_cast<uint64_t>(rg->start), out, allow_overflow_seg_fallback)) {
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

    std::deque<VarcharNativeSegmentBatch> worker_batches(num_threads);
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
            VarcharNativeSegmentBatch &wbatch = worker_batches[t];
            wbatch.segs.reserve((rg_end - rg_begin) * 8u);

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
                if (!ReadPersistentVarcharRowGroupSegments(
                        rg, col_primary, local_st.table_state.column_scans[0],
                        static_cast<uint64_t>(rg->start), wbatch, allow_overflow_seg_fallback)) {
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

inline bool ReadPersistentVarcharColumnSegments(ClientContext &ctx, DuckTableEntry &dt,
                                                StorageIndex col_idx,
                                                VarcharNativeSegmentBatch &out,
                                                bool allow_overflow_seg_fallback = true) {
    return ReadPersistentVarcharColumnSegmentsParallel(ctx, dt, col_idx, out,
                                                       allow_overflow_seg_fallback, storage_workers::SessionLimit(ctx));
}

inline bool ReadPersistentVarcharRowGroupByIdx(ClientContext &ctx, RowGroupCollection &coll,
                                               uint32_t rg_idx, StorageIndex col_idx,
                                               bool rg_relative, VarcharNativeSegmentBatch &out,
                                               bool allow_overflow_seg_fallback = true) {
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
        return true;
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
    return ReadPersistentVarcharRowGroupSegments(rg, col_idx.GetPrimaryIndex(),
                                                 st.table_state.column_scans[0], row_base, out,
                                                 allow_overflow_seg_fallback);
}

} // namespace tenzza
} // namespace duckdb

#endif // TENZZA_PACKED_VARCHAR_130
