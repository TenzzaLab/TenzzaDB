// SPDX-License-Identifier: Apache-2.0
// Resident GPU String Contains Group-By Parallel Late-Materialization Helpers (strict -std=c++11).
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "runtime/legacy_scans/gpu_string_grouped_scan_internal.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/common/bitpacking.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

namespace {

static inline uint32_t GpuStrGroupUnpackBitpackedU32(const uint8_t *packed, uint32_t row_in_seg,
                                                     uint8_t bit_width) {
    if (bit_width == 0u) return 0u;
    const uint32_t w = static_cast<uint32_t>(bit_width);
    if (w >= 32u) {
        uint32_t val = 0u;
        std::memcpy(&val, packed + static_cast<uint64_t>(row_in_seg) * 4ULL, 4u);
        return val;
    }
    const uint64_t bit_pos = static_cast<uint64_t>(row_in_seg) * static_cast<uint64_t>(w);
    const uint64_t word_idx = bit_pos >> 5u;
    const uint32_t bit_in_word = static_cast<uint32_t>(bit_pos & 31ULL);
    uint32_t w0 = 0u;
    std::memcpy(&w0, packed + (word_idx << 2u), 4u);
    const uint32_t mask = (1u << w) - 1u;
    if (bit_in_word + w <= 32u) {
        return (w0 >> bit_in_word) & mask;
    }
    uint32_t w1 = 0u;
    std::memcpy(&w1, packed + ((word_idx + 1ULL) << 2u), 4u);
    return ((w0 >> bit_in_word) | (w1 << (32u - bit_in_word))) & mask;
}

static bool GpuStrGroupReadUncompInblockRow(const uint8_t *base, uint32_t dict_size,
                                            uint32_t dict_end, uint32_t rel,
                                            const uint8_t *&ptr_out, uint32_t &len_out) {
    int32_t cur = 0;
    std::memcpy(&cur, base + 8u + static_cast<size_t>(rel) * sizeof(int32_t), sizeof(int32_t));
    if (cur < 0) return false; // external >4 KB overflow block -> fallback
    uint32_t prev_abs = 0u;
    if (rel > 0u) {
        int32_t prev = 0;
        std::memcpy(&prev, base + 8u + static_cast<size_t>(rel - 1u) * sizeof(int32_t),
                    sizeof(int32_t));
        prev_abs = (prev < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(prev))
                              : static_cast<uint32_t>(prev);
    }
    const uint32_t cur_u = static_cast<uint32_t>(cur);
    if (cur_u < prev_abs || cur_u > dict_size || cur_u > dict_end) return false;
    len_out = cur_u - prev_abs;
    ptr_out = (len_out > 0u) ? (base + dict_end - cur_u) : nullptr;
    return true;
}

static int64_t GpuStrGroupReadFixedRawPtr(const uint8_t *ptr, const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT: {
        int8_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case LogicalTypeId::SMALLINT: {
        int16_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: {
        int32_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return static_cast<int64_t>(v);
    }
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: {
        int64_t v = 0;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
    }
    default:
        return 0LL;
    }
}

static size_t GpuStrGroupFixedWidthBytes(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT: return 1u;
    case LogicalTypeId::SMALLINT: return 2u;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return 4u;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: return 8u;
    default: return 0u;
    }
}

static bool GpuStrGroupTableColAllValid(ClientContext &ctx, DuckTableEntry &dt,
                                        StorageIndex col_si) {
    try {
        unique_ptr<BaseStatistics> st =
            dt.GetStorage().GetStatistics(ctx, col_si.GetPrimaryIndex());
        return st && !st->CanHaveNull();
    } catch (...) {
        return false;
    }
}

// Segment-batched selective fixed integer reader for one RowGroup:
// Jumps straight to abs_rids[0]'s segment via ColumnData::InitializeScanWithOffset, handles
// COMPRESSION_RLE with 4x-unrolled 64-bit run skipping, skips per-RG statistics when
// col_all_valid is known at the table level, and lazily initializes fb_chunk ONLY on fallback.
static bool GpuStrGroupFetchRgFixedRows(ClientContext &ctx, RowGroupCollection &coll, RowGroup *rg,
                                        DuckTransaction &tx, StorageIndex col_si,
                                        const LogicalType &col_type, bool col_all_valid,
                                        const uint32_t *abs_rids, size_t count,
                                        TableScanState &scan_st, DataChunk &fb_chunk,
                                        bool &fb_chunk_ready, ColumnFetchState &fb_state,
                                        int64_t *out_vals, uint8_t *out_valids) {
    if (count == 0u) return true;
    if (!rg || rg->GetCommittedRowCount() != rg->count) return false;
    const size_t elem_w = GpuStrGroupFixedWidthBytes(col_type);
    if (elem_w == 0u) return false;

    const idx_t col_primary = col_si.GetPrimaryIndex();
    auto fallback_range = [&](size_t s_begin, size_t s_end) -> bool {
        if (!fb_chunk_ready) {
            vector<LogicalType> dtypes(1u, col_type);
            fb_chunk.Initialize(ctx, dtypes);
            fb_chunk_ready = true;
        }
        vector<StorageIndex> single_col(1u, col_si);
        for (size_t pos = s_begin; pos < s_end;) {
            const idx_t bn = static_cast<idx_t>(std::min<size_t>(
                static_cast<size_t>(STANDARD_VECTOR_SIZE), s_end - pos));
            fb_chunk.Reset();
            for (idx_t j = 0; j < bn; ++j) {
                rg->FetchRow(TransactionData(tx), fb_state, single_col,
                             static_cast<row_t>(abs_rids[pos + static_cast<size_t>(j)]), fb_chunk,
                             j);
            }
            fb_chunk.SetCardinality(bn);
            UnifiedVectorFormat df;
            fb_chunk.data[0].ToUnifiedFormat(bn, df);
            const bool dav = df.validity.AllValid();
            for (idx_t j = 0; j < bn; ++j) {
                const idx_t dj = df.sel->get_index(j);
                if (dav || df.validity.RowIsValid(dj)) {
                    out_valids[pos + static_cast<size_t>(j)] = 1u;
                    out_vals[pos + static_cast<size_t>(j)] =
                        GpuStrGroupReadFixedUnified(df, dj, col_type);
                } else {
                    out_valids[pos + static_cast<size_t>(j)] = 0u;
                    out_vals[pos + static_cast<size_t>(j)] = 0LL;
                }
            }
            pos += static_cast<size_t>(bn);
        }
        return true;
    };

    const idx_t first_rel =
        (static_cast<idx_t>(abs_rids[0]) >= rg->start)
            ? (static_cast<idx_t>(abs_rids[0]) - rg->start)
            : 0u;
    const idx_t vec_off = first_rel / STANDARD_VECTOR_SIZE;
    if (!RowGroupCollection::InitializeScanInRowGroup(scan_st.table_state, coll, *rg, vec_off,
                                                      rg->start + rg->count)) {
        return fallback_range(0u, count);
    }
    ColumnScanState &cs = scan_st.table_state.column_scans[0];
    if (!cs.current || !cs.segment_tree) {
        return fallback_range(0u, count);
    }

    PackedValidityReader vreader;
    bool vreader_ok = true;
    if (!col_all_valid) {
        vreader_ok = vreader.Init(rg, col_primary, cs);
    }

    size_t idx = 0u;
    ColumnSegment *seg = cs.current;
    while (seg && idx < count) {
        const idx_t seg_start = seg->start;
        const idx_t seg_end = seg_start + seg->count;
        if (static_cast<idx_t>(abs_rids[idx]) >= seg_end) {
            seg = cs.segment_tree->GetNextSegment(seg);
            continue;
        }
        if (static_cast<idx_t>(abs_rids[idx]) < seg_start) {
            return fallback_range(idx, count);
        }
        size_t s_end = idx;
        while (s_end < count && static_cast<idx_t>(abs_rids[s_end]) < seg_end) {
            ++s_end;
        }

        bool seg_handled = false;
        if (seg->GetCompressionFunction().type == CompressionType::COMPRESSION_RLE &&
            seg->segment_type == ColumnSegmentType::PERSISTENT && seg->block && vreader_ok) {
            BufferHandle pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
            const idx_t offset = seg->GetBlockOffset();
            const idx_t block_size = seg->GetBlockManager().GetBlockSize();
            if (offset < block_size) {
                const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
                if (seg_size >= 8u) {
                    const uint8_t *base = pin.Ptr() + offset;
                    uint64_t rle_count_offset = 0ULL;
                    std::memcpy(&rle_count_offset, base, sizeof(uint64_t));
                    if (rle_count_offset >= 8u &&
                        rle_count_offset <= static_cast<uint64_t>(seg_size)) {
                        const uint64_t max_entries = std::min<uint64_t>(
                            (rle_count_offset - 8u) / elem_w,
                            (static_cast<uint64_t>(seg_size) - rle_count_offset) /
                                sizeof(uint16_t));
                        const uint8_t *rl_base = base + rle_count_offset;
                        uint64_t run_end = 0ULL;
                        size_t k = idx;
                        uint64_t target_rel =
                            static_cast<uint64_t>(static_cast<idx_t>(abs_rids[k]) - seg_start);
                        uint64_t e = 0ULL;
                        while (e < max_entries && k < s_end) {
                            if (e + 4ULL <= max_entries) {
                                uint64_t w4 = 0ULL;
                                std::memcpy(&w4, rl_base + e * sizeof(uint16_t), sizeof(uint64_t));
                                const uint64_t r0 = w4 & 0xFFFFULL;
                                const uint64_t r1 = (w4 >> 16u) & 0xFFFFULL;
                                const uint64_t r2 = (w4 >> 32u) & 0xFFFFULL;
                                const uint64_t r3 = (w4 >> 48u) & 0xFFFFULL;
                                const uint64_t s4 = r0 + r1 + r2 + r3;
                                if (run_end + s4 <= target_rel && r0 != 0ULL && r1 != 0ULL &&
                                    r2 != 0ULL && r3 != 0ULL) {
                                    run_end += s4;
                                    e += 4ULL;
                                    continue;
                                }
                            }
                            uint16_t rl = 0u;
                            std::memcpy(&rl, rl_base + e * sizeof(uint16_t), sizeof(uint16_t));
                            if (rl == 0u) break;
                            run_end += static_cast<uint64_t>(rl);
                            if (target_rel < run_end) {
                                const int64_t val =
                                    GpuStrGroupReadFixedRawPtr(base + 8u + e * elem_w, col_type);
                                while (k < s_end && target_rel < run_end) {
                                    if (col_all_valid ||
                                        vreader.IsValid(static_cast<idx_t>(abs_rids[k]))) {
                                        out_valids[k] = 1u;
                                        out_vals[k] = val;
                                    } else {
                                        out_valids[k] = 0u;
                                        out_vals[k] = 0LL;
                                    }
                                    ++k;
                                    if (k < s_end) {
                                        target_rel = static_cast<uint64_t>(
                                            static_cast<idx_t>(abs_rids[k]) - seg_start);
                                    }
                                }
                            }
                            ++e;
                        }
                        if (k == s_end) {
                            seg_handled = true;
                        }
                    }
                }
            }
        }
        if (!seg_handled) {
            if (!fallback_range(idx, s_end)) return false;
        }
        idx = s_end;
        seg = cs.segment_tree->GetNextSegment(seg);
    }
    if (idx < count) {
        return fallback_range(idx, count);
    }
    return true;
}

// Zero-copy segment-batched selective VARCHAR visitor for one RowGroup:
// Jumps straight to abs_rids[0]'s segment via ColumnData::InitializeScanWithOffset, pins each
// touched FSST / DICTIONARY / UNCOMPRESSED_INBLOCK segment ONCE, skips per-RG statistics when
// col_all_valid is known at the table level, and invokes on_row(k, is_null, ptr, len) directly.
template <typename OnRowFn>
static bool GpuStrGroupVisitRgVarcharRows(ClientContext &ctx, RowGroupCollection &coll,
                                          RowGroup *rg, DuckTransaction &tx, StorageIndex col_si,
                                          bool col_all_valid, const uint32_t *abs_rids,
                                          size_t count, TableScanState &scan_st,
                                          DataChunk &fb_chunk, bool &fb_chunk_ready,
                                          ColumnFetchState &fb_state,
                                          std::vector<uint32_t> &fsst_lens,
                                          std::vector<uint8_t> &decode_buf, OnRowFn &&on_row) {
    if (count == 0u) return true;
    if (!rg || rg->GetCommittedRowCount() != rg->count) return false;

    const idx_t col_primary = col_si.GetPrimaryIndex();
    auto fallback_range = [&](size_t s_begin, size_t s_end) -> bool {
        if (!fb_chunk_ready) {
            vector<LogicalType> stypes(1u, LogicalType::VARCHAR);
            fb_chunk.Initialize(ctx, stypes);
            fb_chunk_ready = true;
        }
        vector<StorageIndex> single_col(1u, col_si);
        for (size_t pos = s_begin; pos < s_end;) {
            const idx_t bn = static_cast<idx_t>(std::min<size_t>(
                static_cast<size_t>(STANDARD_VECTOR_SIZE), s_end - pos));
            fb_chunk.Reset();
            for (idx_t j = 0; j < bn; ++j) {
                rg->FetchRow(TransactionData(tx), fb_state, single_col,
                             static_cast<row_t>(abs_rids[pos + static_cast<size_t>(j)]), fb_chunk,
                             j);
            }
            fb_chunk.SetCardinality(bn);
            UnifiedVectorFormat uf;
            fb_chunk.data[0].ToUnifiedFormat(bn, uf);
            const string_t *strs = UnifiedVectorFormat::GetData<string_t>(uf);
            const bool av = uf.validity.AllValid();
            for (idx_t j = 0; j < bn; ++j) {
                const idx_t sj = uf.sel->get_index(j);
                const size_t k = pos + static_cast<size_t>(j);
                if (!av && !uf.validity.RowIsValid(sj)) {
                    on_row(k, true, static_cast<const char *>(nullptr), 0u);
                } else {
                    const string_t &sv = strs[sj];
                    const uint32_t slen = static_cast<uint32_t>(sv.GetSize());
                    on_row(k, false, slen > 0u ? sv.GetData() : nullptr, slen);
                }
            }
            pos += static_cast<size_t>(bn);
        }
        return true;
    };

    const idx_t first_rel =
        (static_cast<idx_t>(abs_rids[0]) >= rg->start)
            ? (static_cast<idx_t>(abs_rids[0]) - rg->start)
            : 0u;
    const idx_t vec_off = first_rel / STANDARD_VECTOR_SIZE;
    if (!RowGroupCollection::InitializeScanInRowGroup(scan_st.table_state, coll, *rg, vec_off,
                                                      rg->start + rg->count)) {
        return fallback_range(0u, count);
    }
    ColumnScanState &cs = scan_st.table_state.column_scans[0];
    if (!cs.current || !cs.segment_tree) {
        return fallback_range(0u, count);
    }

    PackedValidityReader vreader;
    bool vreader_ok = true;
    if (!col_all_valid) {
        vreader_ok = vreader.Init(rg, col_primary, cs);
    }

    size_t idx = 0u;
    ColumnSegment *seg = cs.current;
    while (seg && idx < count) {
        const idx_t seg_start = seg->start;
        const idx_t seg_end = seg_start + seg->count;
        if (static_cast<idx_t>(abs_rids[idx]) >= seg_end) {
            seg = cs.segment_tree->GetNextSegment(seg);
            continue;
        }
        if (static_cast<idx_t>(abs_rids[idx]) < seg_start) {
            return fallback_range(idx, count);
        }
        size_t s_end = idx;
        while (s_end < count && static_cast<idx_t>(abs_rids[s_end]) < seg_end) {
            ++s_end;
        }

        const CompressionType ct = seg->GetCompressionFunction().type;
        bool seg_handled = false;

        if (ct == CompressionType::COMPRESSION_DICTIONARY) {
            PackedDictBlockView dv;
            if (dv.Pin(seg)) {
                for (size_t k = idx; k < s_end; ++k) {
                    const uint32_t rel =
                        static_cast<uint32_t>(static_cast<idx_t>(abs_rids[k]) - seg_start);
                    const uint32_t code =
                        GpuStrGroupUnpackBitpackedU32(dv.packed_codes, rel, dv.width);
                    if (code == 0u || code >= dv.entries) {
                        on_row(k, true, static_cast<const char *>(nullptr), 0u);
                    } else {
                        uint32_t slen = 0u;
                        const uint8_t *sp = dv.StringPtr(code, slen);
                        on_row(k, false, (slen > 0u && sp) ? reinterpret_cast<const char *>(sp)
                                                           : nullptr,
                               slen);
                    }
                }
                seg_handled = true;
            }
        } else if (ct == CompressionType::COMPRESSION_UNCOMPRESSED &&
                   seg->segment_type == ColumnSegmentType::PERSISTENT && seg->block && vreader_ok) {
            BufferHandle pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
            const idx_t offset = seg->GetBlockOffset();
            const idx_t block_size = seg->GetBlockManager().GetBlockSize();
            if (offset < block_size) {
                const idx_t seg_size = std::min<idx_t>(seg->SegmentSize(), block_size - offset);
                const idx_t seg_cnt = seg->count.load();
                if (seg_size >= 8u) {
                    const uint8_t *base = pin.Ptr() + offset;
                    uint32_t dict_size = 0u, dict_end = 0u;
                    std::memcpy(&dict_size, base, 4u);
                    std::memcpy(&dict_end, base + 4u, 4u);
                    if (dict_end <= seg_size && dict_size <= dict_end &&
                        8ULL + static_cast<uint64_t>(seg_cnt) * sizeof(int32_t) <=
                            static_cast<uint64_t>(dict_end - dict_size)) {
                        for (size_t k = idx; k < s_end; ++k) {
                            if (!col_all_valid &&
                                !vreader.IsValid(static_cast<idx_t>(abs_rids[k]))) {
                                on_row(k, true, static_cast<const char *>(nullptr), 0u);
                                continue;
                            }
                            const uint32_t rel =
                                static_cast<uint32_t>(static_cast<idx_t>(abs_rids[k]) - seg_start);
                            const uint8_t *sp = nullptr;
                            uint32_t slen = 0u;
                            if (GpuStrGroupReadUncompInblockRow(base, dict_size, dict_end, rel, sp,
                                                                slen)) {
                                on_row(k, false,
                                       (slen > 0u && sp) ? reinterpret_cast<const char *>(sp)
                                                         : nullptr,
                                       slen);
                            } else {
                                if (!fallback_range(k, k + 1u)) return false;
                            }
                        }
                        seg_handled = true;
                    }
                }
            }
        } else if (ct == CompressionType::COMPRESSION_FSST && vreader_ok) {
            PackedFsstBlockView fv;
            if (fv.Pin(seg)) {
                if (!fv.has_symtable) {
                    for (size_t k = idx; k < s_end; ++k) {
                        const bool is_null =
                            !col_all_valid && !vreader.IsValid(static_cast<idx_t>(abs_rids[k]));
                        on_row(k, is_null, static_cast<const char *>(nullptr), 0u);
                    }
                    seg_handled = true;
                } else {
                    const idx_t max_rel = static_cast<idx_t>(abs_rids[s_end - 1u]) - seg_start;
                    const idx_t need_n = max_rel + 1u;
                    const idx_t aligned_n =
                        BitpackingPrimitives::RoundUpToAlgorithmGroupSize(need_n);
                    if (fsst_lens.size() < aligned_n) {
                        fsst_lens.resize(aligned_n);
                    }
                    if (fv.width == 0u) {
                        std::memset(fsst_lens.data(), 0, need_n * sizeof(uint32_t));
                    } else {
                        BitpackingPrimitives::UnPackBuffer<uint32_t>(
                            data_ptr_cast(fsst_lens.data()),
                            const_cast<data_ptr_t>(fv.packed_lens), aligned_n, fv.width);
                    }
                    uint32_t run_end = 0u;
                    size_t k = idx;
                    idx_t next_rel = static_cast<idx_t>(abs_rids[k]) - seg_start;
                    bool fsst_ok = true;
                    for (idx_t i = 0; i <= max_rel; ++i) {
                        const uint32_t clen = fsst_lens[i];
                        run_end += clen;
                        if (i == next_rel) {
                            if (run_end > fv.dict_size) {
                                fsst_ok = false;
                                break;
                            }
                            if (!col_all_valid &&
                                !vreader.IsValid(static_cast<idx_t>(abs_rids[k]))) {
                                on_row(k, true, static_cast<const char *>(nullptr), 0u);
                            } else if (clen == 0u) {
                                on_row(k, false, static_cast<const char *>(nullptr), 0u);
                            } else {
                                const size_t max_out = static_cast<size_t>(clen) * 8u;
                                if (decode_buf.size() < max_out) {
                                    decode_buf.resize(max_out);
                                }
                                const uint8_t *cp = fv.base + fv.dict_end - run_end;
                                const uint32_t dlen = TqexHostFsstDecode(
                                    cp, clen, fv.sym_table, fv.sym_len, decode_buf.data());
                                on_row(k, false,
                                       dlen > 0u ? reinterpret_cast<const char *>(decode_buf.data())
                                                 : nullptr,
                                       dlen);
                            }
                            ++k;
                            if (k >= s_end) break;
                            next_rel = static_cast<idx_t>(abs_rids[k]) - seg_start;
                        }
                    }
                    if (fsst_ok) {
                        seg_handled = true;
                    }
                }
            }
        }

        if (!seg_handled) {
            if (!fallback_range(idx, s_end)) return false;
        }
        idx = s_end;
        seg = cs.segment_tree->GetNextSegment(seg);
    }

    if (idx < count) {
        return fallback_range(idx, count);
    }
    return true;
}

} // namespace

int GpuStrGroupContainsEmitCb(void *u,
                                  const uint8_t *key_bytes, uint32_t key_len, int32_t key_is_null,
                                  const uint8_t *min0_bytes, uint32_t min0_len, int32_t min0_is_null,
                                  const uint8_t *min1_bytes, uint32_t min1_len, int32_t min1_is_null,
                                  uint64_t count, uint64_t distinct_cnt) {
    try {
        std::vector<GpuStrGroupContainsRow> &rows =
            *static_cast<std::vector<GpuStrGroupContainsRow> *>(u);
        GpuStrGroupContainsRow r;
        r.key_null = (key_is_null != 0);
        if (!r.key_null && key_bytes && key_len > 0u) {
            r.key.assign(reinterpret_cast<const char *>(key_bytes), key_len);
        }
        r.min0_null = (min0_is_null != 0);
        if (!r.min0_null && min0_bytes && min0_len > 0u) {
            r.min0.assign(reinterpret_cast<const char *>(min0_bytes), min0_len);
        }
        r.min1_null = (min1_is_null != 0);
        if (!r.min1_null && min1_bytes && min1_len > 0u) {
            r.min1.assign(reinterpret_cast<const char *>(min1_bytes), min1_len);
        }
        r.count = count;
        r.distinct_cnt = distinct_cnt;
        rows.push_back(std::move(r));
        return 0;
    } catch (...) {
        return -1;
    }
}

bool GpuStrGroupContainsBytes(const char *hay, size_t hlen,
                                     const char *ned, size_t nlen) {
    if (nlen == 0u) return true;
    if (hlen < nlen) return false;
    const unsigned char first = static_cast<unsigned char>(ned[0]);
    if (nlen == 1u) {
        return std::memchr(hay, first, hlen) != nullptr;
    }
    const size_t limit = hlen - nlen;
    size_t pos = 0u;
    while (pos <= limit) {
        const void *hit = std::memchr(hay + pos, first, (limit - pos) + 1u);
        if (!hit) return false;
        const size_t idx = static_cast<size_t>(static_cast<const char *>(hit) - hay);
        if (std::memcmp(hay + idx + 1u, ned + 1u, nlen - 1u) == 0) {
            return true;
        }
        pos = idx + 1u;
    }
    return false;
}

bool GpuStrGroupBytesLess(const char *a, size_t alen,
                                 const char *b, size_t blen) {
    const size_t common = (alen < blen) ? alen : blen;
    if (common > 0u) {
        const int cmp = std::memcmp(a, b, common);
        if (cmp != 0) return cmp < 0;
    }
    return alen < blen;
}

int GpuStrGroupLateEmitKeyCb(void *u, uint32_t, const uint8_t *bytes, uint32_t len,
                                    int32_t is_null) {
    try {
        GpuStrGroupFlatStrPool &pool = *static_cast<GpuStrGroupFlatStrPool *>(u);
        pool.Push(reinterpret_cast<const char *>(bytes), len, is_null != 0);
        return 0;
    } catch (...) {
        return -1;
    }
}

bool GpuStrGroupBuildRgBucketsFromSpans(const std::vector<GpuStrGroupRgSpan> &spans,
                                               const uint32_t *sorted_rids, uint32_t n_rids,
                                               std::vector<GpuStrGroupLateRgWork> &out_work) {
    out_work.clear();
    if (n_rids == 0u) return true;
    out_work.reserve(std::min<size_t>(spans.size(), static_cast<size_t>(n_rids)));
    uint32_t rpos = 0u;
    for (size_t i = 0; i < spans.size() && rpos < n_rids; ++i) {
        const GpuStrGroupRgSpan &sp = spans[i];
        const uint64_t rg_end = sp.row_start + static_cast<uint64_t>(sp.row_count);
        while (rpos < n_rids && static_cast<uint64_t>(sorted_rids[rpos]) < sp.row_start) {
            ++rpos;
        }
        const uint32_t b = rpos;
        while (rpos < n_rids && static_cast<uint64_t>(sorted_rids[rpos]) < rg_end) {
            ++rpos;
        }
        if (rpos > b) {
            GpuStrGroupLateRgWork w;
            w.rg_idx = sp.rg_idx;
            w.rid_begin = b;
            w.rid_end = rpos;
            out_work.push_back(w);
        }
    }
    return rpos == n_rids;
}

bool GpuStrGroupParallelFetchVarcharArena(
    ClientContext &ctx, DuckTableEntry &dt, RowGroupCollection &coll, DuckTransaction &tx,
    GpuStrGroupScopedPool &pool, const std::vector<GpuStrGroupLateRgWork> &rg_work,
    StorageIndex col_si, const uint32_t *sorted_rids, uint32_t n_rids, bool eval_like,
    const char *like_pat, size_t like_plen, bool like_neg, bool store_bytes,
    std::vector<std::vector<char>> &worker_bytes, std::vector<GpuStrGroupArenaSpan> &out_spans) {
    out_spans.assign(static_cast<size_t>(n_rids), GpuStrGroupArenaSpan());
    worker_bytes.clear();
    if (n_rids == 0u) return true;

    const bool col_all_valid = GpuStrGroupTableColAllValid(ctx, dt, col_si);
    const size_t nw = pool.nw;
    worker_bytes.resize(nw);

    std::atomic<size_t> next_w(0u);
    std::atomic<bool> failed(false);
    pool.Run([&](size_t tid) {
        try {
            std::vector<char> &lbuf = worker_bytes[tid];
            if (store_bytes) {
                lbuf.reserve(static_cast<size_t>(std::max<size_t>(4096u, (n_rids / nw + 1u) * 96u)));
            }
            TableScanState scan_st;
            vector<StorageIndex> one(1u, col_si);
            scan_st.Initialize(one, ctx, nullptr);
            DataChunk fb_chunk;
            bool fb_ready = false;
            ColumnFetchState fb_state;
            std::vector<uint32_t> fsst_lens;
            std::vector<uint8_t> decode_buf;
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) return;
                const size_t wi = next_w.fetch_add(1u, std::memory_order_relaxed);
                if (wi >= rg_work.size()) return;
                const GpuStrGroupLateRgWork &item = rg_work[wi];
                RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(item.rg_idx));
                const uint32_t base_idx = item.rid_begin;
                const size_t cnt = static_cast<size_t>(item.rid_end - item.rid_begin);
                auto on_row = [&](size_t k, bool is_null, const char *ptr, uint32_t len) {
                    GpuStrGroupArenaSpan &sp = out_spans[base_idx + k];
                    sp.is_null = is_null ? 1u : 0u;
                    bool pass = true;
                    if (eval_like) {
                        if (is_null) {
                            pass = false;
                        } else {
                            const bool hit = GpuStrGroupContainsBytes(ptr, len, like_pat, like_plen);
                            pass = like_neg ? !hit : hit;
                        }
                    }
                    sp.passed = pass ? 1u : 0u;
                    if (store_bytes && pass && !is_null && len > 0u && ptr) {
                        sp.worker_id = static_cast<uint32_t>(tid);
                        sp.off = static_cast<uint32_t>(lbuf.size());
                        sp.len = len;
                        lbuf.insert(lbuf.end(), ptr, ptr + len);
                    } else {
                        sp.worker_id = 0u;
                        sp.off = 0u;
                        sp.len = 0u;
                    }
                };
                if (!GpuStrGroupVisitRgVarcharRows(ctx, coll, rg, tx, col_si, col_all_valid,
                                                   sorted_rids + base_idx, cnt, scan_st, fb_chunk,
                                                   fb_ready, fb_state, fsst_lens, decode_buf,
                                                   on_row)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    });
    return !failed.load(std::memory_order_acquire);
}

// Single-pass fused parallel payload fetcher for winning Top-(offset+limit) groups:
// Reuses the warm scoped thread pool from Phase 2, fetches any unloaded MIN(VARCHAR) columns
// (reducing directly into per-thread local_min arrays) AND COUNT(DISTINCT) fixed integer column.
bool GpuStrGroupParallelFetchWinningPayloads(
    ClientContext &ctx, DuckTableEntry &dt, RowGroupCollection &coll, DuckTransaction &tx,
    GpuStrGroupScopedPool &pool, const std::vector<GpuStrGroupLateRgWork> &win_rg_work,
    const uint32_t *win_rids, const GpuStrGroupWinRowRef *win_refs, uint32_t n_win, size_t w_cnt,
    bool need_m0, StorageIndex m0_si, bool need_m1, StorageIndex m1_si, bool need_dist,
    StorageIndex dist_si, const LogicalType &dist_type,
    std::vector<GpuStrGroupContainsRow> &emitted, std::vector<int64_t> &dist_vals,
    std::vector<uint8_t> &dist_valids) {
    if (n_win == 0u || w_cnt == 0u) return true;
    if (need_dist) {
        dist_vals.assign(static_cast<size_t>(n_win), 0LL);
        dist_valids.assign(static_cast<size_t>(n_win), 0u);
    }

    const bool m0_all_valid = need_m0 ? GpuStrGroupTableColAllValid(ctx, dt, m0_si) : true;
    const bool m1_all_valid = need_m1 ? GpuStrGroupTableColAllValid(ctx, dt, m1_si) : true;
    const bool dist_all_valid = need_dist ? GpuStrGroupTableColAllValid(ctx, dt, dist_si) : true;
    const size_t nw = pool.nw;

    struct WorkerMins {
        std::vector<uint8_t> m0_valid;
        std::vector<string> m0_val;
        std::vector<uint8_t> m1_valid;
        std::vector<string> m1_val;
    };
    std::vector<WorkerMins> wmins(nw);
    for (size_t t = 0u; t < nw; ++t) {
        if (need_m0) {
            wmins[t].m0_valid.assign(w_cnt, 0u);
            wmins[t].m0_val.resize(w_cnt);
        }
        if (need_m1) {
            wmins[t].m1_valid.assign(w_cnt, 0u);
            wmins[t].m1_val.resize(w_cnt);
        }
    }

    std::atomic<size_t> next_w(0u);
    std::atomic<bool> failed(false);
    pool.Run([&](size_t tid) {
        try {
            WorkerMins &wm = wmins[tid];
            TableScanState scan_m0, scan_m1, scan_d;
            if (need_m0) {
                vector<StorageIndex> one(1u, m0_si);
                scan_m0.Initialize(one, ctx, nullptr);
            }
            if (need_m1) {
                vector<StorageIndex> one(1u, m1_si);
                scan_m1.Initialize(one, ctx, nullptr);
            }
            if (need_dist) {
                vector<StorageIndex> one(1u, dist_si);
                scan_d.Initialize(one, ctx, nullptr);
            }
            DataChunk fb_str_chunk, fb_d_chunk;
            bool fb_str_ready = false, fb_d_ready = false;
            ColumnFetchState fb_state_m0, fb_state_m1, fb_state_d;
            std::vector<uint32_t> fsst_lens;
            std::vector<uint8_t> decode_buf;

            for (;;) {
                if (failed.load(std::memory_order_relaxed)) return;
                const size_t wi = next_w.fetch_add(1u, std::memory_order_relaxed);
                if (wi >= win_rg_work.size()) return;
                const GpuStrGroupLateRgWork &item = win_rg_work[wi];
                RowGroup *rg = coll.GetRowGroup(static_cast<int64_t>(item.rg_idx));
                const uint32_t base_idx = item.rid_begin;
                const size_t cnt = static_cast<size_t>(item.rid_end - item.rid_begin);

                if (need_m0) {
                    auto on_m0 = [&](size_t k, bool is_null, const char *ptr, uint32_t len) {
                        if (is_null) return;
                        const uint32_t wg = win_refs[base_idx + k].win_grp;
                        if (wm.m0_valid[wg] == 0u ||
                            GpuStrGroupBytesLess(ptr, len, wm.m0_val[wg].data(),
                                                 wm.m0_val[wg].size())) {
                            wm.m0_valid[wg] = 1u;
                            if (len > 0u && ptr) {
                                wm.m0_val[wg].assign(ptr, len);
                            } else {
                                wm.m0_val[wg].clear();
                            }
                        }
                    };
                    if (!GpuStrGroupVisitRgVarcharRows(ctx, coll, rg, tx, m0_si, m0_all_valid,
                                                       win_rids + base_idx, cnt, scan_m0,
                                                       fb_str_chunk, fb_str_ready, fb_state_m0,
                                                       fsst_lens, decode_buf, on_m0)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                }
                if (need_m1) {
                    auto on_m1 = [&](size_t k, bool is_null, const char *ptr, uint32_t len) {
                        if (is_null) return;
                        const uint32_t wg = win_refs[base_idx + k].win_grp;
                        if (wm.m1_valid[wg] == 0u ||
                            GpuStrGroupBytesLess(ptr, len, wm.m1_val[wg].data(),
                                                 wm.m1_val[wg].size())) {
                            wm.m1_valid[wg] = 1u;
                            if (len > 0u && ptr) {
                                wm.m1_val[wg].assign(ptr, len);
                            } else {
                                wm.m1_val[wg].clear();
                            }
                        }
                    };
                    if (!GpuStrGroupVisitRgVarcharRows(ctx, coll, rg, tx, m1_si, m1_all_valid,
                                                       win_rids + base_idx, cnt, scan_m1,
                                                       fb_str_chunk, fb_str_ready, fb_state_m1,
                                                       fsst_lens, decode_buf, on_m1)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                }
                if (need_dist) {
                    if (!GpuStrGroupFetchRgFixedRows(ctx, coll, rg, tx, dist_si, dist_type,
                                                     dist_all_valid, win_rids + base_idx, cnt,
                                                     scan_d, fb_d_chunk, fb_d_ready, fb_state_d,
                                                     dist_vals.data() + base_idx,
                                                     dist_valids.data() + base_idx)) {
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    }, true);
    if (failed.load(std::memory_order_acquire)) return false;

    for (size_t t = 0u; t < nw; ++t) {
        const WorkerMins &wm = wmins[t];
        if (need_m0) {
            for (size_t w = 0u; w < w_cnt; ++w) {
                if (wm.m0_valid[w] == 0u) continue;
                if (emitted[w].min0_null ||
                    GpuStrGroupBytesLess(wm.m0_val[w].data(), wm.m0_val[w].size(),
                                         emitted[w].min0.data(), emitted[w].min0.size())) {
                    emitted[w].min0_null = false;
                    emitted[w].min0 = wm.m0_val[w];
                }
            }
        }
        if (need_m1) {
            for (size_t w = 0u; w < w_cnt; ++w) {
                if (wm.m1_valid[w] == 0u) continue;
                if (emitted[w].min1_null ||
                    GpuStrGroupBytesLess(wm.m1_val[w].data(), wm.m1_val[w].size(),
                                         emitted[w].min1.data(), emitted[w].min1.size())) {
                    emitted[w].min1_null = false;
                    emitted[w].min1 = wm.m1_val[w];
                }
            }
        }
    }
    return true;
}

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
