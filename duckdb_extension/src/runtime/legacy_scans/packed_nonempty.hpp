// SPDX-License-Identifier: Apache-2.0
// Header-only packed nonempty VARCHAR row selector & distinct cursor for DuckDB 1.3.0
// (strict -std=c++11). Promoted from execution/packed_nonempty.inc.
#pragma once

#include "runtime/exec_shared_types.hpp"

#include "duckdb/common/bitpacking.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130
inline bool BinaryNonempty(const TableFilter &filter, const LogicalType &type) {
    if (type != LogicalType::VARCHAR || !StringType::GetCollation(type).empty() ||
        filter.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = filter.Cast<ConstantFilter>();
    return cmp.comparison_type == ExpressionType::COMPARE_NOTEQUAL && !cmp.constant.IsNull() &&
           cmp.constant.type() == LogicalType::VARCHAR && StringValue::Get(cmp.constant).empty();
}

// Owns the pin, never any table data beyond the life of one scan worker.
class PackedNonempty {
public:
    static bool Supported(ColumnScanState &state) {
        if (!state.current) return false;
        for (auto s = state.current; s; s = state.segment_tree->GetNextSegment(s)) {
            const auto type = s->GetCompressionFunction().type;
            if (!s->block || s->segment_type != ColumnSegmentType::PERSISTENT ||
                (type != CompressionType::COMPRESSION_FSST &&
                 type != CompressionType::COMPRESSION_DICTIONARY))
                return false;
        }
        return true;
    }
    void Reset(ColumnScanState &state) {
        seg = state.current;
        tree = state.segment_tree;
        pinned = nullptr;
    }
    idx_t Select(idx_t first, idx_t count, SelectionVector &sel) {
        idx_t used = 0, out = 0;
        while (used < count) {
            const auto row = first + used;
            while (seg && row >= seg->start + seg->count) seg = tree->GetNextSegment(seg);
            if (!seg || row < seg->start) throw CompactScanLimit{};
            if (seg != pinned) Pin();
            const auto rel = row - seg->start;
            const auto n = std::min<idx_t>(count - used, seg->count - rel);
            if (width) {
                constexpr idx_t align = BitpackingPrimitives::BITPACKING_ALGORITHM_GROUP_SIZE;
                const auto skip = rel % align;
                const auto read = BitpackingPrimitives::RoundUpToAlgorithmGroupSize(skip + n);
                BitpackingPrimitives::UnPackBuffer<uint32_t>(
                    data_ptr_cast(values), packed + (rel - skip) * width / 8, read, width);
                for (idx_t i = 0; i < n; ++i) {
                    const auto v = values[skip + i];
                    if (dictionary && v >= entries) throw CompactScanLimit{};
                    sel.set_index(out, used + i);
                    out += v != 0 && (!dictionary || v != empty);
                }
            }
            used += n;
        }
        return out;
    }

private:
    void Pin() {
        pin = BufferManager::GetBufferManager(seg->db).Pin(seg->block);
        const idx_t offset = seg->GetBlockOffset(), block = seg->GetBlockManager().GetBlockSize();
        if (offset >= block) throw CompactScanLimit{};
        const auto size = std::min<idx_t>(seg->SegmentSize(), block - offset);
        dictionary = seg->GetCompressionFunction().type == CompressionType::COMPRESSION_DICTIONARY;
        const idx_t header = dictionary ? 20 : 16;
        if (size < header) throw CompactScanLimit{};
        auto *base = pin.Ptr() + offset;
        const auto bytes = Load<uint32_t>(base), end = Load<uint32_t>(base + 4);
        const auto bits = Load<uint32_t>(base + (dictionary ? 16 : 8));
        if (bits > 32 || end > size || bytes > end) throw CompactScanLimit{};
        width = static_cast<bitpacking_width_t>(bits);
        idx_t index = Load<uint32_t>(base + (dictionary ? 8 : 12));
        if (index != header + BitpackingPrimitives::GetRequiredSize(seg->count.load(), width) ||
            index > end - bytes)
            throw CompactScanLimit{};
        if (dictionary) {
            entries = Load<uint32_t>(base + 12);
            empty = UINT32_MAX;
            if (!entries || entries > (end - bytes - index) / 4 ||
                Load<uint32_t>(base + index) != 0)
                throw CompactScanLimit{};
            uint32_t prev = 0;
            for (uint32_t i = 1; i < entries; ++i) {
                const auto at = Load<uint32_t>(base + index + 4 * i);
                if (at < prev || at > bytes) throw CompactScanLimit{};
                if (at == prev) {
                    if (empty != UINT32_MAX) throw CompactScanLimit{};
                    empty = i;
                }
                prev = at;
            }
            if (prev != bytes) throw CompactScanLimit{};
        }
        packed = base + header;
        pinned = seg;
    }
    ColumnSegment *seg = nullptr, *pinned = nullptr;
    ColumnSegmentTree *tree = nullptr;
    BufferHandle pin;
    data_ptr_t packed = nullptr;
    bool dictionary = false;
    bitpacking_width_t width = 0;
    uint32_t entries = 0, empty = 0, values[STANDARD_VECTOR_SIZE + 32];
};

class PackedDistinctCursor {
public:
    PackedDistinctCursor(ClientContext &ctx, DuckTableEntry &table, ParallelTableScanState &parallel,
                         const NativeScanSpec &scan, idx_t key)
        : ctx(ctx), table(table), parallel(parallel), tx(DuckTransaction::Get(ctx, table.catalog)),
          key(key), selected(STANDARD_VECTOR_SIZE) {
        vector<StorageIndex> cols;
        for (const auto &col : scan.column_ids)
            cols.push_back(col.IsRowIdColumn() ? StorageIndex(COLUMN_IDENTIFIER_ROW_ID)
                                               : ResolveLateFetchStorageIndex(table, col));
        scan_state.Initialize(std::move(cols), ctx, scan.table_filters.get());
        scratch.Initialize(ctx, scan.output_types);
        for (idx_t c = 0; c < scan.output_types.size(); ++c)
            slices.emplace_back(STANDARD_VECTOR_SIZE);
    }
    ~PackedDistinctCursor() {
        if (std::getenv("TQEX_COMPACT_COUNT_TRACE"))
            std::fprintf(stderr, "packed distinct groups=%llu\n", (unsigned long long)groups);
    }
    void Read(DataChunk &out) {
        auto &s = scan_state.table_state;
        for (;;) {
            if (!group) {
                if (!table.GetStorage().NextParallelScan(ctx, parallel, scan_state)) return;
                group = s.row_group;
                packed = group->GetCommittedRowCount() == group->count &&
                         PackedNonempty::Supported(s.column_scans[key]);
                for (idx_t c = 0; c < s.GetColumnIds().size(); ++c) {
                    const auto &col = s.GetColumnIds()[c];
                    // PackedNonempty::Select already excludes both NULL (code/len==0) and '' on `key`.
                    if (packed && c != key && !col.IsRowIdColumn() &&
                        group->GetStatistics(col.GetPrimaryIndex())->CanHaveNull())
                        packed = false;
                }
                if (packed) {
                    reader.Reset(s.column_scans[key]);
                    ++groups;
                }
            }
            if (!packed) {
                group->Scan(tx, s, out);
                if (out.size()) return;
                group = nullptr;
                continue;
            }
            const idx_t off = s.vector_index++ * STANDARD_VECTOR_SIZE;
            if (off >= s.max_row_group_row) {
                group = nullptr;
                continue;
            }
            const auto first = group->start + off;
            const auto width = std::min<idx_t>(STANDARD_VECTOR_SIZE, s.max_row_group_row - off);
            const auto count = reader.Select(first, width, selected);
            if (!count) continue;
            scratch.Reset();
            for (idx_t c = 0; c < out.ColumnCount(); ++c) {
                if (s.GetColumnIds()[c].IsRowIdColumn()) {
                    auto ids = FlatVector::GetData<row_t>(out.data[c]);
                    for (idx_t i = 0; i < count; ++i) ids[i] = first + selected.get_index(i);
                    continue;
                }
                auto &st = s.column_scans[c];
                if (first < st.row_index) throw CompactScanLimit{};
                st.NextInternal(first - st.row_index);
                auto *aligned = st.current;
                if (aligned && first + width <= aligned->start + aligned->count) {
                    if (aligned->segment_type != ColumnSegmentType::PERSISTENT)
                        throw CompactScanLimit{};
                    if (!st.initialized) {
                        aligned->InitializeScan(st);
                        st.initialized = true;
                        st.internal_index = aligned->start;
                    }
                    if (st.internal_index < first) aligned->Skip(st);
                    auto &v = out.data[c];
                    // `selected` is read-only across all columns until the caller consumes this chunk.
                    if (aligned->GetCompressionFunction().select)
                        aligned->Select(st, width, v, selected, count);
                    else {
                        aligned->Scan(st, width, v, 0, ScanVectorType::SCAN_ENTIRE_VECTOR);
                        v.Slice(selected, count);
                    }
                    st.internal_index = first + width;
                    st.NextInternal(width);
                    continue;
                }
                auto &slice = slices[c];
                for (idx_t i = 0; i < count;) {
                    const auto base = i, start = first + selected.get_index(i);
                    if (start < st.row_index) throw CompactScanLimit{};
                    st.NextInternal(start - st.row_index);
                    auto *seg = st.current;
                    if (!seg || seg->segment_type != ColumnSegmentType::PERSISTENT)
                        throw CompactScanLimit{};
                    if (!st.initialized) {
                        seg->InitializeScan(st);
                        st.initialized = true;
                        st.internal_index = seg->start;
                    }
                    if (st.internal_index < start) seg->Skip(st);
                    while (i < count && first + selected.get_index(i) < seg->start + seg->count) {
                        slice.set_index(i - base, first + selected.get_index(i) - start);
                        ++i;
                    }
                    if (i == base) throw CompactScanLimit{};
                    const auto span = first + selected.get_index(i - 1) - start + 1;
                    const bool whole = !base && i == count;
                    auto &v = whole ? out.data[c] : scratch.data[c];
                    if (!whole) v.SetVectorType(VectorType::FLAT_VECTOR);
                    if (seg->GetCompressionFunction().select)
                        seg->Select(st, span, v, slice, i - base);
                    else {
                        seg->Scan(st, span, v, 0, ScanVectorType::SCAN_ENTIRE_VECTOR);
                        v.Slice(slice, i - base);
                    }
                    if (!whole) {
                        VectorOperations::Copy(v, out.data[c], i - base, 0, base);
                        scratch.Reset();
                    }
                    st.internal_index = start + span;
                    st.NextInternal(span);
                }
            }
            out.SetCardinality(count);
            return;
        }
    }

private:
    ClientContext &ctx;
    DuckTableEntry &table;
    ParallelTableScanState &parallel;
    DuckTransaction &tx;
    idx_t key, groups = 0;
    SelectionVector selected;
    vector<SelectionVector> slices;
    TableScanState scan_state;
    DataChunk scratch;
    PackedNonempty reader;
    RowGroup *group = nullptr;
    bool packed = false;
};
#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
