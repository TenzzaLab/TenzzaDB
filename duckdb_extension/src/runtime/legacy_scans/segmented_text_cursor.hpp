// SPDX-License-Identifier: Apache-2.0
// Header-only segmented text cursor shared across standalone scan TUs (strict -std=c++11).
// Promoted from execution/segmented_text_cursor.inc.
#pragma once

#include "runtime/exec_shared_types.hpp"
#include "runtime/legacy_scans/packed_nonempty.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/common/bitpacking.hpp"
#include "duckdb/function/compression_function.hpp"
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

class SegmentedTextCursor {
public:
    SegmentedTextCursor(ClientContext &ctx, DuckTableEntry &table, ParallelTableScanState &parts,
                        StorageIndex key, StorageIndex text, const TableFilter &predicate,
                        bool full_row_ids = false, bool null_text_as_empty = false)
        : ctx(ctx), storage(table.GetStorage()), tx(DuckTransaction::Get(ctx, table.catalog)),
          parts(parts), text_id(text.GetPrimaryIndex()), selection(STANDARD_VECTOR_SIZE),
          include_full_row_ids(full_row_ids), treat_null_text_as_empty(null_text_as_empty) {
#ifdef TQEX_PACKED_VARCHAR_130
        binary_nonempty = BinaryNonempty(predicate, storage.GetTypes()[key.GetPrimaryIndex()]);
#endif
        filters.filters.emplace(0, predicate.Copy());
        if (include_full_row_ids) {
            full.Initialize({key, text, StorageIndex(COLUMN_IDENTIFIER_ROW_ID)}, ctx, &filters);
            normal.Initialize(ctx,
                              {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::ROW_TYPE});
        } else {
            full.Initialize({key, text}, ctx, &filters);
            normal.Initialize(ctx, {LogicalType::VARCHAR, LogicalType::VARCHAR});
        }
        keys.Initialize({key, StorageIndex(COLUMN_IDENTIFIER_ROW_ID)}, ctx, &filters);
        visible.Initialize(ctx, {LogicalType::VARCHAR, LogicalType::ROW_TYPE});
        fragment.Initialize(ctx, {LogicalType::VARCHAR});
    }
    ~SegmentedTextCursor() {
        if (std::getenv("TQEX_SMALL_GROUP_TRACE"))
            std::fprintf(stderr, "packed nonempty groups=%llu\n",
                         (unsigned long long)packed_groups);
        if (std::getenv("TQEX_SMALL_GROUP_TRACE"))
            std::fprintf(stderr, "segmented text groups=%llu regular=%llu crossed=%llu\n",
                         static_cast<unsigned long long>(split_groups),
                         static_cast<unsigned long long>(regular_groups),
                         static_cast<unsigned long long>(crossed));
    }
    template <bool RowIds = false, class Sink>
    bool Read(DataChunk &out, idx_t key_slot, idx_t text_slot, Sink &sink) {
        for (;;) {
            if (!group) {
                if (!storage.NextParallelScan(ctx, parts, full)) return false;
                group = full.table_state.row_group;
                split = Eligible();
#ifdef TQEX_PACKED_VARCHAR_130
                auto &state = full.table_state;
                auto &cols = state.GetColumnIds();
                // PackedNonempty::Select filters both NULL (code/len==0) and '' on cols[0].
                packed =
                    RowIds && binary_nonempty && group->GetCommittedRowCount() == group->count &&
                    (treat_null_text_as_empty ||
                     !group->GetStatistics(cols[0].GetPrimaryIndex())->CanHaveNull()) &&
                    (treat_null_text_as_empty ||
                     !group->GetStatistics(text_id)->CanHaveNull()) &&
                    PackedNonempty::Supported(state.column_scans[0]) &&
                    (treat_null_text_as_empty ? split
                                              : PackedNonempty::Supported(state.column_scans[1]));
                if (packed) {
                    reader.Reset(state.column_scans[0]);
                    ++packed_groups;
                }
#endif
                if (split)
                    ++split_groups;
                else
                    ++regular_groups;
                if (split && !packed) {
                    auto &k = keys.table_state;
                    k.max_row = full.table_state.max_row;
                    if (!k.column_scans) k.Initialize(group->GetCollection().GetTypes());
                    if (!group->InitializeScanWithOffset(k, full.table_state.vector_index)) {
                        group = nullptr;
                        continue;
                    }
                }
            }
#ifdef TQEX_PACKED_VARCHAR_130
            if (packed) {
                auto &state = full.table_state;
                const auto vec = state.vector_index++, off = vec * STANDARD_VECTOR_SIZE;
                if (off >= state.max_row_group_row) {
                    group = nullptr;
                    continue;
                }
                const auto n = std::min<idx_t>(STANDARD_VECTOR_SIZE, state.max_row_group_row - off);
                const auto first = group->start + off;
                const auto count = reader.Select(first, n, selection);
                visible.Reset();
                visible.SetCardinality(count);
                auto *ids = FlatVector::GetData<row_t>(visible.data[1]);
                for (idx_t i = 0; i < count; ++i) ids[i] = first + selection.get_index(i);
                if (count) Decode<true>(visible, sink);
                return true;
            }
#endif
            auto &chunk = split ? visible : normal;
            chunk.Reset();
            group->Scan(tx, split ? keys.table_state : full.table_state, chunk);
            if (!chunk.size()) {
                group = nullptr;
                continue;
            }
            if (split) {
                Decode<RowIds>(chunk, sink);
                return true;
            }
            if (include_full_row_ids && RowIds) {
                chunk.data[1].Flatten(chunk.size());
                auto *vals = FlatVector::GetData<string_t>(chunk.data[1]);
                auto &val_mask = FlatVector::Validity(chunk.data[1]);
                if (!val_mask.AllValid()) {
                    for (idx_t i = 0; i < chunk.size(); ++i) {
                        if (!val_mask.RowIsValid(i)) vals[i] = string_t(static_cast<uint32_t>(0));
                    }
                }
                sink(chunk.data[2], vals, chunk.size());
                return true;
            }
            out.data[key_slot].Reference(chunk.data[0]);
            out.data[text_slot].Reference(chunk.data[1]);
            out.SetCardinality(chunk.size());
            return false;
        }
    }

private:
#ifdef TQEX_PACKED_VARCHAR_130
    PackedNonempty reader;
    bool binary_nonempty = false;
#endif
    bool packed = false;
    idx_t packed_groups = 0;
    bool Eligible() {
        auto ok_type = [&](CompressionType t) {
            return t == CompressionType::COMPRESSION_FSST ||
                   (include_full_row_ids && t == CompressionType::COMPRESSION_DICTIONARY);
        };
        auto *seg = full.table_state.column_scans[1].current;
        if (!seg || !ok_type(seg->GetCompressionFunction().type)) return false;
        auto stats = group->GetStatistics(text_id);
        if (!stats || (!treat_null_text_as_empty && stats->CanHaveNull())) return false;
        auto &s = full.table_state.column_scans[1];
        for (; seg; seg = s.segment_tree->GetNextSegment(seg)) {
            if (seg->segment_type != ColumnSegmentType::PERSISTENT ||
                !ok_type(seg->GetCompressionFunction().type))
                return false;
        }
        return true;
    }
    template <bool RowIds, class Sink>
    void Decode(DataChunk &input, Sink &sink) {
        UnifiedVectorFormat fmt;
        input.data[1].ToUnifiedFormat(input.size(), fmt);
        const auto *ids = UnifiedVectorFormat::GetData<row_t>(fmt);
        auto at = [&](idx_t i) { return NumericCast<idx_t>(ids[fmt.sel->get_index(i)]); };
        auto &s = full.table_state.column_scans[1];
        idx_t j = 0;
        while (j < input.size()) {
            const auto first = at(j);
            if (first < s.row_index || first >= group->start + group->count)
                throw CompactScanLimit{};
            s.NextInternal(first - s.row_index);
            auto *seg = s.current;
            if (!seg) throw CompactScanLimit{};
            if (!s.initialized) {
                seg->InitializeScan(s);
                s.internal_index = seg->start;
                s.initialized = true;
            }
            if (s.internal_index < first) seg->Skip(s);
            const auto end = seg->start + seg->count;
            const auto base = j;
            if (base) ++crossed;
            while (j < input.size() && at(j) < end) {
                if (at(j) < first || at(j) - first >= STANDARD_VECTOR_SIZE)
                    throw CompactScanLimit{};
                selection.set_index(j - base, at(j) - first);
                ++j;
            }
            const auto width = at(j - 1) - first + 1;
#ifdef TQEX_PACKED_VARCHAR_130
            if (include_full_row_ids &&
                seg->GetCompressionFunction().type == CompressionType::COMPRESSION_DICTIONARY) {
                if (seg != dict_pinned_seg) {
                    if (!dict_view.Pin(seg)) throw CompactScanLimit{};
                    dict_pinned_seg = seg;
                }
                const idx_t rel = first - seg->start;
                const idx_t sel_cnt = j - base;
                fragment.Reset();
                auto *src = FlatVector::GetData<string_t>(fragment.data[0]);
                if (dict_view.width == 0u) {
                    for (idx_t k = 0; k < sel_cnt; ++k)
                        src[k] = string_t(static_cast<uint32_t>(0));
                } else {
                    constexpr idx_t align = BitpackingPrimitives::BITPACKING_ALGORITHM_GROUP_SIZE;
                    const idx_t skip = rel % align;
                    const idx_t read = BitpackingPrimitives::RoundUpToAlgorithmGroupSize(skip + width);
                    BitpackingPrimitives::UnPackBuffer<uint32_t>(
                        data_ptr_cast(dict_codes),
                        const_cast<data_ptr_t>(dict_view.packed_codes +
                                               ((rel - skip) * dict_view.width) / 8u),
                        read, dict_view.width);
                    for (idx_t k = 0; k < sel_cnt; ++k) {
                        const uint32_t code = dict_codes[skip + selection.get_index(k)];
                        if (code >= dict_view.entries) throw CompactScanLimit{};
                        if (code == 0u) {
                            src[k] = string_t(static_cast<uint32_t>(0));
                        } else {
                            uint32_t slen = 0;
                            const uint8_t *sp = dict_view.StringPtr(code, slen);
                            src[k] = string_t(reinterpret_cast<const char *>(sp), slen);
                        }
                    }
                }
                if (base == 0 && j == input.size()) {
                    sink(input.data[RowIds ? 1 : 0], src, j);
                } else {
                    for (idx_t r = base; r < j; ++r) selection.set_index(r - base, r);
                    Vector keys_slice(input.data[RowIds ? 1 : 0], selection, j - base);
                    sink(keys_slice, src, j - base);
                }
                s.internal_index = first + width;
                s.NextInternal(width);
                continue;
            }
#endif
            fragment.Reset();
            if (seg->GetCompressionFunction().select) {
                seg->Select(s, width, fragment.data[0], selection, j - base);
                if (fragment.data[0].GetVectorType() != VectorType::FLAT_VECTOR) {
                    fragment.data[0].Flatten(j - base);
                }
            } else {
                seg->Scan(s, width, fragment.data[0], 0, ScanVectorType::SCAN_ENTIRE_VECTOR);
                fragment.data[0].Slice(selection, j - base);
                fragment.data[0].Flatten(j - base);
            }
            auto *src = FlatVector::GetData<string_t>(fragment.data[0]);
            if (treat_null_text_as_empty) {
                auto &vmask = FlatVector::Validity(fragment.data[0]);
                if (!vmask.AllValid()) {
                    for (idx_t r = 0; r < j - base; ++r) {
                        if (!vmask.RowIsValid(r)) src[r] = string_t(static_cast<uint32_t>(0));
                    }
                }
            }
            if (base == 0 && j == input.size()) {
                sink(input.data[RowIds ? 1 : 0], src, j);
            } else {
                for (idx_t r = base; r < j; ++r) selection.set_index(r - base, r);
                Vector keys_slice(input.data[RowIds ? 1 : 0], selection, j - base);
                sink(keys_slice, src, j - base);
            }
            s.internal_index = first + width;
            s.NextInternal(width);
        }
    }
    ClientContext &ctx;
    DataTable &storage;
    DuckTransaction &tx;
    ParallelTableScanState &parts;
    idx_t text_id;
    TableFilterSet filters;
    TableScanState full, keys;
    DataChunk normal, visible, fragment;
    SelectionVector selection;
    RowGroup *group = nullptr;
    bool split = false;
    bool include_full_row_ids = false;
    bool treat_null_text_as_empty = false;
#ifdef TQEX_PACKED_VARCHAR_130
    ColumnSegment *dict_pinned_seg = nullptr;
    PackedDictBlockView dict_view;
    uint32_t dict_codes[STANDARD_VECTOR_SIZE + 64]{};
#endif
    idx_t split_groups = 0, regular_groups = 0, crossed = 0;
};

} // namespace tqex
} // namespace duckdb
