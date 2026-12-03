// SPDX-License-Identifier: Apache-2.0
class SegmentedTextCursor {
public:
    SegmentedTextCursor(ClientContext &ctx, DuckTableEntry &table, ParallelTableScanState &parts,
                        StorageIndex key, StorageIndex text, const TableFilter &predicate)
        : ctx(ctx), storage(table.GetStorage()), tx(DuckTransaction::Get(ctx,table.catalog)),
          parts(parts), text_id(text.GetPrimaryIndex()), selection(STANDARD_VECTOR_SIZE) {
        filters.filters.emplace(0,predicate.Copy());
        full.Initialize({key,text},ctx,&filters);
        keys.Initialize({key,StorageIndex(COLUMN_IDENTIFIER_ROW_ID)},ctx,&filters);
        normal.Initialize(ctx,{LogicalType::VARCHAR,LogicalType::VARCHAR});
        visible.Initialize(ctx,{LogicalType::VARCHAR,LogicalType::ROW_TYPE});
        fragment.Initialize(ctx,{LogicalType::VARCHAR});
    }
    ~SegmentedTextCursor() {
        if (std::getenv("TQEX_SMALL_GROUP_TRACE")) std::fprintf(stderr,
            "segmented text groups=%llu regular=%llu crossed=%llu\n",
            static_cast<unsigned long long>(split_groups), static_cast<unsigned long long>(regular_groups),
            static_cast<unsigned long long>(crossed));
    }
    template <class Sink>
    bool Read(DataChunk &out, idx_t key_slot, idx_t text_slot, Sink &sink) {
        for (;;) {
            if (!group) {
                if (!storage.NextParallelScan(ctx,parts,full)) return false;
                group = full.table_state.row_group;
                split = Eligible();
                if (split) ++split_groups; else ++regular_groups;
                if (split) {
                    auto &k=keys.table_state;
                    k.max_row=full.table_state.max_row;
                    if (!k.column_scans) k.Initialize(group->GetCollection().GetTypes());
                    if (!group->InitializeScanWithOffset(k,full.table_state.vector_index)) {
                        group=nullptr; continue;
                    }
                }
            }
            auto &chunk=split ? visible : normal;
            chunk.Reset();
            group->Scan(tx,split ? keys.table_state : full.table_state,chunk);
            if (!chunk.size()) { group=nullptr; continue; }
            if (split) {
                Decode(chunk,sink);
                return true;
            }
            out.data[key_slot].Reference(chunk.data[0]);
            out.data[text_slot].Reference(chunk.data[1]);
            out.SetCardinality(chunk.size());
            return false;
        }
    }
private:
    bool Eligible() {
        auto *seg=full.table_state.column_scans[1].current;
        if (!seg || seg->GetCompressionFunction().type!=CompressionType::COMPRESSION_FSST) return false;
        auto stats=group->GetStatistics(text_id);
        if (!stats || stats->CanHaveNull()) return false;
        auto &s = full.table_state.column_scans[1];
        for (; seg; seg = s.segment_tree->GetNextSegment(seg)) {
            if (seg->segment_type != ColumnSegmentType::PERSISTENT ||
                seg->GetCompressionFunction().type != CompressionType::COMPRESSION_FSST) return false;
        }
        return true;
    }
    template <class Sink>
    void Decode(DataChunk &input, Sink &sink) {
        UnifiedVectorFormat fmt;
        input.data[1].ToUnifiedFormat(input.size(),fmt);
        const auto *ids=UnifiedVectorFormat::GetData<row_t>(fmt);
        auto at=[&](idx_t i) { return NumericCast<idx_t>(ids[fmt.sel->get_index(i)]); };
        auto &s=full.table_state.column_scans[1];
        idx_t j=0;
        while (j<input.size()) {
            const auto first=at(j);
            if (first<s.row_index || first>=group->start+group->count) throw CompactScanLimit{};
            s.NextInternal(first-s.row_index);
            auto *seg=s.current;
            if (!seg || seg->GetCompressionFunction().type!=CompressionType::COMPRESSION_FSST) throw CompactScanLimit{};
            if (!s.initialized) {
                seg->InitializeScan(s);
                s.internal_index=seg->start;
                s.initialized=true;
            }
            if (s.internal_index<first) seg->Skip(s);
            const auto end=seg->start+seg->count;
            const auto base=j;
            if (base) ++crossed;
            while (j<input.size() && at(j)<end) {
                if (at(j)<first || at(j)-first>=STANDARD_VECTOR_SIZE) throw CompactScanLimit{};
                selection.set_index(j-base,at(j)-first); ++j;
            }
            const auto width=at(j-1)-first+1;
            fragment.Reset();
            seg->Select(s,width,fragment.data[0],selection,j-base);
            auto *src=FlatVector::GetData<string_t>(fragment.data[0]);
            if (base == 0 && j == input.size()) {
                sink(input.data[0], src, j);
            } else {
                for (idx_t r=base; r<j; ++r) selection.set_index(r-base,r);
                Vector keys_slice(input.data[0], selection, j-base);
                sink(keys_slice, src, j-base);
            }
            s.internal_index=first+width;
            s.NextInternal(width);
        }
    }
    ClientContext &ctx;
    DataTable &storage;
    DuckTransaction &tx;
    ParallelTableScanState &parts;
    idx_t text_id;
    TableFilterSet filters;
    TableScanState full,keys;
    DataChunk normal,visible,fragment;
    SelectionVector selection;
    RowGroup *group=nullptr;
    bool split=false;
    idx_t split_groups=0, regular_groups=0, crossed=0;
};
