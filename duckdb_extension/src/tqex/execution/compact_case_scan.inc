// SPDX-License-Identifier: Apache-2.0
// NativeStringCaseSpec is produced only for CASE WHEN a=0 AND b=0 THEN s ELSE '' END.
bool CompactCaseAdmitted(const NativePlan &p, const TqexExecutionSourceState &s, CompactKeyLayout &layout) {
    if (!p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 || !p.scan || !p.scan->bind_data ||
        p.scan->function.name != "seq_scan" || !p.scan->projection_ids.empty() || !s.scan_global_state ||
        s.resident_cache_hit || s.resident_cache_build ||
        !p.filter_clauses.empty() || p.filter_program || p.fused_expression_program || !p.string_filters.empty() ||
        !p.string_transforms.empty() || p.grouped_filtered_topn || !p.grouped_affine_outputs.empty() ||
        !p.grouped_literal_outputs.empty() || p.grouped_having_count_greater_than >= 0 ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED || p.grouped_keys.size() < 4 ||
        p.grouped_keys.size() > tqex_compact_case::max_integers+2 || p.varchar_dictionary_requests.size() != 2 ||
        p.grouped_aggregates.size() != 1 || p.grouped_aggregates[0].backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        p.grouped_order_sources != vector<idx_t>({p.grouped_keys.size()}) || p.grouped_order_descending.size() != 1 ||
        !p.grouped_order_descending[0] || p.grouped_limit < 1 || p.grouped_limit > 1024 || p.grouped_offset < 0 ||
        p.grouped_offset > 1024 || p.expression_outputs.size() != 1 ||
        p.expression_output_indices != vector<idx_t>({p.string_case->condition_output_index})) return false;
    const auto &scan = *p.scan;
    auto &bind = scan.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.GetStorage().GetTotalRows() > (1u<<27)) return false;
    if (s.varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::OFF &&
        (s.varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::AUTO ||
         s.varchar_dictionary_hit_mode || !ScanFiltersPushed(p) ||
         !bind.table.ParentCatalog().GetAttached().IsReadOnly())) return false;
    for (auto src : p.grouped_output_sources) if (src > p.grouped_keys.size()) return false;
    const auto &cs = *p.string_case;
    idx_t direct = DConstants::INVALID_INDEX;
    for (idx_t i = 0; i < p.grouped_keys.size(); ++i) {
        const auto &key = p.grouped_keys[i];
        const auto slot = key.runtime_source_index;
        if (slot == cs.output_index) {
            if (layout.case_key != DConstants::INVALID_INDEX || key.logical_type != LogicalType::VARCHAR ||
                key.dictionary_kind != NativeGroupedKeySpec::DictionaryKind::STRING_CASE) return false;
            layout.case_key = i;
            continue;
        }
        if (slot >= scan.output_types.size() || scan.output_types[slot] != key.logical_type) return false;
        if (key.logical_type == LogicalType::VARCHAR) {
            if (direct != DConstants::INVALID_INDEX || key.dictionary_kind != NativeGroupedKeySpec::DictionaryKind::DIRECT) return false;
            direct = slot;
            layout.text = i;
        } else {
            const auto t = key.logical_type.id();
            if (t != LogicalTypeId::TINYINT && t != LogicalTypeId::SMALLINT && t != LogicalTypeId::INTEGER && t != LogicalTypeId::BIGINT) return false;
            layout.numbers.push_back(i);
        }
    }
    if (direct == DConstants::INVALID_INDEX || direct == cs.referer_input_index || layout.case_key == DConstants::INVALID_INDEX ||
        layout.numbers.size()+2 != p.grouped_keys.size() || cs.adv_engine_input_index == cs.search_engine_input_index) return false;
    const idx_t predicates[] = {cs.search_engine_input_index, cs.adv_engine_input_index};
    for (idx_t i=0; i<2; ++i) {
        auto it = std::find_if(layout.numbers.begin()+i, layout.numbers.end(), [&](idx_t k) {
            return p.grouped_keys[k].runtime_source_index == predicates[i]; });
        if (it == layout.numbers.end()) return false;
        std::iter_swap(layout.numbers.begin()+i, it);
    }
    bool found_direct=false, found_source=false;
    for (idx_t i=0; i<2; ++i) {
        const auto &r=p.varchar_dictionary_requests[i];
        if (r.scan_kind != NativeVarcharDictionaryScanKind::PRIMARY_SCAN || !r.bound_collation.empty() ||
            r.output_source >= scan.column_ids.size() || r.output_source >= scan.output_types.size() ||
            scan.output_types[r.output_source] != LogicalType::VARCHAR || scan.column_ids[r.output_source] != r.physical_column ||
            r.rowid_source >= scan.column_ids.size() || r.rowid_source >= scan.output_types.size() ||
            !scan.column_ids[r.rowid_source].IsRowIdColumn() || scan.output_types[r.rowid_source] != LogicalType::BIGINT) return false;
        if (r.output_source == direct && r.grouped_dictionary_key) { layout.text_request=i; found_direct=true; }
        else if (r.output_source == cs.referer_input_index) found_source=true;
    }
    return found_direct && found_source;
}

void AppendCompactCase(const NativePlan &p, const CompactKeyLayout &layout, DataChunk &chunk,
                       const UnifiedVectorFormat &direct, std::vector<uint8_t> &bytes,
                       std::vector<uint32_t> &ends, uint32_t *codes) {
    using namespace tqex_compact_case;
    UnifiedVectorFormat ints[max_integers], source;
    const auto k = layout.numbers.size();
    for (idx_t i=0; i<k; ++i) chunk.data[p.grouped_keys[layout.numbers[i]].runtime_source_index].ToUnifiedFormat(chunk.size(), ints[i]);
    chunk.data[p.string_case->referer_input_index].ToUnifiedFormat(chunk.size(), source);
    for (idx_t r=0; r<chunk.size(); ++r) {
        auto a=direct.sel->get_index(r), b=source.sel->get_index(r);
        bool av=direct.validity.RowIsValid(a), bv=source.validity.RowIsValid(b);
        const auto *d=reinterpret_cast<const string_t *>(direct.data), *s=reinterpret_cast<const string_t *>(source.data);
        const size_t dn=av ? d[a].GetSize() : 0, sn=bv ? s[b].GetSize() : 0;
        const auto begin=bytes.size(), stop=begin+prefix(k)+dn+sn;
        if (dn > (64u<<20) || sn > (64u<<20) || stop > (80u<<20)) throw CompactScanLimit{};
        bytes.resize(stop);
        auto *key=bytes.data()+begin;
        key[4]=static_cast<uint8_t>(k);
        uint16_t flags=(unsigned(av)<<k) | (unsigned(bv)<<(k+1));
        for (idx_t i=0; i<k; ++i) {
            auto &f=ints[i]; const auto j=f.sel->get_index(r);
            int64_t v=0;
            if (f.validity.RowIsValid(j)) {
                flags |= 1u<<i;
                switch (p.grouped_keys[layout.numbers[i]].logical_type.id()) {
                case LogicalTypeId::TINYINT: v=reinterpret_cast<const int8_t *>(f.data)[j]; break;
                case LogicalTypeId::SMALLINT: v=reinterpret_cast<const int16_t *>(f.data)[j]; break;
                case LogicalTypeId::INTEGER: v=reinterpret_cast<const int32_t *>(f.data)[j]; break;
                default: v=reinterpret_cast<const int64_t *>(f.data)[j]; break;
                }
            }
            put<int64_t>(key+header+8*i,v);
        }
        put<uint16_t>(key+5,flags); put<uint32_t>(key+7,dn);
        if (dn) std::memcpy(key+prefix(k),d[a].GetData(),dn);
        if (sn) std::memcpy(key+prefix(k)+dn,s[b].GetData(),sn);
        codes[r]=ends.size()-1; ends.push_back(stop);
    }
}

vector<Value> DecodeCompactCase(const NativePlan &p, const CompactKeyLayout &layout, const uint8_t *ptr, unsigned size) {
    using namespace tqex_compact_case;
    const auto k=layout.numbers.size();
    if (!ptr || !valid_layout(ptr,size) || ptr[4]!=k || read<uint32_t>(ptr)!=size)
        throw InternalException("invalid compact CASE winner");
    vector<Value> row(p.grouped_keys.size());
    const auto flags=read<uint16_t>(ptr+5);
    for (idx_t i=0; i<k; ++i) {
        auto pos=layout.numbers[i]; const auto &t=p.grouped_keys[pos].logical_type;
        row[pos]=(flags & (1u<<i)) ? Value::BIGINT(read<int64_t>(ptr+header+i*8)).DefaultCastAs(t) : Value(t);
    }
    const auto dn=read<uint32_t>(ptr+7); const char *text=reinterpret_cast<const char *>(ptr+prefix(k));
    row[layout.text]= flags & (1u<<k) ? Value(std::string(text,dn)) : Value(LogicalType::VARCHAR);
    row[layout.case_key]= flags & (2u<<k) ? Value(std::string(text+dn,size-prefix(k)-dn)) : Value(LogicalType::VARCHAR);
    return row;
}
