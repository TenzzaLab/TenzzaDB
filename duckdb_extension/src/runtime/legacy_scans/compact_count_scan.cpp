// SPDX-License-Identifier: Apache-2.0
// Standalone compact count & compact CASE scan TU (strict -std=c++11).
#include "runtime/exec_shared_types.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/legacy_scans/packed_nonempty.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"
#include "tqex_compact_case_key.hpp"

#include "duckdb/common/bitpacking.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/column_data.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <thread>
#include <utility>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130
#define TQEX_INSTANTIATE_FIXED_SEG_READER(T)                                                     \
    template bool ReadPersistentFixedSegment<T>(ColumnSegment *, uint64_t,                       \
                                                const BaseStatistics *, ColumnScanState &,       \
                                                SegmentPinOwner &,                               \
                                                tqex_gpu_store::TqexFixedCompSegInput &);        \
    template bool ReadPersistentFixedRowGroupSegments<T>(RowGroup *, idx_t, ColumnScanState &,   \
                                                         uint64_t, FixedCompSegmentBatch &);     \
    template bool ReadPersistentFixedColumnSegments<T>(ClientContext &, DuckTableEntry &,        \
                                                       StorageIndex, FixedCompSegmentBatch &)

TQEX_INSTANTIATE_FIXED_SEG_READER(int8_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(int16_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(int32_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(int64_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint8_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint16_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint32_t);
TQEX_INSTANTIATE_FIXED_SEG_READER(uint64_t);
#undef TQEX_INSTANTIATE_FIXED_SEG_READER
#endif // TQEX_PACKED_VARCHAR_130

uintptr_t TqexSegmentReaderPrunerCompileCheck() {
    uintptr_t acc = 0u;
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::EvalPredOnStats);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::EvalTableFilterOnStats);
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(RowGroupCollection &, const std::vector<RgFilterPred> &,
                             RowGroupPruneResult &)>(&RowGroupPruner::PruneRowGroups));
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(ClientContext &, DuckTableEntry &, const std::vector<RgFilterPred> &,
                             RowGroupCollectionView &, RowGroupPruneResult &)>(
            &RowGroupPruner::PruneRowGroups));
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(RowGroupCollection &, const TableFilterSet *,
                             const vector<StorageIndex> &, const vector<LogicalType> &,
                             RowGroupPruneResult &)>(
            &RowGroupPruner::PruneRowGroupsFromTableFilters));
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::OrderRowGroupsForTopK);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::CanTerminateTopKBeforeRowGroup);
    acc ^= reinterpret_cast<uintptr_t>(&RowGroupPruner::ComputeTableZoneMapSummary);
#ifdef TQEX_PACKED_VARCHAR_130
    acc ^= reinterpret_cast<uintptr_t>(&ReadValiditySegmentView);
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(RowGroup *, idx_t, const LogicalType &, ColumnScanState &, uint64_t,
                             FixedCompSegmentBatch &)>(&ReadPersistentFixedRowGroupSegments));
    acc ^= reinterpret_cast<uintptr_t>(
        static_cast<bool (*)(ClientContext &, DuckTableEntry &, StorageIndex, const LogicalType &,
                             FixedCompSegmentBatch &)>(&ReadPersistentFixedColumnSegments));
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentFixedRowGroupByIdx);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharSegment);
    acc ^= reinterpret_cast<uintptr_t>(&MaterializeUncompressedOverflowVarcharSegmentFlat);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharRowGroupSegments);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharColumnSegments);
    acc ^= reinterpret_cast<uintptr_t>(&ReadPersistentVarcharRowGroupByIdx);
#endif
    return acc;
}

namespace {

// NativeStringCaseSpec is produced only for CASE WHEN a=0 AND b=0 THEN s ELSE '' END.
bool CompactCaseAdmitted(const NativePlan &p, const TqexExecutionSourceStateShared &s,
                         CompactKeyLayout &layout) {
    if (!p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 || !p.scan ||
        !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        !p.scan->projection_ids.empty() || !s.scan_global_state || s.resident_cache_hit ||
        s.resident_cache_build || !p.filter_clauses.empty() || p.filter_program ||
        p.fused_expression_program || !p.string_filters.empty() || !p.string_transforms.empty() ||
        p.grouped_filtered_topn || !p.grouped_affine_outputs.empty() ||
        !p.grouped_literal_outputs.empty() || p.grouped_having_count_greater_than >= 0 ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED || p.grouped_keys.size() < 4 ||
        p.grouped_keys.size() > tqex_compact_case::max_integers + 2 ||
        p.varchar_dictionary_requests.size() != 2 || p.grouped_aggregates.size() != 1 ||
        p.grouped_aggregates[0].backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        p.grouped_order_sources != vector<idx_t>({p.grouped_keys.size()}) ||
        p.grouped_order_descending.size() != 1 || !p.grouped_order_descending[0] ||
        p.grouped_limit < 1 || p.grouped_limit > 1024 || p.grouped_offset < 0 ||
        p.grouped_offset > 1024 || p.expression_outputs.size() != 1 ||
        p.expression_output_indices != vector<idx_t>({p.string_case->condition_output_index}))
        return false;
    const auto &scan = *p.scan;
    auto &bind = scan.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || TqexGetTableTotalRows(bind.table) > (1u << 27))
        return false;
    if (s.varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::OFF &&
        (s.varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::AUTO ||
         s.varchar_dictionary_hit_mode || !ScanFiltersPushed(p) ||
         !bind.table.ParentCatalog().GetAttached().IsReadOnly()))
        return false;
    for (auto src : p.grouped_output_sources)
        if (src > p.grouped_keys.size())
            return false;
    const auto &cs = *p.string_case;
    idx_t direct = DConstants::INVALID_INDEX;
    for (idx_t i = 0; i < p.grouped_keys.size(); ++i) {
        const auto &key = p.grouped_keys[i];
        const auto slot = key.runtime_source_index;
        if (slot == cs.output_index) {
            if (layout.case_key != DConstants::INVALID_INDEX ||
                key.logical_type != LogicalType::VARCHAR ||
                key.dictionary_kind != NativeGroupedKeySpec::DictionaryKind::STRING_CASE)
                return false;
            layout.case_key = i;
            continue;
        }
        if (slot >= scan.output_types.size() || scan.output_types[slot] != key.logical_type)
            return false;
        if (key.logical_type == LogicalType::VARCHAR) {
            if (direct != DConstants::INVALID_INDEX ||
                key.dictionary_kind != NativeGroupedKeySpec::DictionaryKind::DIRECT)
                return false;
            direct = slot;
            layout.text = i;
        } else {
            const auto t = key.logical_type.id();
            if (t != LogicalTypeId::TINYINT && t != LogicalTypeId::SMALLINT &&
                t != LogicalTypeId::INTEGER && t != LogicalTypeId::BIGINT)
                return false;
            layout.numbers.push_back(i);
        }
    }
    if (direct == DConstants::INVALID_INDEX || direct == cs.source_input_index ||
        layout.case_key == DConstants::INVALID_INDEX ||
        layout.numbers.size() + 2 != p.grouped_keys.size() ||
        cs.cond_right_input_index == cs.cond_left_input_index)
        return false;
    const idx_t predicates[] = {cs.cond_left_input_index, cs.cond_right_input_index};
    for (idx_t i = 0; i < 2; ++i) {
        auto it = std::find_if(layout.numbers.begin() + i, layout.numbers.end(), [&](idx_t k) {
            return p.grouped_keys[k].runtime_source_index == predicates[i];
        });
        if (it == layout.numbers.end())
            return false;
        std::iter_swap(layout.numbers.begin() + i, it);
    }
    bool found_direct = false, found_source = false;
    for (idx_t i = 0; i < 2; ++i) {
        const auto &r = p.varchar_dictionary_requests[i];
        if (r.scan_kind != NativeVarcharDictionaryScanKind::PRIMARY_SCAN ||
            !r.bound_collation.empty() || r.output_source >= scan.column_ids.size() ||
            r.output_source >= scan.output_types.size() ||
            scan.output_types[r.output_source] != LogicalType::VARCHAR ||
            scan.column_ids[r.output_source] != r.physical_column ||
            r.rowid_source >= scan.column_ids.size() ||
            r.rowid_source >= scan.output_types.size() ||
            !scan.column_ids[r.rowid_source].IsRowIdColumn() ||
            scan.output_types[r.rowid_source] != LogicalType::BIGINT)
            return false;
        if (r.output_source == direct && r.grouped_dictionary_key) {
            layout.text_request = i;
            found_direct = true;
        } else if (r.output_source == cs.source_input_index) {
            found_source = true;
        }
    }
    return found_direct && found_source;
}

void AppendCompactCase(const NativePlan &p, const CompactKeyLayout &layout, DataChunk &chunk,
                       const UnifiedVectorFormat &direct, std::vector<uint8_t> &bytes,
                       std::vector<uint32_t> &ends, uint32_t *codes) {
    using namespace tqex_compact_case;
    UnifiedVectorFormat ints[max_integers], source;
    const auto k = layout.numbers.size();
    for (idx_t i = 0; i < k; ++i)
        chunk.data[p.grouped_keys[layout.numbers[i]].runtime_source_index].ToUnifiedFormat(
            chunk.size(), ints[i]);
    chunk.data[p.string_case->source_input_index].ToUnifiedFormat(chunk.size(), source);
    for (idx_t r = 0; r < chunk.size(); ++r) {
        auto a = direct.sel->get_index(r), b = source.sel->get_index(r);
        bool av = direct.validity.RowIsValid(a), bv = source.validity.RowIsValid(b);
        const auto *d = reinterpret_cast<const string_t *>(direct.data);
        const auto *s = reinterpret_cast<const string_t *>(source.data);
        const size_t dn = av ? d[a].GetSize() : 0, sn = bv ? s[b].GetSize() : 0;
        const auto begin = bytes.size(), stop = begin + prefix(k) + dn + sn;
        if (dn > (64u << 20) || sn > (64u << 20) || stop > (80u << 20))
            throw CompactScanLimit{};
        bytes.resize(stop);
        auto *key = bytes.data() + begin;
        key[4] = static_cast<uint8_t>(k);
        uint16_t flags = (unsigned(av) << k) | (unsigned(bv) << (k + 1));
        for (idx_t i = 0; i < k; ++i) {
            auto &f = ints[i];
            const auto j = f.sel->get_index(r);
            int64_t v = 0;
            if (f.validity.RowIsValid(j)) {
                flags |= 1u << i;
                switch (p.grouped_keys[layout.numbers[i]].logical_type.id()) {
                case LogicalTypeId::TINYINT:
                    v = reinterpret_cast<const int8_t *>(f.data)[j];
                    break;
                case LogicalTypeId::SMALLINT:
                    v = reinterpret_cast<const int16_t *>(f.data)[j];
                    break;
                case LogicalTypeId::INTEGER:
                    v = reinterpret_cast<const int32_t *>(f.data)[j];
                    break;
                default:
                    v = reinterpret_cast<const int64_t *>(f.data)[j];
                    break;
                }
            }
            put<int64_t>(key + header + 8 * i, v);
        }
        put<uint16_t>(key + 5, flags);
        put<uint32_t>(key + 7, dn);
        if (dn)
            std::memcpy(key + prefix(k), d[a].GetData(), dn);
        if (sn)
            std::memcpy(key + prefix(k) + dn, s[b].GetData(), sn);
        codes[r] = ends.size() - 1;
        ends.push_back(stop);
    }
}

vector<Value> DecodeCompactCase(const NativePlan &p, const CompactKeyLayout &layout,
                                const uint8_t *ptr, unsigned size) {
    using namespace tqex_compact_case;
    const auto k = layout.numbers.size();
    if (!ptr || !valid_layout(ptr, size) || ptr[4] != k || read<uint32_t>(ptr) != size)
        throw InternalException("invalid compact CASE winner");
    vector<Value> row(p.grouped_keys.size());
    const auto flags = read<uint16_t>(ptr + 5);
    for (idx_t i = 0; i < k; ++i) {
        auto pos = layout.numbers[i];
        const auto &t = p.grouped_keys[pos].logical_type;
        row[pos] = (flags & (1u << i)) ? Value::BIGINT(read<int64_t>(ptr + header + i * 8))
                                             .DefaultCastAs(t)
                                       : Value(t);
    }
    const auto dn = read<uint32_t>(ptr + 7);
    const char *text = reinterpret_cast<const char *>(ptr + prefix(k));
    row[layout.text] = (flags & (1u << k)) ? Value(std::string(text, dn))
                                           : Value(LogicalType::VARCHAR);
    row[layout.case_key] = (flags & (2u << k))
                               ? Value(std::string(text + dn, size - prefix(k) - dn))
                               : Value(LogicalType::VARCHAR);
    return row;
}

// A storage hint is not proof of a predicate. Accept only a direct comparison
// copied to the scan on exactly the same slot with the same literal bytes.
bool CompactScanOwnsFilter(const NativePlan &p, bool distinct) {
    if (!ScanFiltersPushed(p))
        return p.string_filters.empty();
    const auto &filters = p.scan->table_filters->filters;
    if (p.string_filters.empty()) {
        // The scan already enforces every predicate. Preserve empty and NULL
        // grouping keys as well as ordinary strings in the compact counter.
        return !distinct && p.grouped_keys.size() == 1 && filters.size() >= 3 &&
               !p.filter_program && !p.fused_expression_program;
    }
    if (p.string_filters.size() != 1 || p.filter_program || (distinct && filters.size() != 1) ||
        (!distinct && p.grouped_keys.size() > 2))
        return false;
    const auto &spec = p.string_filters[0];
    const auto entry = filters.find(spec.input_index);
    if (entry == filters.end() || entry->second->filter_type != TableFilterType::CONSTANT_COMPARISON ||
        spec.negate ||
        (spec.kind != TQEX_STRING_PREDICATE_EQ && spec.kind != TQEX_STRING_PREDICATE_NE))
        return false;
    const auto &cmp = entry->second->Cast<ConstantFilter>();
    if (cmp.comparison_type != (spec.kind == TQEX_STRING_PREDICATE_EQ
                                    ? ExpressionType::COMPARE_EQUAL
                                    : ExpressionType::COMPARE_NOTEQUAL) ||
        cmp.constant.IsNull() || cmp.constant.type() != LogicalType::VARCHAR)
        return false;
    const auto value = cmp.constant.GetValue<string>();
    return value.size() == spec.literal.size() &&
           (value.empty() || std::memcmp(value.data(), spec.literal.data(), value.size()) == 0);
}

bool GetCompactCountLayout(const NativePlan &p, CompactKeyLayout &layout) {
    const bool distinct = p.grouped_aggregates.size() == 1 &&
                          p.grouped_aggregates.front().backend_spec.kind ==
                              TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT;
    // Limit the warm path and the alternative text hash to a single
    // COUNT(*) key filtered by multiple storage columns. A raw string key is
    // also eligible when all predicates belong to other scan columns.
    layout.filtered_text =
        !distinct && p.grouped_keys.size() == 1 && p.grouped_aggregates.size() == 1 &&
        p.grouped_aggregates[0].backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
        p.scan && ScanFiltersPushed(p) && p.scan->table_filters->filters.size() >= 3 &&
        (p.string_filters.empty() ||
         (p.string_filters.size() == 1 && p.string_filters[0].literal.empty() &&
          p.string_filters[0].kind == TQEX_STRING_PREDICATE_NE)) &&
        p.scan->bind_data && p.scan->function.name == "seq_scan" &&
        p.scan->bind_data->Cast<TableScanBindData>().table.ParentCatalog().GetAttached().IsReadOnly();
    if (!p.aggregate_backend || p.aggregate_backend.Metadata()->DeviceIndex() != 0 || !p.scan ||
        !p.scan->bind_data || p.scan->function.name != "seq_scan" ||
        p.varchar_dictionary_requests.size() != 1 || !p.filter_clauses.empty() ||
        !CompactScanOwnsFilter(p, distinct) || !p.string_transforms.empty() || p.string_case ||
        p.grouped_filtered_topn || !p.grouped_affine_outputs.empty() || p.grouped_keys.size() > 3 ||
        p.grouped_having_count_greater_than >= 0 ||
        p.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        (p.grouped_keys.size() != 3 && !p.expression_input_indices.empty()))
        return false;
    const auto &req = p.varchar_dictionary_requests[0];
    if (distinct) {
        const auto &agg = p.grouped_aggregates.front();
        if (!ScanFiltersPushed(p) || p.string_filters[0].input_index != req.output_source ||
            p.grouped_keys.size() > 2 || p.grouped_unordered_limit ||
            !p.expression_outputs.empty() ||
            agg.runtime_input_index >= p.scan->output_types.size() ||
            agg.input_type != LogicalType::BIGINT ||
            p.scan->output_types[agg.runtime_input_index] != LogicalType::BIGINT ||
            agg.result_type != LogicalType::BIGINT)
            return false;
        layout.distinct_slot = agg.runtime_input_index;
    }
    const auto pair = p.grouped_keys.size() >= 2;
    if (p.grouped_keys.size() == 3) {
        NativePreparedMultiCountWindowShape shape;
        if (!TryGetPreparedMultiCountWindowShape(p, shape, false) || !shape.has_key_transforms)
            return false;
        for (idx_t i = 0; i < 3; ++i) {
            if (shape.key_transforms[i] ==
                TQEX_PREPARED_MULTI_COUNT_KEY_EXTRACT_MINUTE_TIMESTAMP) {
                if (layout.minute != DConstants::INVALID_INDEX)
                    return false;
                layout.minute = i;
                layout.timestamp_slot = shape.spec.window.keys[i].slot;
            }
        }
        if (layout.minute == DConstants::INVALID_INDEX)
            return false;
    }
    if (pair) {
        for (idx_t i = 0; i < p.grouped_keys.size(); ++i) {
            if (i == layout.minute)
                continue;
            if (p.grouped_keys[i].runtime_source_index == req.output_source)
                layout.text = i;
            else
                layout.number = i;
        }
        if (layout.number == DConstants::INVALID_INDEX || layout.text == layout.number)
            return false;
        const auto &number = p.grouped_keys[layout.number];
        if (p.grouped_keys[layout.text].logical_type != LogicalType::VARCHAR ||
            (number.logical_type != LogicalType::BIGINT &&
             number.logical_type != LogicalType::SMALLINT &&
             number.logical_type != LogicalType::INTEGER &&
             number.logical_type != LogicalType::TINYINT) ||
            number.runtime_source_index >= p.scan->output_types.size() ||
            p.scan->output_types[number.runtime_source_index] != number.logical_type ||
            number.runtime_source_index == req.rowid_source ||
            (p.grouped_keys.size() == 2 && !p.expression_outputs.empty()) ||
            !p.grouped_literal_outputs.empty())
            return false;
    }
    const auto text_key = layout.text;
    const auto &type =
        p.grouped_keys.empty() ? p.grouped_group_key_type : p.grouped_keys[text_key].logical_type;
    auto &bind = p.scan->bind_data->Cast<TableScanBindData>();
    const auto offset = GroupedAggregateSourceOffset(p);
    const auto source = p.grouped_keys.empty() ? p.grouped_group_key_input_index
                                               : p.grouped_keys[text_key].runtime_source_index;
    if (source != req.output_source || req.output_source >= p.scan->column_ids.size() ||
        req.rowid_source >= p.scan->column_ids.size() ||
        p.scan->column_ids[req.output_source] != req.physical_column ||
        !p.scan->column_ids[req.rowid_source].IsRowIdColumn() || !p.scan->projection_ids.empty() ||
        !req.grouped_dictionary_key)
        return false;
    for (auto source_id : p.grouped_output_sources)
        if (source_id > offset)
            return false;
    return bind.table.IsDuckTable() && TqexGetTableTotalRows(bind.table) <= (1U << 27) &&
           req.scan_kind == NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
           req.bound_collation.empty() && req.rowid_source < p.scan->output_types.size() &&
           req.output_source < p.scan->output_types.size() &&
           p.scan->output_types[req.rowid_source].id() == LogicalTypeId::BIGINT &&
           p.scan->output_types[req.output_source].id() == LogicalTypeId::VARCHAR &&
           type.id() == LogicalTypeId::VARCHAR && p.grouped_aggregates.size() == 1 &&
           (distinct ||
            p.grouped_aggregates[0].backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) &&
           ((p.grouped_order_sources.size() == 1 && p.grouped_order_sources[0] == offset &&
             p.grouped_order_descending.size() == 1 && p.grouped_order_descending[0]) ||
            (pair && p.grouped_unordered_limit && p.grouped_order_sources.empty())) &&
           p.grouped_limit > 0 && p.grouped_limit <= 1024 && p.grouped_offset >= 0 &&
           p.grouped_offset <= 1024;
}

struct CCPayload {
    std::vector<uint8_t> bytes;
    std::vector<uint32_t> ends{0}, codes;
    std::vector<int64_t> ids;
};

struct CCDistinctRow {
    const string_t *text;
    int64_t value, number, rowid;
    uint8_t flags;
};

constexpr idx_t COMPACT_DISTINCT_PROBE_ROWS = 256;

template <bool Probe>
idx_t AppendCompactDistinctRows(const NativePlan &plan, const CompactKeyLayout &layout,
                                DataChunk &chunk, const UnifiedVectorFormat &texts,
                                const UnifiedVectorFormat &positions, CCPayload &packet,
                                vector<CCDistinctRow> &kept) {
    const auto n = Probe ? std::min(COMPACT_DISTINCT_PROBE_ROWS, chunk.size()) : chunk.size();
    const bool pair = layout.number != DConstants::INVALID_INDEX;
    const idx_t header = pair ? 18 : 9;
    UnifiedVectorFormat values, keys;
    chunk.data[layout.distinct_slot].ToUnifiedFormat(chunk.size(), values);
    const auto key_type =
        pair ? plan.grouped_keys[layout.number].logical_type.id() : LogicalTypeId::INVALID;
    if (pair)
        chunk.data[plan.grouped_keys[layout.number].runtime_source_index].ToUnifiedFormat(
            chunk.size(), keys);
    const auto *raw_text = UnifiedVectorFormat::GetData<string_t>(texts);
    const auto *raw_value = UnifiedVectorFormat::GetData<int64_t>(values);
    const auto *raw_pos = UnifiedVectorFormat::GetData<int64_t>(positions);
    kept.clear();
    auto total = packet.bytes.size();
    for (idx_t r = 0; r < n; ++r) {
        const auto t = texts.sel->get_index(r), v = values.sel->get_index(r),
                   p = positions.sel->get_index(r);
        if (!texts.validity.RowIsValid(t))
            throw CompactScanLimit{};
        if (!positions.validity.RowIsValid(p) || raw_pos[p] < 0)
            throw ExecutorException("invalid compact row position");
        const bool vv = values.validity.RowIsValid(v);
        const auto value = vv ? raw_value[v] : 0;
        bool kv = false;
        int64_t number = 0;
        if (pair) {
            const auto k = keys.sel->get_index(r);
            kv = keys.validity.RowIsValid(k);
            if (kv)
                switch (key_type) {
                case LogicalTypeId::TINYINT:
                    number = UnifiedVectorFormat::GetData<int8_t>(keys)[k];
                    break;
                case LogicalTypeId::SMALLINT:
                    number = UnifiedVectorFormat::GetData<int16_t>(keys)[k];
                    break;
                case LogicalTypeId::INTEGER:
                    number = UnifiedVectorFormat::GetData<int32_t>(keys)[k];
                    break;
                default:
                    number = UnifiedVectorFormat::GetData<int64_t>(keys)[k];
                    break;
                }
        }
        const uint8_t flags = unsigned(vv) | (unsigned(kv) << 1);
        const auto *text = raw_text + t;
        if (!kept.empty()) {
            auto &previous = kept.back();
            if (flags == previous.flags && value == previous.value && number == previous.number &&
                (text == previous.text || *text == *previous.text)) {
                previous.rowid = std::min(previous.rowid, raw_pos[p]);
                continue;
            }
        }
        kept.push_back({text, value, number, raw_pos[p], flags});
        total += header + text->GetSize();
    }
    if (Probe)
        return n - kept.size();
    if (total > (80u << 20))
        throw CompactScanLimit{};
    auto off = packet.bytes.size();
    const auto entry = packet.ends.size() - 1;
    const auto first = packet.codes.size();
    const auto count = kept.size();
    packet.bytes.resize(total);
    packet.ends.resize(entry + count + 1);
    packet.codes.resize(first + count);
    packet.ids.resize(first + count);
    for (size_t i = 0; i < count; ++i) {
        const auto &row = kept.data()[i];
        packet.codes[first + i] = entry + i;
        packet.ids[first + i] = row.rowid;
        auto *dest = packet.bytes.data() + off;
        dest[0] = row.flags & 1;
        std::memcpy(dest + 1, &row.value, 8);
        if (pair) {
            dest[9] = 1 | (row.flags & 2);
            std::memcpy(dest + 10, &row.number, 8);
        }
        const auto size = row.text->GetSize();
        if (size)
            std::memcpy(dest + header, row.text->GetData(), size);
        off += header + size;
        packet.ends[entry + i + 1] = off;
    }
    return n - kept.size();
}

bool TryRunCompactCount(ExecutionContext &ctx, const NativePlan &p, DataChunk &output,
                        const CompactKeyLayout &layout, bool *bounded_attempt) {
    const auto &scan = *p.scan;
    const auto bound = TqexGetTableTotalRows(ctx.client, scan.bind_data->Cast<TableScanBindData>().table);
    if (bound > (1u << 27))
        return false;
    const bool minute = layout.minute != DConstants::INVALID_INDEX;
    const bool conditional = layout.case_key != DConstants::INVALID_INDEX;
    const bool distinct = layout.distinct_slot != DConstants::INVALID_INDEX;
    const auto &req = p.varchar_dictionary_requests[layout.text_request];
    const bool pair = layout.number != DConstants::INVALID_INDEX;
    unique_ptr<TableFilterSet> frozen_filters;
    using FrozenPair = std::pair<Value, Value>;
    vector<FrozenPair> frozen;
    // Leave the ordinary native cursor untouched, even if the fast scan exhausts
    // its budget after claiming row groups. Both cursors share one snapshot.
    const bool need_seed = bounded_attempt && pair && !minute && !distinct && !conditional &&
                           p.grouped_unordered_limit && p.grouped_offset == 0 &&
                           p.grouped_limit <= 16 && !ScanFiltersPushed(p);
    auto runtime = CreateNativeScanRuntimeState(ctx, scan, nullptr, need_seed);
    if (!runtime.global_state || !scan.function.init_local || (need_seed && !runtime.local_state))
        return false;
    const auto number_slot =
        pair ? p.grouped_keys[layout.number].runtime_source_index : DConstants::INVALID_INDEX;
    if (need_seed) {
        // Unordered LIMIT accepts any K different groups. Seed from one
        // vector, then count those keys over the entire same snapshot.
        DataChunk first;
        first.Initialize(ctx.client, scan.output_types);
        TableFunctionInput in(scan.bind_data.get(), runtime.local_state.get(),
                              runtime.global_state.get());
        scan.function.function(ctx.client, in, first);
        for (idx_t r = 0; r < first.size() && frozen.size() < NumericCast<idx_t>(p.grouped_limit);
             ++r) {
            const auto number = first.GetValue(number_slot, r);
            const auto text = first.GetValue(req.output_source, r);
            if (std::none_of(frozen.begin(), frozen.end(), [&](const FrozenPair &key) {
                    return Value::NotDistinctFrom(key.first, number) &&
                           Value::NotDistinctFrom(key.second, text);
                }))
                frozen.emplace_back(number, text);
        }
        if (frozen.size() == NumericCast<idx_t>(p.grouped_limit)) {
            vector<Value> numbers;
            auto numeric_filter = make_uniq<ConjunctionOrFilter>();
            for (const auto &key : frozen) {
                const auto &number = key.first;
                if (std::any_of(numbers.begin(), numbers.end(), [&](const Value &v) {
                        return Value::NotDistinctFrom(v, number);
                    }))
                    continue;
                numbers.push_back(number);
                if (number.IsNull())
                    numeric_filter->child_filters.push_back(make_uniq<IsNullFilter>());
                else
                    numeric_filter->child_filters.push_back(
                        make_uniq<ConstantFilter>(ExpressionType::COMPARE_EQUAL, number));
            }
            frozen_filters = make_uniq<TableFilterSet>();
            frozen_filters->filters.emplace(number_slot, std::move(numeric_filter));
            *bounded_attempt = true;
        } else {
            frozen.clear();
        }
        runtime.local_state.reset();
        runtime = CreateNativeScanRuntimeState(ctx, scan, frozen_filters.get(), false);
    }
    auto global = runtime.global_state.get();
    if (!global)
        return false;
    auto *scan_filters = frozen_filters ? frozen_filters.get() : scan.table_filters.get();
    // Reuse the streaming GPU counter. This experiment admits a bounded
    // number of matching rows; dense input retries the ordinary native plan.
    // Predicates on other storage columns can leave a small fraction of
    // the base table. Bound the speculative counter by matching rows, not by
    // physical row IDs. Exceeding this cap leaves the ordinary cursor intact.
    const bool multi_filter =
        !distinct && ScanFiltersPushed(p) && scan.table_filters->filters.size() > 1;
    // A selective offset window with only fixed-width predicates can stage
    // bounded text packets and size the GPU table from actual survivors.
    const bool stage_filtered = bounded_attempt && layout.filtered_text && multi_filter && !pair &&
                                !minute && !conditional && p.grouped_offset > 0 &&
                                p.string_filters.empty();
    if (stage_filtered)
        *bounded_attempt = true;
    constexpr idx_t staged_rows = 1u << 17;
    constexpr uint64_t staged_bytes = 16u << 20;
    auto counter_bound = bound;
    if (stage_filtered) {
        counter_bound = std::min<idx_t>(bound, staged_rows);
    } else if (frozen_filters) {
        counter_bound = std::min<idx_t>(bound, 1u << 18);
    } else if (multi_filter) {
        counter_bound = std::min<idx_t>(bound, 1u << 20);
    }
    const auto *available =
        layout.filtered_text ? p.aggregate_backend.Metadata()->CompactTextCountAPI() : nullptr;
    if (!available) {
        if (layout.require_fast_text)
            return false;
        available = p.aggregate_backend.Metadata()->CompactCountAPI(
            counter_bound > (1u << 24), minute, conditional, distinct);
    }
    if (!available)
        return false;
    const auto &api = *available;
    unsigned workers = std::min<idx_t>(
        std::min<idx_t>(8, TaskScheduler::GetScheduler(ctx.client).NumberOfThreads()),
        std::max<idx_t>(1, global->MaxThreads()));
    struct Scope {
        void *session = nullptr;
        const tqex_compact_count_api *api = nullptr;
        ~Scope() {
            if (session)
                api->destroy(session);
        }
    } gpu;
    char msg[256]{};
    gpu.api = &api;
    auto budget = std::min(TqexResidentExecutionHeadroomBytes(), TqexResidentTotalLiveBytes());
    // Try the smallest owned-key table when storage has already filtered a
    // single binary text key. A full-size retry preserves dense inputs.
    constexpr uint64_t filtered_cap = (2ULL << 30) - 1;
    if (bounded_attempt && !distinct && !conditional && !pair && !minute &&
        bound > (1u << 24) && ScanFiltersPushed(p) && budget > filtered_cap) {
        *bounded_attempt = true;
        budget = filtered_cap;
    }
    const auto create = [&](idx_t rows, unsigned producers) {
        p.aggregate_backend.Wait();
        const auto rc =
            api.create(NumericCast<unsigned>(rows), producers, budget, &gpu.session, msg);
        if (rc != TQEX_COMPACT_OK && rc != TQEX_COMPACT_RETRY)
            throw ExecutorException("compact count create failed: %s", msg);
        return rc == TQEX_COMPACT_OK;
    };
    const auto push = [&](unsigned worker, const CCPayload &a) {
        tqex_compact_packet packet = {a.bytes.data(),
                                      a.ends.data(),
                                      a.codes.data(),
                                      a.ids.data(),
                                      NumericCast<uint32_t>(a.bytes.size()),
                                      NumericCast<uint32_t>(a.ends.size() - 1),
                                      NumericCast<uint32_t>(a.codes.size())};
        char error[256]{};
        const auto rc = api.push(gpu.session, worker, &packet, error);
        if (rc == TQEX_COMPACT_RETRY)
            return false;
        if (rc)
            throw ExecutorException("compact count update failed: %s", error);
        return true;
    };
    const bool overlap = !stage_filtered && (distinct || layout.filtered_text) &&
                         p.aggregate_backend.ready.valid() && workers > 1;
    std::promise<int> session_result;
    auto session_ready = overlap ? session_result.get_future().share() : std::shared_future<int>();
    bool published = false;
    if (!stage_filtered && !overlap && !create(counter_bound, workers))
        return false;
    std::vector<std::vector<CCPayload>> staged(stage_filtered ? workers : 0);
    std::atomic<uint64_t> staged_size{0};
    std::vector<std::exception_ptr> errors(workers);
    std::vector<std::thread> threads;
    std::atomic<size_t> bytes_read{0}, rows_read{0};
    std::atomic<size_t> rows_folded{0};
    const bool trace = std::getenv("TQEX_COMPACT_COUNT_TRACE") != nullptr;
    std::atomic<bool> exhausted{false};
#ifdef TQEX_PACKED_VARCHAR_130
    DuckTableEntry *packed_table = nullptr;
    ParallelTableScanState parallel;
    idx_t packed_key = req.output_source;
    if (distinct && scan.function.name == "seq_scan" && scan.bind_data &&
        scan.projection_ids.empty() && scan.output_types.size() == scan.column_ids.size() &&
        scan_filters && scan_filters->filters.size() == 1 && packed_key < scan.output_types.size() &&
        scan_filters->filters.count(packed_key) &&
        BinaryNonempty(*scan_filters->filters.at(packed_key), scan.output_types[packed_key]) &&
        std::none_of(scan.column_ids.begin(), scan.column_ids.end(), [](const ColumnIndex &c) {
            return c.HasChildren() || (c.IsVirtualColumn() && !c.IsRowIdColumn());
        })) {
        auto &entry = scan.bind_data->Cast<TableScanBindData>().table;
        if (entry.IsDuckTable() && entry.ParentCatalog().GetAttached().IsReadOnly()) {
            auto &dt = entry.Cast<DuckTableEntry>();
            auto &manager = entry.ParentCatalog().GetAttached().GetStorageManager();
            if (dynamic_cast<SingleFileStorageManager *>(&manager) && manager.IsLoaded() &&
                !manager.InMemory() && manager.GetWALSize() == 0 &&
                !LocalStorage::Get(DuckTransaction::Get(ctx.client, dt.catalog))
                     .Find(dt.GetStorage())) {
                packed_table = &dt;
                dt.GetStorage().InitializeParallelScan(ctx.client, parallel);
            }
        }
    }
#endif
    auto run = [&](unsigned w) {
        try {
            TableFunctionInitInput ti(scan.bind_data.get(), scan.column_ids, scan.projection_ids,
                                      scan_filters);
            unique_ptr<LocalTableFunctionState> owned;
#ifdef TQEX_PACKED_VARCHAR_130
            unique_ptr<PackedDistinctCursor> cursor;
            if (packed_table)
                cursor = make_uniq<PackedDistinctCursor>(ctx.client, *packed_table, parallel, scan,
                                                         packed_key);
            else
#endif
            {
                owned = scan.function.init_local(ctx, ti, global);
                if (!owned)
                    throw CompactScanLimit{};
            }
            TableFunctionInput in(scan.bind_data.get(), owned.get(), global);
            DataChunk chunk;
            chunk.Initialize(ctx.client, scan.output_types);
            std::vector<uint32_t> map;
            std::string id;
            CCPayload a;
            vector<CCDistinctRow> distinct_rows;
            size_t folded = 0;
            size_t distinct_seen = 0;
            bool try_fold = true;
            bool probed = false;
            auto flush = [&]() {
                if (a.codes.empty())
                    return;
                if (stage_filtered) {
                    const uint64_t packet_bytes =
                        a.bytes.size() + (a.ends.size() + a.codes.size()) * sizeof(uint32_t) +
                        a.ids.size() * sizeof(int64_t);
                    if (staged_size.fetch_add(packet_bytes) + packet_bytes > staged_bytes)
                        throw CompactScanLimit{};
                    staged[w].push_back(std::move(a));
                    a = CCPayload{};
                } else {
                    if ((session_ready.valid() && session_ready.get() == TQEX_COMPACT_RETRY) ||
                        !push(w, a))
                        throw CompactScanLimit{};
                    a.bytes.clear();
                    a.ends.resize(1);
                    a.codes.clear();
                    a.ids.clear();
                }
                map.clear();
                id.clear();
            };
            for (;;) {
                if (exhausted.load())
                    return;
                chunk.Reset();
#ifdef TQEX_PACKED_VARCHAR_130
                if (cursor)
                    cursor->Read(chunk);
                else
#endif
                    scan.function.function(ctx.client, in, chunk);
                idx_t n = chunk.size();
                if (!n)
                    break;
                if (frozen_filters) {
                    SelectionVector keep(n);
                    idx_t found = 0;
                    for (idx_t r = 0; r < n; ++r) {
                        const auto number = chunk.GetValue(number_slot, r);
                        const auto text = chunk.GetValue(req.output_source, r);
                        if (std::any_of(frozen.begin(), frozen.end(), [&](const FrozenPair &key) {
                                return Value::NotDistinctFrom(key.first, number) &&
                                       Value::NotDistinctFrom(key.second, text);
                            }))
                            keep.set_index(found++, r);
                    }
                    if (!found)
                        continue;
                    if (found != n)
                        chunk.Slice(keep, found);
                    n = found;
                }
                const auto row_bound = layout.filtered_text ? counter_bound : (1u << 27);
                if (rows_read.fetch_add(n) + n > row_bound)
                    throw CompactScanLimit{};
                if (a.codes.size() >= (layout.filtered_text ? 131072u : 32768u) ||
                    a.bytes.size() >= (layout.filtered_text ? (16u << 20) : (4u << 20)))
                    flush();
                auto &v = chunk.data[req.output_source];
                UnifiedVectorFormat f, g;
                bool dict = v.GetVectorType() == VectorType::DICTIONARY_VECTOR &&
                            DictionaryVector::DictionarySize(v).IsValid() &&
                            !DictionaryVector::DictionaryId(v).empty() &&
                            DictionaryVector::Child(v).GetVectorType() == VectorType::FLAT_VECTOR;
                if (dict && !pair && !conditional) {
                    auto &next = DictionaryVector::DictionaryId(v);
                    auto size = DictionaryVector::DictionarySize(v).GetIndex();
                    if (next != id || size != map.size()) {
                        id = next;
                        map.assign(size, UINT32_MAX);
                    }
                } else {
                    id.clear();
                    map.clear();
                }
                v.ToUnifiedFormat(n, f);
                chunk.data[req.rowid_source].ToUnifiedFormat(n, g);
                auto str = reinterpret_cast<const string_t *>(f.data);
                auto pos = reinterpret_cast<const int64_t *>(g.data);
                auto initial = a.bytes.size();
                if (distinct && !probed && n >= COMPACT_DISTINCT_PROBE_ROWS) {
                    // Probe already-loaded rows to decide whether packing runs
                    // is worthwhile. This never changes which rows are counted.
                    const auto duplicates =
                        AppendCompactDistinctRows<true>(p, layout, chunk, f, g, a, distinct_rows);
                    try_fold = duplicates * 2 >= COMPACT_DISTINCT_PROBE_ROWS;
                    probed = true;
                }
                if (distinct && probed && try_fold) {
                    folded +=
                        AppendCompactDistinctRows<false>(p, layout, chunk, f, g, a, distinct_rows);
                    distinct_seen += n;
                    // Probe only on normal input, and drop back to the original
                    // encoder promptly when folding saves too little work.
                    if (distinct_seen >= 4096 && folded * 4 < distinct_seen)
                        try_fold = false;
                    const auto delta = a.bytes.size() - initial;
                    if (counter_bound <= (1u << 24) &&
                        bytes_read.fetch_add(delta) + delta > (1ULL << 30))
                        throw CompactScanLimit{};
                    continue;
                }
                if (g.validity.AllValid() && !g.sel->IsSet()) {
                    if (*std::min_element(pos, pos + n) < 0)
                        throw ExecutorException("negative row position");
                    a.ids.insert(a.ids.end(), pos, pos + n);
                } else {
                    for (idx_t r = 0; r < n; ++r) {
                        auto i = g.sel->get_index(r);
                        if (!g.validity.RowIsValid(i) || pos[i] < 0)
                            throw ExecutorException("invalid compact row position");
                        a.ids.push_back(pos[i]);
                    }
                }
                auto cb = a.codes.size();
                a.codes.resize(cb + n);
                auto *dst = a.codes.data() + cb;
                if (distinct) {
                    UnifiedVectorFormat values, keys;
                    chunk.data[layout.distinct_slot].ToUnifiedFormat(n, values);
                    if (pair)
                        chunk.data[p.grouped_keys[layout.number].runtime_source_index]
                            .ToUnifiedFormat(n, keys);
                    const idx_t header = pair ? 18 : 9;
                    idx_t total = n * header;
                    for (idx_t r = 0; r < n; ++r) {
                        const auto i = f.sel->get_index(r);
                        if (!f.validity.RowIsValid(i))
                            throw CompactScanLimit{};
                        total += str[i].GetSize();
                    }
                    if (initial + total > (80u << 20))
                        throw CompactScanLimit{};
                    a.bytes.resize(initial + total);
                    auto off = initial;
                    for (idx_t r = 0; r < n; ++r) {
                        dst[r] = a.ends.size() - 1;
                        const auto j = values.sel->get_index(r);
                        const bool valid = values.validity.RowIsValid(j);
                        const int64_t val =
                            valid ? UnifiedVectorFormat::GetData<int64_t>(values)[j] : 0;
                        auto *out_ptr = a.bytes.data() + off;
                        out_ptr[0] = valid;
                        std::memcpy(out_ptr + 1, &val, 8);
                        if (pair) {
                            const auto k = keys.sel->get_index(r);
                            const bool key_valid = keys.validity.RowIsValid(k);
                            int64_t number = 0;
                            if (key_valid)
                                switch (p.grouped_keys[layout.number].logical_type.id()) {
                                case LogicalTypeId::TINYINT:
                                    number = UnifiedVectorFormat::GetData<int8_t>(keys)[k];
                                    break;
                                case LogicalTypeId::SMALLINT:
                                    number = UnifiedVectorFormat::GetData<int16_t>(keys)[k];
                                    break;
                                case LogicalTypeId::INTEGER:
                                    number = UnifiedVectorFormat::GetData<int32_t>(keys)[k];
                                    break;
                                default:
                                    number = UnifiedVectorFormat::GetData<int64_t>(keys)[k];
                                    break;
                                }
                            out_ptr[9] = 1 | (key_valid ? 2 : 0);
                            std::memcpy(out_ptr + 10, &number, 8);
                        }
                        const auto &text = str[f.sel->get_index(r)];
                        if (text.GetSize())
                            std::memcpy(out_ptr + header, text.GetData(), text.GetSize());
                        off += header + text.GetSize();
                        a.ends.push_back(off);
                    }
                } else if (conditional) {
                    AppendCompactCase(p, layout, chunk, f, a.bytes, a.ends, dst);
                } else if (pair) {
                    // Fixed-width prefix and two validity bits make this injective,
                    // including NULL/zero, NULL/empty, and embedded zero bytes.
                    UnifiedVectorFormat ints, times;
                    chunk.data[p.grouped_keys[layout.number].runtime_source_index].ToUnifiedFormat(
                        n, ints);
                    if (minute)
                        chunk.data[layout.timestamp_slot].ToUnifiedFormat(n, times);
                    const auto num_type_id = p.grouped_keys[layout.number].logical_type.id();
                    const size_t prefix = minute ? 17 : 9;
                    size_t incoming = prefix * n;
                    for (idx_t r = 0; r < n; ++r) {
                        const auto i = f.sel->get_index(r);
                        if (f.validity.RowIsValid(i)) {
                            const auto len = str[i].GetSize();
                            if (len > (64u << 20))
                                throw CompactScanLimit{};
                            incoming += len;
                        }
                    }
                    if (initial + incoming > (80u << 20))
                        throw CompactScanLimit{};
                    a.bytes.resize(initial + incoming);
                    const auto base = a.ends.size();
                    a.ends.resize(base + n);
                    auto off = initial;
                    for (idx_t r = 0; r < n; ++r) {
                        const auto i = f.sel->get_index(r), j = ints.sel->get_index(r);
                        const bool sv = f.validity.RowIsValid(i), iv = ints.validity.RowIsValid(j);
                        const size_t len = sv ? str[i].GetSize() : 0;
                        a.bytes[off] = (sv ? 1 : 0) | (iv ? 2 : 0);
                        int64_t value = 0;
                        if (iv) {
                            switch (num_type_id) {
                            case LogicalTypeId::TINYINT:
                                value = reinterpret_cast<const int8_t *>(ints.data)[j];
                                break;
                            case LogicalTypeId::SMALLINT:
                                value = reinterpret_cast<const int16_t *>(ints.data)[j];
                                break;
                            case LogicalTypeId::INTEGER:
                                value = reinterpret_cast<const int32_t *>(ints.data)[j];
                                break;
                            default:
                                value = reinterpret_cast<const int64_t *>(ints.data)[j];
                                break;
                            }
                        }
                        std::memcpy(a.bytes.data() + off + 1, &value, sizeof(value));
                        if (minute) {
                            const auto ti = times.sel->get_index(r);
                            const bool tv = times.validity.RowIsValid(ti);
                            const auto ts =
                                tv ? reinterpret_cast<const timestamp_t *>(times.data)[ti].value : 0;
                            a.bytes[off] |= tv ? 4 : 0;
                            std::memcpy(a.bytes.data() + off + 9, &ts, sizeof(ts));
                        }
                        if (len)
                            std::memcpy(a.bytes.data() + off + prefix, str[i].GetData(), len);
                        off += prefix + len;
                        dst[r] = base + r - 1;
                        a.ends[base + r] = off;
                    }
                } else if (!dict && f.validity.AllValid() && !f.sel->IsSet()) {
                    size_t incoming = 0;
                    for (idx_t r = 0; r < n; r++) {
                        if (str[r].GetSize() > (64u << 20))
                            throw CompactScanLimit{};
                        incoming += str[r].GetSize();
                    }
                    if (initial + incoming > (80u << 20))
                        throw CompactScanLimit{};
                    a.bytes.resize(initial + incoming);
                    auto ec = a.ends.size();
                    a.ends.resize(ec + n);
                    auto off = initial;
                    for (idx_t r = 0; r < n; r++) {
                        auto len = str[r].GetSize();
                        if (len)
                            std::memcpy(a.bytes.data() + off, str[r].GetData(), len);
                        off += len;
                        a.ends[ec + r] = off;
                        dst[r] = ec + r - 1;
                    }
                } else {
                    for (idx_t r = 0; r < n; ++r) {
                        auto i = f.sel->get_index(r);
                        if (!f.validity.RowIsValid(i)) {
                            dst[r] = UINT32_MAX;
                            continue;
                        }
                        if (dict && i >= map.size())
                            throw InternalException("invalid compact dictionary index");
                        uint32_t code = dict ? map[i] : UINT32_MAX;
                        if (code == UINT32_MAX) {
                            code = a.ends.size() - 1;
                            auto len = str[i].GetSize();
                            if (len > (64u << 20) || a.bytes.size() + len > (80u << 20))
                                throw CompactScanLimit{};
                            auto end = a.bytes.size();
                            a.bytes.resize(end + len);
                            if (len)
                                std::memcpy(a.bytes.data() + end, str[i].GetData(), len);
                            a.ends.push_back(a.bytes.size());
                            if (dict)
                                map[i] = code;
                        }
                        dst[r] = code;
                    }
                }
                auto delta = a.bytes.size() - initial;
                if (counter_bound <= (1u << 24) &&
                    bytes_read.fetch_add(delta) + delta > (1ULL << 30))
                    throw CompactScanLimit{};
            }
            if (!exhausted.load())
                flush();
            if (folded)
                rows_folded.fetch_add(folded);
        } catch (const CompactScanLimit &) {
            exhausted.store(true);
        } catch (const std::bad_alloc &) {
            exhausted.store(true);
        } catch (...) {
            errors[w] = std::current_exception();
            exhausted.store(true);
        }
    };
    try {
        for (unsigned w = 1; w < workers; w++)
            threads.emplace_back(run, w);
        if (overlap) {
            session_result.set_value(create(counter_bound, workers) ? TQEX_COMPACT_OK
                                                                    : TQEX_COMPACT_RETRY);
            published = true;
        }
        if (!overlap || session_ready.get() == TQEX_COMPACT_OK)
            run(0);
    } catch (...) {
        if (overlap && !published)
            session_result.set_exception(std::current_exception());
        exhausted.store(true);
        for (auto &t : threads)
            t.join();
        throw;
    }
    for (auto &t : threads)
        t.join();
    if (session_ready.valid() && session_ready.get() == TQEX_COMPACT_RETRY)
        return false;
    for (auto &e : errors)
        if (e)
            std::rethrow_exception(e);
    if (exhausted.load()) {
        if (trace)
            std::fprintf(stderr, "TQEX_COMPACT_COUNT retry rows_read=%llu\n",
                         static_cast<unsigned long long>(rows_read.load()));
        return false;
    }
    if (stage_filtered) {
        const auto rows = rows_read.load();
        if (!rows) {
            output.SetCardinality(0);
            return true;
        }
        CCPayload merged;
        try {
            size_t bytes = 0, entries = 0;
            for (const auto &worker : staged)
                for (const auto &packet : worker) {
                    bytes += packet.bytes.size();
                    entries += packet.ends.size() - 1;
                }
            merged.bytes.reserve(bytes);
            merged.ends.reserve(entries + 1);
            merged.codes.reserve(rows);
            merged.ids.reserve(rows);
            for (const auto &worker : staged)
                for (const auto &packet : worker) {
                    const auto byte_base = NumericCast<uint32_t>(merged.bytes.size());
                    const auto code_base = NumericCast<uint32_t>(merged.ends.size() - 1);
                    merged.bytes.insert(merged.bytes.end(), packet.bytes.begin(),
                                        packet.bytes.end());
                    for (auto it = packet.ends.begin() + 1; it != packet.ends.end(); ++it)
                        merged.ends.push_back(byte_base + *it);
                    for (auto code : packet.codes)
                        merged.codes.push_back(code == UINT32_MAX ? code : code_base + code);
                    merged.ids.insert(merged.ids.end(), packet.ids.begin(), packet.ids.end());
                }
            if (!create(rows, 1) || !push(0, merged))
                return false;
        } catch (const std::bad_alloc &) {
            return false;
        }
        if (trace)
            std::fprintf(stderr, "TQEX_COMPACT_COUNT staged rows=%llu bytes=%llu\n",
                         static_cast<unsigned long long>(rows),
                         static_cast<unsigned long long>(merged.bytes.size()));
    }
    struct Result {
        const NativePlan *plan = nullptr;
        const CompactKeyLayout *layout = nullptr;
        vector<vector<Value>> case_rows;
        std::vector<Value> keys;
        std::vector<Value> numbers;
        std::vector<Value> minutes;
        LogicalType number_type = LogicalType::BIGINT;
        bool minute = false;
        bool pair = false;
        std::vector<tqex_compact_winner> winners;
        std::exception_ptr error;
    } result;
    result.pair = pair;
    if (pair)
        result.number_type = p.grouped_keys[layout.number].logical_type;
    if (conditional) {
        result.plan = &p;
        result.layout = &layout;
    }
    result.minute = minute;
    auto emit = [](void *ctx_ptr, unsigned, const tqex_compact_winner *v, const uint8_t *ptr,
                   unsigned n) {
        auto &r = *static_cast<Result *>(ctx_ptr);
        try {
            r.winners.push_back(*v);
            if (r.layout) {
                r.case_rows.push_back(DecodeCompactCase(*r.plan, *r.layout, ptr, n));
                return 0;
            }
            if (r.pair) {
                const unsigned prefix = r.minute ? 17 : 9;
                if (!ptr || n == UINT32_MAX || n < prefix)
                    throw InternalException("invalid compact composite key payload");
                auto flags = *ptr;
                int64_t value;
                std::memcpy(&value, ptr + 1, sizeof(value));
                r.numbers.push_back(flags & 2 ? GroupedKeyValue(r.number_type, value)
                                              : Value(r.number_type));
                if (r.minute)
                    r.minutes.push_back(flags & 4 ? Value::BIGINT(ptr[9])
                                                  : Value(LogicalType::BIGINT));
                ptr += prefix;
                n = flags & 1 ? n - prefix : UINT32_MAX;
            }
            r.keys.push_back(n == UINT32_MAX
                                 ? Value(LogicalType::VARCHAR)
                                 : Value(n ? std::string(reinterpret_cast<const char *>(ptr), n)
                                           : std::string()));
            return 0;
        } catch (...) {
            r.error = std::current_exception();
            return -1;
        }
    };
    unsigned k = p.grouped_limit + p.grouped_offset;
    const auto window =
        p.grouped_offset && !distinct ? p.aggregate_backend.Metadata()->CompactCountWindowAPI()
                                      : nullptr;
    int rc = window ? window(gpu.session, k, p.grouped_offset, conditional, emit, &result, msg)
                    : api.finish(gpu.session, k, emit, &result, msg);
    if (result.error)
        std::rethrow_exception(result.error);
    if (rc == TQEX_COMPACT_RETRY)
        return false;
    if (rc)
        throw ExecutorException("compact count finish failed: %s", msg);
    unsigned n = result.winners.size();
    unsigned offset = window ? 0 : std::min<unsigned>(p.grouped_offset, n);
    output.SetCardinality(n - offset);
    for (unsigned i = offset; i < n; i++) {
        auto &v = result.winners[i];
        if (conditional) {
            for (idx_t j = 0; j < p.grouped_output_sources.size(); ++j) {
                auto src = p.grouped_output_sources[j];
                output.SetValue(j, i - offset,
                                src == p.grouped_keys.size() ? Value::BIGINT(v.count)
                                                             : result.case_rows[i][src]);
            }
            continue;
        }
        auto &key = result.keys[i];
        for (idx_t j = 0; j < p.grouped_output_sources.size(); j++) {
            auto src = p.grouped_output_sources[j];
            output.SetValue(j, i - offset,
                            minute && src == layout.minute ? result.minutes[i]
                            : pair && src < p.grouped_keys.size()
                                ? (src == layout.text ? key : result.numbers[i])
                            : src == 0 ? key
                            : src == GroupedAggregateSourceOffset(p)
                                ? Value::BIGINT(v.count)
                                : GroupedLiteralOutputValue(p, src - 1));
        }
    }
    if (trace)
        std::fprintf(stderr, "TQEX_COMPACT_COUNT complete rows_read=%llu%s\n",
                     static_cast<unsigned long long>(rows_read.load()),
                     frozen_filters ? " key=frozen_pair" : conditional ? " key=conditional" : "");
    if (trace && distinct)
        std::fprintf(stderr, "TQEX_COMPACT_COUNT rows_folded=%llu\n",
                     static_cast<unsigned long long>(rows_folded.load()));
    return true;
}

} // namespace

bool CanPreferOwnedTextCount(const NativePlan &plan) {
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        ScanFiltersPushed(plan) || plan.grouped_aggregates.size() != 1 ||
        plan.grouped_aggregates[0].backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR)
        return false;

    CompactKeyLayout layout;
    if (!GetCompactCountLayout(plan, layout))
        return false;

    auto &table = plan.scan->bind_data->Cast<TableScanBindData>().table;
    const auto rows = TqexGetTableTotalRows(table);
    const auto budget = std::min(TqexResidentExecutionHeadroomBytes(), TqexResidentTotalLiveBytes());
    // The owned-key counter can stream large scans without building a full
    // row-to-dictionary mapping. Leave smaller tables on the resident path.
    constexpr idx_t owned_count_min_rows = 2097152;
    const auto table_budget = rows >= (1U << 26) ? (4ULL << 30) : (2ULL << 30);
    const bool has_minute = layout.minute != DConstants::INVALID_INDEX;
    return table.ParentCatalog().GetAttached().IsReadOnly() && rows > owned_count_min_rows &&
           budget >= table_budget &&
           plan.aggregate_backend.Metadata()->CompactCountAPI(true, has_minute, false, false);
}

bool CompactCountAdmitted(const NativePlan &plan, const TqexExecutionSourceStateShared &state,
                          CompactKeyLayout &layout) {
    if (!state.scan_global_state || state.resident_cache_hit || state.resident_cache_build)
        return false;
    if (plan.string_case)
        return CompactCaseAdmitted(plan, state, layout);
    if (!GetCompactCountLayout(plan, layout))
        return false;
    if (state.varchar_dictionary_policy == ResidentVarcharDictionaryPolicy::OFF)
        return true;
    if (state.varchar_dictionary_policy != ResidentVarcharDictionaryPolicy::AUTO)
        return false;
    layout.require_fast_text = layout.filtered_text;
    // An exact pushed predicate can reduce the input before grouping. For a
    // large scan, keep that opportunity even if a full dictionary is resident.
    auto &table = plan.scan->bind_data->Cast<TableScanBindData>().table;
    const bool single_raw_filter =
        ScanFiltersPushed(plan) && plan.scan->table_filters->filters.size() == 1 &&
        table.ParentCatalog().GetAttached().IsReadOnly() &&
        (state.CanReadRawVarchar(plan) || TqexGetTableTotalRows(table) > (1U << 24));
    return layout.filtered_text || state.prefer_owned_text_count || single_raw_filter;
}

bool RunCompactCount(ExecutionContext &ctx, const NativePlan &p, DataChunk &output,
                     const CompactKeyLayout &layout) {
    bool bounded_attempt = false;
    if (TryRunCompactCount(ctx, p, output, layout, &bounded_attempt))
        return true;
    return bounded_attempt && TryRunCompactCount(ctx, p, output, layout, nullptr);
}

} // namespace tqex
} // namespace duckdb
