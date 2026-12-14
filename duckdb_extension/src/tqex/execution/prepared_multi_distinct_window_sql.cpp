// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_multi_distinct_window_sql.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/main/attached_database.hpp"
#include <algorithm>
namespace duckdb {
namespace tqex {
namespace {
constexpr int64_t BUDGET = 512LL << 20;
int32_t Carrier(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32;
    case LogicalTypeId::BIGINT: return TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64;
    case LogicalTypeId::VARCHAR: return TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
    default: return 0;
    }
}
bool MatchOwners(const NativePlan &plan, const NativePreparedMultiDistinctWindowProgram &program,
                 const vector<ResidentVarcharDictionaryHandle> &dictionaries) {
    const auto &domains = program.Domains();
    if (dictionaries.size() != domains.size()) return false;
    for (idx_t i = 0; i < domains.size(); ++i) {
        const auto &dictionary = dictionaries[i]; const auto &domain = domains[i];
        if (program.Spec().window.keys[i].scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
            if (dictionary.Valid()) return false;
            continue;
        }
        if (!dictionary.Valid() || dictionary.DictionaryId() != domain.id ||
            dictionary.Cardinality() != domain.cardinality || dictionary.Semantics() != domain.semantics ||
            dictionary.Backend()->ModuleIdentity() != plan.aggregate_backend->ModuleIdentity() ||
            dictionary.Backend()->DeviceIndex() != plan.aggregate_backend->DeviceIndex()) return false;
    }
    return true;
}
Value NumericValue(const LogicalType &type, int64_t value) {
    if (type.id() == LogicalTypeId::DATE) return Value::DATE(date_t(NumericCast<int32_t>(value)));
    return Value::BIGINT(value).DefaultCastAs(type);
}
} // namespace
bool TryGetPreparedMultiDistinctWindowShape(const NativePlan &plan, NativePreparedMultiDistinctWindowShape &shape,
    bool require_graph_auto) {
    shape = {};
    const auto count = plan.grouped_keys.size();
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan" ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        (require_graph_auto && plan.cuda_graph_policy != TqexFusionPolicy::AUTO) ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED || count < 2 || count > 8 ||
        plan.grouped_aggregates.size() != 1 || plan.grouped_numeric_aggregate_output_indices != vector<idx_t>({0}) ||
        !plan.expression_instructions.empty() || plan.expression_program || plan.fused_expression_program ||
        !plan.string_transforms.empty() || plan.string_case || !plan.grouped_literal_outputs.empty() ||
        !plan.grouped_affine_outputs.empty() || plan.grouped_unordered_limit || plan.grouped_ordered_full ||
        plan.grouped_filtered_topn || plan.grouped_order_sources != vector<idx_t>({count}) ||
        plan.grouped_order_descending.size() != 1 || plan.grouped_order_nulls_first.size() != 1 ||
        plan.grouped_limit < 0 || plan.grouped_limit > 10000 || plan.grouped_offset < 0 || plan.grouped_offset > 10000 ||
        plan.grouped_output_sources.size() != plan.types.size()) return false;
    const auto &aggregate = plan.grouped_aggregates[0];
    if (aggregate.string_min || aggregate.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT ||
        aggregate.backend_spec.input_index < 0) return false;
    const auto distinct_source = NumericCast<idx_t>(aggregate.backend_spec.input_index);
    if (distinct_source >= plan.scan->output_types.size() || distinct_source >= plan.scan->column_ids.size())
        return false;
    const auto distinct_type = plan.scan->output_types[distinct_source].id();
    if (distinct_type != LogicalTypeId::TINYINT && distinct_type != LogicalTypeId::SMALLINT &&
        distinct_type != LogicalTypeId::INTEGER && distinct_type != LogicalTypeId::BIGINT) return false;
    shape.spec.distinct_slot = aggregate.backend_spec.input_index;
    shape.spec.distinct_scalar_type = Carrier(plan.scan->output_types[distinct_source]);
    if (shape.spec.distinct_scalar_type != aggregate.backend_spec.scalar_type) return false;
    auto &window = shape.spec.window;
    window.key_count = NumericCast<int32_t>(count);
    window.descending = plan.grouped_order_descending[0];
    if (window.descending != 0 && window.descending != 1) return false;
    window.limit = plan.grouped_limit; window.offset = plan.grouped_offset;
    shape.spec.max_workspace_bytes = BUDGET;
    for (idx_t i = 0; i < count; ++i) {
        const auto &key = plan.grouped_keys[i]; const auto source = key.runtime_source_index;
        if (source >= plan.scan->output_types.size() || source >= plan.scan->column_ids.size() ||
            key.logical_type != plan.scan->output_types[source] ||
            key.dictionary_kind == NativeGroupedKeySpec::DictionaryKind::STRING_CASE) return false;
        const auto type = Carrier(key.logical_type);
        if (!type) return false;
        if (type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING &&
            (key.dictionary_kind != NativeGroupedKeySpec::DictionaryKind::DIRECT ||
             key.dictionary_source_index != source)) return false;
        // Match the existing raw multi-key COUNT's lexicographic tie contract.
        window.keys[i] = {NumericCast<int32_t>(source), type, 0};
    }
    for (idx_t i = 0; i < plan.types.size(); ++i) {
        const auto source = plan.grouped_output_sources[i];
        if (source > count || (source < count && plan.types[i] != plan.grouped_keys[source].logical_type) ||
            (source == count && plan.types[i].id() != LogicalTypeId::BIGINT)) return false;
        shape.output_signature += ":output=" + std::to_string(source) + ":" + plan.types[i].ToString();
    }
    return true;
}
bool TryPreparePreparedMultiDistinctWindow(const NativePlan &plan, const NativePreparedMultiDistinctWindowShape &shape,
    const tqex_batch_state *batch, const vector<int32_t> &slots, int32_t raw_column_count, int64_t rows,
    uint64_t snapshot, vector<ResidentVarcharDictionaryHandle> dictionaries, ResidentCacheLedger &ledger,
    shared_ptr<NativePreparedMultiDistinctWindowCache> &cache, string &error) {
    error.clear();
    if (plan.cuda_graph_policy != TqexFusionPolicy::AUTO) {
        error = "PREPARED_MULTI_DISTINCT_GRAPH_POLICY_DISABLED";
        return false;
    }
    if (!plan.aggregate_backend || !plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan" ||
        !batch || !snapshot || rows <= 0 || rows > TQEX_PREPARED_MULTI_DISTINCT_WINDOW_MAX_ROWS ||
        dictionaries.size() != NumericCast<idx_t>(shape.spec.window.key_count)) {
        error = "PREPARED_MULTI_DISTINCT_INVALID_INPUT_METADATA"; return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted ||
        !bind.table.ParentCatalog().GetAttached().IsReadOnly() || !bind.table.GetStorage().IsRoot() ||
        rows != NumericCast<int64_t>(TqexGetTableTotalRows(bind.table))) {
        error = "PREPARED_MULTI_DISTINCT_INCOMPLETE_INPUT"; return false;
    }
    auto spec = shape.spec; spec.max_input_rows = rows;
    const auto distinct_source = spec.distinct_slot;
    if (distinct_source < 0 || NumericCast<idx_t>(distinct_source) >= slots.size() ||
        slots[distinct_source] < 0 || slots[distinct_source] >= raw_column_count) {
        error = "PREPARED_MULTI_DISTINCT_VALUE_OUTSIDE_RAW_COLUMNS"; return false;
    }
    spec.distinct_slot = slots[distinct_source];
    string signature = "prepared-multi-distinct:v1:" + std::to_string(snapshot) + shape.output_signature +
        ":backend=" + std::to_string(plan.aggregate_backend->ModuleIdentity()) +
        ":device=" + std::to_string(plan.aggregate_backend->DeviceIndex());
    for (int32_t i = 0; i < spec.window.key_count; ++i) {
        auto &key = spec.window.keys[i]; const auto source = key.slot;
        if (source < 0 || NumericCast<idx_t>(source) >= slots.size() || slots[source] < 0 || slots[source] >= raw_column_count)
            { error = "PREPARED_MULTI_DISTINCT_SOURCE_OUTSIDE_RAW_COLUMNS"; return false; }
        key.slot = slots[source];
        signature += ":key=" + std::to_string(source) + ":" + std::to_string(key.slot) +
            ":" + std::to_string(key.scalar_type) + ":" + std::to_string(key.nulls_first);
        const auto &dictionary = dictionaries[i];
        if (key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
            if (!dictionary.Valid()) { error = "PREPARED_MULTI_DISTINCT_DICTIONARY_OWNER_UNAVAILABLE"; return false; }
            signature += ":domain=" + std::to_string(dictionary.DictionaryId()) + ":" +
                std::to_string(dictionary.Cardinality()) + ":" + std::to_string(dictionary.Semantics());
        } else if (dictionary.Valid()) { error = "PREPARED_MULTI_DISTINCT_UNEXPECTED_DICTIONARY_OWNER"; return false; }
    }
    signature += ":distinct=" + std::to_string(distinct_source) + ":" +
        std::to_string(spec.distinct_slot) + ":" + std::to_string(spec.distinct_scalar_type);
    signature += ":window=" + std::to_string(spec.window.descending) + ":" +
        std::to_string(spec.window.limit) + ":" + std::to_string(spec.window.offset) + ":" + std::to_string(rows);
    if (cache && cache->signature == signature) {
        error = cache->reason;
        return cache->program && MatchOwners(plan, *cache->program, dictionaries);
    }
    auto next = make_shared_ptr<NativePreparedMultiDistinctWindowCache>();
    next->signature = std::move(signature); next->snapshot = snapshot; next->shape = shape;
    cache = next; // Bound failed admissions to this signature too.
    auto lease = ledger.TryReserve(ResidentCacheClass::GROUPED_TOPN_PIPELINE, BUDGET);
    if (!lease.Valid()) { error = next->reason = "PREPARED_MULTI_DISTINCT_LEASE_UNAVAILABLE"; return false; }
    try {
        auto program = plan.aggregate_backend->TryCreatePreparedMultiDistinctWindow(spec, batch, snapshot, error);
        if (!program || !MatchOwners(plan, *program, dictionaries) ||
            !lease.Shrink(NumericCast<idx_t>(program->ReservedBytes())) || !lease.Commit()) {
            error = next->reason = error.empty() ? "PREPARED_MULTI_DISTINCT_ADMISSION_REJECTED" : error; return false;
        }
        next->reservation = std::move(lease); next->dictionaries = std::move(dictionaries);
        next->program = std::move(program); next->reason = "PREPARED_MULTI_DISTINCT_WINDOW_READY";
        return true;
    } catch (const std::exception &exception) { error = next->reason = exception.what(); return false; }
}
vector<vector<Value>> ExecutePreparedMultiDistinctWindowSQL(const NativePlan &plan,
    const NativePreparedMultiDistinctWindowShape &shape, const tqex_batch_state *batch,
    const NativePreparedMultiDistinctWindowCache &cache) {
    if (!cache.program || !MatchOwners(plan, *cache.program, cache.dictionaries))
        throw InternalException("prepared multi DISTINCT SQL lost domain owners");
    NativePreparedMultiDistinctWindowShape current;
    if (!TryGetPreparedMultiDistinctWindowShape(plan, current) ||
        current.output_signature != cache.shape.output_signature ||
        current.spec.window.key_count != cache.shape.spec.window.key_count ||
        current.spec.window.descending != cache.shape.spec.window.descending ||
        current.spec.window.limit != cache.shape.spec.window.limit ||
        current.spec.window.offset != cache.shape.spec.window.offset ||
        shape.output_signature != current.output_signature ||
        shape.spec.window.key_count != current.spec.window.key_count ||
        current.spec.distinct_slot != cache.shape.spec.distinct_slot ||
        current.spec.distinct_scalar_type != cache.shape.spec.distinct_scalar_type ||
        shape.spec.distinct_slot != current.spec.distinct_slot ||
        shape.spec.distinct_scalar_type != current.spec.distinct_scalar_type)
        throw InternalException("prepared multi DISTINCT SQL output shape changed");
    for (int32_t i = 0; i < current.spec.window.key_count; ++i) {
        const auto &key = current.spec.window.keys[i], &expected = cache.shape.spec.window.keys[i];
        if (key.slot != expected.slot || key.scalar_type != expected.scalar_type || key.nulls_first != expected.nulls_first ||
            shape.spec.window.keys[i].slot != key.slot || shape.spec.window.keys[i].scalar_type != key.scalar_type)
            throw InternalException("prepared multi DISTINCT SQL source shape changed");
    }
    // The backend already checked positive activity independently of DISTINCT.
    // Keep every returned row, including zero DISTINCT groups.
    const auto rows = plan.aggregate_backend->ExecutePreparedMultiDistinctWindow(*cache.program, batch, cache.snapshot);
    const auto key_count = NumericCast<idx_t>(shape.spec.window.key_count);
    vector<NativeStringDictionarySelectedValues> decoded(key_count);
    NativeSelectedVarcharByteBudget budget;
    for (idx_t key = 0; key < key_count; ++key) {
        if (shape.spec.window.keys[key].scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) continue;
        for (idx_t first = 0; first < rows.size(); first += TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS) {
        const auto end = std::min<idx_t>(rows.size(), first + TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS);
        vector<int32_t> codes; vector<uint8_t> validity;
        for (idx_t index = first; index < end; ++index) {
            const auto &row = rows[index];
            codes.push_back(NumericCast<int32_t>(row.key_values[key]));
            validity.push_back(NumericCast<uint8_t>(row.key_validity[key]));
        }
        const auto &dictionary = cache.dictionaries[key];
        auto chunk = dictionary.Backend()->ExportSelectedStringDictionary(
            *dictionary.Program(), codes, validity, budget.RemainingBytes());
        const auto &domain = cache.program->Domains()[key];
        if (chunk.domain.id != domain.id || chunk.domain.cardinality != domain.cardinality ||
            chunk.domain.semantics != domain.semantics || chunk.validity != validity ||
            chunk.offsets.size() != end - first + 1)
            throw InternalException("prepared multi DISTINCT decoded domain/output differs");
        budget.PreflightAndReserve(NumericCast<int64_t>(chunk.bytes.size()), "prepared multi DISTINCT strings");
        const auto base = NumericCast<int64_t>(decoded[key].bytes.size());
        decoded[key].domain = chunk.domain;
        for (idx_t index = 1; index < chunk.offsets.size(); ++index)
            decoded[key].offsets.push_back(base + chunk.offsets[index]);
        decoded[key].bytes.insert(decoded[key].bytes.end(), chunk.bytes.begin(), chunk.bytes.end());
        decoded[key].validity.insert(decoded[key].validity.end(), chunk.validity.begin(), chunk.validity.end());
        }
    }
    vector<vector<Value>> columns(plan.types.size());
    for (idx_t column = 0; column < columns.size(); ++column) {
        const auto source = plan.grouped_output_sources[column];
        for (idx_t i = 0; i < rows.size(); ++i) {
            if (source == key_count) columns[column].push_back(Value::BIGINT(rows[i].count));
            else if (!rows[i].key_validity[source]) columns[column].push_back(Value(plan.types[column]));
            else if (shape.spec.window.keys[source].scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
                const auto begin = decoded[source].offsets[i], length = decoded[source].offsets[i + 1] - begin;
                columns[column].push_back(length == 0 ? Value(string()) :
                    Value(string(reinterpret_cast<const char *>(decoded[source].bytes.data() + begin), length)));
            } else columns[column].push_back(NumericValue(plan.types[column], rows[i].key_values[source]));
        }
    }
    return columns;
}
} // namespace tqex
} // namespace duckdb
