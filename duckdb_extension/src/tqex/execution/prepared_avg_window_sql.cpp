// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_avg_window_sql.hpp"
#include "tqex/execution/prepared_avg_window.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <limits>

namespace duckdb {
namespace tqex {
namespace {
constexpr int64_t AVG_WINDOW_BUDGET = 512LL << 20;
constexpr int64_t AVG_LUT_BUDGET = 64LL << 20;
int32_t IntegerCarrier(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER: return TQEX_BATCH_SCALAR_INT32;
    case LogicalTypeId::BIGINT: return TQEX_BATCH_SCALAR_INT64;
    default: return 0;
    }
}
bool SameSource(const ResidentVarcharDictionaryHandle &a, const ResidentVarcharDictionaryHandle &b) {
    return a.Valid() && b.Valid() && a.Key() == b.Key() && a.Program().get() == b.Program().get() &&
        a.DictionaryId() == b.DictionaryId() && a.Cardinality() == b.Cardinality() &&
        a.Semantics() == b.Semantics() && a.DeviceIndex() == b.DeviceIndex();
}
bool MatchingDictionary(const NativePreparedAvgWindowProgram &program,
                        const ResidentVarcharDictionaryHandle &dictionary) {
    const auto &domain = program.SourceDomain();
    return dictionary.Valid() && domain.id == dictionary.DictionaryId() &&
        domain.cardinality == dictionary.Cardinality() && domain.semantics == dictionary.Semantics();
}
} // namespace

bool TryGetPreparedAvgWindowShape(const NativePlan &plan, NativePreparedAvgWindowShape &shape,
                                  bool allow_raw_byte_length) {
    shape = NativePreparedAvgWindowShape {};
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan" ||
        plan.grouped_keys.size() != 1 || !plan.grouped_affine_outputs.empty() ||
        !plan.grouped_literal_outputs.empty() || plan.grouped_aggregates.size() != 2 ||
        plan.grouped_numeric_aggregate_output_indices != vector<idx_t>({0, 1}) ||
        !plan.grouped_filtered_topn || plan.grouped_unordered_limit || plan.grouped_ordered_full ||
        !plan.expression_instructions.empty() || plan.string_case || plan.string_transforms.size() != 1 ||
        plan.grouped_order_sources.size() != 1 || plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_nulls_first.size() != 1 || plan.grouped_limit < 0 ||
        plan.grouped_limit > TQEX_PREPARED_AVG_WINDOW_MAX_WINDOW || plan.grouped_offset < 0 ||
        plan.grouped_offset > TQEX_PREPARED_AVG_WINDOW_MAX_WINDOW ||
        plan.grouped_output_sources.size() != plan.types.size()) return false;
    const auto &key = plan.grouped_keys[0];
    const auto key_source = key.runtime_source_index;
    if (key.dictionary_kind != NativeGroupedKeySpec::DictionaryKind::NONE ||
        key_source >= plan.scan->output_types.size() || key_source >= plan.scan->column_ids.size() ||
        plan.scan->column_ids[key_source].IsRowIdColumn() || plan.scan->column_ids[key_source].IsEmptyColumn() ||
        key.logical_type != plan.scan->output_types[key_source] ||
        key_source != plan.grouped_group_key_input_index) return false;
    const auto key_carrier = IntegerCarrier(key.logical_type);
    if (!key_carrier) return false;
    const auto avg_index = plan.grouped_order_avg_aggregate_index;
    const auto count_index = plan.grouped_having_count_aggregate_index;
    if (avg_index >= 2 || count_index >= 2 || avg_index == count_index ||
        plan.grouped_order_sources[0] != 1 + avg_index) return false;
    const auto &avg = plan.grouped_aggregates[avg_index];
    const auto &count = plan.grouped_aggregates[count_index];
    const auto &transform = plan.string_transforms[0];
    const bool raw_byte_length = allow_raw_byte_length &&
        transform.kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH;
    if (avg.string_min || count.string_min || avg.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
        avg.backend_spec.scalar_type != TQEX_GROUPED_AGGREGATE_SCALAR_INT64 ||
        avg.backend_spec.input_index < 0 || NumericCast<idx_t>(avg.backend_spec.input_index) != avg.runtime_input_index ||
        avg.runtime_input_index != transform.output_index || avg.result_type.id() != LogicalTypeId::DOUBLE ||
        count.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR || count.backend_spec.input_index != -1 ||
        count.result_type.id() != LogicalTypeId::BIGINT ||
        (!raw_byte_length && transform.kind != TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH) ||
        transform.output_scalar_type != TQEX_BATCH_SCALAR_INT64 || transform.output_type.id() != LogicalTypeId::BIGINT ||
        transform.input_index >= plan.scan->output_types.size() || transform.input_index >= plan.scan->column_ids.size() ||
        plan.scan->output_types[transform.input_index].id() != LogicalTypeId::VARCHAR ||
        plan.scan->column_ids[transform.input_index].IsRowIdColumn() ||
        plan.scan->column_ids[transform.input_index].IsEmptyColumn()) return false;
    const auto request = std::find_if(plan.varchar_dictionary_requests.begin(), plan.varchar_dictionary_requests.end(),
        [&](const NativeVarcharDictionaryRequest &candidate) {
            return candidate.scan_kind == NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
                candidate.output_source == transform.input_index && candidate.category_transform_only &&
                !candidate.requires_raw_varchar;
        });
    if (!raw_byte_length && request == plan.varchar_dictionary_requests.end()) return false;
    const auto minimum = static_cast<__int128>(plan.grouped_having_count_greater_than) + 1;
    if (minimum > std::numeric_limits<int64_t>::max()) return false;
    auto &spec = shape.spec;
    spec.key_slot = NumericCast<int32_t>(key_source);
    spec.key_scalar_type = key_carrier;
    spec.value_slot = NumericCast<int32_t>(transform.input_index);
    spec.value_scalar_type = TQEX_BATCH_SCALAR_STRING;
    spec.value_kind = TQEX_PREPARED_AVG_DICTIONARY_UTF8_LENGTH;
    spec.min_activity_count = minimum < 1 ? 1 : static_cast<int64_t>(minimum);
    spec.max_candidates = TQEX_PREPARED_AVG_WINDOW_MAX_CANDIDATES;
    spec.descending = plan.grouped_order_descending[0];
    spec.nulls_first = plan.grouped_order_nulls_first[0];
    spec.limit = plan.grouped_limit;
    spec.offset = plan.grouped_offset;
    spec.max_workspace_bytes = AVG_WINDOW_BUDGET;
    spec.max_transform_lut_cache_bytes = AVG_LUT_BUDGET;
    shape.avg_aggregate_index = avg_index;
    shape.count_aggregate_index = count_index;
    shape.length_output_source = transform.output_index;
    for (idx_t column = 0; column < plan.types.size(); ++column) {
        const auto source = plan.grouped_output_sources[column];
        if (source == 0) {
            if (plan.types[column] != key.logical_type) return false;
        } else if (source == 1 + avg_index) {
            if (plan.types[column].id() != LogicalTypeId::DOUBLE) return false;
        } else if (source == 1 + count_index) {
            if (plan.types[column].id() != LogicalTypeId::BIGINT) return false;
        } else return false;
        const auto type = plan.types[column].ToString();
        shape.output_signature += std::to_string(source) + ":" + std::to_string(type.size()) + ":" + type;
    }
    return true;
}

bool TryPreparePreparedAvgWindow(
    const NativePlan &plan, const NativePreparedAvgWindowShape &shape,
    const tqex_batch_state *batch, const vector<int32_t> &slots,
    int32_t raw_column_count, int64_t row_count, uint64_t snapshot_id,
    const ResidentVarcharDictionaryHandle &source_dictionary,
    const vector<ResidentVarcharDictionaryHandle> &parent_pins,
    ResidentVarcharDictionaryRegistry &registry, ResidentCacheLedger &ledger,
    shared_ptr<NativePreparedAvgWindowCache> &cache, string &reason) {
    reason.clear();
    if (!plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        plan.cuda_graph_policy != TqexFusionPolicy::AUTO || plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !batch || !snapshot_id || row_count <= 0 || row_count > TQEX_PREPARED_AVG_WINDOW_MAX_ROWS ||
        !plan.scan || !plan.scan->bind_data || plan.scan->function.name != "seq_scan") return false;
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted || !bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind.table.Cast<DuckTableEntry>().GetStorage().IsRoot() ||
        row_count != NumericCast<int64_t>(TqexGetTableTotalRows(bind.table))) return false;
    if (!source_dictionary.Valid() || source_dictionary.DeviceIndex() != plan.aggregate_backend->DeviceIndex() ||
        source_dictionary.Backend()->ModuleIdentity() != plan.aggregate_backend->ModuleIdentity() ||
        source_dictionary.Semantics() != TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        std::find_if(parent_pins.begin(), parent_pins.end(), [&](const ResidentVarcharDictionaryHandle &pin) {
            return SameSource(pin, source_dictionary);
        }) == parent_pins.end()) {
        reason = "PREPARED_AVG_SOURCE_NOT_PINNED"; return false;
    }
    auto spec = shape.spec;
    const auto bind_slot = [&](int32_t source) -> int32_t {
        return source >= 0 && NumericCast<idx_t>(source) < slots.size() ? slots[source] : -1;
    };
    spec.key_slot = bind_slot(spec.key_slot);
    spec.value_slot = bind_slot(spec.value_slot);
    if (spec.key_slot < 0 || spec.key_slot >= raw_column_count || spec.value_slot < 0 || spec.value_slot >= raw_column_count) {
        reason = "PREPARED_AVG_RAW_SOURCE_UNAVAILABLE"; return false;
    }
    spec.max_input_rows = row_count;
    string signature = "prepared-avg:utf8:v1:" + std::to_string(snapshot_id) + ":" + shape.output_signature;
    signature += ":backend=" + std::to_string(reinterpret_cast<uintptr_t>(plan.aggregate_backend.get()));
    signature += ":module=" + std::to_string(plan.aggregate_backend->ModuleIdentity()) +
                 ":device=" + std::to_string(plan.aggregate_backend->DeviceIndex());
    signature += ":source=" + std::to_string(source_dictionary.DictionaryId()) +
                 ":" + std::to_string(source_dictionary.Cardinality()) + ":" + std::to_string(source_dictionary.Semantics());
    for (int64_t value : {int64_t(shape.spec.key_slot), int64_t(spec.key_slot), int64_t(spec.key_scalar_type),
                         int64_t(shape.spec.value_slot), int64_t(spec.value_slot), int64_t(spec.value_kind),
                         int64_t(spec.descending), int64_t(spec.nulls_first), spec.min_activity_count,
                         spec.max_candidates, spec.limit, spec.offset, spec.max_input_rows})
        signature += ":" + std::to_string(value);
    // Account existing dictionary-owned LUTs for the entire registry-entry
    // lifetime, not just while an AVG program happens to pin the same tensor.
    const auto source_metrics = plan.aggregate_backend->StringDictionaryMetrics(*source_dictionary.Program());
    if (source_metrics.current_live_payload_bytes < 0)
        throw ExecutorException("PREPARED_AVG_INVALID_SOURCE_PAYLOAD");
    if (!registry.EnsurePayloadAccounted(source_dictionary,
            source_metrics.current_live_payload_bytes, reason)) return false;
    if (cache && cache->signature == signature && SameSource(cache->source_dictionary, source_dictionary)) {
        if (!cache->program || !MatchingDictionary(*cache->program, source_dictionary) ||
            !cache->reservation.Committed() || cache->reservation.Bytes() != NumericCast<idx_t>(cache->program->ReservedBytes()))
            throw InternalException("PREPARED_AVG_INVALID_CACHED_OWNER");
        return true;
    }
    auto lease = ledger.TryReserve(ResidentCacheClass::GROUPED_TOPN_PIPELINE, AVG_WINDOW_BUDGET);
    if (!lease.Valid()) { reason = "PREPARED_AVG_LEASE_UNAVAILABLE"; return false; }
    // The native factory must require an existing UTF8 LUT; it may not add
    // dictionary-owned allocations after the accounting above.
    auto program = plan.aggregate_backend->TryCreatePreparedAvgWindow(
        spec, batch, source_dictionary.Program(), snapshot_id, reason);
    if (!program) return false;
    if (!MatchingDictionary(*program, source_dictionary) || program->ReservedBytes() <= 0 ||
        program->ReservedBytes() > AVG_WINDOW_BUDGET)
        throw ExecutorException("PREPARED_AVG_INVALID_PREPARED_OWNER");
    if (!lease.Shrink(NumericCast<idx_t>(program->ReservedBytes())) || !lease.Commit()) {
        reason = "PREPARED_AVG_LEASE_COMMIT_FAILED"; return false;
    }
    auto next = make_shared_ptr<NativePreparedAvgWindowCache>();
    next->signature = std::move(signature);
    next->snapshot_id = snapshot_id;
    next->source_dictionary = source_dictionary;
    next->reservation = std::move(lease);
    next->program = std::move(program);
    cache = std::move(next);
    return true;
}

vector<vector<Value>> ExecutePreparedAvgWindowSQL(
    const NativePlan &plan, const NativePreparedAvgWindowShape &shape,
    const tqex_batch_state *batch, const NativePreparedAvgWindowCache &cache) {
    if (!plan.aggregate_backend || !cache.program || !MatchingDictionary(*cache.program, cache.source_dictionary) ||
        !cache.reservation.Committed() || cache.reservation.Bytes() != NumericCast<idx_t>(cache.program->ReservedBytes()))
        throw InternalException("PREPARED_AVG_SQL_OWNER_UNAVAILABLE");
    // No catch or alternate execution after a genuine replay/export failure.
    const auto rows = plan.aggregate_backend->ExecutePreparedAvgWindow(*cache.program, batch, cache.snapshot_id);
    vector<vector<Value>> columns(plan.types.size());
    for (idx_t column = 0; column < columns.size(); ++column) {
        const auto source = plan.grouped_output_sources[column];
        columns[column].reserve(rows.size());
        for (const auto &row : rows) {
            if (source == 0) {
                columns[column].push_back(row.key_validity
                    ? Value::BIGINT(row.key_value).DefaultCastAs(plan.types[column]) : Value(plan.types[column]));
            } else if (source == 1 + shape.avg_aggregate_index) {
                columns[column].push_back(row.avg_validity ? Value::DOUBLE(row.avg_value) : Value(LogicalType::DOUBLE));
            } else if (source == 1 + shape.count_aggregate_index) {
                columns[column].push_back(Value::BIGINT(row.activity_count));
            } else {
                throw InternalException("PREPARED_AVG_SQL_OUTPUT_MAPPING");
            }
        }
    }
    return columns;
}
} // namespace tqex
} // namespace duckdb
