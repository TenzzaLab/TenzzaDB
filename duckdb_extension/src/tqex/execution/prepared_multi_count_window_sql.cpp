// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_multi_count_window_sql.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "tqex/execution/string_case_category_cache.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/storage/data_table.hpp"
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
bool MatchOwners(const NativePlan &plan, const NativePreparedMultiCountWindowProgram &program,
                 const vector<ResidentVarcharDictionaryHandle> &dictionaries) {
    const auto &domains = program.Domains();
    if (dictionaries.size() != domains.size()) return false;
    for (idx_t i = 0; i < domains.size(); ++i) {
        const auto &dictionary = dictionaries[i]; const auto &domain = domains[i];
        if (program.CaseSpec() && i == NumericCast<idx_t>(program.CaseSpec()->key_index)) {
            if (!program.CaseDictionary() || !dictionary.Valid()) return false;
            const auto &info = program.CaseDictionary()->Info();
            if (dictionary.DictionaryId() != info.source_domain.id ||
                dictionary.Cardinality() != info.source_domain.cardinality ||
                dictionary.Semantics() != info.source_domain.semantics ||
                dictionary.DeviceIndex() != info.source_domain.device_index ||
                dictionary.Backend()->ModuleIdentity() != plan.aggregate_backend->ModuleIdentity() ||
                domain.id != info.derived_domain_id || domain.cardinality != info.derived_cardinality ||
                domain.semantics != info.derived_semantics) return false;
            continue;
        }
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
bool SameCaseSpec(const tqex_prepared_multi_count_case_key_spec &a,
                  const tqex_prepared_multi_count_case_key_spec &b) {
    return a.struct_size == b.struct_size && a.abi_version == b.abi_version &&
        a.key_index == b.key_index && a.left_slot == b.left_slot && a.right_slot == b.right_slot &&
        a.source_slot == b.source_slot && a.predicate_kind == b.predicate_kind && a.reserved == b.reserved &&
        a.left_constant == b.left_constant && a.right_constant == b.right_constant;
}
bool SameOwners(const vector<ResidentVarcharDictionaryHandle> &a,
                const vector<ResidentVarcharDictionaryHandle> &b) {
    if (a.size() != b.size()) return false;
    for (idx_t i = 0; i < a.size(); ++i) {
        if (a[i].Valid() != b[i].Valid()) return false;
        if (a[i].Valid() && (!(a[i].Key() == b[i].Key()) || a[i].Program().get() != b[i].Program().get() ||
            a[i].Backend().get() != b[i].Backend().get() || a[i].DictionaryId() != b[i].DictionaryId() ||
            a[i].Cardinality() != b[i].Cardinality() || a[i].Semantics() != b[i].Semantics())) return false;
    }
    return true;
}
bool CaseShape(const NativePlan &plan) {
    if (!plan.string_case || !plan.string_case_program || plan.expression_instructions.size() != 7 ||
        plan.expression_outputs.size() != 1 || plan.expression_output_indices.size() != 1 ||
        plan.expression_input_indices.size() != 2 ||
        plan.expression_input_indices[0] >= plan.scan->output_types.size() ||
        plan.expression_input_indices[1] >= plan.scan->output_types.size()) return false;
    const auto &s = *plan.string_case;
    const idx_t sources[] = {s.cond_left_input_index, s.cond_right_input_index};
    if (sources[0] == sources[1]) return false;
    const auto &predicate_type = plan.scan->output_types[sources[0]];
    if (predicate_type != plan.scan->output_types[sources[1]] ||
        (predicate_type.id() != LogicalTypeId::INTEGER &&
         predicate_type.id() != LogicalTypeId::BIGINT)) return false;
    const auto predicate_scalar = predicate_type.id() == LogicalTypeId::BIGINT
        ? TQEX_BATCH_SCALAR_INT64
        : TQEX_BATCH_SCALAR_INT32;
    const auto expression_scalar = predicate_type.id() == LogicalTypeId::BIGINT
        ? TQEX_EXPRESSION_SCALAR_INT64
        : TQEX_EXPRESSION_SCALAR_INT32;
    if (plan.expression_input_scalar_types !=
        vector<int32_t>({predicate_scalar, predicate_scalar})) return false;
    for (idx_t i = 0; i < 2; ++i) {
        const auto source = sources[i];
        if (source >= plan.scan->output_types.size() || source >= plan.scan->column_ids.size() ||
            plan.scan->output_types[source] != predicate_type ||
            plan.scan->column_ids[source].IsRowIdColumn() || plan.scan->column_ids[source].IsEmptyColumn()) return false;
        const auto &column = plan.expression_instructions[3 * i];
        const auto &constant = plan.expression_instructions[3 * i + 1];
        const auto &equals = plan.expression_instructions[3 * i + 2];
        if (column.opcode != TQEX_EXPRESSION_OPCODE_COLUMN || column.result_type != expression_scalar ||
            column.input_index < 0 || NumericCast<idx_t>(column.input_index) >= plan.expression_input_indices.size() ||
            plan.expression_input_indices[column.input_index] != source ||
            constant.opcode != TQEX_EXPRESSION_OPCODE_CONSTANT || constant.result_type != expression_scalar ||
            constant.int64_value != 0 || equals.opcode != TQEX_EXPRESSION_OPCODE_EQUAL ||
            equals.result_type != TQEX_EXPRESSION_SCALAR_BOOL) return false;
    }
    const auto &both = plan.expression_instructions[6];
    const auto &output = plan.expression_outputs[0];
    if (both.opcode != TQEX_EXPRESSION_OPCODE_AND || both.result_type != TQEX_EXPRESSION_SCALAR_BOOL ||
        output.instruction_offset != 0 || output.instruction_count != 7 || output.result_type != TQEX_EXPRESSION_SCALAR_BOOL ||
        plan.expression_output_indices[0] != s.condition_output_index ||
        s.condition_output_index < plan.scan->output_types.size() || s.output_index < plan.scan->output_types.size() ||
        s.output_index == s.condition_output_index || s.output_index >= plan.runtime_input_count ||
        s.condition_output_index >= plan.runtime_input_count ||
        s.source_input_index >= plan.scan->output_types.size() || s.source_input_index >= plan.scan->column_ids.size() ||
        plan.scan->output_types[s.source_input_index].id() != LogicalTypeId::VARCHAR ||
        plan.scan->column_ids[s.source_input_index].IsRowIdColumn() ||
        plan.scan->column_ids[s.source_input_index].IsEmptyColumn()) return false;
    return true;
}
Value NumericValue(const LogicalType &type, int64_t value) {
    if (type.id() == LogicalTypeId::DATE) return Value::DATE(date_t(NumericCast<int32_t>(value)));
    return Value::BIGINT(value).DefaultCastAs(type);
}
} // namespace
bool TryGetPreparedMultiCountWindowShape(const NativePlan &plan, NativePreparedMultiCountWindowShape &shape,
                                        bool require_graph_auto) {
    shape = {};
    const auto count = plan.grouped_keys.size();
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan || !plan.scan->bind_data ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        (require_graph_auto && plan.cuda_graph_policy != TqexFusionPolicy::AUTO) ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED || count < 2 || count > 8 ||
        plan.grouped_aggregates.size() != 1 || plan.grouped_numeric_aggregate_output_indices != vector<idx_t>({0}) ||
        plan.fused_expression_program ||
        !plan.string_transforms.empty() || !plan.grouped_literal_outputs.empty() ||
        !plan.grouped_affine_outputs.empty() || plan.grouped_unordered_limit || plan.grouped_ordered_full ||
        plan.grouped_order_sources != vector<idx_t>({count}) ||
        plan.grouped_order_descending.size() != 1 || plan.grouped_order_nulls_first.size() != 1 ||
        plan.grouped_limit < 0 || plan.grouped_limit > 10000 || plan.grouped_offset < 0 || plan.grouped_offset > 10000 ||
        plan.grouped_output_sources.size() != plan.types.size()) return false;
    const auto &aggregate = plan.grouped_aggregates[0];
    if (aggregate.string_min || aggregate.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        aggregate.backend_spec.input_index != -1) return false;
    idx_t minute_input = DConstants::INVALID_INDEX;
    idx_t minute_output = DConstants::INVALID_INDEX;
    const bool has_expression = !plan.expression_instructions.empty() || bool(plan.expression_program);
    if (plan.string_case) {
        if (!CaseShape(plan)) return false;
        shape.has_case_key = true;
        shape.case_spec.struct_size = sizeof(shape.case_spec);
        shape.case_spec.abi_version = TQEX_PREPARED_MULTI_COUNT_CASE_KEY_VERSION;
        shape.case_spec.key_index = -1;
        shape.case_spec.left_slot = NumericCast<int32_t>(plan.string_case->cond_left_input_index);
        shape.case_spec.right_slot = NumericCast<int32_t>(plan.string_case->cond_right_input_index);
        shape.case_spec.source_slot = NumericCast<int32_t>(plan.string_case->source_input_index);
        shape.case_spec.predicate_kind =
            plan.scan->output_types[plan.string_case->cond_left_input_index].id() ==
                    LogicalTypeId::BIGINT
                ? TQEX_PREPARED_MULTI_COUNT_CASE_INT64_EQ_AND
                : TQEX_PREPARED_MULTI_COUNT_CASE_INT32_EQ_AND;
        for (auto source : plan.filter_input_indices)
            if (source >= plan.scan->output_types.size()) return false;
        for (const auto &filter : plan.string_filters)
            if (filter.input_index >= plan.scan->output_types.size()) return false;
    } else if (has_expression) {
        // This is a fixed producer contract, not general expression caching.
        // Only the original microsecond TIMESTAMP source enters the native
        // prepare API; the query-local derived output slot is never consumed.
        if (plan.expression_instructions.size() != 2 || plan.expression_outputs.size() != 1 ||
            plan.expression_input_indices.size() != 1 || plan.expression_output_indices.size() != 1 ||
            plan.expression_input_scalar_types != vector<int32_t>({TQEX_BATCH_SCALAR_INT64})) return false;
        const auto &column = plan.expression_instructions[0];
        const auto &extract = plan.expression_instructions[1];
        const auto &output = plan.expression_outputs[0];
        if (column.opcode != TQEX_EXPRESSION_OPCODE_COLUMN || column.result_type != TQEX_EXPRESSION_SCALAR_TIMESTAMP ||
            column.input_index != 0 || extract.opcode != TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE ||
            extract.result_type != TQEX_EXPRESSION_SCALAR_INT64 || output.instruction_offset != 0 ||
            output.instruction_count != 2 || output.result_type != TQEX_EXPRESSION_SCALAR_INT64) return false;
        minute_input = plan.expression_input_indices[0];
        minute_output = plan.expression_output_indices[0];
        if (minute_input >= plan.scan->output_types.size() || minute_input >= plan.scan->column_ids.size() ||
            plan.scan->output_types[minute_input].id() != LogicalTypeId::TIMESTAMP ||
            plan.scan->column_ids[minute_input].IsRowIdColumn() || plan.scan->column_ids[minute_input].IsEmptyColumn() ||
            minute_output < plan.scan->output_types.size() || minute_output >= plan.runtime_input_count) return false;
        // The caller will skip the row expression during warm replay. Filters
        // must therefore consume raw inputs, never its query-local output.
        for (auto source : plan.filter_input_indices)
            if (source >= plan.scan->output_types.size()) return false;
        for (const auto &filter : plan.string_filters)
            if (filter.input_index >= plan.scan->output_types.size()) return false;
    } else if (!plan.expression_outputs.empty() || !plan.expression_input_indices.empty() ||
               !plan.expression_output_indices.empty()) {
        return false;
    }
    auto &window = shape.spec.window;
    window.key_count = NumericCast<int32_t>(count);
    window.descending = plan.grouped_order_descending[0];
    if (window.descending != 0 && window.descending != 1) return false;
    window.limit = plan.grouped_limit; window.offset = plan.grouped_offset;
    shape.spec.max_workspace_bytes = BUDGET;
    shape.key_transforms.assign(count, TQEX_PREPARED_MULTI_COUNT_KEY_RAW);
    for (idx_t i = 0; i < count; ++i) {
        const auto &key = plan.grouped_keys[i]; const auto source = key.runtime_source_index;
        if (shape.has_case_key && source == plan.string_case->output_index) {
            if (shape.case_spec.key_index >= 0 || key.dictionary_kind != NativeGroupedKeySpec::DictionaryKind::STRING_CASE ||
                key.logical_type.id() != LogicalTypeId::VARCHAR ||
                key.dictionary_source_index != plan.string_case->source_input_index) return false;
            shape.case_spec.key_index = NumericCast<int32_t>(i);
            window.keys[i] = {shape.case_spec.source_slot, TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING, 0};
            continue;
        }
        if (has_expression && source == minute_output) {
            if (key.logical_type.id() != LogicalTypeId::BIGINT ||
                key.dictionary_kind != NativeGroupedKeySpec::DictionaryKind::NONE) return false;
            window.keys[i] = {NumericCast<int32_t>(minute_input), TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64, 0};
            shape.key_transforms[i] = TQEX_PREPARED_MULTI_COUNT_KEY_EXTRACT_MINUTE_TIMESTAMP;
            shape.has_key_transforms = true;
            continue;
        }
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
    if (has_expression && !shape.has_key_transforms && !shape.has_case_key) return false;
    if (shape.has_case_key) {
        if (shape.case_spec.key_index < 0 || shape.has_key_transforms) return false;
        shape.output_signature += ":case=" + std::to_string(shape.case_spec.key_index) + ":" +
            std::to_string(shape.case_spec.left_slot) + ":" + std::to_string(shape.case_spec.right_slot) + ":" +
            std::to_string(shape.case_spec.source_slot) + ":eq0-and-eq0:empty:abi1:kind=" +
            std::to_string(shape.case_spec.predicate_kind);
    }
    for (idx_t i = 0; i < plan.types.size(); ++i) {
        const auto source = plan.grouped_output_sources[i];
        if (source > count || (source < count && plan.types[i] != plan.grouped_keys[source].logical_type) ||
            (source == count && plan.types[i].id() != LogicalTypeId::BIGINT)) return false;
        shape.output_signature += ":output=" + std::to_string(source) + ":" + plan.types[i].ToString();
    }
    return true;
}
bool TryPreparePreparedMultiCountWindow(const NativePlan &plan, const NativePreparedMultiCountWindowShape &shape,
    const tqex_batch_state *batch, const vector<int32_t> &slots, int32_t raw_column_count, int64_t rows,
    uint64_t snapshot, vector<ResidentVarcharDictionaryHandle> dictionaries, ResidentCacheLedger &ledger,
    shared_ptr<NativePreparedMultiCountWindowCache> &cache, string &error,
    const vector<ResidentVarcharDictionaryHandle> *parent_pins,
    shared_ptr<NativeStringCaseCategoryCache> *case_category_cache,
    bool complete_filtered_input) {
    error.clear();
    if (!plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        plan.cuda_graph_policy != TqexFusionPolicy::AUTO ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED) {
        error = "PREPARED_MULTI_COUNT_GRAPH_POLICY_DISABLED"; return false;
    }
    if (!batch || !snapshot || rows <= 0 || rows > TQEX_PREPARED_MULTI_COUNT_WINDOW_MAX_ROWS ||
        dictionaries.size() != NumericCast<idx_t>(shape.spec.window.key_count) ||
        shape.key_transforms.size() != dictionaries.size()) {
        error = "PREPARED_MULTI_COUNT_INVALID_INPUT_METADATA"; return false;
    }
    NativePreparedMultiCountWindowShape observed_shape;
    if (!TryGetPreparedMultiCountWindowShape(plan, observed_shape) ||
        observed_shape.output_signature != shape.output_signature ||
        observed_shape.has_case_key != shape.has_case_key ||
        (shape.has_case_key && !SameCaseSpec(observed_shape.case_spec, shape.case_spec))) {
        error = "PREPARED_MULTI_COUNT_CASE_SHAPE_MISMATCH"; return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    // ``complete_filtered_input`` is only set by callers that materialized the
    // plan's immutable literal filters into this dense batch, so the row count
    // deliberately differs from the table row count.
    if (!bind.table.IsDuckTable() ||
        (!complete_filtered_input &&
         rows != NumericCast<int64_t>(TqexGetTableTotalRows(bind.table)))) {
        error = "PREPARED_MULTI_COUNT_INCOMPLETE_INPUT"; return false;
    }
    auto spec = shape.spec; spec.max_input_rows = rows;
    string signature = "prepared-multi-count:v1:" + std::to_string(snapshot) + shape.output_signature +
        ":backend=" + std::to_string(plan.aggregate_backend->ModuleIdentity()) +
        ":device=" + std::to_string(plan.aggregate_backend->DeviceIndex());
    for (int32_t i = 0; i < spec.window.key_count; ++i) {
        auto &key = spec.window.keys[i]; const auto source = key.slot;
        if (source < 0 || NumericCast<idx_t>(source) >= slots.size() || slots[source] < 0 || slots[source] >= raw_column_count)
            { error = "PREPARED_MULTI_COUNT_SOURCE_OUTSIDE_RAW_COLUMNS"; return false; }
        key.slot = slots[source];
        signature += ":key=" + std::to_string(source) + ":" + std::to_string(key.slot) +
            ":" + std::to_string(key.scalar_type) + ":" + std::to_string(key.nulls_first) +
            ":transform=" + std::to_string(shape.key_transforms[i]);
        const auto &dictionary = dictionaries[i];
        if (key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
            if (!dictionary.Valid()) { error = "PREPARED_MULTI_COUNT_DICTIONARY_OWNER_UNAVAILABLE"; return false; }
            signature += ":domain=" + std::to_string(dictionary.DictionaryId()) + ":" +
                std::to_string(dictionary.Cardinality()) + ":" + std::to_string(dictionary.Semantics()) +
                ":owner=" + std::to_string(reinterpret_cast<uintptr_t>(dictionary.Program().get()));
        } else if (dictionary.Valid()) { error = "PREPARED_MULTI_COUNT_UNEXPECTED_DICTIONARY_OWNER"; return false; }
    }
    auto case_spec = shape.case_spec;
    shared_ptr<NativeStringCaseDictionaryResult> case_dictionary;
    if (shape.has_case_key) {
        if (!parent_pins || !case_category_cache || !plan.string_case_program) {
            error = "PREPARED_MULTI_COUNT_CASE_OWNER_UNAVAILABLE"; return false;
        }
        for (auto *slot : {&case_spec.left_slot, &case_spec.right_slot, &case_spec.source_slot}) {
            if (*slot < 0 || NumericCast<idx_t>(*slot) >= slots.size() || slots[*slot] < 0 || slots[*slot] >= raw_column_count) {
                error = "PREPARED_MULTI_COUNT_CASE_SOURCE_NOT_RAW"; return false;
            }
            *slot = slots[*slot];
        }
        const auto &source = dictionaries[case_spec.key_index];
        case_dictionary = TryGetCachedStringCaseCategoryPayload(plan.aggregate_backend,
            *plan.string_case_program, source, *parent_pins, batch, case_spec.source_slot,
            ledger, *case_category_cache, error);
        if (!case_dictionary) return false;
        const auto &info = case_dictionary->Info();
        signature += ":case-input=" + std::to_string(case_spec.left_slot) + ":" +
            std::to_string(case_spec.right_slot) + ":" + std::to_string(case_spec.source_slot) +
            ":" + std::to_string(case_spec.left_constant) + ":" + std::to_string(case_spec.right_constant) +
            ":" + std::to_string(case_spec.predicate_kind) + ":metadata=" +
            std::to_string(reinterpret_cast<uintptr_t>(case_dictionary.get())) + ":derived=" +
            std::to_string(info.derived_domain_id) + ":" + std::to_string(info.derived_cardinality) + ":" +
            std::to_string(info.derived_semantics) + ":lineage=" + std::to_string(info.lineage_version);
    }
    signature += ":window=" + std::to_string(spec.window.descending) + ":" +
        std::to_string(spec.window.limit) + ":" + std::to_string(spec.window.offset) + ":" + std::to_string(rows);
    if (cache && cache->signature == signature) {
        error = cache->reason;
        if (!cache->program) return false;
        if (cache->program->KeyTransforms() != shape.key_transforms ||
            !MatchOwners(plan, *cache->program, dictionaries) || !SameOwners(cache->dictionaries, dictionaries) ||
            cache->case_dictionary.get() != case_dictionary.get() ||
            (shape.has_case_key && (!cache->program->CaseSpec() ||
             !SameCaseSpec(*cache->program->CaseSpec(), case_spec))))
            throw InternalException("prepared multi COUNT cached producer/domain owner changed");
        return true;
    }
    auto next = make_shared_ptr<NativePreparedMultiCountWindowCache>();
    next->signature = std::move(signature); next->snapshot = snapshot; next->shape = shape;
    next->physical_case_spec = case_spec;
    cache = next; // Bound failed admissions to this signature too.
    auto lease = ledger.TryReserve(ResidentCacheClass::GROUPED_TOPN_PIPELINE, BUDGET);
    if (!lease.Valid()) { error = next->reason = "PREPARED_MULTI_COUNT_LEASE_UNAVAILABLE"; return false; }
    try {
        auto program = plan.aggregate_backend->TryCreatePreparedMultiCountWindow(spec, batch, snapshot, error,
            shape.has_key_transforms ? &shape.key_transforms : nullptr,
            shape.has_case_key ? &case_spec : nullptr, case_dictionary);
        if (!program || program->KeyTransforms() != shape.key_transforms || !MatchOwners(plan, *program, dictionaries) ||
            (shape.has_case_key && (!program->CaseSpec() || !SameCaseSpec(*program->CaseSpec(), case_spec) ||
             program->CaseDictionary().get() != case_dictionary.get())) ||
            !lease.Shrink(NumericCast<idx_t>(program->ReservedBytes())) || !lease.Commit()) {
            next->reason = error.empty() ? "PREPARED_MULTI_COUNT_ADMISSION_REJECTED" : error; return false;
        }
        next->reservation = std::move(lease); next->dictionaries = std::move(dictionaries);
        next->case_dictionary = std::move(case_dictionary);
        next->program = std::move(program); next->reason = "PREPARED_MULTI_COUNT_WINDOW_READY";
        return true;
    } catch (const std::exception &exception) { error = next->reason = exception.what(); return false; }
}
vector<vector<Value>> ExecutePreparedMultiCountWindowSQL(const NativePlan &plan,
    const NativePreparedMultiCountWindowShape &shape, const tqex_batch_state *batch,
    const NativePreparedMultiCountWindowCache &cache) {
    if (!cache.program || !MatchOwners(plan, *cache.program, cache.dictionaries))
        throw InternalException("prepared multi COUNT SQL lost domain owners");
    NativePreparedMultiCountWindowShape current;
    if (!TryGetPreparedMultiCountWindowShape(plan, current) ||
        current.output_signature != cache.shape.output_signature ||
        current.spec.window.key_count != cache.shape.spec.window.key_count ||
        current.spec.window.descending != cache.shape.spec.window.descending ||
        current.spec.window.limit != cache.shape.spec.window.limit ||
        current.spec.window.offset != cache.shape.spec.window.offset ||
        current.has_key_transforms != cache.shape.has_key_transforms ||
        current.has_case_key != cache.shape.has_case_key || current.has_case_key != shape.has_case_key ||
        (current.has_case_key && (!SameCaseSpec(current.case_spec, cache.shape.case_spec) ||
         !SameCaseSpec(shape.case_spec, current.case_spec) || !cache.program->CaseSpec() ||
         !SameCaseSpec(*cache.program->CaseSpec(), cache.physical_case_spec) ||
         cache.program->CaseDictionary().get() != cache.case_dictionary.get())) ||
        current.key_transforms != cache.shape.key_transforms || current.key_transforms != cache.program->KeyTransforms() ||
        shape.has_key_transforms != current.has_key_transforms || shape.key_transforms != current.key_transforms ||
        shape.output_signature != current.output_signature ||
        shape.spec.window.key_count != current.spec.window.key_count)
        throw InternalException("prepared multi COUNT SQL output shape changed");
    for (int32_t i = 0; i < current.spec.window.key_count; ++i) {
        const auto &key = current.spec.window.keys[i], &expected = cache.shape.spec.window.keys[i];
        if (key.slot != expected.slot || key.scalar_type != expected.scalar_type || key.nulls_first != expected.nulls_first ||
            shape.spec.window.keys[i].slot != key.slot || shape.spec.window.keys[i].scalar_type != key.scalar_type)
            throw InternalException("prepared multi COUNT SQL source shape changed");
    }
    const auto rows = plan.aggregate_backend->ExecutePreparedMultiCountWindow(*cache.program, batch, cache.snapshot);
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
        const auto &domain = cache.program->Domains()[key];
        NativeStringDictionarySelectedValues chunk;
        if (shape.has_case_key && key == NumericCast<idx_t>(shape.case_spec.key_index)) {
            if (!cache.case_dictionary) throw InternalException("prepared CASE decoder owner disappeared");
            auto selected = plan.aggregate_backend->ExportStringCaseDictionarySelected(
                *cache.case_dictionary, codes, validity, budget.RemainingBytes());
            if (selected.category_codes != codes) throw InternalException("prepared CASE decoder codes differ");
            chunk.domain.id = domain.id;
            chunk.domain.cardinality = domain.cardinality;
            chunk.domain.semantics = domain.semantics;
            chunk.domain.device_index = plan.aggregate_backend->DeviceIndex();
            chunk.offsets = std::move(selected.offsets);
            chunk.bytes = std::move(selected.bytes);
            chunk.validity = std::move(selected.validity);
        } else {
            chunk = dictionary.Backend()->ExportSelectedStringDictionary(
                *dictionary.Program(), codes, validity, budget.RemainingBytes());
        }
        if (chunk.domain.id != domain.id || chunk.domain.cardinality != domain.cardinality ||
            chunk.domain.semantics != domain.semantics || chunk.validity != validity ||
            chunk.offsets.size() != end - first + 1)
            throw InternalException("prepared multi COUNT decoded domain/output differs");
        budget.PreflightAndReserve(NumericCast<int64_t>(chunk.bytes.size()), "prepared multi COUNT strings");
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
