// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/row_topn_window.hpp"
#include "tqex/execution/numeric_order_rank_cache.hpp"
#include "tqex/execution/resident_batch.hpp"
#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/storage/data_table.hpp"
#include <limits>

namespace duckdb {
namespace tqex {
namespace {
constexpr int64_t PROGRAM_BUDGET = 512LL << 20;
constexpr int64_t OUTPUT_STRING_BUDGET = 64LL << 20;
int64_t CheckedAdd(int64_t left, int64_t right) {
    if (left < 0 || right < 0 || left > std::numeric_limits<int64_t>::max() - right)
        throw OutOfMemoryException("row Top-N output admission byte count overflow");
    return left + right;
}
int64_t CheckedMultiply(int64_t value, int64_t factor) {
    if (value < 0 || factor < 0 ||
        (factor != 0 && value > std::numeric_limits<int64_t>::max() / factor))
        throw OutOfMemoryException("row Top-N output admission byte count overflow");
    return value * factor;
}
struct Shape {
    tqex_row_topn_pipeline_spec spec {};
    tqex_multi_key_count_once_spec rank_spec {};
    string signature;
};
int32_t Carrier(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return TQEX_BATCH_SCALAR_INT32;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: return TQEX_BATCH_SCALAR_INT64;
    case LogicalTypeId::VARCHAR: return TQEX_BATCH_SCALAR_STRING;
    default: return 0;
    }
}
bool Qualify(const NativePlan &plan, const CachedResidentBatch &batch, Shape &shape) {
    if (plan.kind != NativePlanKind::ORDERED_FILTERED_SCAN ||
        !plan.ordered_persistent_topn_eligible || plan.ordered_late_materialized ||
        !plan.scan || !plan.scan->bind_data || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 || plan.cuda_graph_policy != TqexFusionPolicy::AUTO ||
        !plan.expression_instructions.empty() || plan.expression_program || plan.fused_expression_program ||
        !plan.string_transforms.empty() || plan.string_case ||
        plan.ordered_sort_keys.empty() || plan.ordered_sort_keys.size() > 2 ||
        plan.types.size() != 1 || plan.types[0].id() != LogicalTypeId::VARCHAR ||
        plan.ordered_output_sources.size() != 1 || !batch.batch || !batch.dictionary_sidecars_retained ||
        batch.row_count <= 0 || batch.row_count > TQEX_ROW_TOPN_PIPELINE_MAX_ROWS ||
        plan.ordered_limit <= 0 || plan.ordered_offset < 0 ||
        plan.ordered_limit > TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS ||
        plan.ordered_offset > TQEX_ROW_TOPN_PIPELINE_MAX_WINDOW - plan.ordered_limit) return false;
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() ||
        batch.row_count != NumericCast<int64_t>(TqexGetTableTotalRows(bind.table))) return false;
    shape.signature = "row-topn-window:v1";
    auto add = [&](int64_t value) { shape.signature += ":" + std::to_string(value); };
    auto slot = [&](idx_t source, int32_t type) {
        if (source >= plan.scan->output_types.size() || source >= batch.resident_slots.size() ||
            source >= plan.scan->column_ids.size() || Carrier(plan.scan->output_types[source]) != type ||
            batch.resident_slots[source] < 0 || batch.resident_slots[source] >= batch.raw_column_count)
            return int32_t(-1);
        return batch.resident_slots[source];
    };
    auto &spec = shape.spec;
    spec.key_count = NumericCast<int32_t>(plan.ordered_sort_keys.size());
    shape.rank_spec.key_count = spec.key_count;
    add(spec.key_count);
    for (int32_t i = 0; i < spec.key_count; ++i) {
        const auto &key = plan.ordered_sort_keys[i];
        const auto type = Carrier(key.type);
        const auto source_slot = slot(key.source_index, type);
        if (!type || source_slot < 0 || (key.order_type != 0 && key.order_type != 1) ||
            (key.null_order != 0 && key.null_order != 1)) return false;
        spec.keys[i] = {source_slot, type, key.order_type, key.null_order};
        shape.rank_spec.keys[i].slot = source_slot;
        shape.rank_spec.keys[i].scalar_type = type == TQEX_BATCH_SCALAR_INT32
            ? TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 : type == TQEX_BATCH_SCALAR_INT64
            ? TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 : 0;
        add(key.source_index); add(source_slot); add(type); add(key.order_type); add(key.null_order);
    }
    spec.payload_slot = slot(plan.ordered_output_sources[0], TQEX_BATCH_SCALAR_STRING);
    if (spec.payload_slot < 0) return false;
    spec.payload_scalar_type = TQEX_BATCH_SCALAR_STRING;
    spec.max_input_rows = batch.row_count;
    spec.limit = plan.ordered_limit;
    spec.offset = plan.ordered_offset;
    spec.max_prepare_estimated_bytes = PROGRAM_BUDGET;
    spec.max_retained_bytes = PROGRAM_BUDGET;
    add(spec.payload_slot); add(spec.limit); add(spec.offset); add(batch.row_count);
    add(plan.aggregate_backend->DeviceIndex());
    return true;
}
} // namespace

bool TryPrepareRowTopNWindow(const NativePlan &plan, CachedResidentBatch &batch,
                            ResidentCacheLedger &ledger) {
    Shape shape;
    if (!Qualify(plan, batch, shape)) return false;
    if (batch.row_topn_window && batch.row_topn_window->signature == shape.signature)
        return static_cast<bool>(batch.row_topn_window->program);
    auto cache = make_shared_ptr<NativeRowTopNWindowCache>();
    cache->signature = shape.signature;
    cache->snapshot_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(batch.batch));
    // Bound both successful and rejected programs to one current signature.
    batch.row_topn_window = cache;
    try {
        auto ranks = PrepareCachedNumericOrderRanks(
            *plan.aggregate_backend, batch.batch, batch.row_count, batch.raw_column_count,
            shape.rank_spec, ledger, batch.numeric_order_ranks);
        for (int32_t i = 0; i < shape.spec.key_count; ++i) {
            if (shape.spec.keys[i].scalar_type != TQEX_BATCH_SCALAR_STRING && !ranks[i]) {
                cache->reason = "ROW_TOPN_WINDOW_NUMERIC_RANK_UNAVAILABLE";
                return false;
            }
        }
        auto lease = ledger.TryReserve(ResidentCacheClass::GROUPED_TOPN_PIPELINE, PROGRAM_BUDGET);
        if (!lease.Valid()) {
            cache->reason = "ROW_TOPN_WINDOW_BUDGET_REJECTED";
            return false;
        }
        auto program = plan.aggregate_backend->TryCreateRowTopNPipeline(
            shape.spec, batch.batch, ranks, cache->snapshot_id, cache->reason);
        if (!program || !lease.Shrink(NumericCast<idx_t>(program->ReservedBytes())) || !lease.Commit())
            return false;
        cache->reservation = std::move(lease);
        cache->program = std::move(program);
        cache->reason = "ROW_TOPN_WINDOW_READY";
        return true;
    } catch (const std::exception &exception) {
        cache->reason = exception.what();
        return false;
    }
}

NativeRowTopNWindowOutput ExecuteRowTopNWindow(
    const NativePlan &plan, CachedResidentBatch &batch,
    const ResidentVarcharDictionaryHandle &dictionary, ResidentCacheLedger &ledger) {
    Shape shape;
    if (!Qualify(plan, batch, shape) || !batch.row_topn_window ||
        batch.row_topn_window->signature != shape.signature || !batch.row_topn_window->program)
        throw InternalException("row Top-N window lost its qualified program");
    const auto &cache = *batch.row_topn_window;
    const auto &expected = cache.program->PayloadDomain();
    if (!dictionary.Valid() || dictionary.DictionaryId() != expected.id ||
        dictionary.Cardinality() != expected.cardinality || dictionary.Semantics() != expected.semantics ||
        dictionary.Backend()->ModuleIdentity() != plan.aggregate_backend->ModuleIdentity() ||
        dictionary.Backend()->DeviceIndex() != plan.aggregate_backend->DeviceIndex())
        throw InternalException("row Top-N window payload decoder domain mismatch");
    NativeRowTopNWindowOutput output;
    // The native estimate includes dictionary-owned inputs (already leased),
    // GPU output and gather workspace. Add both transient host byte copies and
    // bounded row/code/offset staging; host-mirror decoding may need less.
    const auto dictionary_metrics = dictionary.Backend()->StringDictionaryMetrics(*dictionary.Program());
    const auto estimate = dictionary.Backend()->EstimateStringDictionaryLivePayload(
        *dictionary.Program(), TQEX_STRING_DICTIONARY_WORKSPACE_EXPORT,
        shape.spec.limit, OUTPUT_STRING_BUDGET);
    if (dictionary_metrics.current_live_payload_bytes < 0 ||
        estimate < dictionary_metrics.current_live_payload_bytes)
        throw InternalException("row Top-N selected export estimate is below its resident inputs");
    const auto transient_native = estimate - dictionary_metrics.current_live_payload_bytes;
    const auto staging = CheckedAdd(CheckedMultiply(shape.spec.limit, 128), 4096);
    const auto allowance = CheckedAdd(transient_native,
        CheckedAdd(CheckedMultiply(OUTPUT_STRING_BUDGET, 2), staging));
    output.reservation = ledger.TryReserveQueryLive(NumericCast<idx_t>(allowance));
    if (!output.reservation.Valid()) throw OutOfMemoryException("row Top-N window output budget rejected");
    {
    tqex_dictionary_domain domain {};
    const auto rows = plan.aggregate_backend->ExecuteRowTopNPipeline(
        *cache.program, batch.batch, cache.snapshot_id, domain);
    if (domain.id != expected.id || domain.cardinality != expected.cardinality ||
        domain.semantics != expected.semantics)
        throw InternalException("row Top-N window exported dictionary domain mismatch");
    vector<int32_t> codes;
    vector<uint8_t> validity;
    codes.reserve(rows.size()); validity.reserve(rows.size());
    for (const auto &row : rows) {
        codes.push_back(NumericCast<int32_t>(row.payload_value));
        validity.push_back(NumericCast<uint8_t>(row.payload_valid));
    }
    auto decoded = dictionary.Backend()->ExportSelectedStringDictionary(
        *dictionary.Program(), codes, validity, OUTPUT_STRING_BUDGET);
    if (decoded.domain.id != expected.id || decoded.domain.cardinality != expected.cardinality ||
        decoded.domain.semantics != expected.semantics || decoded.validity != validity ||
        decoded.offsets.size() != rows.size() + 1)
        throw InternalException("row Top-N window decoded output contract differs");
    output.column.scalar_type = TQEX_SORT_SCALAR_STRING;
    output.column.offsets = std::move(decoded.offsets);
    output.column.bytes = std::move(decoded.bytes);
    output.column.validity = std::move(decoded.validity);
    } // Release native export, bounded row/code staging and other temporaries.
    const auto retained = CheckedAdd(
        CheckedMultiply(NumericCast<int64_t>(output.column.offsets.size()), sizeof(int64_t)),
        CheckedAdd(NumericCast<int64_t>(output.column.bytes.size()),
                   NumericCast<int64_t>(output.column.validity.size())));
    if (!output.reservation.Shrink(NumericCast<idx_t>(retained)))
        throw InternalException("row Top-N window output lease exceeds admission");
    return output;
}
} // namespace tqex
} // namespace duckdb
