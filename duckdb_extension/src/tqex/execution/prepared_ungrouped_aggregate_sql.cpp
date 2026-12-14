// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_ungrouped_aggregate_sql.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/storage/data_table.hpp"

namespace duckdb {
namespace tqex {
namespace {
constexpr int64_t BUDGET = 512LL << 20;
int32_t Carrier(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: return TQEX_BATCH_SCALAR_INT32;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP: return TQEX_BATCH_SCALAR_INT64;
    default: return 0;
    }
}
bool SameSpecs(const vector<tqex_prepared_ungrouped_aggregate_spec> &left,
               const vector<tqex_prepared_ungrouped_aggregate_spec> &right) {
    if (left.size() != right.size()) return false;
    for (idx_t i = 0; i < left.size(); ++i) {
        if (left[i].kind != right[i].kind || left[i].scalar_type != right[i].scalar_type ||
            left[i].input_slot != right[i].input_slot || left[i].reserved != right[i].reserved) return false;
    }
    return true;
}
int32_t SignedLogicalBits(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT: return TQEX_PREPARED_UNGROUPED_SIGNED8;
    case LogicalTypeId::SMALLINT: return TQEX_PREPARED_UNGROUPED_SIGNED16;
    case LogicalTypeId::INTEGER: return TQEX_PREPARED_UNGROUPED_SIGNED32;
    case LogicalTypeId::BIGINT: return TQEX_PREPARED_UNGROUPED_SIGNED64;
    default: return 0;
    }
}
bool SameSpecsV2(const vector<tqex_prepared_ungrouped_aggregate_spec_v2> &left,
                 const vector<tqex_prepared_ungrouped_aggregate_spec_v2> &right) {
    if (left.size() != right.size()) return false;
    for (idx_t i = 0; i < left.size(); ++i) {
        const auto &a = left[i]; const auto &b = right[i];
        if (a.kind != b.kind || a.scalar_type != b.scalar_type || a.input_slot != b.input_slot ||
            a.logical_input_type != b.logical_input_type || a.avg_finalize != b.avg_finalize ||
            a.reserved != b.reserved) return false;
    }
    return true;
}
} // namespace

bool TryGetPreparedUngroupedAggregateShape(const NativePlan &plan,
    NativePreparedUngroupedAggregateShape &shape, bool require_graph_auto) {
    shape = NativePreparedUngroupedAggregateShape {};
    if (plan.kind != NativePlanKind::UNGROUPED_AGGREGATE_SCAN || !plan.scan || !plan.scan->bind_data ||
        plan.scan->function.name != "seq_scan" || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        (require_graph_auto && plan.cuda_graph_policy != TqexFusionPolicy::AUTO) ||
        plan.aggregates.empty() || plan.aggregates.size() > TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_SPECS ||
        plan.types.empty() || plan.aggregate_output_indices.size() != plan.types.size() ||
        (!plan.ungrouped_affine_outputs.empty() &&
         plan.ungrouped_affine_outputs.size() != plan.types.size())) return false;
    if ((plan.scan->table_filters && !plan.scan->table_filters->filters.empty()) ||
        plan.filter_root_index >= 0 || !plan.filter_clauses.empty() || !plan.filter_input_indices.empty() ||
        plan.filter_program || !plan.string_filters.empty() || !plan.string_filter_programs.empty() ||
        !plan.expression_instructions.empty() || !plan.expression_outputs.empty() ||
        !plan.expression_output_indices.empty() || plan.expression_program || plan.fused_expression_program ||
        plan.string_case || !plan.string_transforms.empty() || !plan.varchar_dictionary_requests.empty() ||
        !plan.values.empty() || plan.join || plan.stage_graph || !plan.grouped_keys.empty() ||
        !plan.filtered_output_sources.empty()) return false;
    bool has_minmax = false, has_additive = false, has_distinct = false;
    for (const auto &aggregate : plan.aggregates) {
        has_additive |= aggregate.backend_spec.kind == TQEX_AGGREGATE_KIND_SUM ||
                        aggregate.backend_spec.kind == TQEX_AGGREGATE_KIND_AVG;
        has_distinct |= aggregate.backend_spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT;
    }
    string signature = has_additive ? "prepared-ungrouped:pristine:v2" : "prepared-ungrouped:pristine:v1";
    for (const auto &aggregate : plan.aggregates) {
        const auto &original = aggregate.backend_spec;
        if (aggregate.string_distinct || aggregate.decimal_product_sum) return false;
        const bool minmax = original.kind == TQEX_AGGREGATE_KIND_MIN || original.kind == TQEX_AGGREGATE_KIND_MAX;
        const bool count = original.kind == TQEX_AGGREGATE_KIND_COUNT_STAR || original.kind == TQEX_AGGREGATE_KIND_COUNT_VALUE;
        const bool sum = original.kind == TQEX_AGGREGATE_KIND_SUM;
        const bool average = original.kind == TQEX_AGGREGATE_KIND_AVG;
        const bool distinct = original.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT;
        if (!minmax && !count && !sum && !average && !distinct) return false;
        // COUNT(DISTINCT) resolves once at prepare over the whole immutable
        // input, so it must never join the additive (v2) lane set, whose
        // replay body is captured with input-independent shapes.
        if (distinct && has_additive) return false;
        tqex_prepared_ungrouped_aggregate_spec spec {};
        spec.kind = original.kind;
        spec.input_slot = original.input_index;
        spec.scalar_type = TQEX_BATCH_SCALAR_INT32;
        tqex_prepared_ungrouped_aggregate_spec_v2 spec_v2 {};
        if (original.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            if (original.input_index != -1 || aggregate.result_type != LogicalType::BIGINT) return false;
        } else {
            if (original.input_index < 0) return false;
            const auto source = NumericCast<idx_t>(original.input_index);
            if (source >= plan.scan->output_types.size() || source >= plan.scan->column_ids.size() ||
                plan.scan->column_ids[source].IsRowIdColumn() || plan.scan->column_ids[source].IsEmptyColumn() ||
                aggregate.input_type != plan.scan->output_types[source]) return false;
            spec.scalar_type = Carrier(aggregate.input_type);
            if (!spec.scalar_type) return false;
            if (has_additive) {
                spec_v2.logical_input_type = SignedLogicalBits(aggregate.input_type);
                if (!spec_v2.logical_input_type) return false;
                if (average) {
                    // The ungrouped lowerer preserves the direct bound input
                    // type. Cast/expression plans were rejected above, so do
                    // not infer an AVG overload from a physical INT32 carrier.
                    if (aggregate.input_type.id() == LogicalTypeId::SMALLINT)
                        spec_v2.avg_finalize = TQEX_PREPARED_UNGROUPED_AVG_DOUBLE_DIVIDE;
                    else if (aggregate.input_type.id() == LogicalTypeId::INTEGER ||
                             aggregate.input_type.id() == LogicalTypeId::BIGINT)
                        spec_v2.avg_finalize = TQEX_PREPARED_UNGROUPED_AVG_HUGEINT_LONG_DOUBLE_DIVIDE;
                    else return false;
                }
            }
            // The SQL lowerer intentionally encodes DATE/TIMESTAMP as their
            // signed storage carriers. Logical output types stay separate.
            const auto aggregate_carrier = spec.scalar_type == TQEX_BATCH_SCALAR_INT32
                ? TQEX_AGGREGATE_SCALAR_INT32 : TQEX_AGGREGATE_SCALAR_INT64;
            if (original.scalar_type != aggregate_carrier ||
                (minmax && aggregate.result_type != aggregate.input_type) ||
                (count && aggregate.result_type != LogicalType::BIGINT) ||
                (sum && aggregate.result_type != LogicalType::HUGEINT) ||
                (distinct && aggregate.result_type != LogicalType::BIGINT) ||
                (average && aggregate.result_type != LogicalType::DOUBLE)) return false;
        }
        has_minmax |= minmax;
        shape.specs.push_back(spec);
        if (has_additive) {
            spec_v2.kind = spec.kind; spec_v2.scalar_type = spec.scalar_type;
            spec_v2.input_slot = spec.input_slot;
            shape.specs_v2.push_back(spec_v2);
            signature += ":logical=" + std::to_string(spec_v2.logical_input_type) +
                ":avg=" + std::to_string(spec_v2.avg_finalize);
        }
        signature += ":agg=" + std::to_string(spec.kind) + ":" + std::to_string(spec.scalar_type) +
            ":" + std::to_string(spec.input_slot) + ":" + aggregate.input_type.ToString() +
            ":" + aggregate.result_type.ToString();
    }
    // Pure metadata-only COUNT(*) ownership stays with the statistics path;
    // COUNT(DISTINCT) has no metadata answer and must claim this program.
    if (!has_minmax && !has_additive && !has_distinct) return false;
    for (idx_t output = 0; output < plan.types.size(); ++output) {
        const auto index = plan.aggregate_output_indices[output];
        if (index >= plan.aggregates.size()) return false;
        const bool affine_output = !plan.ungrouped_affine_outputs.empty() &&
            plan.ungrouped_affine_outputs[output].base_sum_aggregate_index != DConstants::INVALID_INDEX;
        if (affine_output) {
            const auto &affine = plan.ungrouped_affine_outputs[output];
            if (index != affine.base_sum_aggregate_index ||
                affine.base_sum_aggregate_index >= plan.aggregates.size() ||
                affine.count_aggregate_index >= plan.aggregates.size() ||
                plan.types[output] != LogicalType::HUGEINT) return false;
            const auto &base = plan.aggregates[affine.base_sum_aggregate_index];
            const auto &count = plan.aggregates[affine.count_aggregate_index];
            if (base.string_distinct || base.decimal_product_sum ||
                count.string_distinct || count.decimal_product_sum ||
                base.backend_spec.kind != TQEX_AGGREGATE_KIND_SUM ||
                count.backend_spec.kind != TQEX_AGGREGATE_KIND_COUNT_VALUE ||
                base.backend_spec.input_index != count.backend_spec.input_index ||
                base.input_type != count.input_type ||
                base.result_type != LogicalType::HUGEINT ||
                count.result_type != LogicalType::BIGINT) return false;
            signature += ":out_affine=" + std::to_string(index) + ":" +
                std::to_string(affine.count_aggregate_index) + ":" +
                std::to_string(affine.constant) + ":" + plan.types[output].ToString();
        } else if (plan.types[output] != plan.aggregates[index].result_type) return false;
        shape.output_aggregate_indices.push_back(index);
        signature += ":out=" + std::to_string(index) + ":" + plan.types[output].ToString();
    }
    shape.signature = std::move(signature);
    return true;
}

bool TryPreparePreparedUngroupedAggregate(ClientContext &context, const NativePlan &plan,
    const NativePreparedUngroupedAggregateShape &shape, const tqex_batch_state *batch,
    const vector<int32_t> &slots, int32_t raw_column_count, int64_t rows,
    idx_t resident_batch_count, uint64_t snapshot, ResidentCacheLedger &ledger,
    shared_ptr<NativePreparedUngroupedAggregateCache> &cache, string &error) {
    error.clear();
    NativePreparedUngroupedAggregateShape current;
    if (!TryGetPreparedUngroupedAggregateShape(plan, current) || current.signature != shape.signature ||
        !SameSpecs(current.specs, shape.specs) || !SameSpecsV2(current.specs_v2, shape.specs_v2) ||
        current.output_aggregate_indices != shape.output_aggregate_indices) {
        error = "PREPARED_UNGROUPED_SHAPE_OR_POLICY_UNAVAILABLE"; return false;
    }
    if (!batch || !snapshot || resident_batch_count != 1 || rows < 0 ||
        rows > TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS || raw_column_count <= 0 ||
        !context.transaction.IsAutoCommit()) {
        error = "PREPARED_UNGROUPED_INVALID_COMPLETE_INPUT"; return false;
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted ||
        !bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind.table.Cast<DuckTableEntry>().GetStorage().IsRoot() ||
        !bind.table.ParentCatalog().GetCatalogVersion(context).IsValid() ||
        rows != NumericCast<int64_t>(TqexGetTableTotalRows(context, bind.table))) {
        error = "PREPARED_UNGROUPED_SNAPSHOT_NOT_IMMUTABLE_COMPLETE_ROOT"; return false;
    }
    auto specs = shape.specs;
    auto specs_v2 = shape.specs_v2;
    string signature = shape.signature + ":snapshot=" + std::to_string(snapshot) +
        ":rows=" + std::to_string(rows) + ":raw=" + std::to_string(raw_column_count) +
        ":batch=" + std::to_string(reinterpret_cast<uintptr_t>(batch)) +
        ":backend=" + std::to_string(reinterpret_cast<uintptr_t>(plan.aggregate_backend.get())) +
        ":module=" + std::to_string(plan.aggregate_backend->ModuleIdentity()) +
        ":device=" + std::to_string(plan.aggregate_backend->DeviceIndex());
    for (idx_t i = 0; i < specs.size(); ++i) {
        auto &spec = specs[i];
        if (spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) continue;
        const auto source = NumericCast<idx_t>(spec.input_slot);
        if (source >= slots.size() || slots[source] < 0 || slots[source] >= raw_column_count) {
            error = "PREPARED_UNGROUPED_RAW_SLOT_UNAVAILABLE"; return false;
        }
        spec.input_slot = slots[source];
        if (!specs_v2.empty()) specs_v2[i].input_slot = spec.input_slot;
        signature += ":slot=" + std::to_string(spec.input_slot);
    }
    if (cache && cache->signature == signature) {
        error = cache->reason;
        return cache->program && cache->backend_owner.get() == plan.aggregate_backend.get() &&
            SameSpecs(cache->program->Specs(), specs) &&
            cache->program->IsV2() == !specs_v2.empty() && SameSpecsV2(cache->program->SpecsV2(), specs_v2);
    }
    auto next = make_shared_ptr<NativePreparedUngroupedAggregateCache>();
    next->signature = std::move(signature); next->snapshot = snapshot;
    next->shape = shape; next->physical_specs = specs;
    next->physical_specs_v2 = specs_v2;
    cache = next;
    auto lease = ledger.TryReserve(ResidentCacheClass::GROUPED_TOPN_PIPELINE, BUDGET);
    if (!lease.Valid()) { error = next->reason = "PREPARED_UNGROUPED_LEASE_UNAVAILABLE"; return false; }
    auto program = specs_v2.empty() ? plan.aggregate_backend->TryCreatePreparedUngroupedAggregate(
        specs, batch, snapshot, TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS, BUDGET,
        TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY, error) :
        plan.aggregate_backend->TryCreatePreparedUngroupedAggregateV2(
        specs_v2, batch, snapshot, TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS, BUDGET,
        TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY, error);
    if (!program || !SameSpecs(program->Specs(), specs) ||
        program->IsV2() != !specs_v2.empty() || !SameSpecsV2(program->SpecsV2(), specs_v2) ||
        !lease.Shrink(NumericCast<idx_t>(program->ReservedBytes())) || !lease.Commit()) {
        next->reason = error.empty() ? "PREPARED_UNGROUPED_ADMISSION_REJECTED" : error;
        error = next->reason; return false;
    }
    next->reservation = std::move(lease); next->backend_owner = plan.aggregate_backend;
    next->program = std::move(program); next->reason = "PREPARED_UNGROUPED_READY";
    return true;
}

vector<tqex_aggregate_result> ExecutePreparedUngroupedAggregateSQL(const NativePlan &plan,
    const NativePreparedUngroupedAggregateShape &shape, const tqex_batch_state *batch,
    const NativePreparedUngroupedAggregateCache &cache) {
    NativePreparedUngroupedAggregateShape current;
    if (!cache.program || !batch || !TryGetPreparedUngroupedAggregateShape(plan, current) ||
        current.signature != shape.signature || cache.shape.signature != shape.signature ||
        current.output_aggregate_indices != shape.output_aggregate_indices ||
        cache.backend_owner.get() != plan.aggregate_backend.get() ||
        !SameSpecs(current.specs, shape.specs) || !SameSpecsV2(current.specs_v2, shape.specs_v2) ||
        !SameSpecs(cache.program->Specs(), cache.physical_specs) ||
        cache.program->IsV2() != !cache.physical_specs_v2.empty() ||
        !SameSpecsV2(cache.program->SpecsV2(), cache.physical_specs_v2)) {
        throw InternalException("PREPARED_UNGROUPED_SQL_OWNER_OR_MAPPING_MISMATCH");
    }
    auto results = plan.aggregate_backend->ExecutePreparedUngroupedAggregate(*cache.program, batch, cache.snapshot);
    if (results.size() != plan.aggregates.size()) throw InternalException("PREPARED_UNGROUPED_RESULT_ARITY_MISMATCH");
    return results;
}
} // namespace tqex
} // namespace duckdb
