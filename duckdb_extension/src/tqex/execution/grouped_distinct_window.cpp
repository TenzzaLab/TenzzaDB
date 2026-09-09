// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/grouped_distinct_window.hpp"
#include "tqex/execution/resident_batch.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/storage/data_table.hpp"
#include <array>
#include <limits>

namespace duckdb {
namespace tqex {
namespace {
constexpr int64_t WINDOW_BUDGET = 512LL << 20;
struct Shape {
    tqex_grouped_topn_v2_spec spec{};
    vector<int32_t> output_fields;
    string signature;
};
int32_t Carrier(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER: return TQEX_BATCH_SCALAR_INT32;
    case LogicalTypeId::BIGINT: return TQEX_BATCH_SCALAR_INT64;
    default: return 0;
    }
}
bool Qualify(const NativePlan &plan, const CachedResidentBatch &batch, Shape &shape) {
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend || plan.aggregate_backend->DeviceIndex() < 0 ||
        plan.cuda_graph_policy != TqexFusionPolicy::AUTO ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !plan.filter_clauses.empty() || !plan.string_filters.empty() ||
        !plan.expression_instructions.empty() || !plan.string_transforms.empty() || plan.string_case ||
        !plan.varchar_dictionary_requests.empty() || !plan.grouped_affine_outputs.empty() ||
        !plan.grouped_literal_outputs.empty() || plan.grouped_filtered_topn ||
        plan.grouped_unordered_limit || plan.grouped_ordered_full || plan.grouped_offset != 0 ||
        plan.grouped_limit <= 0 || plan.grouped_limit > TQEX_GROUPED_TOPN_V2_MAX_LIMIT ||
        plan.grouped_aggregates.size() != 4 || plan.grouped_numeric_aggregate_output_indices.size() != 4 ||
        plan.grouped_order_sources.size() != 1 || plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_descending[0] != 1 || plan.grouped_order_nulls_first.size() != 1 ||
        plan.grouped_output_sources.size() != plan.types.size() || !batch.batch ||
        batch.row_count <= 0 || batch.row_count > TQEX_GROUPED_TOPN_V2_MAX_ROWS) return false;
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || batch.row_count != NumericCast<int64_t>(bind.table.GetStorage().GetTotalRows())) return false;
    const auto keys = plan.grouped_keys.empty() ? idx_t(1) : plan.grouped_keys.size();
    if (keys > 2) return false;
    auto &spec = shape.spec;
    spec.key_count = NumericCast<int32_t>(keys);
    auto slot = [&](idx_t source, int32_t expected) -> int32_t {
        if (source >= plan.scan->output_types.size() || source >= batch.resident_slots.size() ||
            source >= plan.scan->column_ids.size() || Carrier(plan.scan->output_types[source]) != expected ||
            batch.resident_slots[source] < 0 || batch.resident_slots[source] >= batch.raw_column_count) return -1;
        return batch.resident_slots[source];
    };
    shape.signature = "grouped-distinct-window:v1";
    auto add = [&](int64_t v) { shape.signature += ":" + std::to_string(v); };
    add(keys);
    for (idx_t i = 0; i < keys; ++i) {
        const auto source = plan.grouped_keys.empty() ? plan.grouped_group_key_input_index :
                           plan.grouped_keys[i].runtime_source_index;
        if (source >= plan.scan->output_types.size()) return false;
        const auto type = Carrier(plan.scan->output_types[source]);
        if (!type || (spec.key_slots[i] = slot(source, type)) < 0) return false;
        spec.key_scalar_types[i] = type;
        add(source); add(spec.key_slots[i]); add(type);
    }
    std::array<int32_t, 4> fields{};
    std::array<bool, 4> found{};
    idx_t count_index = DConstants::INVALID_INDEX;
    for (idx_t i = 0; i < 4; ++i) {
        const auto &aggregate = plan.grouped_aggregates[i];
        const auto &a = aggregate.backend_spec;
        if (aggregate.string_min) return false;
        int kind = -1;
        switch (a.kind) {
        case TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR: kind = 0; fields[i] = 2; count_index = i; break;
        case TQEX_GROUPED_AGGREGATE_KIND_SUM: kind = 1; fields[i] = 3; break;
        case TQEX_GROUPED_AGGREGATE_KIND_AVG: kind = 2; fields[i] = 4; break;
        case TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT: kind = 3; fields[i] = 6; break;
        default: return false;
        }
        if (found[kind]) return false;
        found[kind] = true;
        add(a.kind); add(a.input_index); add(a.scalar_type);
        if (kind == 0) {
            if (a.input_index != -1) return false;
            continue;
        }
        if (a.input_index < 0 || (kind != 3 && a.scalar_type != TQEX_BATCH_SCALAR_INT32) ||
            (a.scalar_type != TQEX_BATCH_SCALAR_INT32 && a.scalar_type != TQEX_BATCH_SCALAR_INT64)) return false;
        const auto bound = slot(NumericCast<idx_t>(a.input_index), a.scalar_type);
        if (bound < 0) return false;
        add(bound);
        if (kind == 1) { spec.sum_slot = bound; spec.sum_scalar_type = a.scalar_type; }
        if (kind == 2) { spec.avg_slot = bound; spec.avg_scalar_type = a.scalar_type; }
        if (kind == 3) { spec.distinct_slot = bound; spec.distinct_scalar_type = a.scalar_type; }
    }
    if (plan.grouped_order_sources[0] != keys + count_index) return false;
    for (idx_t i = 0; i < plan.grouped_output_sources.size(); ++i) {
        const auto source = plan.grouped_output_sources[i];
        if (source >= keys + 4) return false;
        shape.output_fields.push_back(source < keys ? NumericCast<int32_t>(source) : fields[source - keys]);
        add(source);
        shape.signature += ":type=" + plan.types[i].ToString();
    }
    spec.sum_min = spec.avg_min = std::numeric_limits<int32_t>::min();
    spec.sum_max = spec.avg_max = std::numeric_limits<int32_t>::max();
    spec.max_input_rows = batch.row_count;
    spec.limit = plan.grouped_limit;
    spec.max_workspace_bytes = WINDOW_BUDGET;
    add(batch.row_count); add(spec.limit); add(plan.aggregate_backend->DeviceIndex());
    return true;
}
} // namespace

bool TryPrepareGroupedDistinctWindow(const NativePlan &plan, CachedResidentBatch &batch, ResidentCacheLedger &ledger) {
    Shape shape;
    if (!Qualify(plan, batch, shape)) return false;
    if (batch.grouped_distinct_window && batch.grouped_distinct_window->signature == shape.signature &&
        batch.grouped_distinct_window->program) return true;
    auto lease = ledger.TryReserve(ResidentCacheClass::GROUPED_TOPN_PIPELINE, WINDOW_BUDGET);
    if (!lease.Valid()) return false;
    try {
        auto cache = make_shared_ptr<NativeGroupedDistinctWindowCache>();
        cache->signature = shape.signature;
        cache->snapshot_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(batch.batch));
        string error;
        auto program = plan.aggregate_backend->TryCreateGroupedTopNV2(
            shape.spec, batch.batch, cache->snapshot_id, true, error);
        if (!program || program->ReservedBytes() < 0 ||
            !lease.Shrink(NumericCast<idx_t>(program->ReservedBytes())) || !lease.Commit()) return false;
        cache->reservation = std::move(lease);
        cache->program = std::move(program);
        batch.grouped_distinct_window = std::move(cache);
        return true;
    } catch (const std::exception &) {
        // No execution state has been skipped yet: ordinary native execution
        // remains available when preparation, capture or admission rejects.
        return false;
    }
}

vector<vector<Value>> ExecuteGroupedDistinctWindow(const NativePlan &plan, CachedResidentBatch &batch) {
    Shape shape;
    if (!Qualify(plan, batch, shape) || !batch.grouped_distinct_window ||
        batch.grouped_distinct_window->signature != shape.signature || !batch.grouped_distinct_window->program)
        throw InternalException("grouped distinct window lost qualified cached program");
    const auto &cache = *batch.grouped_distinct_window;
    const auto rows = plan.aggregate_backend->ExecuteGroupedTopNV2(*cache.program, batch.batch, cache.snapshot_id);
    vector<vector<Value>> columns(plan.types.size());
    for (idx_t c = 0; c < columns.size(); ++c) {
        for (const auto &row : rows) {
            const auto field = shape.output_fields[c];
            if (field == 4) {
                columns[c].push_back(Value::DOUBLE(row.avg_value).DefaultCastAs(plan.types[c]));
            } else {
                const auto value = field < 2 ? row.keys[field] : field == 2 ? row.count :
                                   field == 3 ? row.sum : row.distinct_count;
                columns[c].push_back(Value::BIGINT(value).DefaultCastAs(plan.types[c]));
            }
        }
    }
    return columns;
}
} // namespace tqex
} // namespace duckdb
