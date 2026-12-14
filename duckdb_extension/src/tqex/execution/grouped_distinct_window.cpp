// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/grouped_distinct_window.hpp"
#include "tqex/execution/resident_batch.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/storage/data_table.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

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
// One rejection term per disjunct so a trace can name the first failure. The
// accept set is exactly the former conjunction.
bool Qualify(const NativePlan &plan, const CachedResidentBatch &batch, Shape &shape,
             string *reason) {
    auto reject = [&](const char *detail) {
        if (reason) {
            *reason = detail;
        }
        return false;
    };
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0) {
        return reject("SHAPE_NOT_GROUPED_SCAN");
    }
    if (plan.cuda_graph_policy != TqexFusionPolicy::AUTO) return reject("GRAPH_POLICY_NOT_AUTO");
    if (plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED) return reject("UPDATE_MANY_REQUIRED");
    if (!plan.filter_clauses.empty()) return reject("HAS_NUMERIC_FILTER_CLAUSES");
    if (!plan.string_filters.empty()) return reject("HAS_STRING_FILTERS");
    if (!plan.expression_instructions.empty()) return reject("HAS_ROW_EXPRESSIONS");
    if (!plan.string_transforms.empty() || plan.string_case) return reject("HAS_STRING_TRANSFORM_OR_CASE");
    if (!plan.varchar_dictionary_requests.empty()) return reject("HAS_VARCHAR_DICTIONARY_REQUESTS");
    if (!plan.grouped_affine_outputs.empty() || !plan.grouped_literal_outputs.empty()) {
        return reject("HAS_AFFINE_OR_LITERAL_OUTPUTS");
    }
    if (plan.grouped_filtered_topn) return reject("FILTERED_TOPN");
    if (plan.grouped_unordered_limit) return reject("UNORDERED_LIMIT");
    if (plan.grouped_ordered_full) return reject("ORDERED_FULL_OUTPUT");
    if (plan.grouped_offset != 0) return reject("OFFSET_NOT_ZERO");
    if (plan.grouped_limit <= 0 || plan.grouped_limit > TQEX_GROUPED_TOPN_V2_MAX_LIMIT) {
        return reject("LIMIT_OUT_OF_RANGE");
    }
    if (plan.grouped_aggregates.size() != 4) return reject("AGGREGATE_COUNT_NOT_FOUR");
    if (plan.grouped_numeric_aggregate_output_indices.size() != 4) {
        return reject("NUMERIC_AGGREGATE_OUTPUT_COUNT_NOT_FOUR");
    }
    if (plan.grouped_order_sources.size() != 1 || plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_nulls_first.size() != 1) {
        return reject("ORDER_ARITY");
    }
    if (plan.grouped_order_descending[0] != 1) return reject("ORDER_NOT_DESCENDING");
    if (plan.grouped_output_sources.size() != plan.types.size()) return reject("OUTPUT_SOURCE_ARITY");
    if (!batch.batch) return reject("NO_RESIDENT_BATCH");
    if (batch.row_count <= 0 || batch.row_count > TQEX_GROUPED_TOPN_V2_MAX_ROWS) {
        return reject("ROW_COUNT_OUT_OF_RANGE");
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() ||
        batch.row_count != NumericCast<int64_t>(TqexGetTableTotalRows(bind.table))) {
        return reject("RESIDENT_ROWS_NOT_TABLE_ROWS");
    }
    const auto keys = plan.grouped_keys.empty() ? idx_t(1) : plan.grouped_keys.size();
    if (keys > 2) return reject("KEY_COUNT_ABOVE_TWO");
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
        if (source >= plan.scan->output_types.size()) return reject("KEY_SOURCE_OUT_OF_RANGE");
        const auto type = Carrier(plan.scan->output_types[source]);
        if (!type) return reject("KEY_CARRIER_UNSUPPORTED");
        if ((spec.key_slots[i] = slot(source, type)) < 0) return reject("KEY_SLOT_UNSUPPORTED");
        spec.key_scalar_types[i] = type;
        add(source); add(spec.key_slots[i]); add(type);
    }
    std::array<int32_t, 4> fields{};
    std::array<bool, 4> found{};
    idx_t count_index = DConstants::INVALID_INDEX;
    for (idx_t i = 0; i < 4; ++i) {
        const auto &aggregate = plan.grouped_aggregates[i];
        const auto &a = aggregate.backend_spec;
        if (aggregate.string_min) return reject("STRING_MIN_UNSUPPORTED");
        int kind = -1;
        switch (a.kind) {
        case TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR: kind = 0; fields[i] = 2; count_index = i; break;
        case TQEX_GROUPED_AGGREGATE_KIND_SUM: kind = 1; fields[i] = 3; break;
        case TQEX_GROUPED_AGGREGATE_KIND_AVG: kind = 2; fields[i] = 4; break;
        case TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT: kind = 3; fields[i] = 6; break;
        default: return reject("AGG_KIND_UNSUPPORTED");
        }
        if (found[kind]) return reject("DUPLICATE_AGG_KIND");
        found[kind] = true;
        add(a.kind); add(a.input_index); add(a.scalar_type);
        if (kind == 0) {
            if (a.input_index != -1) return reject("COUNT_STAR_HAS_INPUT");
            continue;
        }
        if (a.input_index < 0 || (a.scalar_type != TQEX_BATCH_SCALAR_INT32 &&
                                  a.scalar_type != TQEX_BATCH_SCALAR_INT64)) {
            if (reason) {
                *reason = "AGG_SCALAR_TYPE_UNSUPPORTED kind=" + std::to_string(a.kind) +
                          " scalar=" + std::to_string(a.scalar_type) + " idx=" +
                          std::to_string(a.input_index) + " plan_type=" + plan.types[i].ToString();
            }
            return false;
        }
        const auto bound = slot(NumericCast<idx_t>(a.input_index), a.scalar_type);
        if (bound < 0) return reject("AGG_SLOT_UNSUPPORTED");
        add(bound);
        if (kind == 1) { spec.sum_slot = bound; spec.sum_scalar_type = a.scalar_type; }
        if (kind == 2) { spec.avg_slot = bound; spec.avg_scalar_type = a.scalar_type; }
        if (kind == 3) { spec.distinct_slot = bound; spec.distinct_scalar_type = a.scalar_type; }
    }
    if (plan.grouped_order_sources[0] != keys + count_index) return reject("ORDER_SOURCE_NOT_COUNT_STAR");
    for (idx_t i = 0; i < plan.grouped_output_sources.size(); ++i) {
        const auto source = plan.grouped_output_sources[i];
        if (source >= keys + 4) return reject("OUTPUT_SOURCE_OUT_OF_RANGE");
        shape.output_fields.push_back(source < keys ? NumericCast<int32_t>(source) : fields[source - keys]);
        add(source);
        shape.signature += ":type=" + plan.types[i].ToString();
    }
    // Declared accumulation bounds must cover every selected subset while
    // keeping rows * max|value| inside int64 (checked by the kernel). INT32
    // columns use their exact type range; INT64 columns declare the widest
    // range the row count permits, and prepare verifies actual values against
    // it, so oversized data simply declines the pipeline instead of
    // overflowing.
    const auto declared_range = [&](int32_t scalar_type) {
        if (scalar_type == TQEX_BATCH_SCALAR_INT32) {
            return std::pair<int64_t, int64_t>{std::numeric_limits<int32_t>::min(),
                                               std::numeric_limits<int32_t>::max()};
        }
        const int64_t rows = batch.row_count > 0 ? batch.row_count : 1;
        const int64_t bound = std::numeric_limits<int64_t>::max() / rows;
        return std::pair<int64_t, int64_t>{-bound, bound};
    };
    const auto sum_range = declared_range(spec.sum_scalar_type);
    const auto avg_range = declared_range(spec.avg_scalar_type);
    spec.sum_min = sum_range.first;
    spec.sum_max = sum_range.second;
    spec.avg_min = avg_range.first;
    spec.avg_max = avg_range.second;
    spec.max_input_rows = batch.row_count;
    spec.limit = plan.grouped_limit;
    spec.max_workspace_bytes = WINDOW_BUDGET;
    add(batch.row_count); add(spec.limit); add(plan.aggregate_backend->DeviceIndex());
    return true;
}
} // namespace

bool TryPrepareGroupedDistinctWindow(const NativePlan &plan, CachedResidentBatch &batch, ResidentCacheLedger &ledger) {
    Shape shape;
    // Rejection reasons are only materialized when a diagnostic asks for them.
    const bool tracing = std::getenv("TQEX_GROUPED_DISTINCT_TRACE") != nullptr;
    string reason;
    const bool qualified = Qualify(plan, batch, shape, tracing ? &reason : nullptr);
    if (tracing) {
        std::fprintf(stderr, "TQEX_GROUPED_DISTINCT_TRACE phase=try-prepare qualified=%d reason=%s\n",
                     qualified ? 1 : 0, qualified ? "ok" : reason.c_str());
    }
    if (!qualified) return false;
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
    if (!Qualify(plan, batch, shape, nullptr) || !batch.grouped_distinct_window ||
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
