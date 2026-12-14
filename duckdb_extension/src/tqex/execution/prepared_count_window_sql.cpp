// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_count_window_sql.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/storage/data_table.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace duckdb {
namespace tqex {
namespace {
constexpr int64_t COUNT_WINDOW_BUDGET = 512LL << 20;
constexpr int64_t BOUNDED_FULL_COUNT_MAX_GROUPS = 257;
bool CountTraceEnabled() {
    const auto value = std::getenv("TQEX_PREPARED_COUNT_TRACE");
    return value && std::strcmp(value, "1") == 0;
}
template <class Container>
void CountTraceList(std::ostringstream &out, const char *name, const Container &values) {
    out << ' ' << name << "=[";
    bool first = true;
    for (const auto &value : values) {
        if (!first) out << ',';
        out << value;
        first = false;
    }
    out << ']';
}
void CountTrace(const NativePlan &plan, const char *stage, const char *reason,
                const NativePreparedCountWindowShape *shape = nullptr,
                int64_t rows = -1, uint64_t snapshot = 0,
                int64_t groups = -1, int64_t reserved = -1) {
    if (!CountTraceEnabled()) return;
    std::ostringstream out;
    out << "TQEX_PREPARED_COUNT_TRACE stage=" << stage << " reason=" << reason
        << " kind=" << static_cast<int>(plan.kind)
        << " scan=" << bool(plan.scan) << " bind=" << bool(plan.scan && plan.scan->bind_data)
        << " device=" << (plan.aggregate_backend ? plan.aggregate_backend->DeviceIndex() : -99)
        << " graph_policy=" << static_cast<int>(plan.cuda_graph_policy)
        << " update_policy=" << static_cast<int>(plan.grouped_update_many_policy)
        << " keys=" << plan.grouped_keys.size() << " aggregates=" << plan.grouped_aggregates.size()
        << " affine=" << plan.grouped_affine_outputs.size() << " literals=" << plan.grouped_literal_outputs.size()
        << " expressions=" << plan.expression_instructions.size() << " transforms=" << plan.string_transforms.size()
        << " string_case=" << bool(plan.string_case)
        << " limit=" << plan.grouped_limit << " offset=" << plan.grouped_offset
        << " ordered_full=" << plan.grouped_ordered_full << " unordered=" << plan.grouped_unordered_limit
        << " filtered_topn=" << plan.grouped_filtered_topn << " group_capacity=" << plan.grouped_group_count
        << " full_candidate=" << (plan.grouped_limit == -1 && plan.grouped_offset == 0 && plan.grouped_literal_outputs.empty())
        << " output_types=" << plan.types.size();
    CountTraceList(out, "numeric_aggregate_outputs", plan.grouped_numeric_aggregate_output_indices);
    CountTraceList(out, "order_sources", plan.grouped_order_sources);
    CountTraceList(out, "order_descending", plan.grouped_order_descending);
    CountTraceList(out, "order_nulls_first", plan.grouped_order_nulls_first);
    CountTraceList(out, "output_sources", plan.grouped_output_sources);
    if (!plan.grouped_aggregates.empty()) out << " aggregate_kind=" << plan.grouped_aggregates[0].backend_spec.kind
        << " aggregate_input=" << plan.grouped_aggregates[0].backend_spec.input_index;
    if (shape) out << " aggregate_source=" << shape->aggregate_source
        << " bounded_full=" << shape->bounded_full_output << " internal_limit=" << shape->spec.limit
        << " key_source=" << shape->spec.key_slot << " key_type=" << shape->spec.key_scalar_type;
    out << " rows=" << rows << " snapshot=" << snapshot << " groups=" << groups << " reserved=" << reserved;
    std::fprintf(stderr, "%s\n", out.str().c_str());
}
int32_t Carrier(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER: return TQEX_BATCH_SCALAR_INT32;
    case LogicalTypeId::BIGINT: return TQEX_BATCH_SCALAR_INT64;
    case LogicalTypeId::VARCHAR: return TQEX_BATCH_SCALAR_STRING;
    default: return 0;
    }
}
bool MatchingDictionary(const NativePlan &plan, const NativePreparedCountWindowProgram &program,
                        const shared_ptr<NativeStringDictionaryProgram> &dictionary) {
    if (program.Spec().key_scalar_type != TQEX_BATCH_SCALAR_STRING) return !dictionary;
    if (!dictionary) return false;
    const auto expected = plan.aggregate_backend->StringDictionaryDomainInfo(*dictionary);
    const auto &actual = program.Domain().dictionary;
    return actual.id == expected.id && actual.cardinality == expected.cardinality &&
           actual.semantics == expected.semantics && expected.device_index == plan.aggregate_backend->DeviceIndex();
}
} // namespace
bool TryGetPreparedCountWindowShape(const NativePlan &plan, NativePreparedCountWindowShape &shape) {
    shape = NativePreparedCountWindowShape{};
    shape.aggregate_source = 1 + plan.grouped_literal_outputs.size();
    // Static shape is only a candidate. Prepare must prove the complete raw
    // input has <=257 groups, including NULL, before this capacity can stand
    // for unlimited SQL output. Do not infer cardinality from carrier width
    // or statistics of the currently selected rows.
    const auto bounded_full_output = plan.grouped_limit == -1 && plan.grouped_offset == 0 &&
        plan.grouped_literal_outputs.empty();
    const auto reject_shape = [&](const char *reason) {
        CountTrace(plan, "shape_reject", reason, &shape);
        return false;
    };
    CountTrace(plan, "shape_enter", "CHECK", &shape);
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan || !plan.scan->bind_data ||
        !plan.aggregate_backend || plan.aggregate_backend.Metadata()->DeviceIndex() < 0)
        return reject_shape("KIND_SCAN_BACKEND");
    if (plan.cuda_graph_policy != TqexFusionPolicy::AUTO ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED) return reject_shape("POLICY");
    if (plan.grouped_keys.size() > 1 || plan.grouped_aggregates.size() != 1 ||
        plan.grouped_numeric_aggregate_output_indices != vector<idx_t>({0})) return reject_shape("KEY_AGGREGATE_ARITY");
    if (!plan.grouped_affine_outputs.empty() || !plan.expression_instructions.empty() ||
        !plan.string_transforms.empty() || plan.string_case) return reject_shape("AFFINE_OR_DERIVED");
    if (plan.grouped_filtered_topn || plan.grouped_unordered_limit ||
        (plan.grouped_ordered_full && !bounded_full_output)) return reject_shape("WINDOW_KIND");
    if (plan.grouped_order_sources != vector<idx_t>({shape.aggregate_source}) ||
        plan.grouped_order_descending.size() != 1 || plan.grouped_order_nulls_first.size() != 1)
        return reject_shape("ORDER_MAPPING");
    if ((plan.grouped_limit < 0 && !bounded_full_output) ||
        plan.grouped_limit > TQEX_PREPARED_COUNT_WINDOW_MAX_LIMIT || plan.grouped_offset < 0 ||
        plan.grouped_offset > TQEX_PREPARED_COUNT_WINDOW_MAX_OFFSET) return reject_shape("WINDOW_BOUNDS");
    if (plan.grouped_output_sources.size() != plan.types.size()) return reject_shape("OUTPUT_ARITY");
    const auto key = plan.grouped_keys.empty() ? plan.grouped_group_key_input_index : plan.grouped_keys[0].runtime_source_index;
    if (key >= plan.scan->output_types.size() || key >= plan.scan->column_ids.size()) return reject_shape("KEY_SOURCE_RANGE");
    auto &spec = shape.spec;
    spec.key_slot = NumericCast<int32_t>(key);
    spec.key_scalar_type = Carrier(plan.scan->output_types[key]);
    if (!spec.key_scalar_type) return reject_shape("KEY_TYPE");
    const auto &aggregate = plan.grouped_aggregates[0];
    if (aggregate.string_min) return reject_shape("STRING_MIN_AGGREGATE");
    if (aggregate.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR && aggregate.backend_spec.input_index == -1) {
        spec.distinct_slot = -1;
        spec.order_kind = TQEX_PREPARED_COUNT_ORDER_COUNT;
    } else if (aggregate.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT &&
               aggregate.backend_spec.input_index >= 0) {
        const auto source = NumericCast<idx_t>(aggregate.backend_spec.input_index);
        if (source >= plan.scan->output_types.size() || source >= plan.scan->column_ids.size()) return reject_shape("DISTINCT_SOURCE_RANGE");
        spec.distinct_slot = aggregate.backend_spec.input_index;
        spec.distinct_scalar_type = Carrier(plan.scan->output_types[source]);
        if ((spec.distinct_scalar_type != TQEX_BATCH_SCALAR_INT32 && spec.distinct_scalar_type != TQEX_BATCH_SCALAR_INT64) ||
            spec.distinct_scalar_type != aggregate.backend_spec.scalar_type) return reject_shape("DISTINCT_TYPE");
        spec.order_kind = TQEX_PREPARED_COUNT_ORDER_DISTINCT;
    } else return reject_shape("AGGREGATE_KIND");
    if (bounded_full_output && (spec.order_kind != TQEX_PREPARED_COUNT_ORDER_COUNT ||
        (spec.key_scalar_type != TQEX_BATCH_SCALAR_INT32 && spec.key_scalar_type != TQEX_BATCH_SCALAR_INT64))) return reject_shape("FULL_OUTPUT_KIND");
    shape.bounded_full_output = bounded_full_output;
    for (const auto &literal : plan.grouped_literal_outputs) {
        // Match the existing constant-group elimination contract exactly.
        // Decimal text is injective for these signed integral types; preserve
        // the logical type too, with length-delimited signature components.
        const auto type = literal.value.type().id();
        if (literal.value.IsNull() ||
            (type != LogicalTypeId::TINYINT && type != LogicalTypeId::SMALLINT &&
             type != LogicalTypeId::INTEGER && type != LogicalTypeId::BIGINT)) return reject_shape("LITERAL_TYPE");
        for (const auto &part : {literal.value.type().ToString(), literal.value.ToString()}) {
            shape.literal_signature += std::to_string(part.size()) + ":" + part;
        }
    }
    for (idx_t column = 0; column < plan.grouped_output_sources.size(); ++column) {
        const auto source = plan.grouped_output_sources[column];
        if (source > shape.aggregate_source) return reject_shape("OUTPUT_SOURCE_RANGE");
        if (source > 0 && source < shape.aggregate_source &&
            plan.grouped_literal_outputs[source - 1].value.type() != plan.types[column]) return reject_shape("LITERAL_OUTPUT_TYPE");
        shape.literal_signature += ":output=" + std::to_string(source) + ":" + plan.types[column].ToString();
    }
    spec.descending = plan.grouped_order_descending[0];
    spec.nulls_first = plan.grouped_order_nulls_first[0];
    spec.limit = bounded_full_output ? BOUNDED_FULL_COUNT_MAX_GROUPS : plan.grouped_limit;
    spec.offset = plan.grouped_offset;
    spec.max_workspace_bytes = COUNT_WINDOW_BUDGET;
    CountTrace(plan, "shape_accept", "CANDIDATE", &shape);
    return true;
}

bool TryPreparePreparedCountWindow(const NativePlan &plan, const NativePreparedCountWindowShape &shape,
    const tqex_batch_state *batch, const vector<int32_t> &slots, int64_t row_count, uint64_t snapshot_id,
    shared_ptr<NativeStringDictionaryProgram> dictionary, ResidentCacheLedger &ledger,
    shared_ptr<NativePreparedCountWindowCache> &cache, string &error,
    bool complete_filtered_input) {
    error.clear();
    CountTrace(plan, "prepare_enter", "CHECK", &shape, row_count, snapshot_id);
    const auto reject_early = [&](const char *reason) {
        CountTrace(plan, "prepare_reject", reason, &shape, row_count, snapshot_id);
        return false;
    };
    if (!batch || !snapshot_id || row_count <= 0 || row_count > TQEX_PREPARED_COUNT_WINDOW_MAX_ROWS)
        return reject_early("BATCH_SNAPSHOT_ROWS");
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    // ``complete_filtered_input`` is only set by the caller that materialized
    // the plan's immutable literal filters into this dense batch, so the row
    // count deliberately differs from the table row count.
    if (!bind.table.IsDuckTable() ||
        (!complete_filtered_input &&
         row_count != NumericCast<int64_t>(TqexGetTableTotalRows(bind.table))))
        return reject_early("INCOMPLETE_INPUT_ROWS");
    if (shape.bounded_full_output && (bind.table.deleted ||
        !bind.table.ParentCatalog().GetAttached().IsReadOnly() || !bind.table.GetStorage().IsRoot()))
        return reject_early("SNAPSHOT_NOT_READONLY_ROOT");
    auto spec = shape.spec;
    const auto bind_slot = [&](int32_t source) -> int32_t {
        return source >= 0 && NumericCast<idx_t>(source) < slots.size() ? slots[source] : -1;
    };
    spec.key_slot = bind_slot(spec.key_slot);
    if (spec.key_slot < 0) return reject_early("KEY_SLOT_UNAVAILABLE");
    if (spec.distinct_slot >= 0 && (spec.distinct_slot = bind_slot(spec.distinct_slot)) < 0)
        return reject_early("DISTINCT_SLOT_UNAVAILABLE");
    spec.max_input_rows = row_count;
    string signature = "prepared-count-window:v1:" + std::to_string(snapshot_id);
    signature += ":full=" + std::to_string(shape.bounded_full_output ? 1 : 0);
    signature += ":literals=" + std::to_string(plan.grouped_literal_outputs.size()) + ":" + shape.literal_signature;
    signature += ":backend=" + std::to_string(plan.aggregate_backend->ModuleIdentity()) +
                 ":device=" + std::to_string(plan.aggregate_backend->DeviceIndex());
    for (int64_t value : {int64_t(shape.spec.key_slot), int64_t(spec.key_slot), int64_t(spec.key_scalar_type),
                         int64_t(shape.spec.distinct_slot), int64_t(spec.distinct_slot), int64_t(spec.distinct_scalar_type),
                         int64_t(spec.order_kind), int64_t(spec.descending), int64_t(spec.nulls_first),
                         spec.limit, spec.offset, spec.max_input_rows}) signature += ":" + std::to_string(value);
    if (dictionary) {
        const auto domain = plan.aggregate_backend->StringDictionaryDomainInfo(*dictionary);
        signature += ":domain=" + std::to_string(domain.id) + ":" + std::to_string(domain.cardinality) + ":" + std::to_string(domain.semantics);
    }
    if (cache && cache->signature == signature) {
        if (cache->program && MatchingDictionary(plan, *cache->program, dictionary)) {
            CountTrace(plan, "cache_hit", "PROGRAM_READY", &shape, row_count, snapshot_id);
            return true;
        }
        if (cache->attempted && !cache->program) {
            error = cache->reason;
            CountTrace(plan, "cached_rejection", error.c_str(), &shape, row_count, snapshot_id);
            return false;
        }
    }
    // Retain failed admission under the immutable-input/operator signature;
    // changing a selection alone must not retry preparation or capture.
    auto next = make_shared_ptr<NativePreparedCountWindowCache>();
    next->signature = std::move(signature);
    next->snapshot_id = snapshot_id;
    next->attempted = true;
    cache = next;
    const auto reject = [&](const string &reason) {
        error = reason.empty() ? "PREPARED_COUNT_ADMISSION_FAILED" : reason;
        next->reason = error;
        CountTrace(plan, "prepare_reject", error.c_str(), &shape, row_count, snapshot_id);
        return false;
    };
    auto lease = ledger.TryReserve(ResidentCacheClass::GROUPED_TOPN_PIPELINE, COUNT_WINDOW_BUDGET);
    if (!lease.Valid()) return reject("PREPARED_COUNT_LEASE_UNAVAILABLE");
    try {
        auto program = plan.aggregate_backend->TryCreatePreparedCountWindow(spec, batch, snapshot_id, true, error);
        if (!program) return reject(error);
        if (shape.bounded_full_output) {
            // Optimizer ranges may describe filtered rows. Validate the actual
            // complete immutable input domain before publishing a full-output
            // program, never an estimated or currently selected group count.
            const auto metrics = plan.aggregate_backend->PreparedCountWindowMetrics(*program);
            CountTrace(plan, "full_domain", "OBSERVED", &shape, row_count, snapshot_id,
                       metrics.group_count, metrics.resident_payload_bytes);
            if (metrics.row_count != row_count || metrics.group_count < 0 ||
                metrics.group_count > BOUNDED_FULL_COUNT_MAX_GROUPS) {
                return reject("PREPARED_COUNT_FULL_OUTPUT_DOMAIN_EXCEEDED");
            }
        }
        if (!MatchingDictionary(plan, *program, dictionary) || program->ReservedBytes() < 0 ||
            !lease.Shrink(NumericCast<idx_t>(program->ReservedBytes())) || !lease.Commit())
            return reject("PREPARED_COUNT_DOMAIN_OR_LEASE_REJECTED");
        next->reservation = std::move(lease);
        next->dictionary = std::move(dictionary);
        next->program = std::move(program);
        next->reason = "PREPARED_COUNT_READY";
        CountTrace(plan, "prepare_accept", next->reason.c_str(), &shape, row_count, snapshot_id,
                   -1, next->program->ReservedBytes());
        return true;
    } catch (const std::exception &exception) {
        return reject(exception.what());
    }
}

vector<vector<Value>> ExecutePreparedCountWindowSQL(const NativePlan &plan, const NativePreparedCountWindowShape &shape,
    const tqex_batch_state *batch, const NativePreparedCountWindowCache &cache) {
    if (!cache.program || !MatchingDictionary(plan, *cache.program, cache.dictionary))
        throw InternalException("prepared count SQL lost program/domain owner");
    if (shape.bounded_full_output) {
        const auto metrics = plan.aggregate_backend->PreparedCountWindowMetrics(*cache.program);
        if (cache.program->Spec().limit != BOUNDED_FULL_COUNT_MAX_GROUPS ||
            cache.program->Spec().offset != 0 || metrics.group_count > BOUNDED_FULL_COUNT_MAX_GROUPS)
            throw InternalException("prepared full COUNT output domain is no longer bounded");
    }
    const auto rows = plan.aggregate_backend->ExecutePreparedCountWindow(*cache.program, batch, cache.snapshot_id);
    NativeStringDictionarySelectedValues decoded;
    if (shape.spec.key_scalar_type == TQEX_BATCH_SCALAR_STRING) {
        vector<int32_t> codes;
        vector<uint8_t> validity;
        for (const auto &row : rows) {
            codes.push_back(NumericCast<int32_t>(row.key_value));
            validity.push_back(NumericCast<uint8_t>(row.key_validity));
        }
        NativeSelectedVarcharByteBudget budget;
        decoded = plan.aggregate_backend->ExportSelectedStringDictionary(*cache.dictionary, codes, validity, budget.RemainingBytes());
        budget.PreflightAndReserve(NumericCast<int64_t>(decoded.bytes.size()), "prepared count window strings");
    }
    vector<vector<Value>> columns(plan.types.size());
    for (idx_t c = 0; c < columns.size(); ++c) {
        for (idx_t i = 0; i < rows.size(); ++i) {
            const auto source = plan.grouped_output_sources[c];
            if (source == shape.aggregate_source) {
                columns[c].push_back(Value::BIGINT(shape.spec.order_kind == TQEX_PREPARED_COUNT_ORDER_COUNT ? rows[i].count : rows[i].distinct_count));
            } else if (source > 0 && source < shape.aggregate_source) {
                columns[c].push_back(plan.grouped_literal_outputs[source - 1].value);
            } else if (!rows[i].key_validity) {
                columns[c].push_back(Value(plan.types[c]));
            } else if (shape.spec.key_scalar_type == TQEX_BATCH_SCALAR_STRING) {
                const auto start = decoded.offsets[i], length = decoded.offsets[i + 1] - start;
                columns[c].push_back(length == 0 ? Value(string()) :
                    Value(string(reinterpret_cast<const char *>(decoded.bytes.data() + start), length)));
            } else {
                columns[c].push_back(Value::BIGINT(rows[i].key_value).DefaultCastAs(plan.types[c]));
            }
        }
    }
    return columns;
}
} // namespace tqex
} // namespace duckdb
