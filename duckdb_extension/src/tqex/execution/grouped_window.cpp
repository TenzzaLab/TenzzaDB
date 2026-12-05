// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/grouped_window.hpp"
#include "tqex/execution/small_grouped_window.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include <algorithm>

namespace duckdb {
namespace tqex {
namespace {
int32_t Carrier(const LogicalType &type) {
    switch (type.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
        return TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32;
    case LogicalTypeId::BIGINT:
        return TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64;
    case LogicalTypeId::VARCHAR:
        return TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
    default:
        return 0;
    }
}
} // namespace

bool TryGetGroupedWindowShape(const NativePlan &plan, NativeGroupedWindowShape &shape) {
    shape = NativeGroupedWindowShape{};
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.aggregate_backend || !plan.aggregate_backend->SupportsGroupedWindow() ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 ||
        plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !plan.expression_instructions.empty() || !plan.string_transforms.empty() ||
        plan.string_case || !plan.grouped_affine_outputs.empty() ||
        !plan.grouped_literal_outputs.empty() || plan.grouped_filtered_topn ||
        plan.grouped_ordered_full || plan.grouped_unordered_limit ||
        plan.grouped_aggregates.size() < 2 ||
        plan.grouped_aggregates.size() > TQEX_GROUPED_WINDOW_MAX_AGGREGATES ||
        plan.grouped_order_sources.size() != 1 || plan.grouped_order_descending.size() != 1 ||
        plan.grouped_order_nulls_first.size() != 1 || plan.grouped_limit < 0 ||
        plan.grouped_limit > TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT || plan.grouped_offset < 0 ||
        plan.grouped_offset > TQEX_MULTI_KEY_COUNT_ONCE_MAX_OFFSET) {
        return false;
    }
    const auto keys = plan.grouped_keys.empty() ? idx_t(1) : plan.grouped_keys.size();
    const auto source_supported = [&](idx_t source) {
        if (source >= plan.scan->output_types.size() || !Carrier(plan.scan->output_types[source])) {
            return false;
        }
        return plan.scan->output_types[source].id() != LogicalTypeId::VARCHAR ||
               std::any_of(
                   plan.varchar_dictionary_requests.begin(), plan.varchar_dictionary_requests.end(),
                   [&](const NativeVarcharDictionaryRequest &request) {
                       return request.scan_kind == NativeVarcharDictionaryScanKind::PRIMARY_SCAN &&
                              request.output_source == source;
                   });
    };
    if (keys > TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS ||
        plan.types.size() != keys + plan.grouped_aggregates.size() ||
        plan.grouped_output_sources.size() != plan.types.size()) {
        return false;
    }
    for (idx_t output = 0; output < plan.types.size(); ++output) {
        if (plan.grouped_output_sources[output] != output) {
            return false;
        }
    }
    shape.grouping.key_count = NumericCast<int32_t>(keys);
    for (idx_t key = 0; key < keys; ++key) {
        const auto source = plan.grouped_keys.empty() ? plan.grouped_group_key_input_index
                                                      : plan.grouped_keys[key].runtime_source_index;
        if (!source_supported(source)) {
            return false;
        }
        const auto type = Carrier(plan.scan->output_types[source]);
        if (!type) {
            return false;
        }
        shape.grouping.keys[key] = {NumericCast<int32_t>(source), type, 0};
    }
    bool has_string_min = false;
    idx_t distinct = 0;
    for (const auto &aggregate : plan.grouped_aggregates) {
        tqex_grouped_window_aggregate spec{};
        idx_t source = aggregate.runtime_input_index;
        if (aggregate.string_min) {
            has_string_min = true;
            spec.kind = TQEX_GROUPED_WINDOW_MIN;
        } else if (aggregate.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
            spec.kind = TQEX_GROUPED_WINDOW_COUNT_STAR;
            spec.value.slot = -1;
            shape.aggregates.push_back(spec);
            continue;
        } else if (aggregate.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT) {
            if (++distinct > 1 || aggregate.backend_spec.input_index < 0) {
                return false;
            }
            source = NumericCast<idx_t>(aggregate.backend_spec.input_index);
            spec.kind = TQEX_GROUPED_WINDOW_COUNT_DISTINCT;
        } else if (aggregate.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_MIN) {
            spec.kind = TQEX_GROUPED_WINDOW_MIN;
        } else if (aggregate.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_MAX) {
            spec.kind = TQEX_GROUPED_WINDOW_MAX;
        } else {
            return false;
        }
        if (!source_supported(source)) {
            return false;
        }
        spec.value = {NumericCast<int32_t>(source), Carrier(plan.scan->output_types[source]), 0};
        shape.aggregates.push_back(spec);
    }
    if (!has_string_min || plan.grouped_order_sources[0] < keys ||
        plan.grouped_order_sources[0] >= keys + shape.aggregates.size()) {
        return false;
    }
    shape.order_aggregate = NumericCast<int32_t>(plan.grouped_order_sources[0] - keys);
    const auto kind = shape.aggregates[shape.order_aggregate].kind;
    if (kind != TQEX_GROUPED_WINDOW_COUNT_STAR && kind != TQEX_GROUPED_WINDOW_COUNT_DISTINCT) {
        return false;
    }
    shape.grouping.descending = plan.grouped_order_descending[0];
    shape.grouping.limit = plan.grouped_limit;
    shape.grouping.offset = plan.grouped_offset;
    return true;
}

vector<vector<Value>>
ExecuteGroupedWindow(const NativePlan &plan, const NativeGroupedWindowShape &shape,
                     const tqex_batch_state *batch, const vector<int32_t> &slots,
                     const vector<shared_ptr<NativeStringDictionaryProgram>> &dictionaries,
                     ResidentCacheLedger &ledger, shared_ptr<NativeSmallGroupedWindowCache> &cache,
                     bool &graph_replayed) {
    auto grouping = shape.grouping;
    auto aggregates = shape.aggregates;
    const auto bind = [&](int32_t source) {
        if (source < 0 || NumericCast<idx_t>(source) >= slots.size() || slots[source] < 0) {
            throw InternalException("grouped window input is unavailable");
        }
        return slots[source];
    };
    for (int32_t key = 0; key < grouping.key_count; ++key) {
        grouping.keys[key].slot = bind(grouping.keys[key].slot);
    }
    for (auto &aggregate : aggregates) {
        if (aggregate.kind != TQEX_GROUPED_WINDOW_COUNT_STAR) {
            aggregate.value.slot = bind(aggregate.value.slot);
        }
    }
    NativeGroupedWindowView result;
    graph_replayed =
        plan.cuda_graph_policy == TqexFusionPolicy::AUTO &&
        TryExecuteCachedSmallGroupedWindow(*plan.aggregate_backend, grouping, aggregates,
                                           shape.order_aggregate, batch, ledger, cache, result);
    if (!graph_replayed) {
        result = plan.aggregate_backend->ExportGroupedWindow(batch, grouping, aggregates,
                                                             shape.order_aggregate);
    }
    vector<vector<Value>> columns(plan.types.size());
    NativeSelectedVarcharByteBudget budget;
    for (idx_t column = 0; column < columns.size(); ++column) {
        const bool key = column < NumericCast<idx_t>(grouping.key_count);
        const auto index = key ? column : column - grouping.key_count;
        const auto &descriptor = key ? shape.grouping.keys[index] : shape.aggregates[index].value;
        vector<int32_t> codes;
        vector<uint8_t> validity;
        for (const auto &row : result.rows) {
            const auto valid = key ? row.key_validity[index] : row.aggregate_validity[index];
            if (valid != 0 && valid != 1) {
                throw ExecutorException("grouped window returned invalid validity");
            }
            if (!key && (shape.aggregates[index].kind == TQEX_GROUPED_WINDOW_COUNT_STAR ||
                         shape.aggregates[index].kind == TQEX_GROUPED_WINDOW_COUNT_DISTINCT)) {
                const auto value = row.aggregate_values[index];
                if (!valid || value < 0 || value > TQEX_MULTI_KEY_COUNT_ONCE_MAX_ROWS ||
                    (shape.aggregates[index].kind == TQEX_GROUPED_WINDOW_COUNT_STAR &&
                     value == 0)) {
                    throw ExecutorException("grouped window returned an invalid COUNT");
                }
            }
            validity.push_back(NumericCast<uint8_t>(valid));
            if (plan.types[column].id() == LogicalTypeId::VARCHAR) {
                codes.push_back(NumericCast<int32_t>(key ? row.key_values[index]
                                                         : row.aggregate_values[index]));
            }
        }
        NativeStringDictionarySelectedValues strings;
        if (plan.types[column].id() == LogicalTypeId::VARCHAR) {
            if (descriptor.slot < 0 || NumericCast<idx_t>(descriptor.slot) >= dictionaries.size() ||
                !dictionaries[descriptor.slot]) {
                throw InternalException("grouped window output dictionary is unavailable");
            }
            const auto &dictionary = *dictionaries[descriptor.slot];
            const auto expected = plan.aggregate_backend->StringDictionaryDomainInfo(dictionary);
            const auto &domain = key ? result.key_domains[index] : result.aggregate_domains[index];
            if (domain.id != expected.id || domain.cardinality != expected.cardinality ||
                domain.semantics != expected.semantics) {
                throw ExecutorException("grouped window output dictionary lineage changed");
            }
            strings = plan.aggregate_backend->ExportSelectedStringDictionary(
                dictionary, codes, validity, budget.RemainingBytes());
            budget.PreflightAndReserve(NumericCast<int64_t>(strings.bytes.size()),
                                       "grouped window strings");
        }
        for (idx_t row = 0; row < result.rows.size(); ++row) {
            if (!validity[row]) {
                columns[column].push_back(Value(plan.types[column]));
            } else if (plan.types[column].id() == LogicalTypeId::VARCHAR) {
                const auto begin = strings.offsets[row];
                const auto length = strings.offsets[row + 1] - begin;
                columns[column].push_back(
                    length == 0
                        ? Value(string())
                        : Value(string(reinterpret_cast<const char *>(strings.bytes.data() + begin),
                                       length)));
            } else {
                const auto value = key ? result.rows[row].key_values[index]
                                       : result.rows[row].aggregate_values[index];
                columns[column].push_back(Value::BIGINT(value).DefaultCastAs(plan.types[column]));
            }
        }
    }
    return columns;
}

} // namespace tqex
} // namespace duckdb
