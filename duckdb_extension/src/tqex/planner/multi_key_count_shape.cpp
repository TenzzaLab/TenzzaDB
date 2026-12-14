// SPDX-License-Identifier: Apache-2.0
#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>

namespace duckdb {
namespace tqex {

bool TryGetNativeMultiKeyCountOnceShape(const NativePlan &plan, NativeMultiKeyCountOnceShape &shape,
                                        string &reason) {
    shape = NativeMultiKeyCountOnceShape{};
    auto reject = [&](const char *detail) {
        reason = detail;
        return false;
    };
    if (plan.kind != NativePlanKind::GROUPED_AGGREGATE_SCAN || !plan.scan ||
        !plan.scan->bind_data || !plan.requires_group_key_encoding ||
        plan.grouped_keys.size() < TQEX_MULTI_KEY_COUNT_ONCE_MIN_KEYS ||
        plan.grouped_keys.size() > TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS) {
        return reject("SHAPE_NOT_MULTI_GROUPED_SCAN");
    }
    const auto key_count = plan.grouped_keys.size();
    if (plan.grouped_update_many_policy == TqexFusionPolicy::REQUIRED ||
        !plan.grouped_affine_outputs.empty() || !plan.grouped_literal_outputs.empty() ||
        plan.grouped_aggregates.size() != 1 ||
        plan.grouped_numeric_aggregate_output_indices != vector<idx_t>({0}) ||
        !plan.string_transforms.empty() || plan.grouped_filtered_topn ||
        plan.grouped_ordered_full) {
        return reject("SHAPE_HAS_OTHER_WORK");
    }
    if (plan.string_case &&
        (plan.expression_outputs.size() != 1 || plan.expression_output_indices.size() != 1 ||
         plan.expression_output_indices[0] != plan.string_case->condition_output_index)) {
        return reject("SHAPE_EXPRESSION_NOT_CASE_CONDITION");
    }
    if (!plan.string_case) {
        if (plan.expression_outputs.size() != plan.expression_output_indices.size()) {
            return reject("EXPRESSION_OUTPUT_ARITY");
        }
        for (const auto &output : plan.expression_outputs) {
            if (output.result_type != TQEX_EXPRESSION_SCALAR_INT32 &&
                output.result_type != TQEX_EXPRESSION_SCALAR_INT64) {
                return reject("EXPRESSION_OUTPUT_NOT_INTEGER");
            }
        }
    }
    if (plan.grouped_output_sources.size() != key_count + 1 || plan.types.size() != key_count + 1) {
        return reject("SHAPE_OUTPUT_ARITY");
    }
    for (idx_t output = 0; output < key_count + 1; ++output) {
        if (plan.grouped_output_sources[output] != output) {
            return reject("SHAPE_OUTPUT_ORDER");
        }
    }
    const auto ordered_count =
        plan.grouped_order_sources.size() == 1 && plan.grouped_order_sources[0] == key_count &&
        plan.grouped_order_descending.size() == 1 && plan.grouped_order_nulls_first.size() == 1;
    const auto unordered_window =
        plan.grouped_unordered_limit && plan.grouped_order_sources.empty();
    if ((!ordered_count && !unordered_window) || plan.grouped_limit < 0 ||
        plan.grouped_limit > TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT || plan.grouped_offset < 0 ||
        plan.grouped_offset > TQEX_MULTI_KEY_COUNT_ONCE_MAX_OFFSET) {
        return reject("ORDER_NOT_BOUNDED_COUNT");
    }
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) {
        return reject("ROW_COUNT_OUT_OF_RANGE");
    }
    const auto rows = TqexGetTableTotalRows(bind.table);
    if (rows == 0 || rows > TQEX_MULTI_KEY_COUNT_ONCE_MAX_ROWS) {
        return reject("ROW_COUNT_OUT_OF_RANGE");
    }
    for (idx_t key = 0; key < key_count; ++key) {
        const auto &candidate = plan.grouped_keys[key];
        shape.key_sources[key] = candidate.runtime_source_index;
        if (candidate.dictionary_kind == NativeGroupedKeySpec::DictionaryKind::STRING_CASE) {
            if (!plan.string_case ||
                candidate.runtime_source_index != plan.string_case->output_index) {
                return reject("CASE_KEY_MISMATCH");
            }
            shape.key_scalar_types[key] = TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32;
        } else if (candidate.dictionary_kind == NativeGroupedKeySpec::DictionaryKind::DIRECT) {
            shape.key_scalar_types[key] = TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
        } else if (candidate.runtime_source_index < plan.scan->output_types.size() &&
                   candidate.logical_type.InternalType() == PhysicalType::INT32) {
            shape.key_scalar_types[key] = TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32;
        } else if (candidate.runtime_source_index < plan.scan->output_types.size() &&
                   candidate.logical_type.InternalType() == PhysicalType::INT64) {
            shape.key_scalar_types[key] = TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64;
        } else {
            const auto output =
                std::find(plan.expression_output_indices.begin(),
                          plan.expression_output_indices.end(), candidate.runtime_source_index);
            if (output == plan.expression_output_indices.end()) {
                return reject("KEY_NOT_SUPPORTED_CODE_OR_INTEGER");
            }
            const auto index = static_cast<idx_t>(output - plan.expression_output_indices.begin());
            const auto type = plan.expression_outputs[index].result_type;
            if (type != TQEX_EXPRESSION_SCALAR_INT32 && type != TQEX_EXPRESSION_SCALAR_INT64) {
                return reject("KEY_EXPRESSION_NOT_INTEGER");
            }
            shape.key_scalar_types[key] = type == TQEX_EXPRESSION_SCALAR_INT32
                                              ? TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32
                                              : TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64;
        }
    }
    const auto &aggregate = plan.grouped_aggregates[0];
    if (!aggregate.string_min &&
        aggregate.backend_spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT &&
        aggregate.backend_spec.input_index >= 0 &&
        static_cast<idx_t>(aggregate.backend_spec.input_index) < plan.scan->output_types.size() &&
        (aggregate.backend_spec.scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT32 ||
         aggregate.backend_spec.scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT64)) {
        shape.distinct_value_source = static_cast<idx_t>(aggregate.backend_spec.input_index);
        shape.distinct_value_scalar_type =
            aggregate.backend_spec.scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT32
                ? TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32
                : TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64;
    } else if (aggregate.string_min ||
               aggregate.backend_spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
               aggregate.backend_spec.input_index != -1) {
        return reject("AGGREGATE_NOT_SUPPORTED_COUNT");
    }
    shape.key_count = key_count;
    shape.count_aggregate_index = 0;
    reason = "ELIGIBLE";
    return true;
}

} // namespace tqex
} // namespace duckdb
