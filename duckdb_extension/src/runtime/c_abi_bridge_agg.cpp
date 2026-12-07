// SPDX-License-Identifier: Apache-2.0
// C ABI bridge for ungrouped aggregates, one-shot count/distinct windows, linear and decimal aggregates.
#include "c_abi_bridge_internal.hpp"
#include "tqex/execution/numeric_order_rank.hpp"
#include "tqex/execution/exact_code_domain.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <string>

namespace duckdb {
namespace tqex {

tqex_aggregate_state *NativeAggregateBackend::Create(
    const vector<tqex_aggregate_spec> &specs) const {
    auto create_fn = RequireFeature(syms->create, "aggregate", "creation");
    tqex_aggregate_state *state = nullptr;
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(specs.data(), NumericCast<int64_t>(specs.size()), device_index, &state,
                  error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data()) : "unknown state creation failure";
        throw ExecutorException("TQEX native aggregate state creation failed: " + detail);
    }
    return state;
}

void NativeAggregateBackend::Update(tqex_aggregate_state *state, int32_t input_index,
                                    const void *data, idx_t count,
                                    const uint8_t *validity) const {
    auto update_fn = RequireFeature(syms->update, "aggregate", "update");
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_fn(state, input_index, data, NumericCast<int64_t>(count), validity, error.data(),
                  error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown update failure";
        throw ExecutorException("TQEX native aggregate update failed: " + detail);
    }
}

void NativeAggregateBackend::UpdateManyFromBatch(
    tqex_aggregate_state *state, const tqex_batch_state *batch,
    const vector<tqex_aggregate_batch_input> &bindings) const {
    if (!state) {
        throw InvalidInputException(
            "TQEX native aggregate multi-update state must not be null");
    }
    if (!batch) {
        throw InvalidInputException(
            "TQEX native aggregate multi-update batch must not be null");
    }
    if (bindings.empty()) {
        throw InvalidInputException(
            "TQEX native aggregate multi-update requires at least one binding");
    }

    vector<int32_t> seen_input_indices;
    seen_input_indices.reserve(bindings.size());
    for (const auto &binding : bindings) {
        if (binding.input_index < -1) {
            throw InvalidInputException(
                "TQEX native aggregate multi-update input index must be -1 or non-negative");
        }
        if ((binding.input_index == -1 && binding.data_slot != -1) ||
            (binding.input_index >= 0 && binding.data_slot < 0)) {
            throw InvalidInputException(
                "TQEX native aggregate multi-update binding has an invalid data slot");
        }
        if (std::find(seen_input_indices.begin(), seen_input_indices.end(),
                      binding.input_index) != seen_input_indices.end()) {
            throw InvalidInputException(
                "TQEX native aggregate multi-update contains a duplicate input index");
        }
        seen_input_indices.push_back(binding.input_index);
    }

    auto update_many_fn = RequireFeature(
        syms->update_many_batch, "aggregate", "resident multi-update");
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_many_fn(state, batch, bindings.data(),
                       NumericCast<int64_t>(bindings.size()), error.data(),
                       error.size()) != 0) {
        const string detail = error[0]
                                  ? string(error.data())
                                  : "unknown resident multi-update failure";
        throw ExecutorException(
            "TQEX native aggregate multi-update failed: " + detail);
    }
}

shared_ptr<NativeGroupedDistinctOnceResult>
NativeAggregateBackend::CreateGroupedDistinctOnce(
    const tqex_batch_state *batch, int32_t group_key_slot,
    int32_t distinct_value_slot, int64_t max_input_rows) const {
    if (!batch || group_key_slot < 0 || distinct_value_slot < 0 ||
        max_input_rows <= 0) {
        throw InvalidInputException(
            "TQEX grouped distinct-once creation arguments are invalid");
    }
    auto create_fn = RequireFeature(
        syms->grouped_distinct_once_create_batch, "grouped distinct-once",
        "creation");
    auto destroy_fn = RequireFeature(
        syms->grouped_distinct_once_destroy, "grouped distinct-once",
        "destruction");
    tqex_grouped_distinct_once_result *result = nullptr;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(batch, group_key_slot, distinct_value_slot, max_input_rows,
                  &result, error.data(), error.size()) != 0 ||
        !result) {
        if (result) {
            destroy_fn(result);
        }
        const string detail =
            error[0] ? string(error.data())
                     : "unknown grouped distinct-once creation failure";
        throw ExecutorException(
            "TQEX grouped distinct-once creation failed: " + detail);
    }
    return shared_ptr<NativeGroupedDistinctOnceResult>(
        new NativeGroupedDistinctOnceResult(destroy_fn, result));
}

int64_t NativeAggregateBackend::GroupCount(
    const NativeGroupedDistinctOnceResult &result) const {
    auto count_fn = RequireFeature(
        syms->grouped_distinct_once_group_count, "grouped distinct-once",
        "group-count inspection");
    const auto count = count_fn(result.result);
    if (count < 0) {
        throw ExecutorException(
            "TQEX grouped distinct-once group count is invalid");
    }
    return count;
}

NativeGroupedDistinctOnceView NativeAggregateBackend::ExportCountOrdered(
    const NativeGroupedDistinctOnceResult &result, bool descending,
    bool nulls_first, int64_t limit, int64_t offset) const {
    if (limit < 0 || offset < 0) {
        throw InvalidInputException(
            "TQEX grouped distinct-once LIMIT/OFFSET must be non-negative");
    }
    const auto group_count = GroupCount(result);
    const auto selected =
        std::min<int64_t>(limit, std::max<int64_t>(0, group_count - offset));
    NativeGroupedDistinctOnceView view;
    view.group_keys.resize(NumericCast<idx_t>(selected));
    view.group_key_validity.resize(NumericCast<idx_t>(selected));
    view.distinct_counts.resize(NumericCast<idx_t>(selected));
    if (selected == 0) {
        return view;
    }
    tqex_grouped_distinct_once_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.limit = limit;
    spec.offset = offset;
    int64_t rows_written = 0;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    auto export_fn = RequireFeature(
        syms->grouped_distinct_once_export_count_ordered,
        "grouped distinct-once", "count-ordered export");
    if (export_fn(result.result, &spec, view.group_keys.data(),
                  view.group_key_validity.data(),
                  view.distinct_counts.data(), selected, &rows_written,
                  error.data(), error.size()) != 0 ||
        rows_written != selected) {
        const string detail =
            error[0] ? string(error.data())
                     : "grouped distinct-once export row count differs";
        throw ExecutorException(
            "TQEX grouped distinct-once export failed: " + detail);
    }
    return view;
}

NativeDictionaryGroupedCountView
NativeAggregateBackend::ExportDictionaryCountOnceOrderedWindow(
    const tqex_batch_state *batch, int32_t string_slot, bool descending,
    bool nulls_first, int64_t limit, int64_t offset) const {
    if (!batch || string_slot < 0) {
        throw InvalidInputException(
            "TQEX dictionary count-once batch and string slot are invalid");
    }
    if (limit < 0 || limit > TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT ||
        offset < 0 || offset > TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX dictionary count-once LIMIT/OFFSET is outside its bounded range");
    }
    auto export_fn = RequireFeature(
        syms->dictionary_count_once_export_ordered_window,
        "dictionary count-once", "ordered-window export");
    NativeDictionaryGroupedCountView view;
    view.dictionary_codes.resize(NumericCast<idx_t>(limit));
    view.counts.resize(NumericCast<idx_t>(limit));
    view.key_validity.resize(NumericCast<idx_t>(limit));
    tqex_dictionary_count_once_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    int64_t rows_written = 0;
    std::array<char, TQEX_DICTIONARY_COUNT_ONCE_C_API_ERROR_CAPACITY> error {};
    if (export_fn(batch, string_slot, &spec, limit, offset,
                  view.dictionary_codes.data(), view.key_validity.data(),
                  view.counts.data(), limit, &rows_written, error.data(),
                  error.size()) != 0 || rows_written < 0 ||
        rows_written > limit) {
        const string detail =
            error[0] ? string(error.data())
                     : "dictionary count-once export row count is invalid";
        throw ExecutorException(
            "TQEX dictionary count-once export failed: " + detail);
    }
    view.dictionary_codes.resize(NumericCast<idx_t>(rows_written));
    view.counts.resize(NumericCast<idx_t>(rows_written));
    view.key_validity.resize(NumericCast<idx_t>(rows_written));
    return view;
}

NativeNumericPairCountWindowView
NativeAggregateBackend::ExportNumericPairCountWindow(
    const tqex_batch_state *batch,
    const tqex_numeric_pair_count_window_spec &spec) const {
    if (!batch) {
        throw InvalidInputException(
            "TQEX numeric pair count window batch must not be null");
    }
    if (spec.limit < 0 ||
        spec.limit > TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_LIMIT ||
        spec.offset < 0 ||
        spec.offset > TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX numeric pair count window LIMIT/OFFSET is outside its bounded range");
    }
    auto export_fn = RequireFeature(
        syms->numeric_pair_count_window_export,
        "numeric pair count window", "ordered export");
    vector<tqex_numeric_pair_count_window_row> rows(
        NumericCast<idx_t>(spec.limit));
    int64_t rows_written = 0;
    std::array<char,
               TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API_ERROR_CAPACITY>
        error {};
    if (export_fn(batch, &spec, rows.data(), spec.limit, &rows_written,
                  error.data(), error.size()) != 0 ||
        rows_written < 0 || rows_written > spec.limit) {
        const string detail =
            error[0] ? string(error.data())
                     : "numeric pair count window row count is invalid";
        throw ExecutorException(
            "TQEX numeric pair count window export failed: " + detail);
    }
    NativeNumericPairCountWindowView view;
    const auto selected_count = NumericCast<idx_t>(rows_written);
    view.key0.resize(selected_count);
    view.key1.resize(selected_count);
    view.counts.resize(selected_count);
    view.key0_validity.resize(selected_count);
    view.key1_validity.resize(selected_count);
    for (idx_t row = 0; row < selected_count; ++row) {
        view.key0[row] = rows[row].key0;
        view.key1[row] = rows[row].key1;
        view.counts[row] = rows[row].count;
        view.key0_validity[row] =
            NumericCast<uint8_t>(rows[row].key0_valid);
        view.key1_validity[row] =
            NumericCast<uint8_t>(rows[row].key1_valid);
    }
    return view;
}

bool NativeAggregateBackend::SupportsGroupedWindow() const {
    const auto version = LoadOptionalSymbol<decltype(&tqex_grouped_window_c_api_version)>(
        handle, true, "tqex_grouped_window_c_api_version");
    return version && version() == TQEX_GROUPED_WINDOW_C_API_VERSION &&
        LoadOptionalSymbol<decltype(&tqex_grouped_window_export)>(
            handle, true, "tqex_grouped_window_export");
}

NativeGroupedWindowView NativeAggregateBackend::ExportGroupedWindow(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec &grouping,
    const vector<tqex_grouped_window_aggregate> &aggregates, int32_t order_aggregate) const {
    if (!SupportsGroupedWindow() || !batch || grouping.key_count < 1 ||
        grouping.key_count > TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS ||
        grouping.limit < 0 || grouping.limit > TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT ||
        aggregates.empty() || aggregates.size() > TQEX_GROUPED_WINDOW_MAX_AGGREGATES) {
        throw InvalidInputException("native grouped window capability or shape is invalid");
    }
    auto function = LoadOptionalSymbol<decltype(&tqex_grouped_window_export)>(
        handle, true, "tqex_grouped_window_export");
    NativeGroupedWindowView result;
    result.rows.resize(NumericCast<idx_t>(grouping.limit));
    result.key_domains.resize(grouping.key_count);
    result.aggregate_domains.resize(aggregates.size());
    std::array<char, 256> error {};
    int64_t written = 0;
    if (function(batch, &grouping, aggregates.data(), NumericCast<int32_t>(aggregates.size()),
                 order_aggregate, result.rows.empty() ? nullptr : result.rows.data(), grouping.limit,
                 result.key_domains.data(), grouping.key_count, result.aggregate_domains.data(),
                 NumericCast<int64_t>(aggregates.size()), &written, error.data(), error.size()) != 0 ||
        written < 0 || written > grouping.limit) {
        throw ExecutorException("native grouped window export failed: " + string(error.data()));
    }
    result.rows.resize(NumericCast<idx_t>(written));
    return result;
}

bool NativeAggregateBackend::SupportsMultiKeyCountOnce() const {
    return syms->multi_key_count_once_export != nullptr;
}

bool NativeAggregateBackend::SupportsMultiKeyCountDistinctOnce() const {
    return LoadOptionalSymbol<decltype(&tqex_multi_key_count_distinct_once_export_ordered)>(
        handle, true, "tqex_multi_key_count_distinct_once_export_ordered") != nullptr;
}

NativeMultiKeyCountOnceView
NativeAggregateBackend::ExportMultiKeyCountOnce(
    const tqex_batch_state *batch,
    const tqex_multi_key_count_once_spec &spec,
    const tqex_multi_key_count_once_key *distinct_value,
    const vector<shared_ptr<NativeNumericOrderRankProgram>> *numeric_ranks,
    bool unordered,
    const vector<shared_ptr<NativeExactCodeDomain>> *code_domains) const {
    if (!batch || spec.key_count < TQEX_MULTI_KEY_COUNT_ONCE_MIN_KEYS ||
        spec.key_count > TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS ||
        (spec.descending != 0 && spec.descending != 1) || spec.limit < 0 ||
        spec.limit > TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT ||
        spec.offset < 0 || spec.offset > TQEX_MULTI_KEY_COUNT_ONCE_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX multi-key count-once spec is outside its bounded contract");
    }
    for (int32_t key = 0; key < spec.key_count; ++key) {
        const auto &descriptor = spec.keys[key];
        if (descriptor.slot < 0 ||
            (descriptor.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 &&
             descriptor.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 &&
             descriptor.scalar_type !=
                 TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) ||
            (descriptor.nulls_first != 0 && descriptor.nulls_first != 1)) {
            throw InvalidInputException(
                "TQEX multi-key count-once descriptor is invalid");
        }
    }
    auto export_fn = RequireFeature(
        syms->multi_key_count_once_export, "multi-key count-once",
        "ordered export");
    NativeMultiKeyCountOnceView view;
    view.key_count = spec.key_count;
    view.rows.resize(NumericCast<idx_t>(spec.limit));
    view.domains.resize(NumericCast<idx_t>(spec.key_count));
    int64_t rows_written = 0;
    std::array<char, TQEX_MULTI_KEY_COUNT_ONCE_C_API_ERROR_CAPACITY> error {};
    auto distinct_export = distinct_value
        ? RequireFeature(LoadOptionalSymbol<decltype(&tqex_multi_key_count_distinct_once_export_ordered)>(
            handle, true, "tqex_multi_key_count_distinct_once_export_ordered"),
            "multi-key DISTINCT", "ordered export") : nullptr;
    decltype(&tqex_multi_key_count_once_export_ordered_with_numeric_ranks) ranked_export = nullptr;
    vector<const tqex_numeric_order_rank *> rank_states;
    if (!distinct_value && numeric_ranks) {
        if (numeric_ranks->size() != NumericCast<idx_t>(spec.key_count)) {
            throw InvalidInputException("NUMERIC_RANK_KEY_ARITY_MISMATCH");
        }
        const auto has_rank = std::any_of(numeric_ranks->begin(), numeric_ranks->end(),
            [](const shared_ptr<NativeNumericOrderRankProgram> &rank) {
                return static_cast<bool>(rank);
            });
        if (has_rank) {
            const auto rank_version =
                LoadOptionalSymbol<decltype(&tqex_numeric_order_rank_c_api_version)>(
                    handle, true, "tqex_numeric_order_rank_c_api_version");
            if (rank_version && rank_version() == TQEX_NUMERIC_ORDER_RANK_C_API_VERSION) {
                ranked_export = LoadOptionalSymbol<decltype(ranked_export)>(
                    handle, true, "tqex_multi_key_count_once_export_ordered_with_numeric_ranks");
            }
        }
        if (ranked_export) {
            for (const auto &rank : *numeric_ranks) {
                if (rank && (rank->backend->ModuleIdentity() != ModuleIdentity() ||
                             rank->backend->DeviceIndex() != device_index)) {
                    throw InvalidInputException("NUMERIC_RANK_SOURCE_MISMATCH: backend differs");
                }
                rank_states.push_back(rank ? rank->state : nullptr);
            }
        }
    }
    decltype(&tqex_multi_key_count_once_export_ordered_with_order_domains) domain_export = nullptr;
    vector<const tqex_exact_code_domain *> domain_states;
    if (code_domains) {
        if (distinct_value || unordered || code_domains->size() != NumericCast<idx_t>(spec.key_count)) {
            throw InvalidInputException("ORDER_DOMAIN_ARRAY_INVALID");
        }
        const auto has_domain = std::any_of(code_domains->begin(), code_domains->end(),
            [](const shared_ptr<NativeExactCodeDomain> &domain) { return static_cast<bool>(domain); });
        if (has_domain) {
            domain_export = RequireFeature(
                LoadOptionalSymbol<decltype(domain_export)>(handle, true,
                    "tqex_multi_key_count_once_export_ordered_with_order_domains"),
                "exact code domain", "multi-key consumer");
            for (idx_t key = 0; key < code_domains->size(); ++key) {
                const auto &domain = (*code_domains)[key];
                if (domain && (!domain->state ||
                    domain->backend->ModuleIdentity() != ModuleIdentity() ||
                    domain->backend->DeviceIndex() != device_index)) {
                    throw InvalidInputException("EXACT_CODE_DOMAIN_SOURCE_MISMATCH: backend differs");
                }
                if (domain && numeric_ranks && (*numeric_ranks)[key]) {
                    throw InvalidInputException("ORDER_DOMAIN_AUTHORITIES_CONFLICT");
                }
                domain_states.push_back(domain ? domain->state : nullptr);
            }
        }
    }
    auto unordered_export = !distinct_value && unordered
        ? LoadOptionalSymbol<decltype(&tqex_multi_key_count_once_export_unordered_bounded)>(
            handle, true, "tqex_multi_key_count_once_export_unordered_bounded")
        : nullptr;
    // A bounded algorithm may decline admission without declining native
    // ownership. Only that explicit status (or an absent symbol) retries.
    int32_t status = 2;
    if (unordered_export) {
        status = unordered_export(batch, &spec,
            rank_states.empty() ? nullptr : rank_states.data(),
            NumericCast<int64_t>(rank_states.size()),
            view.rows.empty() ? nullptr : view.rows.data(), spec.limit,
            view.domains.data(), spec.key_count, &rows_written, error.data(), error.size());
    }
    if (status == 2) {
        rows_written = 0;
        error.fill(0);
        status = domain_export
            ? domain_export(batch, &spec, rank_states.empty() ? nullptr : rank_states.data(),
                domain_states.data(), spec.key_count,
                view.rows.empty() ? nullptr : view.rows.data(), spec.limit,
                view.domains.data(), spec.key_count, &rows_written, error.data(), error.size())
            : distinct_export
            ? distinct_export(batch, &spec, distinct_value,
                view.rows.empty() ? nullptr : view.rows.data(), spec.limit,
                view.domains.data(), spec.key_count, &rows_written, error.data(), error.size())
            : ranked_export
            ? ranked_export(batch, &spec, rank_states.data(), spec.key_count,
                view.rows.empty() ? nullptr : view.rows.data(), spec.limit,
                view.domains.data(), spec.key_count, &rows_written, error.data(), error.size())
            : export_fn(
                batch, &spec, view.rows.empty() ? nullptr : view.rows.data(),
                spec.limit, view.domains.data(), spec.key_count, &rows_written,
                error.data(), error.size());
    }
    if (status != 0 || rows_written < 0 ||
        rows_written > spec.limit) {
        const string detail =
            error[0] ? string(error.data())
                     : "multi-key count-once row count is invalid";
        throw ExecutorException(
            "TQEX multi-key count-once export failed: " + detail);
    }
    view.rows.resize(NumericCast<idx_t>(rows_written));
    for (int32_t key = 0; key < spec.key_count; ++key) {
        const auto &domain = view.domains[NumericCast<idx_t>(key)];
        const auto string_key =
            spec.keys[key].scalar_type ==
            TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
        if ((string_key &&
             (domain.id == 0 || domain.cardinality < 0 ||
              domain.semantics !=
                  TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1)) ||
            (!string_key &&
             (domain.id != 0 || domain.cardinality != 0 ||
              domain.semantics != TQEX_DICTIONARY_SEMANTICS_NONE))) {
            throw ExecutorException(
                "TQEX multi-key count-once returned inconsistent domain metadata");
        }
    }
    for (const auto &row : view.rows) {
        if (row.count < 0 || (!distinct_value && row.count == 0) ||
            row.count > TQEX_MULTI_KEY_COUNT_ONCE_MAX_ROWS) {
            throw ExecutorException(
                "TQEX multi-key count-once returned an invalid COUNT");
        }
        for (int32_t key = 0; key < TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS; ++key) {
            if (row.key_validity[key] != 0 && row.key_validity[key] != 1) {
                throw ExecutorException(
                    "TQEX multi-key count-once returned non-boolean validity");
            }
            if (key >= spec.key_count &&
                (row.key_values[key] != 0 || row.key_validity[key] != 0)) {
                throw ExecutorException(
                    "TQEX multi-key count-once returned non-canonical unused key columns");
            }
            if (key < spec.key_count && row.key_validity[key] == 0 &&
                row.key_values[key] != 0) {
                throw ExecutorException(
                    "TQEX multi-key count-once returned non-canonical NULL payload");
            }
            if (key < spec.key_count && row.key_validity[key] != 0 &&
                spec.keys[key].scalar_type ==
                    TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING &&
                (row.key_values[key] < 0 ||
                 row.key_values[key] >= view.domains[key].cardinality)) {
                throw ExecutorException(
                    "TQEX multi-key count-once returned a dictionary code outside its domain");
            }
        }
    }
    return view;
}

NativeTemporalCountOnceView
NativeAggregateBackend::ExportTemporalCountOnceMinuteOrderedWindow(
    const tqex_batch_state *batch, int32_t timestamp_slot,
    bool descending, bool nulls_first, int64_t limit,
    int64_t offset) const {
    if (!batch || timestamp_slot < 0) {
        throw InvalidInputException(
            "TQEX temporal count-once batch and timestamp slot are invalid");
    }
    if (limit < 0 || limit > TQEX_TEMPORAL_COUNT_ONCE_MAX_LIMIT ||
        offset < 0 || offset > TQEX_TEMPORAL_COUNT_ONCE_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX temporal count-once LIMIT/OFFSET is outside its bounded range");
    }
    auto export_fn = RequireFeature(
        syms->temporal_count_once_export,
        "temporal count-once", "minute ordered-window export");
    NativeTemporalCountOnceView view;
    const auto capacity = NumericCast<idx_t>(limit);
    view.minute_buckets.resize(capacity);
    view.counts.resize(capacity);
    view.key_validity.resize(capacity);
    tqex_temporal_count_once_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    int64_t rows_written = 0;
    std::array<char, TQEX_TEMPORAL_COUNT_ONCE_C_API_ERROR_CAPACITY>
        error {};
    if (export_fn(batch, timestamp_slot, &spec, limit, offset,
                  view.minute_buckets.data(), view.key_validity.data(),
                  view.counts.data(), limit, &rows_written,
                  error.data(), error.size()) != 0 ||
        rows_written < 0 || rows_written > limit) {
        const string detail =
            error[0] ? string(error.data())
                     : "temporal count-once row count is invalid";
        throw ExecutorException(
            "TQEX temporal count-once export failed: " + detail);
    }
    const auto selected_count = NumericCast<idx_t>(rows_written);
    view.minute_buckets.resize(selected_count);
    view.counts.resize(selected_count);
    view.key_validity.resize(selected_count);
    return view;
}

shared_ptr<NativeGroupedDictionaryDistinctOnceResult>
NativeAggregateBackend::CreateGroupedDictionaryDistinctOnce(
    const tqex_batch_state *batch, int32_t group_string_slot,
    int32_t distinct_value_slot, int64_t max_input_rows, bool descending,
    bool nulls_first, int64_t limit, int64_t offset) const {
    if (!batch || group_string_slot < 0 || distinct_value_slot < 0 ||
        max_input_rows < 0) {
        throw InvalidInputException(
            "TQEX grouped dictionary distinct-once creation arguments are invalid");
    }
    if (limit < 0 || limit > TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT ||
        offset < 0 || offset > TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET) {
        throw InvalidInputException(
            "TQEX grouped dictionary distinct-once LIMIT/OFFSET is outside its bounded range");
    }
    auto create_fn = RequireFeature(
        syms->grouped_dictionary_distinct_once_create_batch,
        "grouped dictionary distinct-once", "creation");
    auto destroy_fn = RequireFeature(
        syms->grouped_dictionary_distinct_once_destroy,
        "grouped dictionary distinct-once", "destruction");
    tqex_grouped_distinct_once_order_spec spec {};
    spec.descending = descending ? 1 : 0;
    spec.nulls_first = nulls_first ? 1 : 0;
    spec.limit = limit;
    spec.offset = offset;
    tqex_grouped_dictionary_distinct_once_result *result = nullptr;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(batch, group_string_slot, distinct_value_slot,
                  max_input_rows, &spec, &result, error.data(),
                  error.size()) != 0 || !result) {
        if (result) {
            destroy_fn(result);
        }
        const string detail =
            error[0] ? string(error.data())
                     : "unknown grouped dictionary distinct-once creation failure";
        throw ExecutorException(
            "TQEX grouped dictionary distinct-once creation failed: " +
            detail);
    }
    return shared_ptr<NativeGroupedDictionaryDistinctOnceResult>(
        new NativeGroupedDictionaryDistinctOnceResult(
            destroy_fn, result, limit));
}

int64_t NativeAggregateBackend::GroupedDictionaryDistinctOnceRowCount(
    const NativeGroupedDictionaryDistinctOnceResult &result) const {
    auto row_count_fn = RequireFeature(
        syms->grouped_dictionary_distinct_once_row_count,
        "grouped dictionary distinct-once", "row-count inspection");
    const auto row_count = row_count_fn(result.result);
    if (row_count < 0 || row_count > result.output_capacity) {
        throw ExecutorException(
            "TQEX grouped dictionary distinct-once row count is invalid");
    }
    return row_count;
}

NativeDictionaryGroupedCountView
NativeAggregateBackend::ExportGroupedDictionaryDistinctOnce(
    const NativeGroupedDictionaryDistinctOnceResult &result) const {
    const auto row_count = GroupedDictionaryDistinctOnceRowCount(result);
    NativeDictionaryGroupedCountView view;
    view.dictionary_codes.resize(NumericCast<idx_t>(row_count));
    view.counts.resize(NumericCast<idx_t>(row_count));
    view.key_validity.resize(NumericCast<idx_t>(row_count));
    if (row_count == 0) {
        return view;
    }
    auto export_fn = RequireFeature(
        syms->grouped_dictionary_distinct_once_export_count,
        "grouped dictionary distinct-once", "count export");
    int64_t rows_written = 0;
    std::array<char, TQEX_GROUPED_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (export_fn(result.result, view.dictionary_codes.data(),
                  view.key_validity.data(), view.counts.data(), row_count,
                  &rows_written, error.data(), error.size()) != 0 ||
        rows_written != row_count) {
        const string detail =
            error[0] ? string(error.data())
                     : "grouped dictionary distinct-once export row count differs";
        throw ExecutorException(
            "TQEX grouped dictionary distinct-once export failed: " +
            detail);
    }
    return view;
}

void NativeAggregateBackend::UpdateFromBatch(tqex_aggregate_state *state,
                                             int32_t input_index,
                                             const tqex_batch_state *batch,
                                             int32_t column_slot) const {
    auto update_batch_fn = RequireFeature(syms->update_batch, "aggregate", "resident update");
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_batch_fn(state, input_index, batch, column_slot, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown resident update failure";
        throw ExecutorException("TQEX resident aggregate update failed: " + detail);
    }
}

shared_ptr<NativeLinearAggregateProgram> NativeAggregateBackend::CreateLinearAggregate(
    const vector<tqex_linear_aggregate_spec> &specs, int32_t scalar_type) const {
    auto linear_create_fn = RequireFeature(syms->linear_create, "linear aggregate", "creation");
    auto linear_destroy_fn = RequireFeature(syms->linear_destroy, "linear aggregate", "destruction");
    tqex_linear_aggregate_state *state = nullptr;
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (linear_create_fn(specs.empty() ? nullptr : specs.data(),
                         NumericCast<int64_t>(specs.size()), scalar_type, device_index, &state,
                         error.data(), error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data()) : "unknown linear state creation failure";
        throw ExecutorException("TQEX native linear aggregate state creation failed: " + detail);
    }
    return shared_ptr<NativeLinearAggregateProgram>(
        new NativeLinearAggregateProgram(linear_destroy_fn, state));
}

shared_ptr<NativeLinearAggregateProgram> NativeAggregateBackend::CreateFilteredLinearAggregate(
    const vector<tqex_linear_aggregate_spec> &specs, int32_t scalar_type,
    int32_t compare_kind, int64_t filter_int64_value,
    double filter_double_value) const {
    auto create_fn = RequireFeature(syms->linear_create_filtered, "filtered linear aggregate",
                                    "creation");
    auto destroy_fn = RequireFeature(syms->linear_destroy, "filtered linear aggregate",
                                     "destruction");
    tqex_linear_aggregate_state *state = nullptr;
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (create_fn(specs.empty() ? nullptr : specs.data(),
                  NumericCast<int64_t>(specs.size()), scalar_type, device_index,
                  compare_kind, filter_int64_value, filter_double_value, &state,
                  error.data(), error.size()) != 0 ||
        !state) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown filtered linear state creation failure";
        throw ExecutorException(
            "TQEX fused filtered linear aggregate state creation failed: " + detail);
    }
    return shared_ptr<NativeLinearAggregateProgram>(
        new NativeLinearAggregateProgram(destroy_fn, state));
}

void NativeAggregateBackend::UpdateLinearFromBatch(const NativeLinearAggregateProgram &program,
                                                   const tqex_batch_state *batch,
                                                   int32_t column_slot) const {
    auto linear_update_batch_fn =
        RequireFeature(syms->linear_update_batch, "linear aggregate", "resident update");
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (linear_update_batch_fn(program.state, batch, column_slot, error.data(), error.size()) !=
        0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown linear resident update failure";
        throw ExecutorException("TQEX native linear aggregate update failed: " + detail);
    }
}

void NativeAggregateBackend::UpdateFilteredLinearFromBatch(
    const NativeLinearAggregateProgram &program, const tqex_batch_state *batch,
    int32_t column_slot) const {
    auto update_fn = RequireFeature(syms->linear_update_batch_filtered,
                                    "filtered linear aggregate", "resident update");
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (update_fn(program.state, batch, column_slot, error.data(), error.size()) != 0) {
        const string detail =
            error[0] ? string(error.data())
                     : "unknown filtered linear resident update failure";
        throw ExecutorException(
            "TQEX fused filtered linear aggregate update failed: " + detail);
    }
}

vector<tqex_linear_aggregate_result> NativeAggregateBackend::FinalizeLinear(
    const NativeLinearAggregateProgram &program, idx_t result_count) const {
    auto linear_finalize_fn = RequireFeature(syms->linear_finalize, "linear aggregate", "finalize");
    vector<tqex_linear_aggregate_result> results(result_count);
    std::array<char, TQEX_LINEAR_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (linear_finalize_fn(program.state, results.data(), NumericCast<int64_t>(result_count),
                           error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown linear finalize failure";
        throw ExecutorException("TQEX native linear aggregate finalize failed: " + detail);
    }
    for (auto &result : results) {
        if (result.status != 0) {
            const string detail = result.error[0] ? string(result.error)
                                                  : "unknown linear aggregate result failure";
            throw ExecutorException("TQEX native linear aggregate result failed: " + detail);
        }
    }
    return results;
}

shared_ptr<NativeDecimalAffineProductSumProgram> NativeAggregateBackend::CreateDecimalAffineProductSum(
    const tqex_decimal_affine_product_sum_spec &spec) const {
    auto decimal_affine_create_fn =
        RequireFeature(syms->decimal_affine_create, "decimal affine product-sum", "creation");
    auto decimal_affine_destroy_fn =
        RequireFeature(syms->decimal_affine_destroy, "decimal affine product-sum", "destruction");
    tqex_decimal_affine_product_sum_state *state = nullptr;
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_create_fn(&spec, device_index, &state, error.data(), error.size()) != 0 ||
        !state) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine state creation failure";
        throw ExecutorException("TQEX native decimal affine product-sum state creation failed: " +
                                detail);
    }
    return shared_ptr<NativeDecimalAffineProductSumProgram>(
        new NativeDecimalAffineProductSumProgram(decimal_affine_destroy_fn, state));
}

void NativeAggregateBackend::UpdateDecimalAffineProductSumFromBatch(
    const NativeDecimalAffineProductSumProgram &program, const tqex_batch_state *batch,
    int32_t lhs_slot, int32_t rhs_slot, int32_t predicate_bool_slot) const {
    auto decimal_affine_update_batch_fn = RequireFeature(syms->decimal_affine_update_batch,
                                                         "decimal affine product-sum",
                                                         "resident update");
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_update_batch_fn(program.state, batch, lhs_slot, rhs_slot,
                                       predicate_bool_slot, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine resident update failure";
        throw ExecutorException("TQEX native decimal affine product-sum update failed: " +
                                detail);
    }
}

tqex_decimal_affine_product_sum_result NativeAggregateBackend::FinalizeDecimalAffineProductSum(
    const NativeDecimalAffineProductSumProgram &program) const {
    auto decimal_affine_finalize_fn =
        RequireFeature(syms->decimal_affine_finalize, "decimal affine product-sum", "finalize");
    tqex_decimal_affine_product_sum_result result {};
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_finalize_fn(program.state, &result, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine finalize failure";
        throw ExecutorException("TQEX native decimal affine product-sum finalize failed: " +
                                detail);
    }
    if (result.status != 0) {
        const string detail = result.error[0] ? string(result.error)
                                              : "unknown decimal affine product-sum result failure";
        throw ExecutorException("TQEX native decimal affine product-sum result failed: " +
                                detail);
    }
    return result;
}

shared_ptr<NativeDecimalProductSumProgram> NativeAggregateBackend::CreateDecimalProductSum(
    const tqex_decimal_product_sum_spec &spec) const {
    tqex_decimal_affine_product_sum_spec affine_spec {};
    affine_spec.lhs_width = spec.lhs_width;
    affine_spec.lhs_scale = spec.lhs_scale;
    affine_spec.rhs_width = spec.rhs_width;
    affine_spec.rhs_scale = spec.rhs_scale;
    affine_spec.rhs_multiplier = 1;
    affine_spec.rhs_offset = 0;
    affine_spec.product_width = spec.product_width;
    affine_spec.product_scale = spec.product_scale;
    affine_spec.aggregate_width = spec.aggregate_width;
    affine_spec.aggregate_scale = spec.aggregate_scale;
    affine_spec.predicate_bool_slot = -1;
    auto decimal_affine_create_fn =
        RequireFeature(syms->decimal_affine_create, "decimal affine product-sum", "creation");
    auto decimal_affine_destroy_fn =
        RequireFeature(syms->decimal_affine_destroy, "decimal affine product-sum", "destruction");
    tqex_decimal_affine_product_sum_state *state = nullptr;
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_create_fn(&affine_spec, device_index, &state, error.data(),
                                 error.size()) != 0 || !state) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine state creation failure";
        throw ExecutorException("TQEX native decimal affine product-sum state creation failed: " +
                                detail);
    }
    return shared_ptr<NativeDecimalProductSumProgram>(
        new NativeDecimalProductSumProgram(decimal_affine_destroy_fn, state));
}

void NativeAggregateBackend::UpdateDecimalProductSumFromBatch(
    const NativeDecimalProductSumProgram &program, const tqex_batch_state *batch,
    int32_t lhs_slot, int32_t rhs_slot) const {
    UpdateDecimalProductSumFromBatch(program, batch, lhs_slot, rhs_slot, -1);
}

void NativeAggregateBackend::UpdateDecimalProductSumFromBatch(
    const NativeDecimalProductSumProgram &program, const tqex_batch_state *batch,
    int32_t lhs_slot, int32_t rhs_slot, int32_t predicate_bool_slot) const {
    auto decimal_affine_update_batch_fn = RequireFeature(syms->decimal_affine_update_batch,
                                                         "decimal affine product-sum",
                                                         "resident update");
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_update_batch_fn(program.state, batch, lhs_slot, rhs_slot,
                                       predicate_bool_slot, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine resident update failure";
        throw ExecutorException("TQEX native decimal affine product-sum update failed: " +
                                detail);
    }
}

tqex_decimal_product_sum_result NativeAggregateBackend::FinalizeDecimalProductSum(
    const NativeDecimalProductSumProgram &program) const {
    auto decimal_affine_finalize_fn = RequireFeature(syms->decimal_affine_finalize,
                                                     "decimal affine product-sum", "finalize");
    tqex_decimal_product_sum_result result {};
    std::array<char, TQEX_DECIMAL_C_API_ERROR_CAPACITY> error {};
    if (decimal_affine_finalize_fn(program.state, &result, error.data(), error.size()) != 0) {
        const string detail = error[0] ? string(error.data())
                                       : "unknown decimal affine finalize failure";
        throw ExecutorException("TQEX native decimal affine product-sum finalize failed: " +
                                detail);
    }
    if (result.status != 0) {
        const string detail = result.error[0] ? string(result.error)
                                              : "unknown decimal affine product-sum result failure";
        throw ExecutorException("TQEX native decimal affine product-sum result failed: " +
                                detail);
    }
    return result;
}

vector<tqex_aggregate_result> NativeAggregateBackend::Finalize(tqex_aggregate_state *state,
                                                               idx_t result_count) const {
    auto finalize_fn = RequireFeature(syms->finalize, "aggregate", "finalize");
    vector<tqex_aggregate_result> results(result_count);
    std::array<char, TQEX_AGGREGATE_C_API_ERROR_CAPACITY> error {};
    if (finalize_fn(state, results.data(), NumericCast<int64_t>(result_count), error.data(),
                    error.size()) != 0) {
        const string detail = error[0] ? string(error.data()) : "unknown finalize failure";
        throw ExecutorException("TQEX native aggregate finalize failed: " + detail);
    }
    for (auto &result : results) {
        if (result.status != 0) {
            const string detail = result.error[0] ? string(result.error) : "unknown aggregate result failure";
            throw ExecutorException("TQEX native aggregate result failed: " + detail);
        }
    }
    return results;
}

void NativeAggregateBackend::Destroy(tqex_aggregate_state *state) const {
    if (state) {
        RequireFeature(syms->destroy, "aggregate", "destruction")(state);
    }
}

} // namespace tqex
} // namespace duckdb
