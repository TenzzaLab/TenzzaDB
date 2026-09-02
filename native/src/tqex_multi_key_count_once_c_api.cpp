// SPDX-License-Identifier: Apache-2.0
#include "tqex_multi_key_count_once_c_api.h"
#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kMinKeys = TQEX_MULTI_KEY_COUNT_ONCE_MIN_KEYS;
constexpr int64_t kMaxKeys = TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS;
constexpr int64_t kMaxRows = TQEX_MULTI_KEY_COUNT_ONCE_MAX_ROWS;
constexpr int64_t kMaxLimit = TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT;
constexpr int64_t kMaxOffset = TQEX_MULTI_KEY_COUNT_ONCE_MAX_OFFSET;
constexpr int64_t kOutputColumns = kMaxKeys * 2 + 1;

static_assert(sizeof(tqex_multi_key_count_once_row) ==
                  static_cast<size_t>(kOutputColumns) * sizeof(int64_t),
              "multi-key COUNT output row must be tightly packed");

void CopyError(char *destination, size_t capacity, const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what())
                            : std::string("unknown native exception");
}

at::Device ResolveDevice(int32_t device_index) {
    if (device_index == -1) {
        return at::Device(at::kCPU);
    }
    if (device_index < -1) {
        throw std::invalid_argument(
            "device index must be -1 for CPU or non-negative for CUDA");
    }
    return at::Device(at::kCUDA, device_index);
}

bool SupportedScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 ||
           scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 ||
           scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
}

void ValidateBatch(const tqex_batch_state *batch) {
    if (!batch || batch->row_count < 0 || batch->row_count > kMaxRows ||
        !batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != batch->device ||
        batch->selection.dim() != 1 ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "multi-key COUNT resident batch shape or selection is invalid");
    }
}

void ValidateSpec(const tqex_batch_state &batch,
                  const tqex_multi_key_count_once_spec &spec) {
    if (spec.key_count < kMinKeys || spec.key_count > kMaxKeys ||
        (spec.descending != 0 && spec.descending != 1) ||
        spec.limit < 0 || spec.limit > kMaxLimit || spec.offset < 0 ||
        spec.offset > kMaxOffset) {
        throw std::invalid_argument(
            "multi-key COUNT spec is outside its bounded contract");
    }
    for (int32_t key = 0; key < spec.key_count; ++key) {
        const auto &descriptor = spec.keys[key];
        if (descriptor.slot < 0 ||
            static_cast<size_t>(descriptor.slot) >= batch.columns.size() ||
            !SupportedScalarType(descriptor.scalar_type) ||
            (descriptor.nulls_first != 0 && descriptor.nulls_first != 1)) {
            throw std::invalid_argument(
                "multi-key COUNT key descriptor is invalid");
        }
    }
}

struct SelectedKey {
    at::Tensor values;
    at::Tensor validity;
    TqexDictionaryDomain domain;
};

SelectedKey LoadSelectedKey(
    const tqex_batch_state &batch,
    const tqex_multi_key_count_once_key &descriptor,
    const at::Tensor &selected_rows) {
    const auto &column = batch.columns[static_cast<size_t>(descriptor.slot)];
    if (!column.validity.defined() ||
        column.validity.device() != batch.device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.dim() != 1 ||
        column.validity.numel() != batch.row_count) {
        throw std::invalid_argument(
            "multi-key COUNT key validity is not row-aligned resident BOOL");
    }
    SelectedKey result;
    result.validity = column.validity.index_select(0, selected_rows).contiguous();
    if (descriptor.scalar_type ==
        TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
        const auto domain = TqexQueryDictionaryDomain(column);
        if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
            !column.dictionary_codes.defined() ||
            column.dictionary_codes.device() != batch.device ||
            column.dictionary_codes.scalar_type() != at::kInt ||
            column.dictionary_codes.dim() != 1 ||
            column.dictionary_codes.numel() != batch.row_count ||
            domain.id == 0 || domain.cardinality < 0 ||
            domain.semantics !=
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
            throw std::invalid_argument(
                "multi-key COUNT string key requires authoritative exact-lex resident codes");
        }
        result.values = column.dictionary_codes.index_select(0, selected_rows)
                            .to(at::kLong).contiguous();
        result.domain = domain;
    } else {
        const auto expected_batch_type =
            descriptor.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32
                ? TQEX_BATCH_SCALAR_INT32
                : TQEX_BATCH_SCALAR_INT64;
        const auto expected_tensor_type =
            descriptor.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32
                ? at::kInt
                : at::kLong;
        if (column.scalar_type != expected_batch_type ||
            !column.values.defined() ||
            column.values.device() != batch.device ||
            column.values.scalar_type() != expected_tensor_type ||
            column.values.dim() != 1 ||
            column.values.numel() != batch.row_count) {
            throw std::invalid_argument(
                "multi-key COUNT numeric key resident layout is invalid");
        }
        result.values = column.values.index_select(0, selected_rows)
                            .to(at::kLong).contiguous();
    }
    result.values = at::where(result.validity, result.values,
                              at::zeros_like(result.values));
    return result;
}

at::Tensor StableArgsort(const at::Tensor &values, const at::Tensor &order) {
    if (order.numel() <= 1) {
        return order;
    }
    auto permutation = at::argsort(values.index_select(0, order), true, -1, false);
    return order.index_select(0, permutation);
}

at::Tensor StableLexOrder(const std::vector<SelectedKey> &keys,
                          const tqex_multi_key_count_once_spec &spec) {
    auto order = at::arange(keys[0].values.numel(),
                            keys[0].values.options().dtype(at::kLong));
    for (int64_t key = spec.key_count - 1; key >= 0; --key) {
        const auto &component = keys[static_cast<size_t>(key)];
        order = StableArgsort(component.values, order);
        auto null_rank = spec.keys[key].nulls_first != 0
                             ? component.validity.to(at::kLong)
                             : component.validity.logical_not().to(at::kLong);
        order = StableArgsort(null_rank, order);
    }
    return order;
}

struct GroupedRuns {
    std::vector<at::Tensor> values;
    std::vector<at::Tensor> validity;
    at::Tensor counts;
};

GroupedRuns BuildGroupedRuns(
    const tqex_batch_state &batch,
    const tqex_multi_key_count_once_spec &spec,
    tqex_multi_key_count_once_domain *domains) {
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(batch.device);
    const auto bool_options = at::TensorOptions().dtype(at::kBool).device(batch.device);
    auto selected_rows = batch.selection.nonzero().reshape({-1}).to(at::kLong);
    const auto selected_count = selected_rows.numel();
    std::vector<SelectedKey> selected_keys;
    selected_keys.reserve(static_cast<size_t>(spec.key_count));
    for (int32_t key = 0; key < spec.key_count; ++key) {
        auto selected = LoadSelectedKey(batch, spec.keys[key], selected_rows);
        domains[key] = {selected.domain.id, selected.domain.cardinality,
                        selected.domain.semantics};
        selected_keys.push_back(std::move(selected));
    }
    GroupedRuns grouped;
    grouped.values.resize(static_cast<size_t>(spec.key_count));
    grouped.validity.resize(static_cast<size_t>(spec.key_count));
    if (selected_count == 0) {
        for (int32_t key = 0; key < spec.key_count; ++key) {
            grouped.values[key] = at::empty({0}, long_options);
            grouped.validity[key] = at::empty({0}, bool_options);
        }
        grouped.counts = at::empty({0}, long_options);
        return grouped;
    }
    auto order = StableLexOrder(selected_keys, spec);
    std::vector<at::Tensor> ordered_values;
    std::vector<at::Tensor> ordered_validity;
    ordered_values.reserve(static_cast<size_t>(spec.key_count));
    ordered_validity.reserve(static_cast<size_t>(spec.key_count));
    for (int32_t key = 0; key < spec.key_count; ++key) {
        ordered_values.push_back(selected_keys[key].values.index_select(0, order));
        ordered_validity.push_back(selected_keys[key].validity.index_select(0, order));
    }
    auto boundary = at::ones({selected_count}, bool_options);
    if (selected_count > 1) {
        auto adjacent_differ = at::zeros({selected_count - 1}, bool_options);
        for (int32_t key = 0; key < spec.key_count; ++key) {
            auto left_valid = ordered_validity[key].narrow(0, 0, selected_count - 1);
            auto right_valid = ordered_validity[key].narrow(0, 1, selected_count - 1);
            adjacent_differ |= left_valid.ne(right_valid).logical_or(
                left_valid.logical_and(right_valid).logical_and(
                    ordered_values[key].narrow(0, 0, selected_count - 1).ne(
                        ordered_values[key].narrow(0, 1, selected_count - 1))));
        }
        boundary.narrow(0, 1, selected_count - 1).copy_(adjacent_differ);
    }
    auto starts = boundary.nonzero().reshape({-1}).to(at::kLong);
    auto ends = at::cat(
        {starts.narrow(0, 1, std::max<int64_t>(starts.numel() - 1, 0)),
         at::full({1}, selected_count, long_options)}, 0);
    grouped.counts = (ends - starts).contiguous();
    for (int32_t key = 0; key < spec.key_count; ++key) {
        grouped.validity[key] = ordered_validity[key].index_select(0, starts).contiguous();
        grouped.values[key] = at::where(
            grouped.validity[key], ordered_values[key].index_select(0, starts),
            at::zeros({starts.numel()}, long_options)).contiguous();
    }
    return grouped;
}

at::Tensor SelectPackedOutput(const GroupedRuns &groups,
                              const tqex_multi_key_count_once_spec &spec) {
    const auto group_count = groups.counts.numel();
    const auto long_options = groups.counts.options().dtype(at::kLong);
    const auto retained_count = std::min<int64_t>(group_count, spec.limit + spec.offset);
    const auto selected_count = spec.offset >= retained_count
                                    ? int64_t {0}
                                    : std::min<int64_t>(spec.limit, retained_count - spec.offset);
    if (selected_count == 0) {
        return at::empty({0, kOutputColumns}, long_options);
    }
    const auto maximum_score =
        static_cast<unsigned __int128>(kMaxRows) *
            static_cast<unsigned __int128>(group_count + 1) +
        static_cast<unsigned __int128>(group_count);
    if (maximum_score > static_cast<unsigned __int128>(
                            std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error("multi-key COUNT ordering score exceeds INT64_MAX");
    }
    auto lex_rank = at::arange(group_count, long_options);
    const auto score_base = group_count + 1;
    auto scores = spec.descending != 0
                      ? groups.counts * score_base + (group_count - lex_rank)
                      : groups.counts * score_base + lex_rank;
    auto retained = std::get<1>(
        at::topk(scores, retained_count, 0, spec.descending != 0, true));
    auto selected = retained.narrow(0, spec.offset, selected_count);
    std::vector<at::Tensor> columns;
    columns.reserve(static_cast<size_t>(kOutputColumns));
    const auto zeros = at::zeros({selected_count}, long_options);
    for (int64_t key = 0; key < kMaxKeys; ++key) {
        columns.push_back(key < spec.key_count
                              ? groups.values[static_cast<size_t>(key)].index_select(0, selected)
                              : zeros);
    }
    for (int64_t key = 0; key < kMaxKeys; ++key) {
        columns.push_back(key < spec.key_count
                              ? groups.validity[static_cast<size_t>(key)]
                                    .index_select(0, selected).to(at::kLong)
                              : zeros);
    }
    columns.push_back(groups.counts.index_select(0, selected));
    return at::stack(columns, 1).contiguous();
}

} // namespace

extern "C" uint32_t tqex_multi_key_count_once_c_api_version(void) {
    return TQEX_MULTI_KEY_COUNT_ONCE_C_API_VERSION;
}

extern "C" int32_t tqex_multi_key_count_once_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        auto device = ResolveDevice(device_index);
        auto probe = at::ones({1}, at::TensorOptions().dtype(at::kLong).device(device));
        (void)probe.sum().item<int64_t>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity, "unknown multi-key COUNT backend error");
        return 0;
    }
}

extern "C" int32_t tqex_multi_key_count_once_export_ordered(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *spec,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    try {
        if (!spec || !written || !domains) {
            throw std::invalid_argument(
                "multi-key COUNT spec, domains, and written output must not be null");
        }
        if (output_capacity < 0 || domain_capacity < spec->key_count) {
            throw std::invalid_argument("multi-key COUNT output capacity is too small");
        }
        ValidateBatch(batch);
        ValidateSpec(*batch, *spec);
        for (int32_t key = 0; key < spec->key_count; ++key) {
            domains[key] = {};
        }
        auto grouped = BuildGroupedRuns(*batch, *spec, domains);
        auto selected = SelectPackedOutput(grouped, *spec);
        const auto selected_count = selected.size(0);
        if (output_capacity < selected_count || (selected_count > 0 && !rows)) {
            throw std::invalid_argument("multi-key COUNT row capacity is too small");
        }
        if (selected_count > 0) {
            auto host = selected.to(at::kCPU).contiguous();
            std::memcpy(rows, host.data_ptr<int64_t>(),
                        static_cast<size_t>(selected_count) *
                            sizeof(tqex_multi_key_count_once_row));
        }
        *written = selected_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native multi-key COUNT error");
        return 1;
    }
}
