// SPDX-License-Identifier: Apache-2.0
#include "tqex_dense_dictionary_grouped_window_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr int32_t kMaxCpuThreads = 8;
constexpr int64_t kMaxInputRows =
    TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_MAX_INPUT_ROWS;
constexpr int64_t kMaxCardinality =
    TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_MAX_CARDINALITY;
constexpr int64_t kMaxLimit =
    TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_MAX_LIMIT;
constexpr int64_t kMaxOffset =
    TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_MAX_OFFSET;

void CopyError(char *destination, size_t capacity,
               const std::string &message) {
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

void EnsureCpuThreadCap() {
    if (at::get_num_threads() > kMaxCpuThreads) {
        at::set_num_threads(kMaxCpuThreads);
    }
    TqexInitializeInteropThreadCapOnce();
    if (at::get_num_interop_threads() > kMaxCpuThreads) {
        throw std::runtime_error(
            "ATen inter-op thread pool exceeds the 8-thread TQEX cap");
    }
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

bool SameDomain(const TqexDictionaryDomain &actual,
                const tqex_dictionary_domain &expected) {
    return actual.id == expected.id &&
           actual.cardinality == expected.cardinality &&
           actual.semantics == expected.semantics;
}

void ValidateExpectedDomain(const tqex_dictionary_domain *domain,
                            const char *label) {
    if (!domain || domain->id == 0 || domain->cardinality < 0 ||
        domain->cardinality > kMaxCardinality ||
        domain->semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
        throw std::invalid_argument(
            std::string(label) +
            " requires a bounded authoritative exact-lex dictionary domain whose codes are unsigned-byte lexicographic ranks");
    }
}

void ValidateSpec(
    const tqex_dense_dictionary_grouped_window_spec *spec) {
    if (!spec) {
        throw std::invalid_argument(
            "dense dictionary grouped window spec must not be null");
    }
    if (spec->max_input_rows < 0 ||
        spec->max_input_rows > kMaxInputRows) {
        throw std::invalid_argument(
            "dense dictionary grouped window max_input_rows is outside its bounded range");
    }
    if (spec->max_source_length < 0) {
        throw std::invalid_argument(
            "dense dictionary grouped window max_source_length must be non-negative");
    }
    if (spec->limit < 0 || spec->limit > kMaxLimit ||
        spec->offset < 0 || spec->offset > kMaxOffset) {
        throw std::invalid_argument(
            "dense dictionary grouped window limit or offset is outside its bounded range");
    }
    if ((spec->descending != 0 && spec->descending != 1) ||
        (spec->nulls_first != 0 && spec->nulls_first != 1) ||
        (spec->selected_inputs_non_null != 0 &&
         spec->selected_inputs_non_null != 1)) {
        throw std::invalid_argument(
            "dense dictionary grouped window spec flags must be boolean");
    }
    const auto rows = spec->max_input_rows;
    if (rows > 0 &&
        spec->max_source_length >
            std::numeric_limits<int64_t>::max() / rows / rows) {
        throw std::overflow_error(
            "dense dictionary grouped window AVG cross-product proof exceeds signed INT64");
    }
}

struct InputColumns {
    const TqexBatchColumn *derived = nullptr;
    const TqexBatchColumn *source = nullptr;
    const TqexBatchColumn *length = nullptr;
};

InputColumns ValidateBatchAndColumns(
    const tqex_batch_state *batch, int32_t derived_code_slot,
    int32_t source_string_slot,
    const tqex_dictionary_domain &source_domain,
    int32_t source_length_slot,
    const tqex_dense_dictionary_grouped_window_spec &spec) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (batch->row_count < 0 || batch->row_count > spec.max_input_rows) {
        throw std::invalid_argument(
            "dense dictionary grouped window input row count exceeds its configured cap");
    }
    if (!batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != batch->device ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "dense dictionary grouped window selection has an invalid layout");
    }
    const auto column_count = static_cast<int64_t>(batch->columns.size());
    for (const auto slot :
         {derived_code_slot, source_string_slot, source_length_slot}) {
        if (slot < 0 || slot >= column_count) {
            throw std::out_of_range(
                "dense dictionary grouped window column slot is out of range");
        }
    }
    const auto &derived =
        batch->columns[static_cast<size_t>(derived_code_slot)];
    const auto &source =
        batch->columns[static_cast<size_t>(source_string_slot)];
    const auto &length =
        batch->columns[static_cast<size_t>(source_length_slot)];
    if (derived.scalar_type != TQEX_BATCH_SCALAR_INT32 ||
        !derived.values.defined() ||
        derived.values.scalar_type() != at::kInt ||
        derived.values.device() != batch->device ||
        derived.values.numel() != batch->row_count ||
        !derived.validity.defined() ||
        derived.validity.scalar_type() != at::kBool ||
        derived.validity.device() != batch->device ||
        derived.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "dense dictionary grouped window derived code layout is invalid");
    }
    const auto actual_source_domain = TqexQueryDictionaryDomain(source);
    if (source.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !source.dictionary_codes.defined() ||
        source.dictionary_codes.scalar_type() != at::kInt ||
        source.dictionary_codes.device() != batch->device ||
        source.dictionary_codes.numel() != batch->row_count ||
        !source.validity.defined() ||
        source.validity.scalar_type() != at::kBool ||
        source.validity.device() != batch->device ||
        source.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "dense dictionary grouped window source dictionary-code layout is invalid");
    }
    if (!SameDomain(actual_source_domain, source_domain)) {
        throw std::invalid_argument(
            "dense dictionary grouped window source domain mismatch");
    }
    if (length.scalar_type != TQEX_BATCH_SCALAR_INT64 ||
        !length.values.defined() ||
        length.values.scalar_type() != at::kLong ||
        length.values.device() != batch->device ||
        length.values.numel() != batch->row_count ||
        !length.validity.defined() ||
        length.validity.scalar_type() != at::kBool ||
        length.validity.device() != batch->device ||
        length.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "dense dictionary grouped window source length layout is invalid");
    }

    return {&derived, &source, &length};
}

struct DeviceWindow {
    at::Tensor derived_codes;
    at::Tensor derived_validity;
    at::Tensor source_min_codes;
    at::Tensor source_min_validity;
    at::Tensor counts;
    at::Tensor length_sums;
    at::Tensor length_counts;
    at::Tensor avg_validity;
};

at::Tensor NonzeroRows(const at::Tensor &mask) {
    return at::nonzero(mask).reshape({-1}).to(at::kLong);
}

at::Tensor ExactAverageOrder(
    const at::Tensor &group_ids, const at::Tensor &length_sums,
    const at::Tensor &length_counts, bool descending) {
    if (group_ids.numel() == 0) {
        return group_ids;
    }
    auto sums = length_sums.index_select(0, group_ids);
    auto counts = length_counts.index_select(0, group_ids);
    auto averages = sums.to(at::kDouble) / counts.to(at::kDouble);
    auto candidate_positions =
        at::argsort(averages, true, -1, descending);
    auto ordered_ids = group_ids.index_select(0, candidate_positions);
    if (ordered_ids.numel() <= 1) {
        return ordered_ids;
    }
    auto ordered_sums = length_sums.index_select(0, ordered_ids);
    auto ordered_counts = length_counts.index_select(0, ordered_ids);
    const auto pair_count = ordered_ids.numel() - 1;
    auto left_cross = ordered_sums.narrow(0, 0, pair_count) *
                      ordered_counts.narrow(0, 1, pair_count);
    auto right_cross = ordered_sums.narrow(0, 1, pair_count) *
                       ordered_counts.narrow(0, 0, pair_count);
    auto misordered = descending ? left_cross.lt(right_cross)
                                 : left_cross.gt(right_cross);
    if (misordered.any().item<bool>()) {
        throw std::runtime_error(
            "exact rational AVG order verification failed after FLOAT64 candidate sort");
    }
    return ordered_ids;
}

DeviceWindow BuildDeviceWindow(
    const tqex_batch_state &batch, const InputColumns &columns,
    const tqex_dictionary_domain &derived_domain,
    const tqex_dictionary_domain &source_domain,
    const tqex_dense_dictionary_grouped_window_spec &spec) {
    const auto device = batch.device;
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(device);
    const auto dense_size = derived_domain.cardinality + 1;
    const auto null_group_id = derived_domain.cardinality;

    at::Tensor activity_counts;
    at::Tensor length_sums;
    at::Tensor length_counts;
    auto source_min_codes =
        at::full({dense_size}, source_domain.cardinality, long_options);
    if (spec.selected_inputs_non_null != 0) {
        at::Tensor selected_group_ids;
        at::Tensor selected_lengths;
        at::Tensor selected_source_codes;
        if (batch.selection_pristine) {
            selected_group_ids = columns.derived->values.to(at::kLong);
            selected_lengths = columns.length->values;
            selected_source_codes =
                columns.source->dictionary_codes.to(at::kLong);
        } else {
            auto selected_rows = NonzeroRows(batch.selection);
            selected_group_ids = columns.derived->values
                                     .index_select(0, selected_rows)
                                     .to(at::kLong);
            selected_lengths =
                columns.length->values.index_select(0, selected_rows);
            selected_source_codes = columns.source->dictionary_codes
                                        .index_select(0, selected_rows)
                                        .to(at::kLong);
        }
        activity_counts = at::bincount(
            selected_group_ids, std::nullopt, dense_size).to(at::kLong);
        length_counts = activity_counts;
        length_sums = at::zeros({dense_size}, long_options);
        if (selected_lengths.numel() > 0) {
            length_sums.index_add_(
                0, selected_group_ids, selected_lengths);
            source_min_codes.scatter_reduce_(
                0, selected_group_ids, selected_source_codes, "amin", true);
        }
    } else {
        auto all_group_ids = at::where(
            columns.derived->validity,
            columns.derived->values.to(at::kLong),
            at::full({batch.row_count}, null_group_id, long_options));
        auto selected_group_ids =
            all_group_ids.masked_select(batch.selection);
        activity_counts = at::bincount(
            selected_group_ids, std::nullopt, dense_size).to(at::kLong);

        auto length_mask =
            batch.selection.logical_and(columns.length->validity);
        auto length_group_ids = all_group_ids.masked_select(length_mask);
        auto selected_lengths =
            columns.length->values.masked_select(length_mask);
        length_sums = at::zeros({dense_size}, long_options);
        if (selected_lengths.numel() > 0) {
            length_sums.index_add_(0, length_group_ids, selected_lengths);
        }
        length_counts = at::bincount(
            length_group_ids, std::nullopt, dense_size).to(at::kLong);

        auto source_mask =
            batch.selection.logical_and(columns.source->validity);
        auto source_group_ids = all_group_ids.masked_select(source_mask);
        auto selected_source_codes =
            columns.source->dictionary_codes.masked_select(source_mask)
                .to(at::kLong);
        if (selected_source_codes.numel() > 0) {
            source_min_codes.scatter_reduce_(
                0, source_group_ids, selected_source_codes, "amin", true);
        }
    }

    auto qualifying = activity_counts.gt(0).logical_and(
        activity_counts.gt(spec.having_count_greater_than));
    auto qualifying_ids = NonzeroRows(qualifying);
    if (qualifying_ids.numel() == 0 || spec.limit == 0 ||
        spec.offset >= qualifying_ids.numel()) {
        return {
            at::empty({0}, long_options), at::empty({0}, bool_options),
            at::empty({0}, long_options), at::empty({0}, bool_options),
            at::empty({0}, long_options), at::empty({0}, long_options),
            at::empty({0}, long_options), at::empty({0}, bool_options)};
    }

    auto qualifying_avg_valid =
        length_counts.index_select(0, qualifying_ids).gt(0);
    auto valid_positions = NonzeroRows(qualifying_avg_valid);
    auto null_positions = NonzeroRows(qualifying_avg_valid.logical_not());
    auto valid_ids = qualifying_ids.index_select(0, valid_positions);
    auto null_ids = qualifying_ids.index_select(0, null_positions);
    auto ordered_valid = ExactAverageOrder(
        valid_ids, length_sums, length_counts, spec.descending != 0);
    auto ordered_ids = spec.nulls_first != 0
                           ? at::cat({null_ids, ordered_valid}, 0)
                           : at::cat({ordered_valid, null_ids}, 0);

    const auto selected_count =
        std::min(spec.limit, ordered_ids.numel() - spec.offset);
    auto selected_ids =
        ordered_ids.narrow(0, spec.offset, selected_count).contiguous();
    auto derived_validity = selected_ids.ne(null_group_id);
    auto derived_codes = at::where(
        derived_validity, selected_ids, at::zeros_like(selected_ids));
    auto selected_source_min =
        source_min_codes.index_select(0, selected_ids);
    auto source_min_validity =
        selected_source_min.lt(source_domain.cardinality);
    selected_source_min = at::where(
        source_min_validity, selected_source_min,
        at::zeros_like(selected_source_min));
    auto selected_length_counts =
        length_counts.index_select(0, selected_ids);
    auto selected_avg_validity = selected_length_counts.gt(0);
    return {
        std::move(derived_codes),
        std::move(derived_validity),
        std::move(selected_source_min),
        std::move(source_min_validity),
        activity_counts.index_select(0, selected_ids),
        length_sums.index_select(0, selected_ids),
        std::move(selected_length_counts),
        std::move(selected_avg_validity),
    };
}

void ExportDeviceWindow(
    const DeviceWindow &window,
    tqex_dense_dictionary_grouped_window_row *rows,
    int64_t output_capacity, int64_t *rows_written) {
    const auto selected_count = window.counts.numel();
    if (selected_count > output_capacity) {
        throw std::invalid_argument(
            "dense dictionary grouped window output capacity is too small");
    }
    if (selected_count == 0) {
        *rows_written = 0;
        return;
    }
    if (!rows) {
        throw std::invalid_argument(
            "dense dictionary grouped window rows must not be null when output is selected");
    }
    auto packed = at::stack(
        {window.derived_codes,
         window.derived_validity.to(at::kLong),
         window.source_min_codes,
         window.source_min_validity.to(at::kLong),
         window.counts,
         window.length_sums,
         window.length_counts,
         window.avg_validity.to(at::kLong)},
        0).to(at::kCPU).contiguous();
    const auto *values = packed.data_ptr<int64_t>();
    const auto stride = selected_count;
    for (int64_t row_index = 0; row_index < selected_count; ++row_index) {
        auto &row = rows[row_index];
        row = {};
        row.derived_code = static_cast<int32_t>(values[row_index]);
        row.derived_valid =
            static_cast<int32_t>(values[stride + row_index]);
        row.source_min_code =
            static_cast<int32_t>(values[2 * stride + row_index]);
        row.source_min_valid =
            static_cast<int32_t>(values[3 * stride + row_index]);
        row.count = values[4 * stride + row_index];
        row.length_sum = values[5 * stride + row_index];
        row.length_count = values[6 * stride + row_index];
        row.avg_valid =
            static_cast<int32_t>(values[7 * stride + row_index]);
        row.avg_value = row.avg_valid != 0
                            ? static_cast<double>(
                                  static_cast<long double>(row.length_sum) /
                                  static_cast<long double>(row.length_count))
                            : std::numeric_limits<double>::quiet_NaN();
    }
    *rows_written = selected_count;
}

} // namespace

extern "C" uint32_t
tqex_dense_dictionary_grouped_window_c_api_version(void) {
    return TQEX_DENSE_DICTIONARY_GROUPED_WINDOW_C_API_VERSION;
}

extern "C" int32_t
tqex_dense_dictionary_grouped_window_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        EnsureCpuThreadCap();
        auto device = ResolveDevice(device_index);
        auto probe =
            at::empty({0}, at::TensorOptions().dtype(at::kByte).device(device));
        (void)probe;
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dense dictionary grouped window backend error");
        return 0;
    }
}

extern "C" int32_t
tqex_dense_dictionary_grouped_window_export_batch(
    const tqex_batch_state *batch, int32_t derived_code_slot,
    const tqex_dictionary_domain *derived_domain,
    int32_t source_string_slot,
    const tqex_dictionary_domain *source_domain,
    int32_t source_length_slot,
    const tqex_dense_dictionary_grouped_window_spec *spec,
    tqex_dense_dictionary_grouped_window_row *rows,
    int64_t output_capacity, int64_t *rows_written,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (rows_written) {
        *rows_written = 0;
    }
    try {
        EnsureCpuThreadCap();
        if (!rows_written) {
            throw std::invalid_argument(
                "dense dictionary grouped window rows_written must not be null");
        }
        if (output_capacity < 0) {
            throw std::invalid_argument(
                "dense dictionary grouped window output capacity must be non-negative");
        }
        ValidateExpectedDomain(derived_domain, "derived group key");
        ValidateExpectedDomain(source_domain, "source MIN");
        ValidateSpec(spec);
        const auto columns = ValidateBatchAndColumns(
            batch, derived_code_slot, source_string_slot, *source_domain,
            source_length_slot, *spec);
        auto window = BuildDeviceWindow(
            *batch, columns, *derived_domain, *source_domain, *spec);
        ExportDeviceWindow(window, rows, output_capacity, rows_written);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dense dictionary grouped window error");
        return 1;
    }
}
