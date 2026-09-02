#include "tqex_dictionary_count_once_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

constexpr int32_t kMaxCpuThreads = 8;
constexpr int64_t kMaxInputRows =
    TQEX_DICTIONARY_COUNT_ONCE_MAX_INPUT_ROWS;
constexpr int64_t kMaxCardinality =
    TQEX_DICTIONARY_COUNT_ONCE_MAX_CARDINALITY;
constexpr int64_t kMaxLimit = TQEX_DICTIONARY_COUNT_ONCE_MAX_LIMIT;
constexpr int64_t kMaxOffset = TQEX_DICTIONARY_COUNT_ONCE_MAX_OFFSET;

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

at::Tensor SelectedRows(const at::Tensor &mask) {
    return at::nonzero(mask).reshape({-1}).to(at::kLong);
}

void ValidateBatchAndColumn(const tqex_batch_state *batch,
                            int32_t string_slot) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (batch->row_count < 0 || batch->row_count > kMaxInputRows) {
        throw std::invalid_argument(
            "one-shot dictionary COUNT input row count exceeds its bounded cap");
    }
    if (!batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != batch->device ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "one-shot dictionary COUNT selection has an invalid layout");
    }
    if (string_slot < 0 ||
        static_cast<size_t>(string_slot) >= batch->columns.size()) {
        throw std::out_of_range(
            "one-shot dictionary COUNT string slot is out of range");
    }
    const auto &column = batch->columns[static_cast<size_t>(string_slot)];
    const auto domain = TqexQueryDictionaryDomain(column);
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        domain.id == 0 || domain.cardinality < 0 ||
        domain.cardinality > kMaxCardinality) {
        throw std::invalid_argument(
            "one-shot dictionary COUNT requires a bounded authoritative exact-lex VARCHAR domain");
    }
    if (!column.dictionary_codes.defined() ||
        column.dictionary_codes.scalar_type() != at::kInt ||
        column.dictionary_codes.device() != batch->device ||
        column.dictionary_codes.numel() != batch->row_count ||
        !column.validity.defined() ||
        column.validity.device() != batch->device ||
        column.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "one-shot dictionary COUNT authoritative code layout is invalid");
    }
}

struct OrderedCountWindow {
    at::Tensor codes;
    at::Tensor validity;
    at::Tensor counts;
};

OrderedCountWindow BuildOrderedWindow(
    const tqex_batch_state &batch, int32_t string_slot,
    const tqex_dictionary_count_once_order_spec &spec, int64_t limit,
    int64_t offset) {
    const auto &column = batch.columns[static_cast<size_t>(string_slot)];
    const auto domain = TqexQueryDictionaryDomain(column);
    auto validity = column.validity.to(at::kBool);
    auto selected_valid = batch.selection.logical_and(validity);
    auto selected_codes =
        column.dictionary_codes.masked_select(selected_valid).to(at::kLong);
    auto histogram = at::bincount(selected_codes, std::nullopt,
                                  domain.cardinality);
    auto active_codes = SelectedRows(histogram.gt(0));
    auto active_counts = histogram.index_select(0, active_codes).to(at::kLong);

    auto null_count = batch.selection
                          .logical_and(validity.logical_not())
                          .to(at::kLong)
                          .sum()
                          .reshape({1});
    const auto device = batch.device;
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(device);
    auto valid_flags = at::ones({active_codes.numel()}, bool_options);
    auto null_code = at::zeros({1}, long_options);
    auto null_flag = at::zeros({1}, bool_options);
    auto null_active = null_count.gt(0).to(at::kBool);
    at::Tensor candidate_codes;
    at::Tensor candidate_counts;
    at::Tensor candidate_validity;
    at::Tensor active;
    if (spec.nulls_first != 0) {
        candidate_codes = at::cat({null_code, active_codes}, 0);
        candidate_counts = at::cat({null_count, active_counts}, 0);
        candidate_validity = at::cat({null_flag, valid_flags}, 0);
        active = at::cat({null_active, valid_flags}, 0);
    } else {
        candidate_codes = at::cat({active_codes, null_code}, 0);
        candidate_counts = at::cat({active_counts, null_count}, 0);
        candidate_validity = at::cat({valid_flags, null_flag}, 0);
        active = at::cat({valid_flags, null_active}, 0);
    }
    auto active_rows = SelectedRows(active);
    auto codes = candidate_codes.index_select(0, active_rows);
    auto counts = candidate_counts.index_select(0, active_rows);
    auto key_validity = candidate_validity.index_select(0, active_rows);

    const auto group_count = counts.numel();
    const auto retained_count =
        std::min<int64_t>(group_count, limit + offset);
    const auto selected_count =
        offset >= retained_count
            ? int64_t {0}
            : std::min<int64_t>(limit, retained_count - offset);
    if (selected_count == 0) {
        return {
            at::empty({0}, at::TensorOptions().dtype(at::kInt).device(device)),
            at::empty({0}, bool_options),
            at::empty({0}, long_options),
        };
    }

    // Candidate order is the exact secondary tie order: authoritative codes
    // ascend and NULL occupies its declared position. Pack that unique rank
    // with COUNT into a bounded INT64 score, then select only limit+offset
    // groups. count<=2M and group_count<=2M+1 keep the product far below INT64.
    auto tie_rank = at::arange(group_count, long_options);
    const auto score_base = group_count + 1;
    auto scores = spec.descending != 0
                      ? counts * score_base + (group_count - tie_rank)
                      : counts * score_base + tie_rank;
    auto retained_order = std::get<1>(at::topk(
        scores, retained_count, -1, spec.descending != 0, true));
    auto order = retained_order.narrow(0, offset, selected_count);
    return {
        codes.index_select(0, order)
            .to(at::kInt)
            .contiguous(),
        key_validity.index_select(0, order)
            .contiguous(),
        counts.index_select(0, order)
            .contiguous(),
    };
}

} // namespace

extern "C" uint32_t tqex_dictionary_count_once_c_api_version(void) {
    return TQEX_DICTIONARY_COUNT_ONCE_C_API_VERSION;
}

extern "C" int32_t tqex_dictionary_count_once_backend_available(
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
                  "unknown one-shot dictionary COUNT backend error");
        return 0;
    }
}

extern "C" int32_t tqex_dictionary_count_once_export_ordered_window(
    const tqex_batch_state *batch, int32_t string_slot,
    const tqex_dictionary_count_once_order_spec *spec, int64_t limit,
    int64_t offset, int32_t *dictionary_codes_out,
    uint8_t *key_validity_out, int64_t *counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (rows_written) {
        *rows_written = 0;
    }
    try {
        EnsureCpuThreadCap();
        if (!spec || !rows_written) {
            throw std::invalid_argument(
                "one-shot dictionary COUNT spec and rows_written must not be null");
        }
        if ((spec->descending != 0 && spec->descending != 1) ||
            (spec->nulls_first != 0 && spec->nulls_first != 1)) {
            throw std::invalid_argument(
                "one-shot dictionary COUNT order flags must be boolean");
        }
        if (limit < 0 || limit > kMaxLimit || offset < 0 ||
            offset > kMaxOffset || output_capacity < 0) {
            throw std::invalid_argument(
                "one-shot dictionary COUNT limit, offset, or capacity is outside its bounded range");
        }
        ValidateBatchAndColumn(batch, string_slot);
        auto selected =
            BuildOrderedWindow(*batch, string_slot, *spec, limit, offset);
        const auto selected_count = selected.counts.numel();
        if (selected_count > output_capacity) {
            throw std::invalid_argument(
                "one-shot dictionary COUNT output capacity is below the selected window");
        }
        if (selected_count == 0) {
            return 0;
        }
        if (!dictionary_codes_out || !key_validity_out || !counts_out) {
            throw std::invalid_argument(
                "one-shot dictionary COUNT output buffers must not be null");
        }
        auto host_codes = selected.codes.to(at::kCPU).contiguous();
        auto host_validity =
            selected.validity.to(at::kByte).to(at::kCPU).contiguous();
        auto host_counts = selected.counts.to(at::kCPU).contiguous();
        std::memcpy(dictionary_codes_out, host_codes.data_ptr<int32_t>(),
                    static_cast<size_t>(selected_count) * sizeof(int32_t));
        std::memcpy(key_validity_out, host_validity.data_ptr<uint8_t>(),
                    static_cast<size_t>(selected_count) * sizeof(uint8_t));
        std::memcpy(counts_out, host_counts.data_ptr<int64_t>(),
                    static_cast<size_t>(selected_count) * sizeof(int64_t));
        *rows_written = selected_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown one-shot dictionary COUNT error");
        return 1;
    }
}
