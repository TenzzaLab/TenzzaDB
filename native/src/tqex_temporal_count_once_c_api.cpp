// SPDX-License-Identifier: Apache-2.0
#include "tqex_temporal_count_once_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

constexpr int32_t kMaxCpuThreads = 8;
constexpr int64_t kMaxInputRows =
    TQEX_TEMPORAL_COUNT_ONCE_MAX_INPUT_ROWS;
constexpr int64_t kMaxLimit = TQEX_TEMPORAL_COUNT_ONCE_MAX_LIMIT;
constexpr int64_t kMaxOffset = TQEX_TEMPORAL_COUNT_ONCE_MAX_OFFSET;
constexpr int64_t kMicrosPerMinute = 60'000'000;
constexpr int64_t kTimestampInfinity =
    std::numeric_limits<int64_t>::max();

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

void ValidateBatchAndColumn(const tqex_batch_state *batch,
                            int32_t timestamp_slot) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (batch->row_count < 0 || batch->row_count > kMaxInputRows) {
        throw std::invalid_argument(
            "one-shot temporal COUNT input row count exceeds its bounded cap");
    }
    if (!batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != batch->device ||
        batch->selection.dim() != 1 ||
        batch->selection.numel() != batch->row_count ||
        !batch->selection.is_contiguous()) {
        throw std::invalid_argument(
            "one-shot temporal COUNT selection has an invalid layout");
    }
    if (timestamp_slot < 0 ||
        static_cast<size_t>(timestamp_slot) >= batch->columns.size()) {
        throw std::out_of_range(
            "one-shot temporal COUNT timestamp slot is out of range");
    }
    const auto &column =
        batch->columns[static_cast<size_t>(timestamp_slot)];
    if (column.scalar_type != TQEX_BATCH_SCALAR_INT64 ||
        !column.values.defined() ||
        column.values.scalar_type() != at::kLong ||
        column.values.device() != batch->device || column.values.dim() != 1 ||
        column.values.numel() != batch->row_count ||
        !column.values.is_contiguous() || !column.validity.defined() ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.device() != batch->device ||
        column.validity.dim() != 1 ||
        column.validity.numel() != batch->row_count ||
        !column.validity.is_contiguous()) {
        throw std::invalid_argument(
            "one-shot temporal COUNT requires a resident INT64 TIMESTAMP carrier");
    }
}

struct OrderedWindow {
    at::Tensor buckets;
    at::Tensor validity;
    at::Tensor counts;
};

OrderedWindow BuildOrderedWindow(
    const tqex_batch_state &batch, int32_t timestamp_slot,
    const tqex_temporal_count_once_order_spec &spec, int64_t limit,
    int64_t offset) {
    const auto &column =
        batch.columns[static_cast<size_t>(timestamp_slot)];
    const auto device = batch.device;
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(device);

    auto validity = column.validity.to(at::kBool);
    auto selected_valid = batch.selection.logical_and(validity);
    auto selected_micros = column.values.masked_select(selected_valid);
    auto finite = selected_micros.ne(kTimestampInfinity)
                      .logical_and(selected_micros.ne(-kTimestampInfinity));
    auto safe_micros =
        at::where(finite, selected_micros, at::zeros_like(selected_micros));
    auto finite_buckets =
        at::div(safe_micros, kMicrosPerMinute, "floor") * kMicrosPerMinute;
    auto buckets = at::where(finite, finite_buckets, selected_micros);

    auto unique = at::_unique2(buckets, true, false, true);
    auto sorted_buckets = std::get<0>(unique).to(at::kLong).contiguous();
    auto sorted_counts = std::get<2>(unique).to(at::kLong).contiguous();
    if (spec.descending != 0) {
        sorted_buckets = sorted_buckets.flip({0});
        sorted_counts = sorted_counts.flip({0});
    }

    auto valid_flags = at::ones({sorted_buckets.numel()}, bool_options);
    auto null_count = batch.selection
                          .logical_and(validity.logical_not())
                          .to(at::kLong)
                          .sum()
                          .reshape({1});
    auto null_bucket = at::zeros({1}, long_options);
    auto null_flag = at::zeros({1}, bool_options);
    auto null_active = null_count.gt(0).to(at::kBool);

    at::Tensor candidate_buckets;
    at::Tensor candidate_validity;
    at::Tensor candidate_counts;
    at::Tensor active;
    if (spec.nulls_first != 0) {
        candidate_buckets = at::cat({null_bucket, sorted_buckets}, 0);
        candidate_validity = at::cat({null_flag, valid_flags}, 0);
        candidate_counts = at::cat({null_count, sorted_counts}, 0);
        active = at::cat({null_active, valid_flags}, 0);
    } else {
        candidate_buckets = at::cat({sorted_buckets, null_bucket}, 0);
        candidate_validity = at::cat({valid_flags, null_flag}, 0);
        candidate_counts = at::cat({sorted_counts, null_count}, 0);
        active = at::cat({valid_flags, null_active}, 0);
    }
    auto active_rows = at::nonzero(active).reshape({-1}).to(at::kLong);
    auto ordered_buckets = candidate_buckets.index_select(0, active_rows);
    auto ordered_validity = candidate_validity.index_select(0, active_rows);
    auto ordered_counts = candidate_counts.index_select(0, active_rows);

    const auto group_count = ordered_counts.numel();
    const auto selected_count =
        offset >= group_count
            ? int64_t {0}
            : std::min<int64_t>(limit, group_count - offset);
    return {
        ordered_buckets.narrow(0, std::min(offset, group_count),
                               selected_count)
            .contiguous(),
        ordered_validity.narrow(0, std::min(offset, group_count),
                                selected_count)
            .contiguous(),
        ordered_counts.narrow(0, std::min(offset, group_count),
                              selected_count)
            .contiguous(),
    };
}

} // namespace

extern "C" uint32_t tqex_temporal_count_once_c_api_version(void) {
    return TQEX_TEMPORAL_COUNT_ONCE_C_API_VERSION;
}

extern "C" int32_t tqex_temporal_count_once_backend_available(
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
                  "unknown one-shot temporal COUNT backend error");
        return 0;
    }
}

extern "C" int32_t
tqex_temporal_count_once_export_minute_ordered_window(
    const tqex_batch_state *batch, int32_t timestamp_slot,
    const tqex_temporal_count_once_order_spec *spec, int64_t limit,
    int64_t offset, int64_t *minute_buckets_out,
    uint8_t *key_validity_out, int64_t *counts_out,
    int64_t output_capacity, int64_t *rows_written, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (rows_written) {
        *rows_written = 0;
    }
    try {
        EnsureCpuThreadCap();
        if (!spec || !rows_written) {
            throw std::invalid_argument(
                "one-shot temporal COUNT spec and rows_written must not be null");
        }
        if ((spec->descending != 0 && spec->descending != 1) ||
            (spec->nulls_first != 0 && spec->nulls_first != 1)) {
            throw std::invalid_argument(
                "one-shot temporal COUNT order flags must be boolean");
        }
        if (limit < 0 || limit > kMaxLimit || offset < 0 ||
            offset > kMaxOffset || output_capacity < 0) {
            throw std::invalid_argument(
                "one-shot temporal COUNT limit, offset, or capacity is outside its bounded range");
        }
        ValidateBatchAndColumn(batch, timestamp_slot);
        auto selected = BuildOrderedWindow(
            *batch, timestamp_slot, *spec, limit, offset);
        const auto selected_count = selected.counts.numel();
        if (selected_count > output_capacity) {
            throw std::invalid_argument(
                "one-shot temporal COUNT output capacity is below the selected window");
        }
        if (selected_count == 0) {
            return 0;
        }
        if (!minute_buckets_out || !key_validity_out || !counts_out) {
            throw std::invalid_argument(
                "one-shot temporal COUNT output buffers must not be null");
        }

        // Pack the complete bounded result before the only device-to-host
        // transfer. Validity occupies one INT64 plane and is narrowed with the
        // corresponding buckets/counts before crossing the boundary.
        auto host = at::stack(
                        {selected.buckets,
                         selected.validity.to(at::kLong), selected.counts},
                        0)
                        .to(at::kCPU)
                        .contiguous();
        const auto *payload = host.data_ptr<int64_t>();
        std::memcpy(minute_buckets_out, payload,
                    static_cast<size_t>(selected_count) * sizeof(int64_t));
        std::memcpy(counts_out, payload + 2 * selected_count,
                    static_cast<size_t>(selected_count) * sizeof(int64_t));
        const auto *host_validity = payload + selected_count;
        for (int64_t index = 0; index < selected_count; ++index) {
            key_validity_out[index] =
                static_cast<uint8_t>(host_validity[index]);
        }
        *rows_written = selected_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown one-shot temporal COUNT error");
        return 1;
    }
}
