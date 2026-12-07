// SPDX-License-Identifier: Apache-2.0
#include "tqex_numeric_pair_count_window_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

constexpr int32_t kMaxCpuThreads = 8;
constexpr int64_t kMaxRows = TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_ROWS;
constexpr int64_t kMaxLimit = TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_LIMIT;
constexpr int64_t kMaxOffset = TQEX_NUMERIC_PAIR_COUNT_WINDOW_MAX_OFFSET;
constexpr size_t kKeyCount = TQEX_NUMERIC_PAIR_COUNT_WINDOW_KEY_COUNT;

static_assert(sizeof(tqex_numeric_pair_count_window_row) ==
                  5 * sizeof(int64_t),
              "numeric pair COUNT output row must be tightly packed");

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

at::ScalarType ToAtenScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT32:
        return at::kInt;
    case TQEX_NUMERIC_PAIR_COUNT_WINDOW_SCALAR_INT64:
        return at::kLong;
    default:
        throw std::invalid_argument(
            "numeric pair COUNT keys must be INT32 or INT64");
    }
}

unsigned __int128 RangeWidth(int64_t minimum, int64_t maximum) {
    if (minimum > maximum) {
        throw std::invalid_argument(
            "numeric pair COUNT key range minimum exceeds maximum");
    }
    const auto width = static_cast<__int128>(maximum) -
                       static_cast<__int128>(minimum) + 1;
    return static_cast<unsigned __int128>(width);
}

struct PackedDomain {
    bool fits = false;
    int64_t width1 = 0;
    std::array<unsigned __int128, kKeyCount> valid_widths {};
};

PackedDomain ResolvePackedDomain(
    const tqex_numeric_pair_count_window_spec &spec) {
    PackedDomain result;
    std::array<unsigned __int128, kKeyCount> widths {};
    for (size_t key = 0; key < kKeyCount; ++key) {
        result.valid_widths[key] = RangeWidth(
            spec.key_min_values[key], spec.key_max_values[key]);
        widths[key] = result.valid_widths[key] +
                      static_cast<unsigned __int128>(
                          spec.key_nullable[key] != 0);
    }
    const auto maximum = static_cast<unsigned __int128>(
        std::numeric_limits<int64_t>::max());
    if (widths[0] == 0 || widths[1] == 0 || widths[0] > maximum ||
        widths[1] > maximum || widths[0] > maximum / widths[1]) {
        return result;
    }
    result.fits = true;
    result.width1 = static_cast<int64_t>(widths[1]);
    return result;
}

void ValidateSpec(const tqex_numeric_pair_count_window_spec &spec) {
    for (size_t key = 0; key < kKeyCount; ++key) {
        if (spec.key_slots[key] < 0) {
            throw std::invalid_argument(
                "numeric pair COUNT key slots must be non-negative");
        }
        (void)ToAtenScalarType(spec.key_scalar_types[key]);
        (void)RangeWidth(spec.key_min_values[key],
                         spec.key_max_values[key]);
        if (spec.key_nullable[key] != 0 &&
            spec.key_nullable[key] != 1) {
            throw std::invalid_argument(
                "numeric pair COUNT nullable flags must be boolean");
        }
    }
    if (spec.key_slots[0] == spec.key_slots[1]) {
        throw std::invalid_argument(
            "numeric pair COUNT key slots must be distinct");
    }
    if ((spec.descending != 0 && spec.descending != 1) ||
        (spec.nulls_first != 0 && spec.nulls_first != 1)) {
        throw std::invalid_argument(
            "numeric pair COUNT order flags must be boolean");
    }
    if (spec.limit < 0 || spec.limit > kMaxLimit || spec.offset < 0 ||
        spec.offset > kMaxOffset) {
        throw std::invalid_argument(
            "numeric pair COUNT limit or offset exceeds its bounded cap");
    }
}

const TqexBatchColumn &RequireColumn(
    const tqex_batch_state &batch, int32_t slot, int32_t scalar_type) {
    if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
        throw std::out_of_range(
            "numeric pair COUNT key slot is outside the resident batch");
    }
    const auto &column = batch.columns[static_cast<size_t>(slot)];
    if (column.scalar_type != scalar_type || !column.values.defined() ||
        column.values.scalar_type() != ToAtenScalarType(scalar_type) ||
        column.values.device() != batch.device ||
        column.values.numel() != batch.row_count ||
        !column.validity.defined() ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.device() != batch.device ||
        column.validity.numel() != batch.row_count) {
        throw std::invalid_argument(
            "numeric pair COUNT key must be a matching resident INT32/INT64 column");
    }
    return column;
}

void ValidateBatch(const tqex_batch_state *batch) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (batch->row_count < 0 || batch->row_count > kMaxRows ||
        !batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != batch->device ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "numeric pair COUNT resident batch shape or selection is invalid");
    }
}

at::Tensor StableArgsort(const at::Tensor &values,
                         const at::Tensor &order) {
    if (order.numel() <= 1) {
        return order;
    }
    auto permutation = at::argsort(
        values.index_select(0, order), true, -1, false);
    return order.index_select(0, permutation);
}

at::Tensor NullableDigit(
    const at::Tensor &values, const at::Tensor &validity,
    int64_t minimum, unsigned __int128 valid_width, bool nullable,
    bool nulls_first) {
    if (!nullable) {
        return values - minimum;
    }
    // Replacing NULL payloads before subtraction avoids signed overflow when a
    // narrow valid domain sits next to INT64_MIN or INT64_MAX.
    auto safe_values = at::where(
        validity, values, at::full_like(values, minimum));
    auto valid_digit = safe_values - minimum;
    if (nulls_first) {
        return at::where(validity, valid_digit + 1,
                         at::zeros_like(valid_digit));
    }
    return at::where(
        validity, valid_digit,
        at::full_like(valid_digit, static_cast<int64_t>(valid_width)));
}

at::Tensor StableLexOrder(
    const std::array<at::Tensor, kKeyCount> &keys,
    const std::array<at::Tensor, kKeyCount> &validity,
    const tqex_numeric_pair_count_window_spec &spec) {
    const auto long_options = keys[0].options().dtype(at::kLong);
    auto order = at::arange(keys[0].numel(), long_options);
    for (int64_t key = static_cast<int64_t>(kKeyCount) - 1;
         key >= 0; --key) {
        auto normalized = at::where(
            validity[static_cast<size_t>(key)],
            keys[static_cast<size_t>(key)],
            at::zeros_like(keys[static_cast<size_t>(key)]));
        order = StableArgsort(normalized, order);
        if (spec.key_nullable[static_cast<size_t>(key)] != 0) {
            auto null_rank = spec.nulls_first != 0
                                 ? validity[static_cast<size_t>(key)]
                                       .to(at::kLong)
                                 : validity[static_cast<size_t>(key)]
                                       .logical_not()
                                       .to(at::kLong);
            order = StableArgsort(null_rank, order);
        }
    }
    return order;
}

struct GroupedRuns {
    std::array<at::Tensor, kKeyCount> keys;
    std::array<at::Tensor, kKeyCount> validity;
    at::Tensor counts;
    at::Tensor representative_order;
    at::Tensor group_starts;
};

GroupedRuns BuildGroupedRuns(
    const tqex_batch_state &batch,
    const tqex_numeric_pair_count_window_spec &spec) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(batch.device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(batch.device);
    auto selected_rows =
        batch.selection.nonzero().reshape({-1}).to(at::kLong);
    const auto selected_count = selected_rows.numel();
    if (selected_count == 0) {
        return {{at::empty({0}, long_options), at::empty({0}, long_options)},
                {at::empty({0}, bool_options), at::empty({0}, bool_options)},
                at::empty({0}, long_options), {}, {}};
    }

    std::array<at::Tensor, kKeyCount> selected_keys;
    std::array<at::Tensor, kKeyCount> selected_validity;
    for (size_t key = 0; key < kKeyCount; ++key) {
        const auto &column = RequireColumn(
            batch, spec.key_slots[key], spec.key_scalar_types[key]);
        selected_keys[key] = column.values.index_select(0, selected_rows)
                                 .to(at::kLong)
                                 .contiguous();
        selected_validity[key] =
            spec.key_nullable[key] != 0
                ? column.validity.index_select(0, selected_rows).contiguous()
                : at::ones({selected_count}, bool_options);
    }

    const auto packed_domain = ResolvePackedDomain(spec);
    at::Tensor order;
    at::Tensor packed;
    if (packed_domain.fits) {
        auto digit0 = NullableDigit(
            selected_keys[0], selected_validity[0], spec.key_min_values[0],
            packed_domain.valid_widths[0], spec.key_nullable[0] != 0,
            spec.nulls_first != 0);
        auto digit1 = NullableDigit(
            selected_keys[1], selected_validity[1], spec.key_min_values[1],
            packed_domain.valid_widths[1], spec.key_nullable[1] != 0,
            spec.nulls_first != 0);
        // key0 is the major lexicographic component; key1 is the minor one.
        packed = digit1 + digit0 * packed_domain.width1;
        auto sorted = at::sort(packed, true, -1, false);
        GroupedRuns grouped;
        grouped.counts = std::get<2>(
            at::unique_consecutive(std::get<0>(sorted), false, true));
        grouped.group_starts = at::cumsum(grouped.counts, 0) - grouped.counts;
        grouped.representative_order = std::get<1>(sorted);
        // Keep selected inputs, not per-group key copies. The output window
        // chooses representative rows only after COUNT/lexicographic TopN.
        grouped.keys = std::move(selected_keys);
        grouped.validity = std::move(selected_validity);
        return grouped;
    } else {
        order = StableLexOrder(selected_keys, selected_validity, spec);
    }

    std::array<at::Tensor, kKeyCount> ordered_keys;
    std::array<at::Tensor, kKeyCount> ordered_validity;
    for (size_t key = 0; key < kKeyCount; ++key) {
        ordered_keys[key] = selected_keys[key].index_select(0, order);
        ordered_validity[key] =
            selected_validity[key].index_select(0, order);
    }

    auto boundary = at::ones({selected_count}, bool_options);
    if (selected_count > 1) {
        at::Tensor adjacent_differ;
        if (packed_domain.fits) {
            auto ordered_packed = packed.index_select(0, order);
            adjacent_differ =
                ordered_packed.narrow(0, 1, selected_count - 1)
                    .ne(ordered_packed.narrow(0, 0, selected_count - 1));
        } else {
            adjacent_differ = at::zeros({selected_count - 1}, bool_options);
            for (size_t key = 0; key < kKeyCount; ++key) {
                auto left_valid =
                    ordered_validity[key].narrow(0, 0, selected_count - 1);
                auto right_valid =
                    ordered_validity[key].narrow(0, 1, selected_count - 1);
                auto validity_differs = left_valid.ne(right_valid);
                auto valid_value_differs =
                    left_valid.logical_and(right_valid)
                        .logical_and(
                            ordered_keys[key]
                                .narrow(0, 0, selected_count - 1)
                                .ne(ordered_keys[key].narrow(
                                    0, 1, selected_count - 1)));
                adjacent_differ |=
                    validity_differs.logical_or(valid_value_differs);
            }
        }
        boundary.narrow(0, 1, selected_count - 1)
            .copy_(adjacent_differ);
    }

    auto starts = boundary.nonzero().reshape({-1}).to(at::kLong);
    auto ends = at::cat(
        {starts.narrow(0, 1, std::max<int64_t>(starts.numel() - 1, 0)),
         at::full({1}, selected_count, long_options)},
        0);
    auto counts = ends - starts;

    GroupedRuns grouped;
    grouped.counts = std::move(counts);
    for (size_t key = 0; key < kKeyCount; ++key) {
        grouped.validity[key] =
            ordered_validity[key].index_select(0, starts).contiguous();
        grouped.keys[key] = at::where(
                                grouped.validity[key],
                                ordered_keys[key].index_select(0, starts),
                                at::zeros({starts.numel()}, long_options))
                                .contiguous();
    }
    return grouped;
}

at::Tensor SelectPackedOutput(
    const GroupedRuns &groups,
    const tqex_numeric_pair_count_window_spec &spec) {
    const auto group_count = groups.counts.numel();
    const auto long_options = groups.counts.options().dtype(at::kLong);
    const auto retained_count =
        std::min<int64_t>(group_count, spec.limit + spec.offset);
    const auto selected_count =
        spec.offset >= retained_count
            ? int64_t {0}
            : std::min<int64_t>(spec.limit,
                                retained_count - spec.offset);
    if (selected_count == 0) {
        return at::empty({0, 5}, long_options);
    }

    // COUNT <= 2M and group_count <= 2M make the unique COUNT+lex score
    // bounded. Keep this explicit checked proof next to the multiplication so
    // future cap changes cannot silently introduce signed overflow.
    const auto maximum_score =
        static_cast<unsigned __int128>(kMaxRows) *
            static_cast<unsigned __int128>(group_count + 1) +
        static_cast<unsigned __int128>(group_count);
    if (maximum_score > static_cast<unsigned __int128>(
                            std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error(
            "numeric pair COUNT ordering score exceeds INT64_MAX");
    }
    auto lex_rank = at::arange(group_count, long_options);
    const auto score_base = group_count + 1;
    auto scores =
        spec.descending != 0
            ? groups.counts * score_base + (group_count - lex_rank)
            : groups.counts * score_base + lex_rank;
    auto retained = std::get<1>(at::topk(
        scores, retained_count, 0, spec.descending != 0, true));
    auto selected = retained.narrow(0, spec.offset, selected_count);
    const auto key_rows = groups.representative_order.defined()
        ? groups.representative_order.index_select(
              0, groups.group_starts.index_select(0, selected))
        : selected;
    auto validity0 = groups.validity[0].index_select(0, key_rows);
    auto validity1 = groups.validity[1].index_select(0, key_rows);
    auto key0 = groups.keys[0].index_select(0, key_rows);
    auto key1 = groups.keys[1].index_select(0, key_rows);
    if (groups.representative_order.defined()) {
        const auto zeros = at::zeros({selected_count}, long_options);
        key0 = at::where(validity0, key0, zeros);
        key1 = at::where(validity1, key1, zeros);
    }

    return at::stack(
               {key0, key1,
                groups.counts.index_select(0, selected),
                validity0.to(at::kLong), validity1.to(at::kLong)},
               1)
        .contiguous();
}

} // namespace

extern "C" uint32_t
tqex_numeric_pair_count_window_c_api_version(void) {
    return TQEX_NUMERIC_PAIR_COUNT_WINDOW_C_API_VERSION;
}

extern "C" int32_t tqex_numeric_pair_count_window_backend_available(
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
                  "unknown numeric pair COUNT backend error");
        return 0;
    }
}

extern "C" int32_t tqex_numeric_pair_count_window_export_ordered(
    const tqex_batch_state *batch,
    const tqex_numeric_pair_count_window_spec *spec,
    tqex_numeric_pair_count_window_row *rows, int64_t capacity,
    int64_t *written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    try {
        EnsureCpuThreadCap();
        if (!spec || !written) {
            throw std::invalid_argument(
                "numeric pair COUNT spec and written must not be null");
        }
        if (capacity < 0) {
            throw std::invalid_argument(
                "numeric pair COUNT output capacity must be non-negative");
        }
        ValidateSpec(*spec);
        ValidateBatch(batch);
        auto grouped = BuildGroupedRuns(*batch, *spec);
        auto output = SelectPackedOutput(grouped, *spec);
        const auto selected_count = output.size(0);
        if (selected_count > capacity) {
            throw std::invalid_argument(
                "numeric pair COUNT output capacity is below the selected window");
        }
        if (selected_count == 0) {
            return 0;
        }
        if (!rows) {
            throw std::invalid_argument(
                "numeric pair COUNT output rows must not be null");
        }
        // One packed device-to-host transfer for the already sliced window.
        auto host_output = output.to(at::kCPU).contiguous();
        std::memcpy(rows, host_output.data_ptr<int64_t>(),
                    static_cast<size_t>(selected_count) *
                        sizeof(tqex_numeric_pair_count_window_row));
        *written = selected_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown numeric pair COUNT execution error");
        return 1;
    }
}
