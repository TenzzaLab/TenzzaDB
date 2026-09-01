#include "tqex_sort_c_api.h"
#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using std::vector;

struct ResidentSortKey {
    int32_t scalar_type = 0;
    int32_t slot = -1;
    int32_t descending = 0;
    int32_t nulls_first = 0;
    at::Tensor values;
    at::Tensor validity;
    at::Tensor offsets;
    at::Tensor bytes;
};

constexpr int64_t kStringChunkWidth = 7;

void CopyError(char *destination, size_t capacity, const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what()) : std::string("unknown native exception");
}

at::ScalarType ToAtenScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_SORT_SCALAR_INT32:
        return at::kInt;
    case TQEX_SORT_SCALAR_INT64:
        return at::kLong;
    case TQEX_SORT_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_SORT_SCALAR_FLOAT64:
        return at::kDouble;
    default:
        throw std::invalid_argument("unsupported sort scalar type");
    }
}

at::Device ResolveDevice(int32_t device_index) {
    if (device_index == -1) {
        return at::Device(at::kCPU);
    }
    if (device_index < -1) {
        throw std::invalid_argument("device index must be -1 for CPU or non-negative for CUDA");
    }
    return at::Device(at::kCUDA, device_index);
}

void ValidateBinaryFlag(int32_t value, const char *name) {
    if (value != 0 && value != 1) {
        throw std::invalid_argument(std::string(name) + " must be 0 or 1");
    }
}

at::Tensor LoadDenseTensor(const tqex_sort_key_spec &spec, int64_t row_count, const at::Device &device) {
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(ToAtenScalarType(spec.scalar_type)).device(device));
    }
    if (!spec.values) {
        throw std::invalid_argument("sort key values must not be null when row_count is non-zero");
    }
    auto cpu_tensor = at::from_blob(
        const_cast<void *>(spec.values), {row_count},
        at::TensorOptions().dtype(ToAtenScalarType(spec.scalar_type)).device(at::kCPU));
    return device.is_cpu() ? cpu_tensor : cpu_tensor.to(device);
}

at::Tensor BuildStringChunkKey(const at::Tensor &starts, const at::Tensor &lengths,
                               const at::Tensor &bytes, int64_t base) {
    const auto row_count = starts.numel();
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    }
    if (bytes.numel() == 0) {
        return at::zeros({row_count}, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    }

    auto positions = at::arange(kStringChunkWidth,
                                at::TensorOptions().dtype(at::kLong).device(starts.device()))
                         .view({1, kStringChunkWidth});
    positions = positions + base;
    auto valid = positions < lengths.view({-1, 1});
    auto indices = starts.view({-1, 1}) + positions;
    indices = indices.clamp(0, bytes.numel() - 1);
    auto chars = bytes.index_select(0, indices.reshape({-1})).view({row_count, kStringChunkWidth}).to(at::kLong) +
                 1;

    auto key = at::zeros({row_count}, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    for (int64_t i = 0; i < kStringChunkWidth; ++i) {
        auto col = chars.select(1, i) * valid.select(1, i).to(at::kLong);
        key = key.bitwise_or(col.bitwise_left_shift(8 * (kStringChunkWidth - 1 - i)));
    }
    return key;
}

at::Tensor StableLexicographicOrder(const at::Tensor &starts, const at::Tensor &lengths,
                                    const at::Tensor &bytes, bool descending) {
    const auto row_count = starts.numel();
    auto order = at::arange(row_count, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    if (row_count <= 1) {
        return order;
    }

    const auto max_len = lengths.max().item<int64_t>();
    const auto chunk_count = (max_len + kStringChunkWidth - 1) / kStringChunkWidth;
    for (int64_t chunk = chunk_count - 1; chunk >= 0; --chunk) {
        auto ordered_starts = starts.index_select(0, order);
        auto ordered_lengths = lengths.index_select(0, order);
        auto key = BuildStringChunkKey(ordered_starts, ordered_lengths, bytes, chunk * kStringChunkWidth);
        auto local_order = at::argsort(key, true, -1, descending);
        order = order.index_select(0, local_order);
    }
    return order;
}

at::Tensor LoadValidityTensor(const tqex_sort_key_spec &spec, int64_t row_count, const at::Device &device) {
    if (!spec.validity) {
        return at::empty({0}, at::TensorOptions().dtype(at::kLong).device(device));
    }
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kLong).device(device));
    }
    auto cpu_validity = at::from_blob(
        const_cast<uint8_t *>(spec.validity), {row_count},
        at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    auto device_validity = device.is_cpu() ? cpu_validity : cpu_validity.to(device);
    return device_validity.to(at::kLong).clamp(0, 1);
}

at::Tensor StableSortByResidentString(const at::Tensor &order, const at::Tensor &offsets,
                                      const at::Tensor &bytes, const at::Tensor &validity,
                                      bool descending, bool nulls_first) {
    if (order.numel() <= 1) {
        return order;
    }

    auto ordered_validity = at::index_select(validity, 0, order);
    auto valid_positions = ordered_validity.nonzero().reshape({-1});
    auto null_positions = ordered_validity.logical_not().nonzero().reshape({-1});

    at::Tensor valid_order;
    if (valid_positions.numel() > 0) {
        valid_order = at::index_select(order, 0, valid_positions);
        auto starts = offsets.index_select(0, valid_order);
        auto lengths = offsets.index_select(0, valid_order + 1) - starts;
        auto valid_order_indices = StableLexicographicOrder(starts, lengths, bytes, descending);
        valid_order = at::index_select(valid_order, 0, valid_order_indices);
    } else {
        valid_order = at::empty({0}, order.options());
    }

    if (null_positions.numel() == 0) {
        return valid_order;
    }

    auto null_order = at::index_select(order, 0, null_positions);
    return nulls_first ? at::cat({null_order, valid_order}, 0) : at::cat({valid_order, null_order}, 0);
}

at::Tensor StableSortByValue(const at::Tensor &order, const at::Tensor &values, bool descending) {
    if (values.numel() == 0) {
        return order;
    }
    auto ordered_values = at::index_select(values, 0, order);
    auto local_order = at::argsort(ordered_values, true, -1, descending);
    return at::index_select(order, 0, local_order);
}

at::Tensor StableSortByNulls(const at::Tensor &order, const at::Tensor &validity, bool nulls_first) {
    if (validity.numel() == 0) {
        return order;
    }
    auto ordered_validity = at::index_select(validity, 0, order);
    auto null_rank = nulls_first ? ordered_validity : at::ones_like(ordered_validity) - ordered_validity;
    auto local_order = at::argsort(null_rank, true, -1, false);
    return at::index_select(order, 0, local_order);
}

at::Tensor LoadSelectionRows(const tqex_batch_state *batch) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    return batch->selection.nonzero().reshape({-1});
}

ResidentSortKey LoadResidentSortKey(const tqex_batch_state *batch, const tqex_sort_batch_key_spec &spec) {
    ValidateBinaryFlag(spec.descending, "descending");
    ValidateBinaryFlag(spec.nulls_first, "nulls_first");
    if (spec.slot < 0 || static_cast<size_t>(spec.slot) >= batch->columns.size()) {
        throw std::out_of_range("resident sort key slot is out of range");
    }
    const auto &column = batch->columns[static_cast<size_t>(spec.slot)];
    if (spec.scalar_type == TQEX_SORT_SCALAR_STRING) {
        if (column.scalar_type != TQEX_BATCH_SCALAR_STRING) {
            throw std::invalid_argument(
                "resident sort key scalar type does not match batch column scalar type");
        }
        if (!column.validity.defined()) {
            throw std::invalid_argument("resident string column is missing validity");
        }
        if (!column.offsets.defined() || !column.bytes.defined()) {
            throw std::invalid_argument("resident string column is missing offsets or bytes");
        }
        const auto offsets_device = column.offsets.device();
        const auto bytes_device = column.bytes.device();
        const auto validity_device = column.validity.device();
        if (offsets_device != batch->device || bytes_device != batch->device ||
            validity_device != batch->device) {
            throw std::invalid_argument("resident batch column device differs from batch device");
        }
    } else {
        (void)ToAtenScalarType(spec.scalar_type);
        if (!column.values.defined()) {
            throw std::invalid_argument("resident batch column is missing values");
        }
        if (column.values.device() != batch->device || column.validity.device() != batch->device) {
            throw std::invalid_argument("resident batch column device differs from batch device");
        }
        if (column.scalar_type != spec.scalar_type) {
            throw std::invalid_argument(
                "resident sort key scalar type does not match batch column scalar type");
        }
    }

    ResidentSortKey loaded;
    loaded.scalar_type = spec.scalar_type;
    loaded.slot = spec.slot;
    loaded.descending = spec.descending;
    loaded.nulls_first = spec.nulls_first;
    if (spec.scalar_type == TQEX_SORT_SCALAR_STRING) {
        loaded.validity = column.validity;
        loaded.offsets = column.offsets;
        loaded.bytes = column.bytes;
    } else {
        loaded.values = column.values;
        loaded.validity = column.validity;
    }
    return loaded;
}

int64_t ComputeOutputCount(int64_t row_count, int64_t limit, int64_t offset) {
    if (row_count <= 0 || offset >= row_count) {
        return 0;
    }
    const auto remaining = row_count - offset;
    if (limit < 0) {
        return remaining;
    }
    return std::min(limit, remaining);
}

} // namespace

extern "C" uint32_t tqex_sort_c_api_version(void) {
    return TQEX_SORT_C_API_VERSION;
}

extern "C" int32_t tqex_sort_backend_available(int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        const auto device = ResolveDevice(device_index);
        auto probe = at::ones({1}, at::TensorOptions().dtype(at::kLong).device(device));
        (void)probe.sum().item<int64_t>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native sort backend error");
        return 0;
    }
}

extern "C" int32_t tqex_sort_row_indices(const tqex_sort_key_spec *keys, int64_t key_count,
                                          int64_t row_count, int64_t limit, int64_t offset,
                                          int32_t device_index, int64_t *row_indices,
                                          int64_t row_indices_capacity, int64_t *row_indices_count,
                                          char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (row_indices_count) {
        *row_indices_count = 0;
    }
    try {
        if (key_count < 0) {
            throw std::invalid_argument("sort key count must be non-negative");
        }
        if (row_count < 0) {
            throw std::invalid_argument("row count must be non-negative");
        }
        if (limit < -1) {
            throw std::invalid_argument("limit must be -1 or non-negative");
        }
        if (offset < 0) {
            throw std::invalid_argument("offset must be non-negative");
        }
        if (key_count > 0 && !keys) {
            throw std::invalid_argument("sort keys must not be null when key_count is non-zero");
        }
        const auto output_count = ComputeOutputCount(row_count, limit, offset);
        if (output_count > row_indices_capacity) {
            throw std::invalid_argument("row_indices_capacity is too small for the requested window");
        }
        if (output_count > 0 && !row_indices) {
            throw std::invalid_argument("row_indices must not be null when the requested window is non-empty");
        }

        const auto device = ResolveDevice(device_index);
        auto order = at::arange(row_count, at::TensorOptions().dtype(at::kLong).device(device));
        for (int64_t key_index = key_count - 1; key_index >= 0; --key_index) {
            const auto &spec = keys[key_index];
            ValidateBinaryFlag(spec.descending, "descending");
            ValidateBinaryFlag(spec.nulls_first, "nulls_first");
            auto values = LoadDenseTensor(spec, row_count, device);
            order = StableSortByValue(order, values, spec.descending != 0);
            if (spec.validity) {
                auto validity = LoadValidityTensor(spec, row_count, device);
                order = StableSortByNulls(order, validity, spec.nulls_first != 0);
            }
        }

        if (output_count == 0) {
            if (row_indices_count) {
                *row_indices_count = 0;
            }
            return 0;
        }

        auto window = order.narrow(0, offset, output_count);
        auto cpu_window = window.to(at::kCPU).contiguous();
        std::memcpy(row_indices, cpu_window.data_ptr<int64_t>(),
                    static_cast<size_t>(output_count) * sizeof(int64_t));
        if (row_indices_count) {
            *row_indices_count = output_count;
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        if (row_indices_count) {
            *row_indices_count = 0;
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native sort error");
        if (row_indices_count) {
            *row_indices_count = 0;
        }
        return 1;
    }
}

extern "C" int32_t tqex_sort_row_indices_batch(const tqex_batch_state *batch,
                                               const tqex_sort_batch_key_spec *keys, int64_t key_count,
                                               int64_t limit, int64_t offset, int64_t *row_indices,
                                               int64_t row_indices_capacity, int64_t *row_indices_count,
                                               char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (row_indices_count) {
        *row_indices_count = 0;
    }
    try {
        if (!batch) {
            throw std::invalid_argument("resident batch must not be null");
        }
        if (key_count < 0) {
            throw std::invalid_argument("sort key count must be non-negative");
        }
        if (limit < -1) {
            throw std::invalid_argument("limit must be -1 or non-negative");
        }
        if (offset < 0) {
            throw std::invalid_argument("offset must be non-negative");
        }
        if (key_count > 0 && !keys) {
            throw std::invalid_argument("resident sort keys must not be null when key_count is non-zero");
        }

        auto order = LoadSelectionRows(batch);
        const auto output_count = ComputeOutputCount(order.numel(), limit, offset);
        if (output_count > row_indices_capacity) {
            throw std::invalid_argument("row_indices_capacity is too small for the requested window");
        }
        if (output_count > 0 && !row_indices) {
            throw std::invalid_argument("row_indices must not be null when the requested window is non-empty");
        }

        for (int64_t key_index = key_count - 1; key_index >= 0; --key_index) {
            const auto loaded = LoadResidentSortKey(batch, keys[key_index]);
            if (loaded.scalar_type == TQEX_SORT_SCALAR_STRING) {
                order = StableSortByResidentString(order, loaded.offsets, loaded.bytes, loaded.validity,
                                                   loaded.descending != 0, loaded.nulls_first != 0);
            } else {
                order = StableSortByValue(order, loaded.values, loaded.descending != 0);
                order = StableSortByNulls(order, loaded.validity.to(at::kLong), loaded.nulls_first != 0);
            }
        }

        if (output_count == 0) {
            if (row_indices_count) {
                *row_indices_count = 0;
            }
            return 0;
        }

        auto window = order.narrow(0, offset, output_count);
        auto cpu_window = window.to(at::kCPU).contiguous();
        std::memcpy(row_indices, cpu_window.data_ptr<int64_t>(),
                    static_cast<size_t>(output_count) * sizeof(int64_t));
        if (row_indices_count) {
            *row_indices_count = output_count;
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        if (row_indices_count) {
            *row_indices_count = 0;
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown resident sort error");
        if (row_indices_count) {
            *row_indices_count = 0;
        }
        return 1;
    }
}
