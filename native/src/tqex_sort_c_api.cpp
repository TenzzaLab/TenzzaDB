#include "tqex_sort_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_string_dictionary_c_api.h"
#ifdef TQEX_ROCM_STRING_KERNELS
#include "tqex_rocm_count_topn.hpp"
#include "tqex_rocm_device_probe.hpp"
#endif

#include <ATen/ATen.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <numeric>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

enum class PersistentTopNStorageMode : uint8_t {
    UNSET,
    NUMERIC,
    RAW_STRING,
    AUTHORITATIVE_DICTIONARY,
};

struct PersistentTopNColumn {
    int32_t slot = -1;
    int32_t scalar_type = 0;
    bool required_for_output = false;
    PersistentTopNStorageMode mode = PersistentTopNStorageMode::UNSET;
    at::Tensor values;
    at::Tensor validity;
    at::Tensor offsets;
    at::Tensor bytes;
    TqexDictionaryDomain dictionary_domain;
    const tqex_string_dictionary_state *dictionary = nullptr;
};

using OwnedDictionaryTopNExport = std::unique_ptr<
    tqex_string_dictionary_selected_export,
    decltype(&tqex_string_dictionary_selected_export_destroy)>;

// One optional, query-local decoded payload. The owned chunks are the same
// allocations used by an uncached finalize; retaining them requires room for
// their offsets, validity and bytes alongside the canonical resident window.
struct CachedDictionaryTopNExport {
    int64_t output_index = -1;
    int64_t row_count = 0;
    int64_t required_bytes = 0;
    int64_t payload_bytes = 0;
    std::vector<OwnedDictionaryTopNExport> chunks;
    std::vector<tqex_string_dictionary_selected_view> views;
};

struct tqex_row_topn_state {
    tqex_row_topn_state(at::Device device_p, int32_t device_index_p,
                        int64_t limit_p, int64_t offset_p,
                        int64_t max_input_rows_p, int64_t max_live_payload_bytes_p,
                        std::vector<tqex_sort_batch_key_spec> keys_p,
                        std::vector<tqex_row_topn_column_spec> payloads_p)
        : device(std::move(device_p)), device_index(device_index_p),
          limit(limit_p), offset(offset_p), window_rows(limit_p + offset_p),
          max_input_rows(max_input_rows_p),
          max_live_payload_bytes(max_live_payload_bytes_p),
          keys(std::move(keys_p)), payloads(std::move(payloads_p)) {
    }

    at::Device device;
    int32_t device_index;
    int64_t limit;
    int64_t offset;
    int64_t window_rows;
    int64_t max_input_rows;
    int64_t max_live_payload_bytes;
    int64_t retained_rows = 0;
    int64_t retained_payload_bytes = 0;
    std::vector<tqex_sort_batch_key_spec> keys;
    std::vector<tqex_row_topn_column_spec> payloads;
    std::vector<PersistentTopNColumn> columns;
    std::vector<size_t> key_column_indices;
    std::vector<size_t> payload_column_indices;
    bool update_started = false;
    mutable std::unique_ptr<CachedDictionaryTopNExport> cached_dictionary_export;
};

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
    bool authoritative_dictionary = false;
    TqexDictionaryDomain dictionary_domain;
};

at::ScalarType ToAtenScalarType(int32_t scalar_type);

int64_t ScalarWidth(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_SORT_SCALAR_INT32:
    case TQEX_SORT_SCALAR_FLOAT32:
        return 4;
    case TQEX_SORT_SCALAR_INT64:
    case TQEX_SORT_SCALAR_FLOAT64:
        return 8;
    default:
        throw std::invalid_argument("persistent Top-N numeric scalar type is invalid");
    }
}

PersistentTopNColumn EmptyPersistentColumn(
    const PersistentTopNColumn &descriptor, const at::Device &device) {
    PersistentTopNColumn result = descriptor;
    result.validity = at::empty(
        {0}, at::TensorOptions().dtype(at::kBool).device(device));
    if (result.mode == PersistentTopNStorageMode::RAW_STRING) {
        result.offsets = at::zeros(
            {1}, at::TensorOptions().dtype(at::kLong).device(device));
        result.bytes = at::empty(
            {0}, at::TensorOptions().dtype(at::kByte).device(device));
    } else if (result.mode ==
               PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY) {
        result.values = at::empty(
            {0}, at::TensorOptions().dtype(at::kInt).device(device));
    } else {
        result.values = at::empty(
            {0}, at::TensorOptions()
                     .dtype(ToAtenScalarType(result.scalar_type))
                     .device(device));
    }
    return result;
}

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
                               const at::Tensor &bytes, int64_t base,
                               const at::Tensor &lane_positions,
                               const at::Tensor &lane_weights) {
    const auto row_count = starts.numel();
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    }
    if (bytes.numel() == 0) {
        return at::zeros({row_count}, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    }

    auto positions = lane_positions + base;
    auto valid = positions < lengths.view({-1, 1});
    auto indices = starts.view({-1, 1}) + positions;
    indices = indices.clamp(0, bytes.numel() - 1);
    auto chars = bytes.index_select(0, indices.reshape({-1})).view({row_count, kStringChunkWidth}).to(at::kLong) +
                 1;
    // Base 257 reserves digit zero for the end-of-string sentinel and maps
    // every raw byte to 1..256. Seven digits fit in signed INT64, including
    // embedded NUL and 0xFF, while preserving exact byte lexicographic order.
    return (chars * valid.to(at::kLong) * lane_weights).sum(1);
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
    const auto tensor_options =
        at::TensorOptions().dtype(at::kLong).device(starts.device());
    const auto lane_positions =
        at::arange(kStringChunkWidth, tensor_options)
            .view({1, kStringChunkWidth});
    const auto lane_weights =
        at::tensor({INT64_C(288136807515649), INT64_C(1121154893057),
                    INT64_C(4362470401), INT64_C(16974593),
                    INT64_C(66049), INT64_C(257), INT64_C(1)},
                   tensor_options)
            .view({1, kStringChunkWidth});
    for (int64_t chunk = chunk_count - 1; chunk >= 0; --chunk) {
        auto ordered_starts = starts.index_select(0, order);
        auto ordered_lengths = lengths.index_select(0, order);
        auto key = BuildStringChunkKey(
            ordered_starts, ordered_lengths, bytes,
            chunk * kStringChunkWidth, lane_positions, lane_weights);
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

bool TryPrefixPrunedStringWindow(const at::Tensor &input_order,
                                 const ResidentSortKey &key,
                                 int64_t window_rows,
                                 at::Tensor &result) {
    if (window_rows <= 0 || window_rows > 100 ||
        key.scalar_type != TQEX_SORT_SCALAR_STRING) {
        return false;
    }
    if (input_order.numel() <= 1) {
        result = input_order;
        return true;
    }

    auto ordered_validity = key.validity.index_select(0, input_order);
    auto valid_positions = ordered_validity.nonzero().reshape({-1});
    auto null_positions = ordered_validity.logical_not().nonzero().reshape({-1});
    auto valid_rows = input_order.index_select(0, valid_positions);
    auto null_rows = input_order.index_select(0, null_positions);

    const auto sort_valid_prefix = [&](int64_t requested,
                                       at::Tensor &sorted) {
        if (requested <= 0 || valid_rows.numel() == 0) {
            sorted = at::empty({0}, input_order.options());
            return true;
        }
        if (valid_rows.numel() == 1) {
            sorted = valid_rows;
            return true;
        }

        auto candidates = valid_rows;
        auto starts = key.offsets.index_select(0, candidates);
        auto lengths = key.offsets.index_select(0, candidates + 1) - starts;
        auto groups = at::zeros(
            {candidates.numel()},
            at::TensorOptions().dtype(at::kLong).device(candidates.device()));
        const auto tensor_options =
            at::TensorOptions().dtype(at::kLong).device(candidates.device());
        const auto lane_positions =
            at::arange(kStringChunkWidth, tensor_options)
                .view({1, kStringChunkWidth});
        const auto lane_weights =
            at::tensor({INT64_C(288136807515649),
                        INT64_C(1121154893057), INT64_C(4362470401),
                        INT64_C(16974593), INT64_C(66049),
                        INT64_C(257), INT64_C(1)},
                       tensor_options)
                .view({1, kStringChunkWidth});
        const auto tie_heavy_limit =
            std::max<int64_t>(4096, requested * 256);

        int64_t base = 0;
        bool first_round = true;
        while (candidates.numel() > 1) {
            const auto active_max_len = lengths.max().item<int64_t>();
            if (base >= active_max_len) {
                break;
            }
            auto words = BuildStringChunkKey(
                starts, lengths, key.bytes, base, lane_positions,
                lane_weights);
            auto local_order =
                at::argsort(words, true, -1, key.descending != 0);
            candidates = candidates.index_select(0, local_order);
            starts = starts.index_select(0, local_order);
            lengths = lengths.index_select(0, local_order);
            words = words.index_select(0, local_order);
            groups = groups.index_select(0, local_order);

            // Prefix groups are the most-significant key. Restore them with
            // one stable pass after sorting this chunk within every group.
            auto group_order = at::argsort(groups, true, -1, false);
            candidates = candidates.index_select(0, group_order);
            starts = starts.index_select(0, group_order);
            lengths = lengths.index_select(0, group_order);
            words = words.index_select(0, group_order);
            groups = groups.index_select(0, group_order);

            auto boundary = at::ones(
                {1}, at::TensorOptions().dtype(at::kBool).device(candidates.device()));
            if (candidates.numel() > 1) {
                boundary = at::cat(
                    {boundary,
                     groups.narrow(0, 1, groups.numel() - 1)
                             .ne(groups.narrow(0, 0, groups.numel() - 1)) |
                         words.narrow(0, 1, words.numel() - 1)
                             .ne(words.narrow(0, 0, words.numel() - 1))},
                    0);
            }
            auto next_groups = boundary.to(at::kLong).cumsum(0) - 1;
            if (candidates.numel() > requested) {
                const auto cutoff =
                    next_groups[requested - 1].item<int64_t>();
                auto keep = next_groups.le(cutoff);
                candidates = candidates.masked_select(keep);
                starts = starts.masked_select(keep);
                lengths = lengths.masked_select(keep);
                next_groups = next_groups.masked_select(keep);
            }
            if (first_round && candidates.numel() > tie_heavy_limit) {
                // A huge first-prefix tie does not benefit from pruning. Use
                // the proven complete stable-sort path instead.
                return false;
            }
            groups = std::move(next_groups);
            base += kStringChunkWidth;
            first_round = false;
        }
        sorted = candidates.narrow(
            0, 0, std::min<int64_t>(requested, candidates.numel()));
        return true;
    };

    const auto null_count = null_rows.numel();
    const auto valid_count = valid_rows.numel();
    if (key.nulls_first != 0) {
        const auto take_null = std::min<int64_t>(window_rows, null_count);
        const auto remaining = window_rows - take_null;
        at::Tensor sorted_valid;
        if (!sort_valid_prefix(std::min<int64_t>(remaining, valid_count),
                               sorted_valid)) {
            return false;
        }
        result = at::cat(
            {null_rows.narrow(0, 0, take_null), sorted_valid}, 0);
    } else {
        const auto take_valid = std::min<int64_t>(window_rows, valid_count);
        at::Tensor sorted_valid;
        if (!sort_valid_prefix(take_valid, sorted_valid)) {
            return false;
        }
        const auto take_null = std::min<int64_t>(
            window_rows - sorted_valid.numel(), null_count);
        result = at::cat(
            {sorted_valid, null_rows.narrow(0, 0, take_null)}, 0);
    }
    return true;
}

at::Tensor StableSortByValue(const at::Tensor &order, const at::Tensor &values,
                             bool descending, const at::Tensor &validity = {}) {
    if (values.numel() == 0) {
        return order;
    }
    auto ordered_values = at::index_select(values, 0, order);
    if (validity.defined() && validity.numel() != 0) {
        // Equal SQL NULLs must retain the lower-priority key order, regardless
        // of the arbitrary physical carriers in their value tensor.
        ordered_values = at::where(validity.index_select(0, order).to(at::kBool),
                                   ordered_values, at::zeros_like(ordered_values));
    }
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
        const auto &domain = column.dictionary_domain;
        if (domain.semantics ==
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
            if (domain.id == 0 || domain.cardinality < 0 ||
                !column.dictionary_codes.defined() ||
                column.dictionary_codes.scalar_type() != at::kInt ||
                column.dictionary_codes.device() != batch->device ||
                column.dictionary_codes.numel() != batch->row_count) {
                throw std::invalid_argument(
                    "persistent Top-N authoritative dictionary sidecar is malformed");
            }
            auto invalid_codes = column.validity.logical_and(
                column.dictionary_codes.lt(0).logical_or(
                    column.dictionary_codes.ge(domain.cardinality)));
            invalid_codes = invalid_codes.logical_or(
                column.validity.logical_not().logical_and(
                    column.dictionary_codes.ne(0)));
            if (invalid_codes.any().item<bool>()) {
                throw std::out_of_range(
                    "persistent Top-N authoritative dictionary code is outside its domain");
            }
            loaded.authoritative_dictionary = true;
            loaded.dictionary_domain = domain;
            loaded.values = column.dictionary_codes;
        } else if (domain.semantics !=
                       TQEX_DICTIONARY_SEMANTICS_NONE &&
                   domain.semantics !=
                       TQEX_DICTIONARY_SEMANTICS_BATCH_LOCAL_HINT) {
            throw std::invalid_argument(
                "persistent Top-N dictionary semantics are invalid");
        }
    } else {
        loaded.values = column.values;
        loaded.validity = column.validity;
    }
    return loaded;
}

bool SameDictionaryDomain(const TqexDictionaryDomain &left,
                          const TqexDictionaryDomain &right) {
    return left.id == right.id &&
           left.cardinality == right.cardinality &&
           left.semantics == right.semantics;
}

at::Tensor StableDictionaryWindow(const at::Tensor &input_order,
                                  const ResidentSortKey &key,
                                  int64_t window_rows) {
    if (!key.authoritative_dictionary ||
        key.scalar_type != TQEX_SORT_SCALAR_STRING) {
        throw std::invalid_argument(
            "persistent Top-N authoritative dictionary key is invalid");
    }
    const auto take =
        std::min<int64_t>(window_rows, input_order.numel());
    if (take == 0) {
        return input_order.narrow(0, 0, 0);
    }
    auto validity = key.validity.index_select(0, input_order);
    auto codes = key.values.index_select(0, input_order).to(at::kLong);
    const auto cardinality = key.dictionary_domain.cardinality;
    auto value_rank = key.descending != 0
                          ? cardinality - 1 - codes
                          : codes;
    at::Tensor primary_rank;
    if (key.nulls_first != 0) {
        primary_rank = at::where(
            validity, value_rank + 1, at::zeros_like(value_rank));
    } else {
        primary_rank = at::where(
            validity, value_rank,
            at::full_like(value_rank, cardinality));
    }
    const auto stride = input_order.numel() + 1;
    auto stable_ordinal = at::arange(
        input_order.numel(), input_order.options());
    auto composite = primary_rank * stride + stable_ordinal;
    auto local_rows = std::get<1>(
        at::topk(composite, take, 0, false, true));
    return input_order.index_select(0, local_rows);
}

PersistentTopNColumn GatherDictionaryTopNColumn(
    const tqex_batch_state *batch, const PersistentTopNColumn &descriptor,
    const at::Tensor &rows) {
    const auto slot = descriptor.slot;
    if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
        throw std::out_of_range(
            "persistent Top-N dictionary key slot is out of range");
    }
    const auto &source = batch->columns[static_cast<size_t>(slot)];
    if (!source.dictionary_codes.defined() ||
        source.dictionary_codes.scalar_type() != at::kInt ||
        source.dictionary_codes.device() != batch->device ||
        source.dictionary_codes.numel() != batch->row_count ||
        !source.validity.defined() ||
        source.validity.device() != batch->device ||
        source.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "persistent Top-N dictionary key tensors are invalid");
    }
    PersistentTopNColumn result = descriptor;
    result.values = source.dictionary_codes.index_select(0, rows);
    result.validity = source.validity.index_select(0, rows);
    return result;
}

PersistentTopNColumn GatherTopNColumn(const tqex_batch_state *batch,
                                      const PersistentTopNColumn &descriptor,
                                      const at::Tensor &rows) {
    const auto slot = descriptor.slot;
    const auto scalar_type = descriptor.scalar_type;
    if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
        throw std::out_of_range("persistent Top-N column slot is out of range");
    }
    const auto &source = batch->columns[static_cast<size_t>(slot)];
    PersistentTopNColumn result = descriptor;
    if (!source.validity.defined() || source.validity.device() != batch->device ||
        source.validity.numel() != batch->row_count) {
        throw std::invalid_argument("persistent Top-N column validity is invalid");
    }
    result.validity = source.validity.index_select(0, rows);
    if (scalar_type != TQEX_SORT_SCALAR_STRING) {
        (void)ToAtenScalarType(scalar_type);
        if (source.scalar_type != scalar_type || !source.values.defined() ||
            source.values.device() != batch->device ||
            source.values.numel() != batch->row_count) {
            throw std::invalid_argument("persistent Top-N numeric column is invalid");
        }
        result.values = source.values.index_select(0, rows);
        return result;
    }
    if (source.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !source.offsets.defined() || !source.bytes.defined() ||
        source.offsets.device() != batch->device ||
        source.bytes.device() != batch->device ||
        source.offsets.numel() != batch->row_count + 1) {
        throw std::invalid_argument("persistent Top-N string column is invalid");
    }
    if (rows.numel() == 0) {
        result.offsets = at::zeros(
            {1}, at::TensorOptions().dtype(at::kLong).device(batch->device));
        result.bytes = source.bytes.narrow(0, 0, 0);
        return result;
    }
    auto starts = source.offsets.index_select(0, rows);
    auto ends = source.offsets.index_select(0, rows + 1);
    auto lengths = ends - starts;
    auto cumulative = at::cumsum(lengths, 0);
    result.offsets = at::cat(
        {at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(batch->device)),
         cumulative},
        0);
    const auto byte_count = cumulative[-1].item<int64_t>();
    if (byte_count == 0) {
        result.bytes = source.bytes.narrow(0, 0, 0);
        return result;
    }
    auto destination = at::arange(
        byte_count, at::TensorOptions().dtype(at::kLong).device(batch->device));
    auto owner = at::bucketize(destination, cumulative, false, true);
    auto destination_starts = cumulative - lengths;
    auto source_positions = starts.index_select(0, owner) + destination -
                            destination_starts.index_select(0, owner);
    result.bytes = source.bytes.index_select(0, source_positions);
    return result;
}

PersistentTopNColumn ConcatTopNColumn(const PersistentTopNColumn &left,
                                      const PersistentTopNColumn &right) {
    if (left.slot != right.slot || left.scalar_type != right.scalar_type ||
        left.mode != right.mode) {
        throw std::invalid_argument("persistent Top-N column types changed across updates");
    }
    if (left.mode == PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY &&
        !SameDictionaryDomain(left.dictionary_domain,
                              right.dictionary_domain)) {
        throw std::invalid_argument(
            "persistent Top-N authoritative dictionary domain changed across updates");
    }
    PersistentTopNColumn result = left;
    result.validity = at::cat({left.validity, right.validity}, 0);
    if (left.mode != PersistentTopNStorageMode::RAW_STRING) {
        result.values = at::cat({left.values, right.values}, 0);
        return result;
    }
    const auto left_bytes = left.bytes.numel();
    auto shifted_right = right.offsets.narrow(0, 1, right.offsets.numel() - 1) +
                         left_bytes;
    result.offsets = at::cat({left.offsets, shifted_right}, 0);
    result.bytes = at::cat({left.bytes, right.bytes}, 0);
    return result;
}

int64_t TopNColumnPayloadBytes(const PersistentTopNColumn &column) {
    int64_t bytes = column.validity.numel();
    if (column.mode == PersistentTopNStorageMode::RAW_STRING) {
        return bytes + column.offsets.numel() * int64_t(sizeof(int64_t)) +
               column.bytes.numel();
    }
    if (column.mode ==
        PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY) {
        return bytes + column.values.numel() * int64_t(sizeof(int32_t));
    }
    return bytes + column.values.numel() * ScalarWidth(column.scalar_type);
}

void CopyDictionaryTopNExport(const CachedDictionaryTopNExport &decoded,
                             tqex_row_topn_output_column &output, bool sizing) {
    output.required_string_bytes = decoded.required_bytes;
    if (sizing) {
        return;
    }
    if (!output.string_offsets || !output.validity ||
        output.string_offsets_capacity < decoded.row_count + 1 ||
        output.validity_capacity < decoded.row_count ||
        output.string_bytes_capacity < decoded.required_bytes ||
        (decoded.required_bytes > 0 && !output.string_bytes)) {
        throw std::invalid_argument("persistent Top-N string output capacity is too small");
    }
    int64_t row_base = 0;
    int64_t byte_base = 0;
    for (const auto &view : decoded.views) {
        // These are bounded host result offsets, not input-table processing.
        for (int64_t row = row_base == 0 ? 0 : 1; row <= view.row_count; ++row) {
            output.string_offsets[row_base + row] = view.offsets[row] + byte_base;
        }
        if (view.row_count > 0) {
            std::memcpy(output.validity + row_base, view.validity,
                        static_cast<size_t>(view.row_count));
        }
        if (view.byte_count > 0) {
            std::memcpy(output.string_bytes + byte_base, view.bytes,
                        static_cast<size_t>(view.byte_count));
        }
        row_base += view.row_count;
        byte_base += view.byte_count;
    }
}

PersistentTopNColumn SelectTopNColumn(const PersistentTopNColumn &source,
                                      const at::Tensor &rows) {
    PersistentTopNColumn result = source;
    result.validity = source.validity.index_select(0, rows);
    if (source.mode != PersistentTopNStorageMode::RAW_STRING) {
        result.values = source.values.index_select(0, rows);
        return result;
    }
    if (rows.numel() == 0) {
        result.offsets = at::zeros(
            {1}, at::TensorOptions().dtype(at::kLong).device(rows.device()));
        result.bytes = source.bytes.narrow(0, 0, 0);
        return result;
    }
    auto starts = source.offsets.index_select(0, rows);
    auto ends = source.offsets.index_select(0, rows + 1);
    auto lengths = ends - starts;
    auto cumulative = at::cumsum(lengths, 0);
    result.offsets = at::cat(
        {at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(rows.device())),
         cumulative},
        0);
    const auto byte_count = cumulative[-1].item<int64_t>();
    if (byte_count == 0) {
        result.bytes = source.bytes.narrow(0, 0, 0);
        return result;
    }
    auto destination = at::arange(
        byte_count, at::TensorOptions().dtype(at::kLong).device(rows.device()));
    auto owner = at::bucketize(destination, cumulative, false, true);
    auto destination_starts = cumulative - lengths;
    auto source_positions = starts.index_select(0, owner) + destination -
                            destination_starts.index_select(0, owner);
    result.bytes = source.bytes.index_select(0, source_positions);
    return result;
}

at::Tensor SortResidentOrder(const tqex_batch_state *batch,
                             const tqex_sort_batch_key_spec *keys,
                             int64_t key_count,
                             const vector<ResidentSortKey> *validated_keys = nullptr) {
    auto order = LoadSelectionRows(batch);
    for (int64_t key_index = key_count - 1; key_index >= 0; --key_index) {
        const auto loaded = validated_keys
                                ? (*validated_keys)[static_cast<size_t>(key_index)]
                                : LoadResidentSortKey(batch, keys[key_index]);
        if (loaded.scalar_type == TQEX_SORT_SCALAR_STRING) {
            if (loaded.authoritative_dictionary) {
                order = StableSortByValue(order, loaded.values,
                                          loaded.descending != 0);
                order = StableSortByNulls(order, loaded.validity.to(at::kLong),
                                          loaded.nulls_first != 0);
            } else {
                order = StableSortByResidentString(
                    order, loaded.offsets, loaded.bytes, loaded.validity,
                    loaded.descending != 0, loaded.nulls_first != 0);
            }
        } else {
            order = StableSortByValue(order, loaded.values,
                                      loaded.descending != 0, loaded.validity);
            order = StableSortByNulls(order, loaded.validity.to(at::kLong),
                                      loaded.nulls_first != 0);
        }
    }
    return order;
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

at::Tensor SortResidentOrderFrom(const tqex_batch_state *batch,
                                 const tqex_sort_batch_key_spec *keys,
                                 int64_t key_count, at::Tensor order,
                                 const vector<ResidentSortKey> *validated_keys) {
    for (int64_t key_index = key_count - 1; key_index >= 0; --key_index) {
        const auto loaded = validated_keys
                                ? (*validated_keys)[static_cast<size_t>(key_index)]
                                : LoadResidentSortKey(batch, keys[key_index]);
        if (loaded.scalar_type == TQEX_SORT_SCALAR_STRING) {
            if (loaded.authoritative_dictionary) {
                order = StableSortByValue(order, loaded.values,
                                          loaded.descending != 0);
                order = StableSortByNulls(order, loaded.validity.to(at::kLong),
                                          loaded.nulls_first != 0);
            } else {
                order = StableSortByResidentString(
                    order, loaded.offsets, loaded.bytes, loaded.validity,
                    loaded.descending != 0, loaded.nulls_first != 0);
            }
        } else {
            order = StableSortByValue(order, loaded.values,
                                      loaded.descending != 0, loaded.validity);
            order = StableSortByNulls(order, loaded.validity.to(at::kLong),
                                      loaded.nulls_first != 0);
        }
    }
    return order;
}

// Multi-key Top-N only needs the rows whose leading key can still reach the
// bounded window. Sort once by the leading numeric key to find its cutoff,
// then run the full lexicographic sort over the (usually tiny) prefix that
// includes the cutoff tie block. Sorting both keys over the whole morsel is
// quadratic across the many full-scale scan batches.
//
// ClickBench's two-key ordered scan over 100M rows is the motivating case:
// two stable sorts per 2M-row morsel held it at ~4.3s, while one leading-key
// sort plus a small tie-block sort brings it to ~0.65s with an identical
// result.
bool TryBoundedLeadingNumericWindow(
    const tqex_batch_state *batch, const tqex_sort_batch_key_spec *keys,
    int64_t key_count, int64_t window_rows,
    const vector<ResidentSortKey> *validated_keys, at::Tensor &result) {
    if (key_count < 2 || window_rows <= 0 || window_rows > 10000) {
        return false;
    }
    const auto leading = validated_keys
                             ? (*validated_keys)[0]
                             : LoadResidentSortKey(batch, keys[0]);
    if (leading.scalar_type == TQEX_SORT_SCALAR_STRING) {
        return false;
    }
    const auto selected = LoadSelectionRows(batch);
    if (selected.numel() <= window_rows) {
        return false;
    }
    std::array<tqex_sort_batch_key_spec, 1> leading_spec {keys[0]};
    auto leading_order =
        SortResidentOrder(batch, leading_spec.data(), 1, validated_keys);
    const auto boundary_row = leading_order.select(0, window_rows - 1);
    const auto boundary_valid = leading.validity.index_select(0, boundary_row);
    const auto boundary_value = leading.values.index_select(0, boundary_row);
    const auto ordered_valid = leading.validity.index_select(0, leading_order);
    const auto ordered_values = leading.values.index_select(0, leading_order);
    const auto equal =
        ordered_valid.eq(boundary_valid)
            .logical_and(
                ordered_valid.logical_not().logical_or(
                    ordered_values.eq(boundary_value)));
    const auto equal_positions = equal.nonzero().reshape({-1});
    if (equal_positions.numel() == 0) {
        return false;
    }
    const auto last_equal = equal_positions.select(0, equal_positions.numel() - 1)
                                .item<int64_t>();
    const auto prefix_len = last_equal + 1;
    if (prefix_len <= 0 || prefix_len >= leading_order.numel()) {
        return false;
    }
    auto prefix = leading_order.narrow(0, 0, prefix_len);
    result = SortResidentOrderFrom(batch, keys, key_count, std::move(prefix),
                                   validated_keys);
    return true;
}

at::Tensor SortResidentWindow(const tqex_batch_state *batch,
                              const tqex_sort_batch_key_spec *keys,
                              int64_t key_count, int64_t limit,
                              int64_t offset,
                              const vector<ResidentSortKey> *validated_keys = nullptr) {
    at::Tensor prefix_order;
    const bool bounded_string_window =
        key_count == 1 && limit > 0 && offset >= 0 &&
        limit <= 100 - std::min<int64_t>(offset, 100);
    if (key_count == 1 && limit > 0 && offset >= 0) {
        const auto selected = LoadSelectionRows(batch);
        const auto loaded = validated_keys ? (*validated_keys)[0]
                                          : LoadResidentSortKey(batch, keys[0]);
        if (loaded.authoritative_dictionary) {
            auto window = StableDictionaryWindow(
                selected, loaded, limit + offset);
            const auto output_count = ComputeOutputCount(
                window.numel(), limit, offset);
            return window.narrow(0, offset, output_count);
        }
    }
    if (bounded_string_window) {
        const auto selected = LoadSelectionRows(batch);
        const auto loaded = validated_keys ? (*validated_keys)[0]
                                          : LoadResidentSortKey(batch, keys[0]);
        if (TryPrefixPrunedStringWindow(
                selected, loaded, limit + offset, prefix_order)) {
            const auto output_count = ComputeOutputCount(
                prefix_order.numel(), limit, offset);
            return prefix_order.narrow(0, offset, output_count);
        }
    }
    if (limit > 0 && offset >= 0) {
        at::Tensor bounded_order;
        if (TryBoundedLeadingNumericWindow(
                batch, keys, key_count, limit + offset, validated_keys,
                bounded_order)) {
            const auto output_count = ComputeOutputCount(
                bounded_order.numel(), limit, offset);
            return bounded_order.narrow(0, offset, output_count);
        }
    }
    auto order = SortResidentOrder(batch, keys, key_count, validated_keys);
    const auto output_count = ComputeOutputCount(order.numel(), limit, offset);
    return order.narrow(0, offset, output_count);
}

bool IsFloatingSortScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_SORT_SCALAR_FLOAT32 ||
           scalar_type == TQEX_SORT_SCALAR_FLOAT64;
}

at::Tensor StableBoundedFiniteNumericRows(const at::Tensor &rows,
                                          const at::Tensor &values,
                                          bool descending, int64_t take) {
    if (take <= 0 || rows.numel() == 0) {
        return rows.narrow(0, 0, 0);
    }
    if (rows.numel() != values.numel()) {
        throw std::invalid_argument(
            "bounded numeric Top-N rows and values have different lengths");
    }

    if (take >= rows.numel()) {
        auto order = at::argsort(values, true, -1, descending);
        return rows.index_select(0, order);
    }

#if defined(USE_ROCM)
    // torch 2.12 ROCm can return stale values and out-of-range indices from
    // topk for some integer tensor shapes (for example a 95-row INT64 key).
    // The bounded window is capped at 10000 rows, so an exact stable sort is
    // cheap and keeps the Top-N contract independent of that primitive.
    if (values.is_cuda()) {
        auto order = at::argsort(values, true, -1, descending);
        return rows.index_select(0, order.narrow(0, 0, take));
    }
#endif

    // topk finds the value boundary in O(N log K). The boundary equality
    // pass selects the earliest input rows at that boundary, which preserves
    // the stable sort contract even when many values tie at the cutoff.
    auto top = at::topk(values, take, 0, descending, true);
    auto cutoff = std::get<0>(top).narrow(0, take - 1, 1);
    auto better = descending ? values.gt(cutoff) : values.lt(cutoff);
    auto equal = values.eq(cutoff);
    auto better_rows = rows.masked_select(better);
    auto equal_rows = rows.masked_select(equal);
    const auto better_count = better_rows.numel();
    if (better_count >= take) {
        throw std::runtime_error(
            "bounded numeric Top-N cutoff selected too many better rows");
    }
    const auto equal_take = take - better_count;
    if (equal_take > equal_rows.numel()) {
        throw std::runtime_error(
            "bounded numeric Top-N cutoff has too few equal rows");
    }

    auto selected_equal = equal_rows.narrow(0, 0, equal_take);
    auto candidates = better_count == 0
                          ? selected_equal
                          : at::cat({better_rows, selected_equal}, 0);
    auto candidate_values = values.masked_select(better);
    if (better_count > 0) {
        auto equal_values = values.masked_select(equal).narrow(0, 0, equal_take);
        candidate_values = at::cat({candidate_values, equal_values}, 0);
    } else {
        candidate_values = values.masked_select(equal).narrow(0, 0, equal_take);
    }
    auto order = at::argsort(candidate_values, true, -1, descending);
    return candidates.index_select(0, order);
}

at::Tensor StableBoundedNumericRows(const at::Tensor &rows,
                                    const at::Tensor &values,
                                    int32_t scalar_type, bool descending,
                                    int64_t take) {
    if (!IsFloatingSortScalarType(scalar_type)) {
        return StableBoundedFiniteNumericRows(rows, values, descending, take);
    }

    // PyTorch orders NaNs after ordinary values in ascending order and before
    // ordinary values in descending order. Keep that behavior explicit while
    // applying the bounded cutoff only to non-NaN values, because NaN != NaN
    // cannot be used as a cutoff equality predicate.
    auto nan = at::isnan(values);
    auto nan_rows = rows.masked_select(nan);
    auto finite = nan.logical_not();
    auto finite_rows = rows.masked_select(finite);
    auto finite_values = values.masked_select(finite);
    if (descending) {
        const auto take_nan = std::min<int64_t>(take, nan_rows.numel());
        const auto remaining = take - take_nan;
        auto finite_result = StableBoundedFiniteNumericRows(
            finite_rows, finite_values, true, remaining);
        if (take_nan == 0) {
            return finite_result;
        }
        if (remaining == 0) {
            return nan_rows.narrow(0, 0, take_nan);
        }
        return at::cat(
            {nan_rows.narrow(0, 0, take_nan), finite_result}, 0);
    }

    const auto take_finite = std::min<int64_t>(take, finite_rows.numel());
    const auto remaining = take - take_finite;
    auto finite_result = StableBoundedFiniteNumericRows(
        finite_rows, finite_values, false, take_finite);
    if (remaining == 0) {
        return finite_result;
    }
    if (take_finite == 0) {
        return nan_rows.narrow(0, 0, remaining);
    }
    return at::cat(
        {finite_result, nan_rows.narrow(0, 0, remaining)}, 0);
}

void ValidateBatchSelection(const tqex_batch_state *batch) {
    if (!batch || !batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != batch->device ||
        batch->selection.dim() != 1 ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument("resident batch selection layout is invalid");
    }
}

#ifdef TQEX_ROCM_STRING_KERNELS
at::Tensor TryRocmPristineNumericWindow(const tqex_batch_state &batch,
                                       const ResidentSortKey &key,
                                       int64_t window_rows) {
    if (!batch.device.is_cuda() || !batch.selection_pristine ||
        window_rows > kCountTopNMaxWindow ||
        (key.scalar_type != TQEX_SORT_SCALAR_INT32 &&
         key.scalar_type != TQEX_SORT_SCALAR_INT64) ||
        !key.values.is_contiguous() || !key.validity.is_contiguous() ||
        key.values.numel() != batch.row_count ||
        key.validity.numel() != batch.row_count) {
        return {};
    }

    const tqex_gpu::DeviceGuard guard(batch.device.index());
    const auto stream = tqex_gpu::GetCurrentStream(batch.device.index());
    const TqexRowKeyView view{
        key.values.const_data_ptr(), nullptr,
        reinterpret_cast<const uint8_t *>(key.validity.const_data_ptr<bool>()),
        key.scalar_type == TQEX_SORT_SCALAR_INT64 ? 1 : 0,
        key.descending != 0, key.nulls_first != 0};
    const auto block_count = [](int64_t rows) {
        return 1 + (rows - 1) / kCountTopNBlock;
    };
    const auto first_blocks = block_count(batch.row_count);
    if (first_blocks > std::numeric_limits<int>::max()) {
        return {};
    }
    const auto options = key.values.options().dtype(at::kLong);
    std::array<at::Tensor, 2> scratch{
        at::empty({first_blocks * window_rows}, options),
        first_blocks == 1 ? at::Tensor() :
            at::empty({block_count(first_blocks * window_rows) * window_rows}, options)};

    // Each block keeps its best stable window. Repeating on the union of
    // those candidates preserves every row in the global window.
    const int64_t *input = nullptr;
    int target = 0;
    for (auto rows = batch.row_count;;) {
        const auto blocks = block_count(rows);
        auto *output = scratch[target].data_ptr<int64_t>();
        if (const auto *error = TqexRocmRowWindowPass(
                view, {}, 1, input, rows, static_cast<int>(blocks),
                static_cast<int>(window_rows), output, stream.stream())) {
            throw std::runtime_error(error);
        }
        if (blocks == 1) {
            return scratch[target].narrow(0, 0, window_rows);
        }
        input = output;
        rows = blocks * window_rows;
        target = 1 - target;
    }
}
#endif

at::Tensor SelectBoundedNumericWindow(const tqex_batch_state *batch,
                                     const tqex_sort_batch_key_spec &key,
                                     int64_t window_rows) {
    ValidateBatchSelection(batch);
    const auto loaded = LoadResidentSortKey(batch, key);
    if (!IsFloatingSortScalarType(loaded.scalar_type) &&
        loaded.scalar_type != TQEX_SORT_SCALAR_INT32 &&
        loaded.scalar_type != TQEX_SORT_SCALAR_INT64) {
        throw std::invalid_argument(
            "bounded numeric Top-N supports only fixed-width numeric keys");
    }
    if (window_rows <= 0) {
        return at::empty({0}, batch->selection.options().dtype(at::kLong));
    }
#ifdef TQEX_ROCM_STRING_KERNELS
    auto rocm_window = TryRocmPristineNumericWindow(*batch, loaded, window_rows);
    if (rocm_window.defined()) {
        return rocm_window;
    }
#endif
    auto rows = batch->selection.nonzero().reshape({-1}).to(at::kLong);
    if (rows.numel() == 0) {
        return rows;
    }

    auto selected_validity = loaded.validity.index_select(0, rows);
    auto valid_rows = rows.masked_select(selected_validity);
    auto null_rows = rows.masked_select(selected_validity.logical_not());
    const auto bounded_window =
        std::min<int64_t>(window_rows, rows.numel());
    const auto valid_values = loaded.values.index_select(0, valid_rows);

    if (key.nulls_first != 0) {
        const auto take_null = std::min<int64_t>(bounded_window,
                                                 null_rows.numel());
        const auto take_valid = bounded_window - take_null;
        auto valid_result = StableBoundedNumericRows(
            valid_rows, valid_values, loaded.scalar_type,
            key.descending != 0, take_valid);
        if (take_null == 0) {
            return valid_result;
        }
        if (take_valid == 0) {
            return null_rows.narrow(0, 0, take_null);
        }
        return at::cat(
            {null_rows.narrow(0, 0, take_null), valid_result}, 0);
    }

    const auto take_valid = std::min<int64_t>(bounded_window,
                                              valid_rows.numel());
    const auto take_null = bounded_window - take_valid;
    auto valid_result = StableBoundedNumericRows(
        valid_rows, valid_values, loaded.scalar_type,
        key.descending != 0, take_valid);
    if (take_null == 0) {
        return valid_result;
    }
    if (take_valid == 0) {
        return null_rows.narrow(0, 0, take_null);
    }
    return at::cat(
        {valid_result, null_rows.narrow(0, 0, take_null)}, 0);
}

TqexDictionaryDomain BoundDictionaryDomain(
    const tqex_string_dictionary_state *dictionary,
    int32_t expected_device_index) {
    if (!dictionary) {
        throw std::invalid_argument(
            "persistent Top-N dictionary must not be null");
    }
    if (tqex_string_dictionary_state_phase(dictionary) !=
        TQEX_STRING_DICTIONARY_FINALIZED) {
        throw std::invalid_argument(
            "persistent Top-N dictionary must be finalized");
    }
    if (tqex_string_dictionary_state_device_index(dictionary) !=
        expected_device_index) {
        throw std::invalid_argument(
            "persistent Top-N dictionary device differs from state device");
    }
    tqex_dictionary_domain domain {};
    char error[TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY] = {};
    if (tqex_string_dictionary_state_domain_info(
            dictionary, &domain, error, sizeof(error)) != 0) {
        throw std::invalid_argument(
            std::string("persistent Top-N dictionary domain is invalid: ") +
            error);
    }
    if (domain.id == 0 || domain.cardinality < 0 ||
        domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
        throw std::invalid_argument(
            "persistent Top-N dictionary domain is not authoritative exact lex");
    }
    return TqexDictionaryDomain {
        domain.id, domain.cardinality, domain.semantics};
}

size_t FindPersistentColumn(
    const std::vector<PersistentTopNColumn> &columns, int32_t slot) {
    for (size_t index = 0; index < columns.size(); ++index) {
        if (columns[index].slot == slot) {
            return index;
        }
    }
    return columns.size();
}

PersistentTopNColumn LockPersistentColumnMode(
    const tqex_row_topn_state *state, const tqex_batch_state *batch,
    const PersistentTopNColumn &source, const ResidentSortKey &loaded) {
    if (source.slot < 0 ||
        static_cast<size_t>(source.slot) >= batch->columns.size()) {
        throw std::out_of_range(
            "persistent Top-N column slot is out of range");
    }
    PersistentTopNColumn result = source;
    if (source.scalar_type != TQEX_SORT_SCALAR_STRING) {
        if (source.mode != PersistentTopNStorageMode::UNSET &&
            source.mode != PersistentTopNStorageMode::NUMERIC) {
            throw std::invalid_argument(
                "persistent Top-N numeric storage mode changed across updates");
        }
        if (source.mode == PersistentTopNStorageMode::UNSET) {
            result.mode = PersistentTopNStorageMode::NUMERIC;
            result = EmptyPersistentColumn(result, state->device);
        }
        return result;
    }

    const auto &batch_column =
        batch->columns[static_cast<size_t>(source.slot)];
    TqexDictionaryDomain bound_domain;
    if (source.dictionary) {
        bound_domain = BoundDictionaryDomain(
            source.dictionary, state->device_index);
    }

    if (source.mode == PersistentTopNStorageMode::UNSET) {
        if (source.dictionary) {
            if (!loaded.authoritative_dictionary ||
                !SameDictionaryDomain(bound_domain,
                                      loaded.dictionary_domain)) {
                throw std::invalid_argument(
                    "persistent Top-N bound dictionary domain differs from batch domain");
            }
            result.mode =
                PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY;
            result.dictionary_domain = loaded.dictionary_domain;
        } else if (loaded.authoritative_dictionary &&
                   !source.required_for_output) {
            result.mode =
                PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY;
            result.dictionary_domain = loaded.dictionary_domain;
        } else {
            if (!batch_column.string_raw_payload_complete) {
                throw std::invalid_argument(
                    "persistent Top-N code-only VARCHAR output requires a bound dictionary");
            }
            result.mode = PersistentTopNStorageMode::RAW_STRING;
            if (loaded.authoritative_dictionary) {
                result.dictionary_domain = loaded.dictionary_domain;
            }
        }
        return EmptyPersistentColumn(result, state->device);
    }

    if (source.mode ==
        PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY) {
        if (!loaded.authoritative_dictionary ||
            !SameDictionaryDomain(source.dictionary_domain,
                                  loaded.dictionary_domain) ||
            (source.dictionary &&
             !SameDictionaryDomain(bound_domain,
                                   source.dictionary_domain))) {
            throw std::invalid_argument(
                "persistent Top-N authoritative dictionary domain changed across updates");
        }
        return result;
    }
    if (source.mode != PersistentTopNStorageMode::RAW_STRING ||
        !batch_column.string_raw_payload_complete) {
        throw std::invalid_argument(
            "persistent Top-N raw VARCHAR storage changed across updates");
    }
    if (source.dictionary_domain.semantics ==
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
        (!loaded.authoritative_dictionary ||
         !SameDictionaryDomain(source.dictionary_domain,
                               loaded.dictionary_domain))) {
        throw std::invalid_argument(
            "persistent Top-N authoritative dictionary domain changed across updates");
    }
    return result;
}

at::Tensor SortPersistentWindow(
    const tqex_row_topn_state *state,
    const std::vector<PersistentTopNColumn> &columns,
    int64_t row_count) {
    auto order = at::arange(
        row_count,
        at::TensorOptions().dtype(at::kLong).device(state->device));
    if (state->keys.size() == 1) {
        const auto &key = state->keys[0];
        const auto &column = columns[state->key_column_indices[0]];
        if (column.mode ==
            PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY) {
            ResidentSortKey resident;
            resident.scalar_type = TQEX_SORT_SCALAR_STRING;
            resident.descending = key.descending;
            resident.nulls_first = key.nulls_first;
            resident.values = column.values;
            resident.validity = column.validity;
            resident.authoritative_dictionary = true;
            resident.dictionary_domain = column.dictionary_domain;
            return StableDictionaryWindow(order, resident,
                                          state->window_rows);
        }
    }
    for (int64_t key_index =
             static_cast<int64_t>(state->keys.size()) - 1;
         key_index >= 0; --key_index) {
        const auto &key = state->keys[static_cast<size_t>(key_index)];
        const auto &column = columns[
            state->key_column_indices[static_cast<size_t>(key_index)]];
        if (column.mode == PersistentTopNStorageMode::RAW_STRING) {
            order = StableSortByResidentString(
                order, column.offsets, column.bytes, column.validity,
                key.descending != 0, key.nulls_first != 0);
        } else {
            order = StableSortByValue(order, column.values,
                                      key.descending != 0,
                                      column.mode == PersistentTopNStorageMode::NUMERIC
                                          ? column.validity : at::Tensor());
            order = StableSortByNulls(order, column.validity.to(at::kLong),
                                      key.nulls_first != 0);
        }
    }
    return order.narrow(
        0, 0, std::min<int64_t>(state->window_rows, order.numel()));
}

} // namespace

extern "C" uint32_t tqex_sort_c_api_version(void) {
    return TQEX_SORT_C_API_VERSION;
}

extern "C" int32_t tqex_sort_backend_available(int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        const auto device = ResolveDevice(device_index);
#ifdef TQEX_ROCM_STRING_KERNELS
        if (device.is_cuda()) {
            TqexCheckRocmDevice(device);
            return 1;
        }
#endif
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
            auto validity = LoadValidityTensor(spec, row_count, device);
            order = StableSortByValue(order, values, spec.descending != 0, validity);
            if (spec.validity) {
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

        auto window = SortResidentWindow(batch, keys, key_count, limit, offset);
        const auto output_count = window.numel();
        if (output_count > row_indices_capacity) {
            throw std::invalid_argument("row_indices_capacity is too small for the requested window");
        }
        if (output_count > 0 && !row_indices) {
            throw std::invalid_argument("row_indices must not be null when the requested window is non-empty");
        }

        if (output_count == 0) {
            if (row_indices_count) {
                *row_indices_count = 0;
            }
            return 0;
        }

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

extern "C" int32_t tqex_sort_bounded_row_indices_batch(
    const tqex_batch_state *batch, const tqex_sort_batch_key_spec *keys,
    int64_t key_count, int64_t limit, int64_t offset, int64_t *row_indices,
    int64_t row_indices_capacity, int64_t *row_indices_count, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (row_indices_count) {
        *row_indices_count = 0;
    }
    try {
        if (!batch) {
            throw std::invalid_argument("resident batch must not be null");
        }
        if (key_count != 1 || !keys) {
            throw std::invalid_argument(
                "bounded numeric Top-N requires exactly one sort key");
        }
        if (limit < 0) {
            throw std::invalid_argument(
                "bounded numeric Top-N limit must be non-negative");
        }
        if (offset < 0) {
            throw std::invalid_argument(
                "bounded numeric Top-N offset must be non-negative");
        }
        constexpr int64_t max_window =
            static_cast<int64_t>(TQEX_BOUNDED_TOPN_MAX_WINDOW);
        if (offset > max_window || limit > max_window - offset) {
            throw std::invalid_argument(
                "bounded numeric Top-N limit+offset exceeds 10000");
        }
        if (row_indices_capacity < 0) {
            throw std::invalid_argument(
                "bounded numeric Top-N output capacity must be non-negative");
        }

        const auto window_rows =
            std::min<int64_t>(limit + offset, batch->row_count);
        auto window = SelectBoundedNumericWindow(batch, keys[0], window_rows);
        const auto output_count = ComputeOutputCount(
            window.numel(), limit, offset);
        if (output_count > row_indices_capacity) {
            throw std::invalid_argument(
                "bounded numeric Top-N output capacity is too small");
        }
        if (output_count > 0 && !row_indices) {
            throw std::invalid_argument(
                "bounded numeric Top-N output buffer must not be null");
        }
        if (output_count == 0) {
            return 0;
        }

        auto output = window.narrow(0, offset, output_count);
        auto cpu_output = output.to(at::kCPU).contiguous();
        std::memcpy(row_indices, cpu_output.data_ptr<int64_t>(),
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
        CopyError(error, error_capacity,
                  "unknown bounded numeric Top-N error");
        if (row_indices_count) {
            *row_indices_count = 0;
        }
        return 1;
    }
}

extern "C" int32_t tqex_row_topn_state_create(
    const tqex_sort_batch_key_spec *keys, int64_t key_count,
    const tqex_row_topn_column_spec *payloads, int64_t payload_count,
    int64_t limit, int64_t offset, int64_t max_input_rows,
    int64_t max_live_payload_bytes, int32_t device_index,
    tqex_row_topn_state **state, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state) {
            throw std::invalid_argument("persistent Top-N state output must not be null");
        }
        if (!keys || key_count <= 0 || key_count > 8) {
            throw std::invalid_argument("persistent Top-N requires one to eight sort keys");
        }
        if (!payloads || payload_count <= 0 || payload_count > 8) {
            throw std::invalid_argument("persistent Top-N requires one to eight payload columns");
        }
        constexpr int64_t max_window =
            static_cast<int64_t>(TQEX_ROW_TOPN_MAX_WINDOW);
        if (limit <= 0 || offset < 0 || offset > max_window ||
            limit > max_window - offset) {
            throw std::invalid_argument(
                "persistent Top-N limit+offset must be between 1 and 10000");
        }
        if (max_input_rows <= 0 || max_live_payload_bytes <= 0) {
            throw std::invalid_argument("persistent Top-N row and payload budgets must be positive");
        }
        vector<tqex_sort_batch_key_spec> copied_keys(keys, keys + key_count);
        for (auto &key : copied_keys) {
            if (key.slot < 0) {
                throw std::invalid_argument("persistent Top-N key slot must be non-negative");
            }
            ValidateBinaryFlag(key.descending, "descending");
            ValidateBinaryFlag(key.nulls_first, "nulls_first");
            if (key.scalar_type != TQEX_SORT_SCALAR_STRING) {
                (void)ToAtenScalarType(key.scalar_type);
            }
        }
        vector<tqex_row_topn_column_spec> copied_payloads(
            payloads, payloads + payload_count);
        for (auto &payload : copied_payloads) {
            if (payload.slot < 0) {
                throw std::invalid_argument("persistent Top-N payload slot must be non-negative");
            }
            if (payload.scalar_type != TQEX_SORT_SCALAR_STRING) {
                (void)ToAtenScalarType(payload.scalar_type);
            }
        }
        const auto device = ResolveDevice(device_index);
        auto created = std::make_unique<tqex_row_topn_state>(
            device, device_index, limit, offset, max_input_rows,
            max_live_payload_bytes, std::move(copied_keys),
            std::move(copied_payloads));
        const auto add_column = [&](int32_t slot, int32_t scalar_type,
                                    bool required_for_output) {
            const auto existing = FindPersistentColumn(created->columns, slot);
            if (existing != created->columns.size()) {
                auto &column = created->columns[existing];
                if (column.scalar_type != scalar_type) {
                    throw std::invalid_argument(
                        "persistent Top-N slot is declared with conflicting scalar types");
                }
                column.required_for_output =
                    column.required_for_output || required_for_output;
                return existing;
            }
            PersistentTopNColumn column;
            column.slot = slot;
            column.scalar_type = scalar_type;
            column.required_for_output = required_for_output;
            created->columns.push_back(std::move(column));
            return created->columns.size() - 1;
        };
        created->key_column_indices.reserve(static_cast<size_t>(key_count));
        for (const auto &key : created->keys) {
            created->key_column_indices.push_back(
                add_column(key.slot, key.scalar_type, false));
        }
        created->payload_column_indices.reserve(
            static_cast<size_t>(payload_count));
        for (const auto &payload : created->payloads) {
            created->payload_column_indices.push_back(
                add_column(payload.slot, payload.scalar_type, true));
        }
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown persistent Top-N creation error");
        return 1;
    }
}

extern "C" int32_t tqex_row_topn_state_bind_dictionary(
    tqex_row_topn_state *state, int32_t slot,
    const tqex_string_dictionary_state *dictionary, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state || !dictionary) {
            throw std::invalid_argument(
                "persistent Top-N state and dictionary must not be null");
        }
        if (state->update_started) {
            throw std::invalid_argument(
                "persistent Top-N dictionary must be bound before the first update");
        }
        const auto index = FindPersistentColumn(state->columns, slot);
        if (index == state->columns.size() ||
            state->columns[index].scalar_type != TQEX_SORT_SCALAR_STRING) {
            throw std::invalid_argument(
                "persistent Top-N dictionary slot must name a VARCHAR key or payload");
        }
        (void)BoundDictionaryDomain(dictionary, state->device_index);
        auto &column = state->columns[index];
        if (column.dictionary && column.dictionary != dictionary) {
            throw std::invalid_argument(
                "persistent Top-N dictionary slot is already bound");
        }
        column.dictionary = dictionary;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown persistent Top-N dictionary binding error");
        return 1;
    }
}

extern "C" int32_t tqex_row_topn_state_update(
    tqex_row_topn_state *state, const tqex_batch_state *batch,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state || !batch) {
            throw std::invalid_argument("persistent Top-N state and batch must not be null");
        }
        if (batch->device != state->device) {
            throw std::invalid_argument("persistent Top-N batch device changed across updates");
        }
        if (batch->row_count < 0 || batch->row_count > state->max_input_rows) {
            throw std::invalid_argument("persistent Top-N batch exceeds max_input_rows");
        }
        // Evict optional host output before allocating incoming candidates.
        // Failed updates keep the canonical resident window intact, so their
        // previous result remains available through a fresh finalize.
        state->cached_dictionary_export.reset();
        state->update_started = true;
        auto locked_columns = state->columns;
        vector<ResidentSortKey> validated_columns;
        validated_columns.reserve(locked_columns.size());
        for (auto &column : locked_columns) {
            const tqex_sort_batch_key_spec validation {
                column.slot, column.scalar_type, 0, 0};
            validated_columns.push_back(LoadResidentSortKey(batch, validation));
            column = LockPersistentColumnMode(
                state, batch, column, validated_columns.back());
        }
        vector<ResidentSortKey> validated_keys;
        validated_keys.reserve(state->keys.size());
        for (size_t index = 0; index < state->keys.size(); ++index) {
            auto key = validated_columns[state->key_column_indices[index]];
            key.descending = state->keys[index].descending;
            key.nulls_first = state->keys[index].nulls_first;
            validated_keys.push_back(std::move(key));
        }

        auto selected_rows = SortResidentWindow(
            batch, state->keys.data(),
            static_cast<int64_t>(state->keys.size()),
            state->window_rows, 0, &validated_keys);
        if (selected_rows.numel() == 0) {
            state->columns = std::move(locked_columns);
            return 0;
        }

        vector<PersistentTopNColumn> combined_columns;
        combined_columns.reserve(locked_columns.size());
        int64_t live_payload = 0;
        for (const auto &column : locked_columns) {
            auto incoming =
                column.mode ==
                        PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY
                    ? GatherDictionaryTopNColumn(batch, column, selected_rows)
                    : GatherTopNColumn(batch, column, selected_rows);
            auto combined = state->retained_rows == 0
                                ? std::move(incoming)
                                : ConcatTopNColumn(column, incoming);
            const auto bytes = TopNColumnPayloadBytes(combined);
            if (bytes > state->max_live_payload_bytes - live_payload) {
                throw std::overflow_error("persistent Top-N live payload budget exceeded");
            }
            live_payload += bytes;
            combined_columns.push_back(std::move(combined));
        }

        // SortResidentWindow already orders and bounds the incoming rows. With
        // no retained prefix there is nothing to merge: preserve these owned
        // gathers directly, including the offset prefix needed by finalize.
        // Publish only after every column has passed the live payload budget.
        if (state->retained_rows == 0) {
            state->columns = std::move(combined_columns);
            state->retained_rows = selected_rows.numel();
            state->retained_payload_bytes = live_payload;
            return 0;
        }

        const auto combined_rows = state->retained_rows + selected_rows.numel();
        auto keep_rows = SortPersistentWindow(
            state, combined_columns, combined_rows);
        const auto keep_count = keep_rows.numel();
        vector<PersistentTopNColumn> next_columns;
        next_columns.reserve(combined_columns.size());
        int64_t retained_payload = 0;
        for (auto &column : combined_columns) {
            auto retained = SelectTopNColumn(column, keep_rows);
            retained_payload += TopNColumnPayloadBytes(retained);
            next_columns.push_back(std::move(retained));
        }
        if (retained_payload > state->max_live_payload_bytes) {
            throw std::overflow_error("persistent Top-N retained payload budget exceeded");
        }
        state->columns = std::move(next_columns);
        state->retained_rows = keep_count;
        state->retained_payload_bytes = retained_payload;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown persistent Top-N update error");
        return 1;
    }
}

extern "C" int32_t tqex_row_topn_state_finalize(
    const tqex_row_topn_state *state, tqex_row_topn_output_column *outputs,
    int64_t output_count, int64_t *row_count, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (row_count) {
        *row_count = 0;
    }
    try {
        if (!state || !row_count || output_count < 0 ||
            output_count != static_cast<int64_t>(state->payloads.size()) ||
            (output_count > 0 && !outputs)) {
            throw std::invalid_argument("persistent Top-N finalize arguments are invalid");
        }
        const auto result_count = ComputeOutputCount(
            state->retained_rows, state->limit, state->offset);
        if (result_count == 0) {
            for (int64_t index = 0; index < output_count; ++index) {
                if (outputs[index].scalar_type !=
                    state->payloads[static_cast<size_t>(index)].scalar_type) {
                    throw std::invalid_argument(
                        "persistent Top-N output scalar type differs from payload spec");
                }
                outputs[index].required_string_bytes = 0;
            }
            *row_count = 0;
            return 0;
        }
        at::Tensor rows;
        for (int64_t index = 0; index < output_count; index++) {
            auto &output = outputs[index];
            const auto &spec = state->payloads[static_cast<size_t>(index)];
            if (output.scalar_type != spec.scalar_type) {
                throw std::invalid_argument("persistent Top-N output scalar type differs from payload spec");
            }
            output.required_string_bytes = 0;
            const auto &source = state->columns[state->payload_column_indices[
                static_cast<size_t>(index)]];
            const bool sizing = !output.values && !output.string_offsets &&
                                !output.string_bytes && !output.validity;
            if (source.mode == PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY) {
                if (!source.dictionary) {
                    throw std::invalid_argument(
                        "persistent Top-N dictionary output is missing its decoder");
                }
                const auto current_domain = BoundDictionaryDomain(
                    source.dictionary, state->device_index);
                if (!SameDictionaryDomain(current_domain, source.dictionary_domain)) {
                    throw std::invalid_argument(
                        "persistent Top-N dictionary output domain changed before finalize");
                }
                const auto &cached = state->cached_dictionary_export;
                if (cached && cached->output_index == index &&
                    cached->row_count == result_count) {
                    CopyDictionaryTopNExport(*cached, output, sizing);
                    continue;
                }
            }
            // Keep at most one decoded output live. A different payload uses
            // the original transient finalize budget, without a second cache.
            state->cached_dictionary_export.reset();
            auto selected = source;
            if (source.mode == PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY) {
                selected.values = source.values.narrow(0, state->offset, result_count);
                selected.validity = source.validity.narrow(0, state->offset, result_count);
            } else {
                if (!rows.defined()) {
                    rows = at::arange(
                        state->offset, state->offset + result_count,
                        at::TensorOptions().dtype(at::kLong).device(state->device));
                }
                selected = SelectTopNColumn(source, rows);
            }
            if (spec.scalar_type == TQEX_SORT_SCALAR_STRING) {
                if (selected.mode ==
                    PersistentTopNStorageMode::AUTHORITATIVE_DICTIONARY) {
                    auto cpu_codes = selected.values.to(at::kCPU).contiguous();
                    auto cpu_validity = selected.validity.to(at::kByte)
                                            .to(at::kCPU)
                                            .contiguous();
                    char dictionary_error[
                        TQEX_STRING_DICTIONARY_C_API_ERROR_CAPACITY] = {};
                    auto decoded_output = std::make_unique<CachedDictionaryTopNExport>();
                    decoded_output->output_index = index;
                    decoded_output->row_count = result_count;
                    auto &decoded_chunks = decoded_output->chunks;
                    auto &views = decoded_output->views;
                    constexpr int64_t max_export_rows =
                        static_cast<int64_t>(
                            TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS);
                    int64_t required_bytes = 0;
                    for (int64_t base = 0; base < result_count;
                         base += max_export_rows) {
                        const auto chunk_rows = std::min<int64_t>(
                            max_export_rows, result_count - base);
                        tqex_string_dictionary_selected_export *raw_export =
                            nullptr;
                        if (tqex_string_dictionary_state_export_selected(
                                selected.dictionary,
                                cpu_codes.data_ptr<int32_t>() + base,
                                cpu_validity.data_ptr<uint8_t>() + base,
                                chunk_rows, state->max_live_payload_bytes,
                                &raw_export, dictionary_error,
                                sizeof(dictionary_error)) != 0) {
                            throw std::runtime_error(
                                std::string(
                                    "persistent Top-N selected dictionary decode failed: ") +
                                dictionary_error);
                        }
                        OwnedDictionaryTopNExport decoded(
                            raw_export,
                            &tqex_string_dictionary_selected_export_destroy);
                        tqex_string_dictionary_selected_view view {};
                        if (tqex_string_dictionary_selected_export_view(
                                decoded.get(), &view, dictionary_error,
                                sizeof(dictionary_error)) != 0) {
                            throw std::runtime_error(
                                std::string(
                                    "persistent Top-N selected dictionary view failed: ") +
                                dictionary_error);
                        }
                        if (view.byte_count >
                            state->max_live_payload_bytes - required_bytes) {
                            throw std::overflow_error(
                                "persistent Top-N selected dictionary output exceeds live payload budget");
                        }
                        required_bytes += view.byte_count;
                        decoded_chunks.push_back(std::move(decoded));
                        views.push_back(view);
                    }
                    decoded_output->required_bytes = required_bytes;
                    CopyDictionaryTopNExport(*decoded_output, output, sizing);
                    auto remaining = state->max_live_payload_bytes -
                                     state->retained_payload_bytes;
                    bool cache_fits = remaining >= 0;
                    for (const auto &view : views) {
                        const auto metadata_bytes =
                            (view.row_count + 1) * int64_t(sizeof(int64_t)) +
                            view.row_count;
                        if (!cache_fits || metadata_bytes > remaining) {
                            cache_fits = false;
                            break;
                        }
                        remaining -= metadata_bytes;
                        if (view.byte_count > remaining) {
                            cache_fits = false;
                            break;
                        }
                        remaining -= view.byte_count;
                    }
                    if (cache_fits) {
                        decoded_output->payload_bytes =
                            state->max_live_payload_bytes -
                            state->retained_payload_bytes - remaining;
                        state->cached_dictionary_export = std::move(decoded_output);
                    }
                    continue;
                }
                output.required_string_bytes = selected.bytes.numel();
                if (sizing) {
                    continue;
                }
                if (!output.string_offsets || !output.validity ||
                    output.string_offsets_capacity < result_count + 1 ||
                    output.validity_capacity < result_count ||
                    output.string_bytes_capacity < selected.bytes.numel() ||
                    (selected.bytes.numel() > 0 && !output.string_bytes)) {
                    throw std::invalid_argument("persistent Top-N string output capacity is too small");
                }
                auto cpu_offsets = selected.offsets.to(at::kCPU).contiguous();
                auto cpu_validity = selected.validity.to(at::kByte).to(at::kCPU).contiguous();
                auto cpu_bytes = selected.bytes.to(at::kCPU).contiguous();
                std::memcpy(output.string_offsets, cpu_offsets.data_ptr<int64_t>(),
                            static_cast<size_t>(result_count + 1) * sizeof(int64_t));
                std::memcpy(output.validity, cpu_validity.data_ptr<uint8_t>(),
                            static_cast<size_t>(result_count));
                if (selected.bytes.numel() > 0) {
                    std::memcpy(output.string_bytes, cpu_bytes.data_ptr<uint8_t>(),
                                static_cast<size_t>(selected.bytes.numel()));
                }
            } else {
                if (sizing) {
                    continue;
                }
                if (!output.values || !output.validity ||
                    output.values_capacity < result_count ||
                    output.validity_capacity < result_count) {
                    throw std::invalid_argument("persistent Top-N numeric output capacity is too small");
                }
                auto cpu_values = selected.values.to(at::kCPU).contiguous();
                auto cpu_validity = selected.validity.to(at::kByte).to(at::kCPU).contiguous();
                std::memcpy(output.values, cpu_values.data_ptr(),
                            static_cast<size_t>(result_count * ScalarWidth(spec.scalar_type)));
                std::memcpy(output.validity, cpu_validity.data_ptr<uint8_t>(),
                            static_cast<size_t>(result_count));
            }
        }
        *row_count = result_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown persistent Top-N finalize error");
        return 1;
    }
}

extern "C" void tqex_row_topn_state_destroy(tqex_row_topn_state *state) {
    delete state;
}
