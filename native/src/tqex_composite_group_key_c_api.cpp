#include "tqex_composite_group_key_c_api.h"

#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct CompositeLookupRun {
    at::Tensor primary;
    at::Tensor secondary;
    at::Tensor dense_ids;
    int64_t row_count = 0;
};

struct CompositeStringArena {
    at::Tensor offsets;
    at::Tensor bytes;
    int64_t byte_size = 0;
};

struct tqex_composite_group_key_state {
    tqex_composite_group_key_state(at::Device device_p,
                                   std::vector<int32_t> scalar_types_p)
        : device(std::move(device_p)), scalar_types(std::move(scalar_types_p)) {
        const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
        const auto bool_options = at::TensorOptions().dtype(at::kBool).device(device);
        dense_values.reserve(scalar_types.size());
        dense_validity.reserve(scalar_types.size());
        dense_strings.reserve(scalar_types.size());
        for (size_t component = 0; component < scalar_types.size(); ++component) {
            dense_validity.push_back(at::empty({16}, bool_options));
            CompositeStringArena strings;
            if (scalar_types[component] ==
                TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
                dense_values.push_back(at::Tensor());
                strings.offsets = at::empty({16}, long_options);
                strings.offsets.narrow(0, 0, 1).zero_();
                strings.bytes = at::empty(
                    {64}, at::TensorOptions().dtype(at::kByte).device(device));
            } else {
                dense_values.push_back(at::empty({16}, long_options));
            }
            dense_strings.push_back(std::move(strings));
        }
    }

    at::Device device;
    std::vector<int32_t> scalar_types;

    // Component payloads live in geometrically grown append-only arenas in
    // dense-id discovery order. Device-resident fingerprint LSM runs only
    // narrow candidates; every candidate is verified against these payloads.
    std::vector<at::Tensor> dense_values;
    std::vector<at::Tensor> dense_validity;
    std::vector<CompositeStringArena> dense_strings;
    int64_t dense_count = 0;
    int64_t dense_capacity = 16;
    int32_t fingerprint_bits = 64;
    std::vector<CompositeLookupRun> lookup_levels;
};

namespace {

constexpr int32_t kMaxCpuThreads = 8;
constexpr int64_t kFingerprintBase1 = 1315423911LL;
constexpr int64_t kFingerprintBase2 = 2654435761LL;
constexpr int64_t kFingerprintValidity1 = 97531LL;
constexpr int64_t kFingerprintValidity2 = 314159LL;
constexpr int64_t kMaxCandidatePairs = 1LL << 18;
constexpr int64_t kCandidateQueryChunk = kMaxCandidatePairs;
constexpr int64_t kMaxAverageCandidatePairs = 8;
constexpr int64_t kStringRadix = 257;
constexpr int64_t kStringRadixBytes = 7;

int32_t ConfiguredCpuThreadCap() {
    const auto configured = std::getenv("TQEX_MAX_CPU_THREADS");
    if (!configured || !configured[0]) {
        return kMaxCpuThreads;
    }
    char *end = nullptr;
    const auto parsed = std::strtol(configured, &end, 10);
    if (!end || *end != '\0' || parsed < 1) {
        return kMaxCpuThreads;
    }
    return static_cast<int32_t>(std::min<long>(parsed, kMaxCpuThreads));
}

int32_t ConfiguredFingerprintBits() {
    const auto configured = std::getenv("TQEX_TEST_COMPOSITE_FINGERPRINT_BITS");
    if (!configured || !configured[0]) {
        return 64;
    }
    char *end = nullptr;
    const auto parsed = std::strtol(configured, &end, 10);
    if (!end || *end != '\0' || parsed < 0 || parsed > 64) {
        throw std::invalid_argument(
            "TQEX_TEST_COMPOSITE_FINGERPRINT_BITS must be between 0 and 64");
    }
    return static_cast<int32_t>(parsed);
}

void EnsureCpuThreadCap() {
    const auto configured = ConfiguredCpuThreadCap();
    if (at::get_num_threads() != configured) {
        at::set_num_threads(configured);
    }
    static std::once_flag interop_cap_once;
    std::call_once(interop_cap_once, []() {
        if (at::get_num_interop_threads() > kMaxCpuThreads) {
            at::set_num_interop_threads(kMaxCpuThreads);
        }
    });
    if (at::get_num_interop_threads() > kMaxCpuThreads) {
        throw std::runtime_error(
            "ATen inter-op thread pool exceeds the 8-thread TQEX cap");
    }
}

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

bool IsSupportedScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 ||
           scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 ||
           scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING;
}

bool IsStringScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING;
}

at::Tensor SelectRows(const at::Tensor &mask) {
    if (mask.numel() == 0) {
        return at::empty(
            {0}, at::TensorOptions().dtype(at::kLong).device(mask.device()));
    }
    return mask.nonzero().reshape({-1}).to(at::kLong);
}

void AppendResidentInt64Column(tqex_batch_state *batch, at::Tensor values,
                               at::Tensor validity, int32_t *output_slot,
                               const at::Device &device) {
    if (batch->columns.size() >=
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("batch column count exceeds int32 range");
    }
    if (!values.defined() || values.device() != device ||
        values.scalar_type() != at::kLong || values.numel() != batch->row_count) {
        throw std::invalid_argument(
            "composite encoded values must be a row-aligned resident INT64 tensor");
    }
    if (!validity.defined() || validity.device() != device ||
        validity.scalar_type() != at::kBool || validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "composite encoded validity must be a row-aligned resident BOOL tensor");
    }
    TqexBatchColumn column;
    column.scalar_type = TQEX_BATCH_SCALAR_INT64;
    column.values = std::move(values);
    column.validity = std::move(validity);
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(column));
}

struct ResidentTuple {
    std::vector<at::Tensor> values;
    std::vector<at::Tensor> validity;

    int64_t RowCount() const {
        return values.empty() ? 0 : values.front().numel();
    }
};

struct ResidentStringBuffer {
    at::Tensor offsets;
    at::Tensor bytes;

    int64_t RowCount() const {
        return offsets.defined() ? offsets.numel() - 1 : 0;
    }
};

ResidentStringBuffer EmptyStringBuffer(const at::Device &device) {
    return {
        at::zeros(
            {1}, at::TensorOptions().dtype(at::kLong).device(device)),
        at::empty(
            {0}, at::TensorOptions().dtype(at::kByte).device(device)),
    };
}

void ValidateResidentStringColumn(const TqexBatchColumn &column,
                                  const at::Device &device,
                                  int64_t row_count) {
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.offsets.defined() || !column.bytes.defined()) {
        throw std::invalid_argument(
            "resident composite component is not a complete string column");
    }
    if (column.offsets.device() != device || column.bytes.device() != device ||
        column.offsets.scalar_type() != at::kLong ||
        column.bytes.scalar_type() != at::kByte ||
        column.offsets.numel() != row_count + 1) {
        throw std::invalid_argument(
            "resident composite string offsets or bytes are invalid");
    }
}

// Compact TCR gather matching old TQEX VarChar_String.apply_index. The include
// mask canonicalizes SQL NULL to an empty byte span without changing validity.
ResidentStringBuffer GatherStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows, const at::Tensor &include) {
    const auto device = source_offsets.device();
    if (rows.numel() == 0) {
        return EmptyStringBuffer(device);
    }
    if (rows.device() != device || rows.scalar_type() != at::kLong ||
        include.device() != device || include.scalar_type() != at::kBool ||
        include.numel() != rows.numel()) {
        throw std::invalid_argument(
            "resident composite string gather arguments are invalid");
    }
    auto safe_rows = rows.clamp_min(0);
    auto starts = source_offsets.index_select(0, safe_rows);
    auto ends = source_offsets.index_select(0, safe_rows + 1);
    auto lengths = at::where(include, ends - starts, at::zeros_like(starts));
    auto cumulative = at::cumsum(lengths, 0);
    ResidentStringBuffer result;
    result.offsets = at::cat(
        {at::zeros(
             {1}, at::TensorOptions().dtype(at::kLong).device(device)),
         cumulative},
        0);
    const auto byte_count =
        cumulative.select(0, cumulative.numel() - 1).item<int64_t>();
    if (byte_count == 0) {
        result.bytes = source_bytes.narrow(0, 0, 0);
        return result;
    }
    auto destination = at::arange(
        byte_count,
        at::TensorOptions().dtype(at::kLong).device(device));
    auto owner = at::bucketize(destination, cumulative, false, true);
    auto destination_starts = cumulative - lengths;
    auto source_positions = starts.index_select(0, owner) + destination -
                            destination_starts.index_select(0, owner);
    result.bytes = source_bytes.index_select(0, source_positions);
    return result;
}

ResidentStringBuffer GatherStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows) {
    return GatherStrings(
        source_offsets, source_bytes, rows,
        at::ones({rows.numel()},
                 at::TensorOptions().dtype(at::kBool).device(rows.device())));
}

ResidentStringBuffer ConcatenateStrings(
    const ResidentStringBuffer &left,
    const ResidentStringBuffer &right) {
    if (left.RowCount() == 0) {
        return right;
    }
    if (right.RowCount() == 0) {
        return left;
    }
    return {
        at::cat(
            {left.offsets,
             right.offsets.narrow(0, 1, right.offsets.numel() - 1) +
                 left.bytes.numel()},
            0),
        at::cat({left.bytes, right.bytes}, 0),
    };
}

at::Tensor BuildRadixWords(
    const at::Tensor &starts, const at::Tensor &lengths,
    const at::Tensor &bytes, int64_t base) {
    const auto row_count = starts.numel();
    const auto device = starts.device();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return at::empty({0}, long_options);
    }
    auto offsets = at::arange(kStringRadixBytes, long_options);
    auto positions = starts.reshape({-1, 1}) +
                     offsets.reshape({1, -1}) + base;
    auto valid = offsets.reshape({1, -1}) <
                 (lengths - base).clamp_min(0).reshape({-1, 1});
    auto safe_bytes = bytes.numel() == 0
                          ? at::zeros(
                                {1}, at::TensorOptions()
                                         .dtype(at::kByte)
                                         .device(device))
                          : bytes;
    auto characters = safe_bytes
                          .index_select(
                              0, positions
                                     .clamp(0, safe_bytes.numel() - 1)
                                     .reshape({-1}))
                          .reshape({row_count, kStringRadixBytes})
                          .to(at::kLong);
    auto words = at::zeros({row_count}, long_options);
    for (int64_t index = 0; index < kStringRadixBytes; ++index) {
        auto digit = (characters.select(1, index) + 1) *
                     valid.select(1, index).to(at::kLong);
        words = words * kStringRadix + digit;
    }
    return words;
}

at::Tensor BuildRadixWordsAtOffsets(
    const at::Tensor &starts, const at::Tensor &lengths,
    const at::Tensor &bytes, const at::Tensor &bases) {
    const auto row_count = starts.numel();
    const auto device = starts.device();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return at::empty({0}, long_options);
    }
    auto offsets = at::arange(kStringRadixBytes, long_options);
    auto positions = starts.reshape({-1, 1}) + bases.reshape({-1, 1}) +
                     offsets.reshape({1, -1});
    auto valid = offsets.reshape({1, -1}) <
                 (lengths - bases).clamp_min(0).reshape({-1, 1});
    auto safe_bytes = bytes.numel() == 0
                          ? at::zeros(
                                {1}, at::TensorOptions()
                                         .dtype(at::kByte)
                                         .device(device))
                          : bytes;
    auto characters = safe_bytes
                          .index_select(
                              0, positions
                                     .clamp(0, safe_bytes.numel() - 1)
                                     .reshape({-1}))
                          .reshape({row_count, kStringRadixBytes})
                          .to(at::kLong);
    auto words = at::zeros({row_count}, long_options);
    for (int64_t index = 0; index < kStringRadixBytes; ++index) {
        auto digit = (characters.select(1, index) + 1) *
                     valid.select(1, index).to(at::kLong);
        words = words * kStringRadix + digit;
    }
    return words;
}

struct LexEncodeResult {
    at::Tensor codes;
    at::Tensor representatives;
};

// Exact LibTorch/ATen translation of old TQEX tcr_string_encode: refine only
// still-ambiguous prefix classes using stable base-257 words of seven bytes.
// Sentinel zero and byte+1 keep every uint8 value, including NUL and 0xff,
// distinct and preserve byte-wise lexicographic order without hashing.
LexEncodeResult ExactLexEncode(const ResidentStringBuffer &strings) {
    const auto device = strings.offsets.device();
    const auto row_count = strings.RowCount();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return {at::empty({0}, long_options), at::empty({0}, long_options)};
    }
    auto starts = strings.offsets.narrow(0, 0, row_count);
    auto lengths = strings.offsets.narrow(0, 1, row_count) - starts;
    const auto max_length = lengths.max().item<int64_t>();
    auto order = at::arange(row_count, long_options);
    auto groups = at::zeros({row_count}, long_options);
    auto sub_order = order;
    auto block_starts = at::zeros({1}, long_options);
    auto block_lengths = at::full({1}, row_count, long_options);
    auto next_free_id = at::zeros({}, long_options);
    auto duplicate_checked = at::zeros(
        {row_count},
        at::TensorOptions().dtype(at::kBool).device(device));

    int64_t round = 0;
    for (int64_t base = 0; base < max_length;
         base += kStringRadixBytes, ++round) {
        const auto active_rows = sub_order.numel();
        auto sub_lengths = lengths.index_select(0, sub_order);
        auto words = BuildRadixWords(
            starts.index_select(0, sub_order), sub_lengths,
            strings.bytes, base);
        auto old_groups = groups.index_select(0, sub_order);
        auto dense_old_groups = at::zeros_like(old_groups);
        if (active_rows > 1) {
            dense_old_groups.narrow(0, 1, active_rows - 1)
                .copy_(at::cumsum(
                    old_groups.narrow(0, 1, active_rows - 1)
                        .ne(old_groups.narrow(0, 0, active_rows - 1))
                        .to(at::kLong),
                    0));
        }

        auto permutation = at::argsort(words, true, -1, false);
        sub_order = sub_order.index_select(0, permutation);
        sub_lengths = sub_lengths.index_select(0, permutation);
        words = words.index_select(0, permutation);
        dense_old_groups = dense_old_groups.index_select(0, permutation);
        permutation = at::argsort(dense_old_groups, true, -1, false);
        sub_order = sub_order.index_select(0, permutation);
        sub_lengths = sub_lengths.index_select(0, permutation);
        words = words.index_select(0, permutation);
        dense_old_groups = dense_old_groups.index_select(0, permutation);

        auto block_first = at::cumsum(block_lengths, 0) - block_lengths;
        auto within_block = at::arange(active_rows, long_options) -
                            at::repeat_interleave(block_first, block_lengths);
        auto destinations =
            block_starts.index_select(0, dense_old_groups) + within_block;
        order.index_copy_(0, destinations, sub_order);

        auto class_boundary = at::ones(
            {active_rows},
            at::TensorOptions().dtype(at::kBool).device(device));
        if (active_rows > 1) {
            class_boundary.narrow(0, 1, active_rows - 1)
                .copy_(dense_old_groups.narrow(0, 1, active_rows - 1)
                           .ne(dense_old_groups.narrow(
                               0, 0, active_rows - 1)) |
                       words.narrow(0, 1, active_rows - 1)
                           .ne(words.narrow(0, 0, active_rows - 1)));
        }
        auto class_ids = at::cumsum(class_boundary.to(at::kLong), 0) - 1;
        groups.index_copy_(0, sub_order, class_ids + next_free_id);
        next_free_id += class_ids.select(0, active_rows - 1) + 1;

        auto counts = at::bincount(class_ids);
        auto max_lengths = at::zeros({counts.numel()}, long_options);
        max_lengths.scatter_reduce_(
            0, class_ids, sub_lengths, "amax", false);
        auto unresolved =
            counts.gt(1) & max_lengths.gt(base + kStringRadixBytes);

        // Faithfully retain old TQEX's active-subset long-duplicate shortcut.
        if (round < 8 && unresolved.any().item<bool>()) {
            auto class_first = at::cumsum(counts, 0) - counts;
            auto long_unresolved = unresolved & max_lengths.gt(56);
            if (long_unresolved.any().item<bool>()) {
                auto representatives = at::repeat_interleave(
                    sub_order.index_select(0, class_first), counts);
                auto check_mask =
                    long_unresolved.index_select(0, class_ids) &
                    ~duplicate_checked.index_select(0, sub_order);
                const auto check_count = check_mask.sum().item<int64_t>();
                const auto max_check_length =
                    max_lengths
                        .index_select(0, SelectRows(long_unresolved))
                        .max()
                        .item<int64_t>();
                if (check_count > 0 &&
                    check_count <=
                        300000000LL /
                            std::max<int64_t>(max_check_length, 1)) {
                    auto check_positions = SelectRows(check_mask);
                    auto check_rows =
                        sub_order.index_select(0, check_positions);
                    auto check_classes =
                        class_ids.index_select(0, check_positions);
                    auto representative_rows =
                        representatives.index_select(0, check_positions);
                    auto check_lengths = lengths.index_select(0, check_rows);
                    auto representative_lengths =
                        lengths.index_select(0, representative_rows);
                    auto row_equal =
                        check_lengths.eq(representative_lengths);
                    for (int64_t compare_base = 0;
                         compare_base < max_check_length;
                         compare_base += kStringRadixBytes) {
                        row_equal &=
                            BuildRadixWords(
                                starts.index_select(0, check_rows),
                                check_lengths, strings.bytes, compare_base)
                                .eq(BuildRadixWords(
                                    starts.index_select(
                                        0, representative_rows),
                                    representative_lengths, strings.bytes,
                                    compare_base));
                    }
                    duplicate_checked.index_fill_(0, check_rows, true);
                    auto non_duplicates =
                        at::zeros({counts.numel()}, long_options);
                    non_duplicates.scatter_add_(
                        0, check_classes, (~row_equal).to(at::kLong));
                    auto checked_classes = at::zeros(
                        {counts.numel()},
                        at::TensorOptions()
                            .dtype(at::kBool)
                            .device(device));
                    checked_classes.index_fill_(0, check_classes, true);
                    unresolved &=
                        (~checked_classes | non_duplicates.gt(0));
                }
            }
        }

        if (!unresolved.any().item<bool>()) {
            break;
        }
        auto keep_rows = unresolved.index_select(0, class_ids);
        sub_order = sub_order.index_select(0, SelectRows(keep_rows));
        auto active_classes = SelectRows(unresolved);
        auto class_first = at::cumsum(counts, 0) - counts;
        block_starts = destinations.index_select(
            0, class_first.index_select(0, active_classes));
        block_lengths = counts.index_select(0, active_classes);
    }

    auto ordered_groups = groups.index_select(0, order);
    auto boundary = at::ones(
        {row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    if (row_count > 1) {
        boundary.narrow(0, 1, row_count - 1)
            .copy_(ordered_groups.narrow(0, 1, row_count - 1)
                       .ne(ordered_groups.narrow(0, 0, row_count - 1)));
    }
    auto dense_sequence = at::cumsum(boundary.to(at::kLong), 0) - 1;
    groups.index_copy_(0, order, dense_sequence);
    return {groups, order.index_select(0, SelectRows(boundary))};
}

struct ResidentMixedTuple {
    std::vector<at::Tensor> values;
    std::vector<at::Tensor> validity;
    std::vector<ResidentStringBuffer> strings;

    int64_t RowCount() const {
        return validity.empty() ? 0 : validity.front().numel();
    }
};

ResidentMixedTuple GatherMixedTuple(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &source, const at::Tensor &rows) {
    ResidentMixedTuple result;
    result.values.reserve(state->scalar_types.size());
    result.validity.reserve(state->scalar_types.size());
    result.strings.reserve(state->scalar_types.size());
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        result.validity.push_back(
            source.validity[component].index_select(0, rows));
        if (IsStringScalarType(state->scalar_types[component])) {
            result.values.push_back(at::Tensor());
            result.strings.push_back(GatherStrings(
                source.strings[component].offsets,
                source.strings[component].bytes, rows));
        } else {
            result.values.push_back(
                source.values[component].index_select(0, rows));
            result.strings.push_back(ResidentStringBuffer {});
        }
    }
    return result;
}

ResidentMixedTuple ConcatenateMixedTuples(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &left,
    const ResidentMixedTuple &right) {
    ResidentMixedTuple result;
    result.values.reserve(state->scalar_types.size());
    result.validity.reserve(state->scalar_types.size());
    result.strings.reserve(state->scalar_types.size());
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        result.validity.push_back(at::cat(
            {left.validity[component], right.validity[component]}, 0));
        if (IsStringScalarType(state->scalar_types[component])) {
            result.values.push_back(at::Tensor());
            result.strings.push_back(ConcatenateStrings(
                left.strings[component], right.strings[component]));
        } else {
            result.values.push_back(at::cat(
                {left.values[component], right.values[component]}, 0));
            result.strings.push_back(ResidentStringBuffer {});
        }
    }
    return result;
}

struct TupleEncodeResult {
    at::Tensor codes;
    at::Tensor representatives;
};

// Exact translation of old TQEX multi-column Group_By: stable-sort tuple
// components from last to first, then form exact adjacent boundaries and the
// inverse. NULL is a separate canonical symbol ordered before valid values.
// There is no mixed-radix packing and therefore no overflow identity.
TupleEncodeResult ExactTupleEncode(const ResidentTuple &tuple,
                                   const at::Device &device) {
    const auto row_count = tuple.RowCount();
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return {at::empty({0}, long_options), at::empty({0}, long_options)};
    }
    auto order = at::arange(row_count, long_options);
    for (int64_t component = static_cast<int64_t>(tuple.values.size()) - 1;
         component >= 0; --component) {
        auto permutation = at::argsort(
            tuple.values[static_cast<size_t>(component)].index_select(0, order),
            true, -1, false);
        order = order.index_select(0, permutation);
        permutation = at::argsort(
            tuple.validity[static_cast<size_t>(component)]
                .index_select(0, order)
                .to(at::kLong),
            true, -1, false);
        order = order.index_select(0, permutation);
    }

    auto boundary = at::ones(
        {row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    if (row_count > 1) {
        auto changed = at::zeros(
            {row_count - 1},
            at::TensorOptions().dtype(at::kBool).device(device));
        for (size_t component = 0; component < tuple.values.size(); ++component) {
            auto ordered_values = tuple.values[component].index_select(0, order);
            auto ordered_validity = tuple.validity[component].index_select(0, order);
            changed |= ordered_validity.narrow(0, 1, row_count - 1)
                           .ne(ordered_validity.narrow(0, 0, row_count - 1));
            changed |= ordered_values.narrow(0, 1, row_count - 1)
                           .ne(ordered_values.narrow(0, 0, row_count - 1));
        }
        boundary.narrow(0, 1, row_count - 1).copy_(changed);
    }
    auto sorted_codes = at::cumsum(boundary.to(at::kLong), 0) - 1;
    auto inverse = at::empty({row_count}, long_options);
    inverse.index_copy_(0, order, sorted_codes);
    return {inverse, order.index_select(0, SelectRows(boundary))};
}

ResidentTuple BuildSortableTuple(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &tuple) {
    ResidentTuple sortable;
    sortable.values.reserve(state->scalar_types.size());
    sortable.validity = tuple.validity;
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        if (IsStringScalarType(state->scalar_types[component])) {
            auto encoded = ExactLexEncode(tuple.strings[component]);
            sortable.values.push_back(at::where(
                tuple.validity[component], encoded.codes,
                at::zeros_like(encoded.codes)));
        } else {
            sortable.values.push_back(tuple.values[component]);
        }
    }
    return sortable;
}

TupleEncodeResult ExactMixedTupleEncode(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &tuple) {
    return ExactTupleEncode(BuildSortableTuple(state, tuple), state->device);
}

at::Tensor ApplyFingerprintMask(const at::Tensor &fingerprint, int32_t bits) {
    if (bits == 64) {
        return fingerprint;
    }
    if (bits == 0) {
        return at::zeros_like(fingerprint);
    }
    const auto mask = static_cast<int64_t>((uint64_t {1} << bits) - 1);
    return fingerprint.bitwise_and(mask);
}

struct TupleFingerprints {
    at::Tensor primary;
    at::Tensor secondary;
};

TupleFingerprints BuildStringFingerprints(
    const ResidentStringBuffer &strings) {
    const auto row_count = strings.RowCount();
    const auto device = strings.offsets.device();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    auto starts = strings.offsets.narrow(0, 0, row_count);
    auto lengths = strings.offsets.narrow(0, 1, row_count) - starts;
    if (row_count == 0) {
        return {at::empty({0}, long_options), at::empty({0}, long_options)};
    }
    auto primary = lengths * kFingerprintBase1;
    auto secondary = lengths * kFingerprintBase2;
    auto last_bases = (lengths - kStringRadixBytes).clamp_min(0);
    constexpr int64_t kFingerprintSamples = 9;
    for (int64_t sample = 0; sample < kFingerprintSamples; ++sample) {
        auto bases = at::floor_divide(
            last_bases * sample, kFingerprintSamples - 1);
        auto word = BuildRadixWordsAtOffsets(
            starts, lengths, strings.bytes, bases);
        primary = primary * kFingerprintBase1 + word;
        secondary = secondary * kFingerprintBase2 +
                    word * (sample + 1);
    }
    return {primary.contiguous(), secondary.contiguous()};
}

// Fingerprints are indexing metadata, never tuple identity. Values are already
// canonical zero for NULL, while the validity contribution keeps distinct NULL
// patterns apart in the normal fast path. Exact comparison remains mandatory.
TupleFingerprints BuildTupleFingerprints(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &tuple) {
    const auto row_count = tuple.RowCount();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto primary = at::full({row_count}, 1469598103934665603LL, long_options);
    auto secondary = at::full({row_count}, 1099511628211LL, long_options);
    for (size_t component = 0; component < tuple.values.size(); ++component) {
        auto validity = tuple.validity[component].to(at::kLong);
        const auto ordinal = static_cast<int64_t>(component + 1);
        at::Tensor primary_value;
        at::Tensor secondary_value;
        if (IsStringScalarType(state->scalar_types[component])) {
            auto string_fingerprints =
                BuildStringFingerprints(tuple.strings[component]);
            primary_value = at::where(
                tuple.validity[component], string_fingerprints.primary,
                at::zeros_like(string_fingerprints.primary));
            secondary_value = at::where(
                tuple.validity[component], string_fingerprints.secondary,
                at::zeros_like(string_fingerprints.secondary));
        } else {
            primary_value = tuple.values[component];
            secondary_value = tuple.values[component];
        }
        primary = primary * kFingerprintBase1 + primary_value +
                  validity * kFingerprintValidity1 + ordinal * 17;
        secondary = secondary * kFingerprintBase2 +
                    secondary_value * (ordinal * 2 + 1) +
                    validity * kFingerprintValidity2 + ordinal * 97;
    }
    return {
        ApplyFingerprintMask(primary, state->fingerprint_bits).contiguous(),
        ApplyFingerprintMask(secondary, state->fingerprint_bits).contiguous(),
    };
}

ResidentMixedTuple LoadSelectedMixedTuple(
    const tqex_composite_group_key_state *state,
    const tqex_batch_state *batch, const int32_t *key_slots,
    const at::Tensor &selected_rows) {
    ResidentMixedTuple result;
    result.values.reserve(state->scalar_types.size());
    result.validity.reserve(state->scalar_types.size());
    result.strings.reserve(state->scalar_types.size());
    for (size_t component = 0; component < state->scalar_types.size(); ++component) {
        const auto slot = key_slots[component];
        if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
            throw std::out_of_range("composite group key slot is out of range");
        }
        const auto &column = batch->columns[static_cast<size_t>(slot)];
        at::Tensor validity;
        if (column.validity.defined()) {
            if (column.validity.device() != state->device ||
                column.validity.scalar_type() != at::kBool ||
                column.validity.numel() != batch->row_count) {
                throw std::invalid_argument(
                    "resident composite component validity is invalid");
            }
            validity = column.validity.to(at::kBool).index_select(0, selected_rows);
        } else {
            validity = at::ones(
                {selected_rows.numel()},
                at::TensorOptions().dtype(at::kBool).device(state->device));
        }
        if (IsStringScalarType(state->scalar_types[component])) {
            ValidateResidentStringColumn(
                column, state->device, batch->row_count);
            result.values.push_back(at::Tensor());
            result.strings.push_back(GatherStrings(
                column.offsets, column.bytes, selected_rows, validity));
        } else {
            if (column.scalar_type != state->scalar_types[component] ||
                !column.values.defined() ||
                column.values.device() != state->device ||
                column.values.numel() != batch->row_count) {
                throw std::invalid_argument(
                    "resident composite numeric component type, device, or row count differs from state");
            }
            auto values =
                column.values.to(at::kLong).index_select(0, selected_rows);
            result.values.push_back(
                at::where(validity, values, at::zeros_like(values)));
            result.strings.push_back(ResidentStringBuffer {});
        }
        result.validity.push_back(std::move(validity));
    }
    return result;
}

at::Tensor StableArgsort(const at::Tensor &values, const at::Tensor &order) {
    if (order.numel() <= 1) {
        return order;
    }
    return order.index_select(
        0, at::argsort(values.index_select(0, order), true, -1, false));
}

CompositeLookupRun MakeLookupRun(at::Tensor primary, at::Tensor secondary,
                                 at::Tensor dense_ids) {
    const auto row_count = dense_ids.numel();
    if (primary.numel() != row_count || secondary.numel() != row_count) {
        throw std::invalid_argument(
            "composite lookup run columns have different lengths");
    }
    auto order = at::arange(
        row_count,
        at::TensorOptions().dtype(at::kLong).device(dense_ids.device()));
    order = StableArgsort(secondary, order);
    order = StableArgsort(primary, order);
    return {primary.index_select(0, order), secondary.index_select(0, order),
            dense_ids.index_select(0, order), row_count};
}

CompositeLookupRun MergeLookupRuns(const CompositeLookupRun &left,
                                   const CompositeLookupRun &right) {
    if (left.row_count == 0) {
        return right;
    }
    if (right.row_count == 0) {
        return left;
    }
    return MakeLookupRun(at::cat({left.primary, right.primary}, 0),
                         at::cat({left.secondary, right.secondary}, 0),
                         at::cat({left.dense_ids, right.dense_ids}, 0));
}

void InsertLookupRun(tqex_composite_group_key_state *state,
                     CompositeLookupRun run) {
    if (run.row_count == 0) {
        return;
    }
    auto carry = std::move(run);
    for (size_t level = 0;; ++level) {
        if (level >= state->lookup_levels.size()) {
            state->lookup_levels.push_back(std::move(carry));
            return;
        }
        auto &slot = state->lookup_levels[level];
        if (slot.row_count == 0) {
            slot = std::move(carry);
            return;
        }
        carry = MergeLookupRuns(slot, carry);
        slot = CompositeLookupRun {};
    }
}

at::Tensor ExactStringCandidateMatches(
    const tqex_composite_group_key_state *state, size_t component,
    const ResidentStringBuffer &queries, const at::Tensor &query_ids,
    const at::Tensor &dense_ids) {
    const auto pair_count = query_ids.numel();
    auto matches = at::ones(
        {pair_count},
        at::TensorOptions().dtype(at::kBool).device(state->device));
    if (pair_count == 0) {
        return matches;
    }
    const auto &arena = state->dense_strings[component];
    auto query_starts = queries.offsets.index_select(0, query_ids);
    auto query_lengths =
        queries.offsets.index_select(0, query_ids + 1) - query_starts;
    auto dense_starts = arena.offsets.index_select(0, dense_ids);
    auto dense_lengths =
        arena.offsets.index_select(0, dense_ids + 1) - dense_starts;
    matches &= query_lengths.eq(dense_lengths);
    const auto max_length = query_lengths.numel() == 0
                                ? 0
                                : query_lengths.max().item<int64_t>();
    for (int64_t base = 0; base < max_length;
         base += kStringRadixBytes) {
        auto active = SelectRows(matches & query_lengths.gt(base));
        if (active.numel() == 0) {
            break;
        }
        auto equal = BuildRadixWords(
                         query_starts.index_select(0, active),
                         query_lengths.index_select(0, active),
                         queries.bytes, base)
                         .eq(BuildRadixWords(
                             dense_starts.index_select(0, active),
                             dense_lengths.index_select(0, active),
                             arena.bytes, base));
        matches.index_copy_(0, active, equal);
    }
    return matches;
}

at::Tensor ExactCandidateMatches(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries, const at::Tensor &query_ids,
    const at::Tensor &dense_ids) {
    const auto pair_count = query_ids.numel();
    if (dense_ids.numel() != pair_count) {
        throw std::invalid_argument(
            "composite exact-match candidate columns have different lengths");
    }
    auto matches = at::ones(
        {pair_count},
        at::TensorOptions().dtype(at::kBool).device(state->device));
    for (size_t component = 0; component < queries.values.size(); ++component) {
        auto query_validity =
            queries.validity[component].index_select(0, query_ids);
        auto dense_validity =
            state->dense_validity[component].index_select(0, dense_ids);
        matches &= query_validity.eq(dense_validity);
        if (IsStringScalarType(state->scalar_types[component])) {
            matches &= ExactStringCandidateMatches(
                state, component, queries.strings[component], query_ids,
                dense_ids);
        } else {
            matches &= queries.values[component]
                           .index_select(0, query_ids)
                           .eq(state->dense_values[component].index_select(
                               0, dense_ids));
        }
    }
    return matches;
}

at::Tensor SecondaryBoundWithinPrimaryRange(
    const CompositeLookupRun &run, const at::Tensor &query_secondary,
    const at::Tensor &primary_lower, const at::Tensor &primary_upper,
    bool upper_bound) {
    auto lower = primary_lower.clone();
    auto upper = primary_upper.clone();
    int64_t iterations = 0;
    for (auto width = run.row_count; width > 0; width /= 2) {
        ++iterations;
    }
    for (int64_t iteration = 0; iteration < iterations; ++iteration) {
        auto active = lower.lt(upper);
        auto middle = at::floor_divide(lower + upper, 2);
        auto safe_middle = middle.clamp_max(run.row_count - 1);
        auto middle_values = run.secondary.index_select(0, safe_middle);
        auto advance = upper_bound ? middle_values.le(query_secondary)
                                   : middle_values.lt(query_secondary);
        advance &= active;
        lower = at::where(advance, middle + 1, lower);
        upper = at::where(active & ~advance, middle, upper);
    }
    return lower;
}

void ApplyExactCandidatePairs(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries, const at::Tensor &query_ids,
    const at::Tensor &candidate_dense_ids,
    at::Tensor *matched_dense_ids) {
    auto exact_pairs = SelectRows(ExactCandidateMatches(
        state, queries, query_ids, candidate_dense_ids));
    if (exact_pairs.numel() == 0) {
        return;
    }
    auto exact_query_ids = query_ids.index_select(0, exact_pairs);
    auto exact_query_unique =
        at::_unique2(exact_query_ids, true, false, true);
    if (std::get<2>(exact_query_unique).gt(1).any().item<bool>()) {
        throw std::runtime_error(
            "composite fingerprint run contains duplicate exact keys");
    }
    matched_dense_ids->index_copy_(
        0, exact_query_ids,
        candidate_dense_ids.index_select(0, exact_pairs));
}

// Pathological dual-fingerprint collisions fall back to one exact resident
// tuple sort/merge for the run. This preserves the old TQEX exact tuple
// semantics while keeping work O((R+Q) log(R+Q)), rather than scanning R for
// every query. It is never used on the normal bounded-candidate path.
void ExactLookupRunFallback(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries, const CompositeLookupRun &run,
    const at::Tensor &unresolved,
    at::Tensor *matched_dense_ids) {
    ResidentMixedTuple run_categories;
    run_categories.values.reserve(state->scalar_types.size());
    run_categories.validity.reserve(state->scalar_types.size());
    run_categories.strings.reserve(state->scalar_types.size());
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        run_categories.validity.push_back(
            state->dense_validity[component].index_select(
                0, run.dense_ids));
        if (IsStringScalarType(state->scalar_types[component])) {
            const auto &arena = state->dense_strings[component];
            run_categories.values.push_back(at::Tensor());
            run_categories.strings.push_back(GatherStrings(
                arena.offsets, arena.bytes, run.dense_ids));
        } else {
            run_categories.values.push_back(
                state->dense_values[component].index_select(
                    0, run.dense_ids));
            run_categories.strings.push_back(ResidentStringBuffer {});
        }
    }
    auto query_categories =
        GatherMixedTuple(state, queries, unresolved);
    auto merged = ConcatenateMixedTuples(
        state, run_categories, query_categories);
    auto encoded = ExactMixedTupleEncode(state, merged);
    const auto group_count = encoded.representatives.numel();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto run_codes = encoded.codes.narrow(0, 0, run.row_count);
    auto run_code_unique = at::_unique2(run_codes, true, false, true);
    if (std::get<2>(run_code_unique).gt(1).any().item<bool>()) {
        throw std::runtime_error(
            "composite lookup run contains duplicate exact keys");
    }
    auto code_to_dense = at::full({group_count}, -1, long_options);
    code_to_dense.index_copy_(0, run_codes, run.dense_ids);
    auto query_dense_ids = code_to_dense.index_select(
        0, encoded.codes.narrow(0, run.row_count, unresolved.numel()));
    auto found = SelectRows(query_dense_ids.ge(0));
    if (found.numel() > 0) {
        matched_dense_ids->index_copy_(
            0, unresolved.index_select(0, found),
            query_dense_ids.index_select(0, found));
    }
}

bool RequiresExactRunFallback(const at::Tensor &counts,
                              int64_t query_count) {
    if (query_count == 0) {
        return false;
    }
    const auto maximum = counts.max().item<int64_t>();
    const auto total = counts.sum().item<int64_t>();
    if (maximum > kMaxCandidatePairs) {
        return true;
    }
    if (total <= kMaxCandidatePairs) {
        return false;
    }
    if (query_count >
        std::numeric_limits<int64_t>::max() /
            kMaxAverageCandidatePairs) {
        return true;
    }
    return total > query_count * kMaxAverageCandidatePairs;
}

void ResolveBoundedCandidatePairs(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries, const CompositeLookupRun &run,
    const at::Tensor &unresolved, const at::Tensor &pair_lower,
    const at::Tensor &counts, at::Tensor *matched_dense_ids) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    for (int64_t query_start = 0; query_start < unresolved.numel();) {
        auto query_chunk = std::min<int64_t>(
            kCandidateQueryChunk, unresolved.numel() - query_start);
        auto candidate_count = counts.narrow(0, query_start, query_chunk)
                                   .sum()
                                   .item<int64_t>();
        while (candidate_count > kMaxCandidatePairs && query_chunk > 1) {
            query_chunk = (query_chunk + 1) / 2;
            candidate_count = counts.narrow(0, query_start, query_chunk)
                                  .sum()
                                  .item<int64_t>();
        }
        if (candidate_count > kMaxCandidatePairs) {
            throw std::runtime_error(
                "composite bounded candidate invariant was violated");
        }
        if (candidate_count > 0) {
            auto chunk_counts =
                counts.narrow(0, query_start, query_chunk);
            auto chunk_lower =
                pair_lower.narrow(0, query_start, query_chunk);
            auto chunk_queries =
                unresolved.narrow(0, query_start, query_chunk);
            auto chunk_positions = at::arange(query_chunk, long_options);
            auto repeated_positions =
                at::repeat_interleave(chunk_positions, chunk_counts);
            auto repeated_prefix = at::repeat_interleave(
                at::cumsum(chunk_counts, 0) - chunk_counts,
                chunk_counts);
            auto within_range =
                at::arange(candidate_count, long_options) - repeated_prefix;
            auto run_positions =
                chunk_lower.index_select(0, repeated_positions) + within_range;
            auto query_ids =
                chunk_queries.index_select(0, repeated_positions);
            auto candidate_dense_ids =
                run.dense_ids.index_select(0, run_positions);
            ApplyExactCandidatePairs(
                state, queries, query_ids, candidate_dense_ids,
                matched_dense_ids);
        }
        query_start += query_chunk;
    }
}

at::Tensor LookupExistingDenseIds(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries,
    const TupleFingerprints &fingerprints) {
    const auto query_count = queries.RowCount();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto matched_dense_ids = at::full({query_count}, -1, long_options);
    for (const auto &run : state->lookup_levels) {
        if (run.row_count == 0) {
            continue;
        }
        auto unresolved = SelectRows(matched_dense_ids.lt(0));
        if (unresolved.numel() == 0) {
            break;
        }
        auto query_primary =
            fingerprints.primary.index_select(0, unresolved);
        auto primary_lower = at::searchsorted(run.primary, query_primary);
        auto primary_upper =
            at::searchsorted(run.primary, query_primary, false, true);
        auto query_secondary =
            fingerprints.secondary.index_select(0, unresolved);
        auto pair_lower = SecondaryBoundWithinPrimaryRange(
            run, query_secondary, primary_lower, primary_upper, false);
        auto pair_upper = SecondaryBoundWithinPrimaryRange(
            run, query_secondary, primary_lower, primary_upper, true);
        auto counts = pair_upper - pair_lower;
        if (RequiresExactRunFallback(counts, unresolved.numel())) {
            ExactLookupRunFallback(
                state, queries, run, unresolved, &matched_dense_ids);
            continue;
        }
        ResolveBoundedCandidatePairs(
            state, queries, run, unresolved, pair_lower, counts,
            &matched_dense_ids);
    }
    return matched_dense_ids;
}

int64_t GeometricCapacity(int64_t current, int64_t required) {
    auto capacity = std::max<int64_t>(current, 16);
    while (capacity < required) {
        if (capacity > std::numeric_limits<int64_t>::max() / 2) {
            throw std::overflow_error(
                "composite category arena capacity exceeds signed 64-bit range");
        }
        capacity *= 2;
    }
    return capacity;
}

void EnsureDenseCapacity(tqex_composite_group_key_state *state,
                         int64_t required_count) {
    const auto current_capacity = state->dense_capacity;
    if (current_capacity >= required_count) {
        return;
    }
    const auto new_capacity =
        GeometricCapacity(current_capacity, required_count);
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    for (size_t component = 0; component < state->dense_values.size(); ++component) {
        auto grown_validity = at::empty({new_capacity}, bool_options);
        if (state->dense_count > 0) {
            grown_validity.narrow(0, 0, state->dense_count)
                .copy_(state->dense_validity[component].narrow(
                    0, 0, state->dense_count));
        }
        if (!IsStringScalarType(state->scalar_types[component])) {
            auto grown_values = at::empty({new_capacity}, long_options);
            if (state->dense_count > 0) {
                grown_values.narrow(0, 0, state->dense_count)
                    .copy_(state->dense_values[component].narrow(
                        0, 0, state->dense_count));
            }
            state->dense_values[component] = std::move(grown_values);
        }
        state->dense_validity[component] = std::move(grown_validity);
    }
    state->dense_capacity = new_capacity;
}

void EnsureDenseStringCapacity(tqex_composite_group_key_state *state,
                               size_t component,
                               int64_t required_groups,
                               int64_t required_bytes) {
    auto &arena = state->dense_strings[component];
    if (required_groups == std::numeric_limits<int64_t>::max()) {
        throw std::overflow_error(
            "composite string offset count exceeds signed 64-bit range");
    }
    const auto required_offsets = required_groups + 1;
    if (arena.offsets.numel() < required_offsets) {
        const auto capacity =
            GeometricCapacity(arena.offsets.numel(), required_offsets);
        auto grown = at::empty(
            {capacity},
            at::TensorOptions().dtype(at::kLong).device(state->device));
        grown.narrow(0, 0, state->dense_count + 1)
            .copy_(arena.offsets.narrow(0, 0, state->dense_count + 1));
        arena.offsets = std::move(grown);
    }
    if (arena.bytes.numel() < required_bytes) {
        const auto capacity =
            GeometricCapacity(arena.bytes.numel(), required_bytes);
        auto grown = at::empty(
            {capacity},
            at::TensorOptions().dtype(at::kByte).device(state->device));
        if (arena.byte_size > 0) {
            grown.narrow(0, 0, arena.byte_size)
                .copy_(arena.bytes.narrow(0, 0, arena.byte_size));
        }
        arena.bytes = std::move(grown);
    }
}

void AppendDenseStringComponent(
    tqex_composite_group_key_state *state, size_t component,
    const ResidentStringBuffer &strings, const at::Tensor &validity,
    int64_t append_count, int64_t required_count) {
    auto rows = at::arange(
        append_count,
        at::TensorOptions().dtype(at::kLong).device(state->device));
    auto canonical = GatherStrings(
        strings.offsets, strings.bytes, rows, validity);
    const auto append_bytes = canonical.bytes.numel();
    auto &arena = state->dense_strings[component];
    if (append_bytes >
        std::numeric_limits<int64_t>::max() - arena.byte_size) {
        throw std::overflow_error(
            "composite string arena exceeds signed 64-bit range");
    }
    const auto required_bytes = arena.byte_size + append_bytes;
    EnsureDenseStringCapacity(
        state, component, required_count, required_bytes);
    arena.offsets.narrow(0, state->dense_count + 1, append_count)
        .copy_(canonical.offsets.narrow(0, 1, append_count) +
               arena.byte_size);
    if (append_bytes > 0) {
        arena.bytes.narrow(0, arena.byte_size, append_bytes)
            .copy_(canonical.bytes);
    }
    arena.byte_size = required_bytes;
}

void AppendDenseCategories(tqex_composite_group_key_state *state,
                           const ResidentMixedTuple &categories) {
    const auto append_count = categories.RowCount();
    if (append_count == 0) {
        return;
    }
    if (append_count >
        std::numeric_limits<int64_t>::max() - state->dense_count) {
        throw std::overflow_error(
            "composite category count exceeds signed 64-bit range");
    }
    const auto required_count = state->dense_count + append_count;
    EnsureDenseCapacity(state, required_count);
    for (size_t component = 0; component < state->dense_values.size(); ++component) {
        if (IsStringScalarType(state->scalar_types[component])) {
            AppendDenseStringComponent(
                state, component, categories.strings[component],
                categories.validity[component], append_count,
                required_count);
        } else {
            state->dense_values[component]
                .narrow(0, state->dense_count, append_count)
                .copy_(categories.values[component]);
        }
        state->dense_validity[component]
            .narrow(0, state->dense_count, append_count)
            .copy_(categories.validity[component]);
    }
    state->dense_count = required_count;
}

int64_t ActiveGroupCount(const tqex_composite_group_key_state *state) {
    return state->dense_count;
}

at::Tensor EncodeResidentTuple(tqex_composite_group_key_state *state,
                               const tqex_batch_state *batch,
                               const int32_t *key_slots) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto output = at::zeros({batch->row_count}, long_options);
    auto selected_rows = SelectRows(batch->selection);
    if (selected_rows.numel() == 0) {
        return output;
    }

    auto local =
        LoadSelectedMixedTuple(state, batch, key_slots, selected_rows);
    auto local_encoded = ExactMixedTupleEncode(state, local);
    auto local_categories = GatherMixedTuple(
        state, local, local_encoded.representatives);
    auto fingerprints = BuildTupleFingerprints(state, local_categories);
    auto dense_ids_by_local_category =
        LookupExistingDenseIds(state, local_categories, fingerprints);

    const auto local_category_count = local_categories.RowCount();
    auto first_positions = at::full(
        {local_category_count}, std::numeric_limits<int64_t>::max(),
        long_options);
    first_positions.scatter_reduce_(
        0, local_encoded.codes,
        at::arange(selected_rows.numel(), long_options), "amin", false);
    auto new_local_categories =
        SelectRows(dense_ids_by_local_category.lt(0));
    if (new_local_categories.numel() > 0) {
        auto discovery_order = at::argsort(
            first_positions.index_select(0, new_local_categories),
            true, -1, false);
        auto ordered_new_categories =
            new_local_categories.index_select(0, discovery_order);
        auto ordered_dense_ids =
            at::arange(ordered_new_categories.numel(), long_options) +
            ActiveGroupCount(state);
        dense_ids_by_local_category.index_copy_(
            0, ordered_new_categories, ordered_dense_ids);

        AppendDenseCategories(
            state, GatherMixedTuple(
                state, local_categories, ordered_new_categories));
        InsertLookupRun(
            state,
            MakeLookupRun(
                fingerprints.primary.index_select(0, ordered_new_categories),
                fingerprints.secondary.index_select(0, ordered_new_categories),
                ordered_dense_ids));
    }

    output.index_copy_(
        0, selected_rows,
        dense_ids_by_local_category.index_select(0, local_encoded.codes));
    return output;
}

} // namespace

extern "C" uint32_t tqex_composite_group_key_c_api_version(void) {
    return TQEX_COMPOSITE_GROUP_KEY_C_API_VERSION;
}

extern "C" int32_t tqex_composite_group_key_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        auto device = ResolveDevice(device_index);
        if (!device.is_cpu()) {
            auto probe = at::empty(
                {0}, at::TensorOptions().dtype(at::kByte).device(device));
            (void)probe;
        }
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite group key backend error");
        return 0;
    }
}

extern "C" int32_t tqex_composite_group_key_state_create(
    const int32_t *scalar_types, int32_t key_count, int32_t device_index,
    tqex_composite_group_key_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state || !scalar_types) {
            throw std::invalid_argument(
                "composite scalar types and state output must not be null");
        }
        if (key_count < 1 ||
            key_count > static_cast<int32_t>(TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS)) {
            throw std::invalid_argument(
                "composite key count must be between one and eight");
        }
        std::vector<int32_t> types;
        types.reserve(static_cast<size_t>(key_count));
        for (int32_t component = 0; component < key_count; ++component) {
            if (!IsSupportedScalarType(scalar_types[component])) {
                throw std::invalid_argument(
                    "unsupported composite group key scalar type");
            }
            types.push_back(scalar_types[component]);
        }
        EnsureCpuThreadCap();
        auto device = ResolveDevice(device_index);
        if (!device.is_cpu()) {
            auto probe = at::empty(
                {0}, at::TensorOptions().dtype(at::kByte).device(device));
            (void)probe;
        }
        auto created = std::make_unique<tqex_composite_group_key_state>(
            device, std::move(types));
        created->fingerprint_bits = ConfiguredFingerprintBits();
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite group key creation error");
        return 1;
    }
}

extern "C" int32_t tqex_composite_group_key_state_encode_batch(
    tqex_composite_group_key_state *state, tqex_batch_state *batch,
    const int32_t *key_slots, int32_t key_count, int32_t *output_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        if (!state || !batch || !key_slots || !output_slot) {
            throw std::invalid_argument(
                "composite state, batch, key slots, and output slot must not be null");
        }
        if (key_count != static_cast<int32_t>(state->scalar_types.size())) {
            throw std::invalid_argument(
                "composite encode key count differs from state");
        }
        EnsureCpuThreadCap();
        if (batch->device != state->device || batch->row_count < 0 ||
            !batch->selection.defined() ||
            batch->selection.device() != state->device ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument(
                "resident batch device, row count, or selection is invalid");
        }
        auto encoded = EncodeResidentTuple(state, batch, key_slots);
        AppendResidentInt64Column(batch, std::move(encoded),
                                  batch->selection.clone(), output_slot,
                                  state->device);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite group key encoding error");
        return 1;
    }
}

extern "C" int64_t tqex_composite_group_key_active_group_count(
    const tqex_composite_group_key_state *state) {
    return state ? ActiveGroupCount(state) : 0;
}

extern "C" int32_t tqex_composite_group_key_state_export_dense_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    int64_t start_index, int64_t *values_out, uint8_t *validity_out,
    int64_t capacity, int64_t *written, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    try {
        if (!state || !written) {
            throw std::invalid_argument(
                "composite state and written output must not be null");
        }
        if (component_index < 0 ||
            static_cast<size_t>(component_index) >= state->dense_values.size()) {
            throw std::out_of_range(
                "composite export component is out of range");
        }
        if (IsStringScalarType(
                state->scalar_types[static_cast<size_t>(component_index)])) {
            throw std::invalid_argument(
                "numeric composite export does not accept VARCHAR components");
        }
        if (start_index < 0 || capacity < 0) {
            throw std::invalid_argument(
                "composite export start and capacity must be non-negative");
        }
        const auto group_count = ActiveGroupCount(state);
        if (start_index > group_count) {
            throw std::out_of_range(
                "composite export start is past the dense key range");
        }
        const auto write_count =
            std::min<int64_t>(group_count - start_index, capacity);
        if (write_count == 0) {
            return 0;
        }
        if (!values_out || !validity_out) {
            throw std::invalid_argument(
                "composite export buffers must not be null");
        }

        // Key payload transfer is confined to this explicit final-export API.
        auto host_values = state->dense_values[static_cast<size_t>(component_index)]
                               .narrow(0, start_index, write_count)
                               .to(at::kCPU)
                               .contiguous();
        auto host_validity = state->dense_validity[static_cast<size_t>(component_index)]
                                 .narrow(0, start_index, write_count)
                                 .to(at::kByte)
                                 .to(at::kCPU)
                                 .contiguous();
        std::memcpy(values_out, host_values.data_ptr<int64_t>(),
                    static_cast<size_t>(write_count) * sizeof(int64_t));
        std::memcpy(validity_out, host_validity.data_ptr<uint8_t>(),
                    static_cast<size_t>(write_count) * sizeof(uint8_t));
        *written = write_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite group key export error");
        return 1;
    }
}

extern "C" int32_t
tqex_composite_group_key_state_export_dense_string_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    int64_t start_index, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out,
    int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *offsets_written,
    int64_t *bytes_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (offsets_written) {
        *offsets_written = 0;
    }
    if (bytes_written) {
        *bytes_written = 0;
    }
    try {
        if (!state || !offsets_written || !bytes_written) {
            throw std::invalid_argument(
                "composite string state and output counters must not be null");
        }
        if (component_index < 0 ||
            static_cast<size_t>(component_index) >=
                state->dense_strings.size()) {
            throw std::out_of_range(
                "composite string export component is out of range");
        }
        const auto component = static_cast<size_t>(component_index);
        if (!IsStringScalarType(state->scalar_types[component])) {
            throw std::invalid_argument(
                "string composite export requires a VARCHAR component");
        }
        if (start_index < 0 || offsets_out_capacity < 0 ||
            bytes_out_capacity < 0 || validity_out_capacity < 0) {
            throw std::invalid_argument(
                "composite string export start and capacities must be non-negative");
        }
        const auto group_count = ActiveGroupCount(state);
        if (start_index > group_count) {
            throw std::out_of_range(
                "composite string export start is past the dense key range");
        }
        if (start_index == group_count) {
            return 0;
        }
        if (offsets_out_capacity < 2 || validity_out_capacity < 1) {
            throw std::invalid_argument(
                "composite string export requires offset and validity capacity");
        }
        if (!offsets_out || !validity_out ||
            (bytes_out_capacity > 0 && !bytes_out)) {
            throw std::invalid_argument(
                "composite string export buffers must not be null");
        }

        const auto candidate_count = std::min<int64_t>(
            group_count - start_index,
            std::min<int64_t>(offsets_out_capacity - 1,
                              validity_out_capacity));
        const auto &arena = state->dense_strings[component];
        auto host_offsets = arena.offsets
                                .narrow(0, start_index,
                                        candidate_count + 1)
                                .to(at::kCPU)
                                .contiguous();
        const auto *offset_data = host_offsets.data_ptr<int64_t>();
        const auto byte_start = offset_data[0];
        int64_t write_count = 0;
        while (write_count < candidate_count &&
               offset_data[write_count + 1] - byte_start <=
                   bytes_out_capacity) {
            ++write_count;
        }
        offsets_out[0] = 0;
        for (int64_t index = 0; index < write_count; ++index) {
            offsets_out[index + 1] =
                offset_data[index + 1] - byte_start;
        }
        const auto write_bytes = offsets_out[write_count];
        if (write_bytes > 0) {
            auto host_bytes = arena.bytes
                                  .narrow(0, byte_start, write_bytes)
                                  .to(at::kCPU)
                                  .contiguous();
            std::memcpy(bytes_out, host_bytes.data_ptr<uint8_t>(),
                        static_cast<size_t>(write_bytes));
        }
        if (write_count > 0) {
            auto host_validity = state->dense_validity[component]
                                     .narrow(0, start_index, write_count)
                                     .to(at::kByte)
                                     .to(at::kCPU)
                                     .contiguous();
            std::memcpy(validity_out,
                        host_validity.data_ptr<uint8_t>(),
                        static_cast<size_t>(write_count));
        }
        *offsets_written = write_count + 1;
        *bytes_written = write_bytes;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite string export error");
        return 1;
    }
}

extern "C" void tqex_composite_group_key_state_destroy(
    tqex_composite_group_key_state *state) {
    delete state;
}
