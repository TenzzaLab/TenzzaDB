// SPDX-License-Identifier: Apache-2.0
#include "tqex_string_tcr_internal.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tqex::string_tcr {
namespace {

constexpr int64_t kRadix = 257;
constexpr int64_t kRadixBytes = 7;
constexpr int64_t kRadixMatrixElementCap = 512LL << 10;
constexpr int64_t kGatherOutputByteChunk = 1LL << 20;
constexpr int64_t kExactCompareByteChunk = 64;
constexpr int64_t kExactCompareElementCap = 1LL << 20;
constexpr int64_t kExactDuplicateWorkLimit = 300000000LL;

at::Tensor SelectRows(const at::Tensor &mask) {
    if (mask.numel() == 0) {
        return at::empty(
            {0}, at::TensorOptions().dtype(at::kLong).device(mask.device()));
    }
    return mask.nonzero().reshape({-1}).to(at::kLong);
}

at::Tensor RadixWeights(const at::Device &device) {
    // 257^7 - 1 is below INT64_MAX, so the weighted reduction is exact.
    return at::tensor(
        std::vector<int64_t> {288136807515649LL, 1121154893057LL,
                              4362470401LL, 16974593LL, 66049LL,
                              257LL, 1LL},
        at::TensorOptions().dtype(at::kLong).device(device));
}

at::Tensor BuildRadixWords(
    const at::Tensor &starts, const at::Tensor &lengths,
    const at::Tensor &bytes, int64_t base,
    const at::Tensor &radix_weights) {
    const auto row_count = starts.numel();
    const auto device = starts.device();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return at::empty({0}, long_options);
    }
    auto result = at::empty({row_count}, long_options);
    const auto row_chunk = std::max<int64_t>(
        1, kRadixMatrixElementCap / kRadixBytes);
    auto byte_offsets = at::arange(kRadixBytes, long_options)
                            .reshape({1, kRadixBytes});
    auto safe_bytes = bytes.numel() == 0
                          ? at::zeros(
                                {1}, at::TensorOptions().dtype(at::kByte).device(device))
                          : bytes;
    for (int64_t row_base = 0; row_base < row_count;
         row_base += row_chunk) {
        const auto rows_in_chunk =
            std::min(row_chunk, row_count - row_base);
        auto chunk_starts = starts.narrow(0, row_base, rows_in_chunk);
        auto chunk_lengths = lengths.narrow(0, row_base, rows_in_chunk);
        auto valid = byte_offsets.lt(
            (chunk_lengths - base).clamp_min(0).reshape({-1, 1}));
        auto positions = chunk_starts.reshape({-1, 1}) + base + byte_offsets;
        positions = at::where(valid, positions, at::zeros_like(positions));
        auto characters =
            safe_bytes.index_select(0, positions.reshape({-1}))
                .reshape({rows_in_chunk, kRadixBytes})
                .to(at::kLong);
        auto digits = at::where(valid, characters + 1,
                                at::zeros_like(characters));
        auto words =
            (digits * radix_weights.reshape({1, kRadixBytes})).sum(1);
        result.narrow(0, row_base, rows_in_chunk).copy_(words);
    }
    return result;
}

at::Tensor RowsEqualRepresentatives(
    const at::Tensor &starts, const at::Tensor &lengths,
    const at::Tensor &bytes, const at::Tensor &rows,
    const at::Tensor &representatives) {
    if (rows.numel() != representatives.numel()) {
        throw std::invalid_argument(
            "exact string comparison row counts differ");
    }
    const auto pair_count = rows.numel();
    const auto device = starts.device();
    if (pair_count == 0) {
        return at::empty(
            {0}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    auto row_starts = starts.index_select(0, rows);
    auto row_lengths = lengths.index_select(0, rows);
    auto representative_starts = starts.index_select(0, representatives);
    auto representative_lengths =
        lengths.index_select(0, representatives);
    auto equal = row_lengths.eq(representative_lengths);
    const auto max_length =
        at::maximum(row_lengths, representative_lengths).max().item<int64_t>();
    const auto row_chunk = std::max<int64_t>(
        1, kExactCompareElementCap / kExactCompareByteChunk);
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    auto safe_bytes = bytes.numel() == 0
                          ? at::zeros(
                                {1}, at::TensorOptions().dtype(at::kByte).device(device))
                          : bytes;
    for (int64_t base = 0; base < max_length;
         base += kExactCompareByteChunk) {
        const auto byte_count =
            std::min(kExactCompareByteChunk, max_length - base);
        auto offsets = at::arange(base, base + byte_count, long_options)
                           .reshape({1, byte_count});
        for (int64_t row_base = 0; row_base < pair_count;
             row_base += row_chunk) {
            const auto rows_in_chunk =
                std::min(row_chunk, pair_count - row_base);
            auto chunk_starts =
                row_starts.narrow(0, row_base, rows_in_chunk);
            auto chunk_lengths =
                row_lengths.narrow(0, row_base, rows_in_chunk);
            auto chunk_representative_starts =
                representative_starts.narrow(0, row_base, rows_in_chunk);
            auto chunk_representative_lengths =
                representative_lengths.narrow(0, row_base, rows_in_chunk);
            auto valid = offsets.lt(chunk_lengths.reshape({-1, 1}));
            auto representative_valid = offsets.lt(
                chunk_representative_lengths.reshape({-1, 1}));
            auto positions =
                (chunk_starts.reshape({-1, 1}) + offsets)
                    .clamp(0, safe_bytes.numel() - 1);
            auto representative_positions =
                (chunk_representative_starts.reshape({-1, 1}) + offsets)
                    .clamp(0, safe_bytes.numel() - 1);
            auto same_bytes =
                safe_bytes.index_select(0, positions.reshape({-1}))
                    .reshape({rows_in_chunk, byte_count})
                    .eq(safe_bytes
                            .index_select(
                                0, representative_positions.reshape({-1}))
                            .reshape({rows_in_chunk, byte_count}));
            auto same_validity = valid.eq(representative_valid);
            auto chunk_equal =
                same_validity
                    .logical_and(valid.logical_not().logical_or(same_bytes))
                    .all(1);
            auto destination = equal.narrow(0, row_base, rows_in_chunk);
            destination.copy_(destination.logical_and(chunk_equal));
        }
    }
    return equal;
}

} // namespace

int64_t SaturatingAdd(int64_t left, int64_t right) {
    if (left < 0 || right < 0) {
        throw std::invalid_argument(
            "logical tensor payload terms must be non-negative");
    }
    if (left > std::numeric_limits<int64_t>::max() - right) {
        return std::numeric_limits<int64_t>::max();
    }
    return left + right;
}

int64_t SaturatingMultiply(int64_t left, int64_t right) {
    if (left < 0 || right < 0) {
        throw std::invalid_argument(
            "logical tensor payload terms must be non-negative");
    }
    if (left == 0 || right == 0) {
        return 0;
    }
    if (left > std::numeric_limits<int64_t>::max() / right) {
        return std::numeric_limits<int64_t>::max();
    }
    return left * right;
}

int64_t TensorPayloadBytes(const at::Tensor &tensor) {
    if (!tensor.defined()) {
        return 0;
    }
    return SaturatingMultiply(
        tensor.numel(), static_cast<int64_t>(tensor.element_size()));
}

int64_t GatherStringsWorkspaceBytes(int64_t output_bytes) {
    if (output_bytes < 0) {
        throw std::invalid_argument(
            "string gather output bytes must be non-negative");
    }
    const auto tile = std::min(output_bytes, kGatherOutputByteChunk);
    // Conservative per-element contract covers destination, owner,
    // source_positions, gathered bytes, index_select/copy temporaries, and
    // allocator-independent logical workspace margin.
    return SaturatingMultiply(tile, 64);
}

int64_t ExactLexWorkspaceBytes(int64_t row_count) {
    if (row_count < 0) {
        throw std::invalid_argument(
            "exact lex row count must be non-negative");
    }
    auto workspace = SaturatingMultiply(
        SaturatingAdd(row_count, 1), 192);
    const auto radix_elements = std::min(
        SaturatingMultiply(row_count, kRadixBytes),
        kRadixMatrixElementCap);
    const auto compare_elements = std::min(
        SaturatingMultiply(row_count, kExactCompareByteChunk),
        kExactCompareElementCap);
    // Radix and exact-compare tiles execute in different phases. Take their
    // maximum rather than summing non-simultaneous workspaces. The 64-byte
    // coefficient covers every named tensor plus logical margin in either tile.
    const auto tile_workspace = std::max(
        SaturatingMultiply(radix_elements, 64),
        SaturatingMultiply(compare_elements, 64));
    workspace = SaturatingAdd(
        workspace, tile_workspace);
    return workspace;
}

void ValidateResidentTcr(const ResidentStringBuffer &strings) {
    if (!strings.offsets.defined() || !strings.bytes.defined() ||
        strings.offsets.scalar_type() != at::kLong ||
        strings.bytes.scalar_type() != at::kByte ||
        strings.offsets.device() != strings.bytes.device() ||
        strings.offsets.dim() != 1 || strings.bytes.dim() != 1 ||
        strings.offsets.numel() < 1) {
        throw std::invalid_argument("resident TCR layout is invalid");
    }
    if (strings.offsets.select(0, 0).item<int64_t>() != 0 ||
        strings.offsets.select(0, strings.offsets.numel() - 1)
                .item<int64_t>() != strings.bytes.numel()) {
        throw std::invalid_argument(
            "resident TCR offsets do not span its byte buffer");
    }
    if (strings.offsets.numel() > 1 &&
        !strings.offsets.narrow(0, 0, strings.offsets.numel() - 1)
             .le(strings.offsets.narrow(0, 1, strings.offsets.numel() - 1))
             .all()
             .item<bool>()) {
        throw std::invalid_argument(
            "resident TCR offsets must be nondecreasing");
    }
}

static ResidentStringBuffer GatherStringsImpl(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows, const at::Tensor &include,
    bool validate_rows, int64_t max_output_bytes) {
    const auto device = source_offsets.device();
    if (source_offsets.scalar_type() != at::kLong ||
        source_bytes.scalar_type() != at::kByte ||
        source_bytes.device() != device || rows.device() != device ||
        rows.scalar_type() != at::kLong || include.device() != device ||
        include.scalar_type() != at::kBool ||
        include.numel() != rows.numel() || max_output_bytes < 0) {
        throw std::invalid_argument("resident string gather arguments are invalid");
    }
    if (rows.numel() == 0) {
        return {
            at::zeros(
                {1}, at::TensorOptions().dtype(at::kLong).device(device)),
            at::empty(
                {0}, at::TensorOptions().dtype(at::kByte).device(device)),
        };
    }
    if (validate_rows && (rows.min().item<int64_t>() < 0 ||
        rows.max().item<int64_t>() >= source_offsets.numel() - 1)) {
        throw std::out_of_range("resident string gather row is out of range");
    }
    auto starts = source_offsets.index_select(0, rows);
    auto ends = source_offsets.index_select(0, rows + 1);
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
    if (byte_count < 0 || byte_count > max_output_bytes) {
        throw std::runtime_error("resident string gather output byte budget exceeded");
    }
    if (byte_count == 0) {
        result.bytes = source_bytes.narrow(0, 0, 0);
        return result;
    }
    auto destination_starts = cumulative - lengths;
    result.bytes = at::empty({byte_count}, source_bytes.options());
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    for (int64_t byte_base = 0; byte_base < byte_count;
         byte_base += kGatherOutputByteChunk) {
        const auto byte_end =
            std::min(byte_count, byte_base + kGatherOutputByteChunk);
        auto destination = at::arange(byte_base, byte_end, long_options);
        auto owner = at::bucketize(destination, cumulative, false, true);
        auto source_positions = starts.index_select(0, owner) + destination -
                                destination_starts.index_select(0, owner);
        auto gathered = source_bytes.index_select(0, source_positions);
        result.bytes.narrow(0, byte_base, byte_end - byte_base)
            .copy_(gathered);
    }
    return result;
}

ResidentStringBuffer GatherStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows, const at::Tensor &include) {
    return GatherStringsImpl(source_offsets, source_bytes, rows, include, true,
                             std::numeric_limits<int64_t>::max());
}

ResidentStringBuffer GatherValidatedStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows, const at::Tensor &include, int64_t max_output_bytes) {
    return GatherStringsImpl(source_offsets, source_bytes, rows, include, false, max_output_bytes);
}

ResidentStringBuffer GatherStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows) {
    return GatherStrings(
        source_offsets, source_bytes, rows,
        at::ones(
            {rows.numel()},
            at::TensorOptions().dtype(at::kBool).device(rows.device())));
}

ExactLexEncoding ExactLexEncode(const ResidentStringBuffer &strings) {
    ValidateResidentTcr(strings);
    const auto device = strings.offsets.device();
    const auto row_count = strings.offsets.numel() - 1;
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return {at::empty({0}, long_options),
                at::empty({0}, long_options)};
    }
    auto starts = strings.offsets.narrow(0, 0, row_count);
    auto lengths = strings.offsets.narrow(0, 1, row_count) - starts;
    const auto max_length = lengths.max().item<int64_t>();
    auto order = at::arange(row_count, long_options);
    auto groups = at::zeros({row_count}, long_options);
    auto active_order = order;
    auto block_starts = at::zeros({1}, long_options);
    auto block_lengths = at::full({1}, row_count, long_options);
    auto next_free_id = at::zeros({}, long_options);
    auto duplicate_checked = at::zeros(
        {row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    auto radix_weights = RadixWeights(device);

    int64_t round = 0;
    for (int64_t base = 0; base < max_length;
         base += kRadixBytes, ++round) {
        const auto active_rows = active_order.numel();
        auto active_lengths = lengths.index_select(0, active_order);
        auto words = BuildRadixWords(
            starts.index_select(0, active_order), active_lengths,
            strings.bytes, base, radix_weights);
        auto old_groups = groups.index_select(0, active_order);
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
        active_order = active_order.index_select(0, permutation);
        active_lengths = active_lengths.index_select(0, permutation);
        words = words.index_select(0, permutation);
        dense_old_groups = dense_old_groups.index_select(0, permutation);
        permutation = at::argsort(dense_old_groups, true, -1, false);
        active_order = active_order.index_select(0, permutation);
        active_lengths = active_lengths.index_select(0, permutation);
        words = words.index_select(0, permutation);
        dense_old_groups = dense_old_groups.index_select(0, permutation);

        auto block_first = at::cumsum(block_lengths, 0) - block_lengths;
        auto within_block = at::arange(active_rows, long_options) -
                            at::repeat_interleave(block_first, block_lengths);
        auto destinations =
            block_starts.index_select(0, dense_old_groups) + within_block;
        order.index_copy_(0, destinations, active_order);

        auto class_boundary = at::ones(
            {active_rows},
            at::TensorOptions().dtype(at::kBool).device(device));
        if (active_rows > 1) {
            class_boundary.narrow(0, 1, active_rows - 1)
                .copy_(
                    dense_old_groups.narrow(0, 1, active_rows - 1)
                        .ne(dense_old_groups.narrow(0, 0, active_rows - 1)) |
                    words.narrow(0, 1, active_rows - 1)
                        .ne(words.narrow(0, 0, active_rows - 1)));
        }
        auto class_ids = at::cumsum(class_boundary.to(at::kLong), 0) - 1;
        groups.index_copy_(0, active_order, class_ids + next_free_id);
        next_free_id += class_ids.select(0, active_rows - 1) + 1;

        auto counts = at::bincount(class_ids);
        auto max_lengths = at::zeros({counts.numel()}, long_options);
        max_lengths.scatter_reduce_(
            0, class_ids, active_lengths, "amax", false);
        auto unresolved =
            counts.gt(1) & max_lengths.gt(base + kRadixBytes);

        if (round < 8 && unresolved.any().item<bool>()) {
            auto class_first = at::cumsum(counts, 0) - counts;
            auto long_unresolved = unresolved & max_lengths.gt(56);
            if (long_unresolved.any().item<bool>()) {
                auto representative_rows = at::repeat_interleave(
                    active_order.index_select(0, class_first), counts);
                auto check_mask =
                    long_unresolved.index_select(0, class_ids) &
                    duplicate_checked.index_select(0, active_order)
                        .logical_not();
                const auto check_count =
                    check_mask.sum().item<int64_t>();
                const auto max_check_length =
                    max_lengths.index_select(
                        0, SelectRows(long_unresolved))
                        .max()
                        .item<int64_t>();
                if (check_count > 0 && max_check_length > 0 &&
                    check_count <=
                        kExactDuplicateWorkLimit / max_check_length) {
                    auto check_positions = SelectRows(check_mask);
                    auto check_rows =
                        active_order.index_select(0, check_positions);
                    auto check_classes =
                        class_ids.index_select(0, check_positions);
                    auto representatives =
                        representative_rows.index_select(0, check_positions);
                    auto exact = RowsEqualRepresentatives(
                        starts, lengths, strings.bytes, check_rows,
                        representatives);
                    duplicate_checked.index_fill_(0, check_rows, true);
                    auto class_non_duplicates =
                        at::zeros({counts.numel()}, long_options);
                    class_non_duplicates.scatter_add_(
                        0, check_classes,
                        exact.logical_not().to(at::kLong));
                    auto checked_classes = at::zeros(
                        {counts.numel()},
                        at::TensorOptions().dtype(at::kBool).device(device));
                    checked_classes.index_fill_(0, check_classes, true);
                    unresolved &=
                        checked_classes.logical_not() |
                        class_non_duplicates.gt(0);
                }
            }
        }

        if (!unresolved.any().item<bool>()) {
            break;
        }
        auto keep_rows = unresolved.index_select(0, class_ids);
        active_order =
            active_order.index_select(0, SelectRows(keep_rows));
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
    return {std::move(groups),
            order.index_select(0, SelectRows(boundary))};
}

} // namespace tqex::string_tcr
