// SPDX-License-Identifier: Apache-2.0
#include "tqex_grouped_string_min_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_selected_ids_internal.hpp"
#include "tqex_string_dictionary_internal.hpp"
#if defined(TQEX_ROCM_STRING_KERNELS)
#include "tqex_rocm_string_kernels.hpp"
#endif

#include <ATen/ATen.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

enum class StringMinInputMode : int32_t {
    UNSET = 0,
    RAW = 1,
    GLOBAL_DICTIONARY = 2,
};

struct tqex_grouped_string_min_state {
    tqex_grouped_string_min_state(at::Device device_p, int64_t max_group_count_p)
        : device(std::move(device_p)), max_group_count(max_group_count_p) {
        const auto long_options =
            at::TensorOptions().dtype(at::kLong).device(device);
        const auto bool_options =
            at::TensorOptions().dtype(at::kBool).device(device);
        candidate_starts = at::empty({0}, long_options);
        candidate_lengths = at::empty({0}, long_options);
        has_value = at::empty({0}, bool_options);
        candidate_codes = at::empty(
            {0}, at::TensorOptions().dtype(at::kInt).device(device));
        radix_weights = at::tensor(
            std::vector<int64_t> {288136807515649LL, 1121154893057LL,
                                  4362470401LL, 16974593LL, 66049LL,
                                  257LL, 1LL},
            long_options);
        arena_bytes = at::empty(
            {64}, at::TensorOptions().dtype(at::kByte).device(device));
    }

    at::Device device;
    int64_t max_group_count = 0;
    int64_t active_group_count = 0;
    int64_t group_capacity = 0;
    at::Tensor candidate_starts;
    at::Tensor candidate_lengths;
    at::Tensor has_value;
    at::Tensor candidate_codes;
    at::Tensor radix_weights;
    StringMinInputMode input_mode = StringMinInputMode::UNSET;
    TqexDictionaryDomain dictionary_domain;
    at::Tensor dictionary_offsets;
    at::Tensor dictionary_bytes;

    // Append-only candidate TCR arena. Replaced candidates become stale and
    // are compacted once stale storage materially exceeds the live payload.
    at::Tensor arena_bytes;
    int64_t arena_size = 0;
    int64_t live_byte_size = 0;
};

namespace {

constexpr int64_t kStringRadix = 257;
constexpr int64_t kStringRadixBytes = 7;
constexpr int64_t kCompactionMinStaleBytes = 64LL * 1024LL;
constexpr int64_t kExactDuplicateWorkLimit = 300000000LL;
constexpr int64_t kExactCompareByteChunk = 64;
constexpr int64_t kExactCompareElementChunk = 1LL << 20;
constexpr int64_t kPackByteChunk = 1LL << 20;

struct PackedStrings {
    at::Tensor offsets;
    at::Tensor bytes;
};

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

int64_t GrowCapacity(int64_t current, int64_t required, int64_t maximum,
                     int64_t minimum) {
    if (required < 0 || maximum < 0 || required > maximum) {
        throw std::out_of_range("requested capacity exceeds its configured maximum");
    }
    if (required <= current) {
        return current;
    }
    auto next = std::max(current, std::min(minimum, maximum));
    while (next < required) {
        if (next > maximum / 2) {
            next = maximum;
        } else {
            next *= 2;
        }
        if (next < required && next == maximum) {
            throw std::out_of_range(
                "requested capacity exceeds its configured maximum");
        }
    }
    return next;
}

int64_t CandidateCodesPayloadBytes(int64_t group_capacity) {
    if (group_capacity < 0 ||
        group_capacity >
            std::numeric_limits<int64_t>::max() /
                static_cast<int64_t>(sizeof(int32_t))) {
        throw std::overflow_error(
            "grouped string MIN candidate code payload exceeds signed 64-bit range");
    }
    return group_capacity * static_cast<int64_t>(sizeof(int32_t));
}

at::Tensor SelectRows(const at::Tensor &mask) {
    return mask.nonzero().reshape({-1});
}

at::Tensor BuildPackedOffsets(const at::Tensor &lengths) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(lengths.device());
    auto offsets = at::zeros({lengths.numel() + 1}, long_options);
    if (lengths.numel() > 0) {
        offsets.narrow(0, 1, lengths.numel())
            .copy_(at::cumsum(lengths, 0));
    }
    return offsets;
}

void ValidateStringSlices(const at::Tensor &starts,
                          const at::Tensor &lengths,
                          const at::Tensor &source_bytes) {
    if (starts.scalar_type() != at::kLong ||
        lengths.scalar_type() != at::kLong ||
        starts.device() != source_bytes.device() ||
        lengths.device() != source_bytes.device() ||
        starts.numel() != lengths.numel()) {
        throw std::invalid_argument("string starts and lengths are invalid");
    }
    const auto row_count = starts.numel();
    if (row_count == 0) {
        return;
    }
    if (lengths.lt(0).any().item<bool>() || starts.lt(0).any().item<bool>()) {
        throw std::invalid_argument("string starts and lengths must be non-negative");
    }
    auto ends = starts + lengths;
    if (ends.max().item<int64_t>() > source_bytes.numel()) {
        throw std::out_of_range("string slice exceeds its byte buffer");
    }
}

void CopyPackedBytesChunked(const at::Tensor &starts,
                            const at::Tensor &lengths,
                            const at::Tensor &source_bytes,
                            const at::Tensor &offsets,
                            at::Tensor &target_bytes) {
    const auto row_count = starts.numel();
    if (offsets.scalar_type() != at::kLong ||
        offsets.device() != source_bytes.device() ||
        offsets.numel() != row_count + 1 ||
        target_bytes.scalar_type() != at::kByte ||
        target_bytes.device() != source_bytes.device()) {
        throw std::invalid_argument("packed string copy tensors are invalid");
    }
    const auto total_bytes = offsets.select(0, row_count).item<int64_t>();
    if (target_bytes.numel() < total_bytes) {
        throw std::invalid_argument("packed string target is too small");
    }
    if (total_bytes == 0) {
        return;
    }
    auto row_ends = offsets.narrow(0, 1, row_count);
    auto row_begins = offsets.narrow(0, 0, row_count);
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(source_bytes.device());
    for (int64_t byte_offset = 0; byte_offset < total_bytes;
         byte_offset += kPackByteChunk) {
        const auto byte_end =
            std::min(total_bytes, byte_offset + kPackByteChunk);
        auto linear = at::arange(byte_offset, byte_end, long_options);
        auto row_ids = at::searchsorted(row_ends, linear, false, true);
        linear -= row_begins.index_select(0, row_ids);
        auto source_positions = starts.index_select(0, row_ids);
        source_positions += linear;
        // index_select materializes this bounded chunk before a possibly
        // overlapping in-place compaction copy writes into the arena.
        auto gathered = source_bytes.index_select(0, source_positions);
        target_bytes.narrow(0, byte_offset, byte_end - byte_offset)
            .copy_(gathered);
    }
}

PackedStrings PackStrings(const at::Tensor &starts,
                          const at::Tensor &lengths,
                          const at::Tensor &source_bytes) {
    ValidateStringSlices(starts, lengths, source_bytes);
    auto offsets = BuildPackedOffsets(lengths);
    const auto total_bytes =
        offsets.select(0, lengths.numel()).item<int64_t>();
    auto packed_bytes = at::empty({total_bytes}, source_bytes.options());
    CopyPackedBytesChunked(starts, lengths, source_bytes, offsets,
                           packed_bytes);
    return {std::move(offsets), std::move(packed_bytes)};
}

at::Tensor BuildRadixWords(const at::Tensor &starts,
                           const at::Tensor &lengths,
                           const at::Tensor &bytes, int64_t base,
                           const at::Tensor &radix_weights) {
    const auto row_count = starts.numel();
    const auto device = bytes.device();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return at::empty({0}, long_options);
    }
    if (radix_weights.scalar_type() != at::kLong ||
        radix_weights.device() != device ||
        radix_weights.numel() != kStringRadixBytes) {
        throw std::invalid_argument("string radix weights are invalid");
    }
    auto offsets = at::arange(kStringRadixBytes, long_options);
    auto valid = offsets.reshape({1, -1}) <
                 (lengths - base).clamp_min(0).reshape({-1, 1});
    auto positions = starts.reshape({-1, 1}) + base +
                     offsets.reshape({1, -1});
    at::Tensor gathered;
    if (bytes.numel() == 0) {
        gathered = at::zeros(
            {row_count, kStringRadixBytes},
            at::TensorOptions().dtype(at::kByte).device(device));
    } else {
        auto safe_positions = at::where(valid, positions, at::zeros_like(positions));
        gathered = bytes.index_select(0, safe_positions.reshape({-1}))
                       .reshape({row_count, kStringRadixBytes});
    }
    auto gathered_long = gathered.to(at::kLong);
    auto digits = at::where(valid, gathered_long + 1,
                            at::zeros_like(gathered_long));
    return (digits * radix_weights.reshape({1, kStringRadixBytes})).sum(1);
}

at::Tensor RowsEqualRepresentatives(const at::Tensor &starts,
                                    const at::Tensor &lengths,
                                    const at::Tensor &bytes,
                                    const at::Tensor &rows,
                                    const at::Tensor &representatives) {
    if (rows.numel() != representatives.numel()) {
        throw std::invalid_argument("exact string comparison row counts differ");
    }
    if (rows.numel() == 0) {
        return at::empty(
            {0}, at::TensorOptions().dtype(at::kBool).device(bytes.device()));
    }
    auto row_starts = starts.index_select(0, rows);
    auto row_lengths = lengths.index_select(0, rows);
    auto representative_starts = starts.index_select(0, representatives);
    auto representative_lengths = lengths.index_select(0, representatives);
    auto equal = row_lengths.eq(representative_lengths);
    const auto max_length =
        at::maximum(row_lengths, representative_lengths).max().item<int64_t>();
    const auto row_count = rows.numel();
    const auto row_chunk = std::max<int64_t>(
        1, kExactCompareElementChunk / kExactCompareByteChunk);
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(bytes.device());
    auto safe_bytes = bytes.numel() == 0
                          ? at::zeros(
                                {1},
                                at::TensorOptions().dtype(at::kByte).device(
                                    bytes.device()))
                          : bytes;
    for (int64_t base = 0; base < max_length;
         base += kExactCompareByteChunk) {
        const auto byte_count =
            std::min(kExactCompareByteChunk, max_length - base);
        auto offsets = at::arange(base, base + byte_count, long_options)
                           .reshape({1, byte_count});
        for (int64_t row_base = 0; row_base < row_count;
             row_base += row_chunk) {
            const auto rows_in_chunk =
                std::min(row_chunk, row_count - row_base);
            auto chunk_row_starts =
                row_starts.narrow(0, row_base, rows_in_chunk);
            auto chunk_row_lengths =
                row_lengths.narrow(0, row_base, rows_in_chunk);
            auto chunk_representative_starts =
                representative_starts.narrow(0, row_base, rows_in_chunk);
            auto chunk_representative_lengths =
                representative_lengths.narrow(0, row_base, rows_in_chunk);
            auto row_valid = offsets.lt(chunk_row_lengths.reshape({-1, 1}));
            auto representative_valid =
                offsets.lt(chunk_representative_lengths.reshape({-1, 1}));
            auto row_positions =
                (chunk_row_starts.reshape({-1, 1}) + offsets)
                    .clamp(0, safe_bytes.numel() - 1);
            auto representative_positions =
                (chunk_representative_starts.reshape({-1, 1}) + offsets)
                    .clamp(0, safe_bytes.numel() - 1);
            auto same_bytes =
                safe_bytes
                    .index_select(0, row_positions.reshape({-1}))
                    .reshape({rows_in_chunk, byte_count})
                    .eq(safe_bytes
                            .index_select(
                                0, representative_positions.reshape({-1}))
                            .reshape({rows_in_chunk, byte_count}));
            auto same_validity = row_valid.eq(representative_valid);
            auto chunk_equal =
                same_validity
                    .logical_and(row_valid.logical_not().logical_or(same_bytes))
                    .all(1);
            auto destination = equal.narrow(0, row_base, rows_in_chunk);
            destination.copy_(destination.logical_and(chunk_equal));
        }
    }
    return equal;
}

// Master-derived active-subset radix MIN. Every round refines only the
// smallest seven-byte prefix class in each group; resolved groups disappear
// from subsequent rounds. The base-257 word makes sentinel 0 distinct from
// every raw byte+1, including NUL and 0xff.
at::Tensor SelectGroupedMinimumRows(const at::Tensor &groups,
                                    const at::Tensor &starts,
                                    const at::Tensor &lengths,
                                    const at::Tensor &bytes,
                                    int64_t group_capacity,
                                    const at::Tensor &radix_weights) {
    const auto row_count = groups.numel();
    const auto device = groups.device();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(device);
    if (row_count == 0) {
        return at::empty({0}, long_options);
    }
    if (starts.numel() != row_count || lengths.numel() != row_count) {
        throw std::invalid_argument("grouped string row vectors differ in length");
    }

    auto group_order = at::argsort(groups, true, -1, false);
    auto ordered_groups = groups.index_select(0, group_order);
    auto group_boundary = at::ones({row_count}, bool_options);
    if (row_count > 1) {
        group_boundary.narrow(0, 1, row_count - 1)
            .copy_(ordered_groups.narrow(0, 1, row_count - 1)
                       .ne(ordered_groups.narrow(0, 0, row_count - 1)));
    }
    auto observed_groups =
        ordered_groups.index_select(0, SelectRows(group_boundary));
    auto result_by_group = at::full({group_capacity}, -1, long_options);
    auto duplicate_checked = at::zeros({group_capacity}, bool_options);
    auto active_rows = at::arange(row_count, long_options);
    const auto max_length = lengths.max().item<int64_t>();

    int64_t round = 0;
    for (int64_t base = 0; active_rows.numel() > 0;
         base += kStringRadixBytes, ++round) {
        if (base > max_length + kStringRadixBytes) {
            throw std::runtime_error("grouped string MIN radix refinement did not converge");
        }
        auto active_groups = groups.index_select(0, active_rows);
        auto active_lengths = lengths.index_select(0, active_rows);
        auto words = BuildRadixWords(starts.index_select(0, active_rows),
                                     active_lengths, bytes, base,
                                     radix_weights);

        auto min_words = at::full(
            {group_capacity}, std::numeric_limits<int64_t>::max(), long_options);
        min_words.scatter_reduce_(0, active_groups, words, "amin", false);
        auto keep = words.eq(min_words.index_select(0, active_groups));
        auto kept_rows = active_rows.index_select(0, SelectRows(keep));
        auto kept_groups = groups.index_select(0, kept_rows);
        auto kept_lengths = lengths.index_select(0, kept_rows);

        auto counts = at::zeros({group_capacity}, long_options);
        counts.scatter_add_(0, kept_groups, at::ones_like(kept_groups));
        auto max_lengths = at::zeros({group_capacity}, long_options);
        max_lengths.scatter_reduce_(0, kept_groups, kept_lengths, "amax", false);
        auto first_rows = at::full({group_capacity}, row_count, long_options);
        first_rows.scatter_reduce_(0, kept_groups, kept_rows, "amin", false);

        auto resolved = counts.eq(1).logical_or(
            counts.gt(0).logical_and(max_lengths.le(base + kStringRadixBytes)));

        auto duplicate_candidates =
            counts.gt(1)
                .logical_and(max_lengths.gt(56))
                .logical_and(duplicate_checked.logical_not());
        if (round < 8 && duplicate_candidates.any().item<bool>()) {
            auto check_rows_mask =
                duplicate_candidates.index_select(0, kept_groups);
            auto check_rows = kept_rows.index_select(0, SelectRows(check_rows_mask));
            auto check_groups = groups.index_select(0, check_rows);
            auto check_max_length =
                max_lengths.index_select(0, SelectRows(duplicate_candidates))
                    .max()
                    .item<int64_t>();
            if (check_rows.numel() > 0 && check_max_length > 0 &&
                check_rows.numel() <=
                    kExactDuplicateWorkLimit / check_max_length) {
                auto representatives =
                    first_rows.index_select(0, check_groups);
                auto exact = RowsEqualRepresentatives(
                    starts, lengths, bytes, check_rows, representatives);
                auto mismatch_counts = at::zeros({group_capacity}, long_options);
                mismatch_counts.scatter_add_(0, check_groups,
                                             exact.logical_not().to(at::kLong));
                auto exact_duplicate_groups =
                    duplicate_candidates.logical_and(mismatch_counts.eq(0));
                resolved = resolved.logical_or(exact_duplicate_groups);
                duplicate_checked.index_fill_(
                    0, SelectRows(duplicate_candidates), true);
            }
        }

        auto resolved_groups = SelectRows(resolved);
        if (resolved_groups.numel() > 0) {
            result_by_group.index_copy_(
                0, resolved_groups,
                first_rows.index_select(0, resolved_groups));
        }
        auto unresolved_rows =
            resolved.index_select(0, kept_groups).logical_not();
        active_rows = kept_rows.index_select(0, SelectRows(unresolved_rows));
    }

    auto selected = result_by_group.index_select(0, observed_groups);
    if (selected.lt(0).any().item<bool>()) {
        throw std::runtime_error("grouped string MIN did not resolve every observed group");
    }
    return selected;
}

void EnsureMetadataCapacity(tqex_grouped_string_min_state *state,
                            int64_t required) {
    if (required <= state->group_capacity) {
        return;
    }
    const auto next = GrowCapacity(state->group_capacity, required,
                                   state->max_group_count, 16);
    // candidate_codes is a persistent INT32 tensor: exactly 4*next bytes.
    (void)CandidateCodesPayloadBytes(next);
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    auto starts = at::zeros({next}, long_options);
    auto lengths = at::zeros({next}, long_options);
    auto has_value = at::zeros({next}, bool_options);
    auto codes = at::full(
        {next}, std::numeric_limits<int32_t>::max(),
        at::TensorOptions().dtype(at::kInt).device(state->device));
    if (state->group_capacity > 0) {
        starts.narrow(0, 0, state->group_capacity)
            .copy_(state->candidate_starts);
        lengths.narrow(0, 0, state->group_capacity)
            .copy_(state->candidate_lengths);
        has_value.narrow(0, 0, state->group_capacity)
            .copy_(state->has_value);
        codes.narrow(0, 0, state->group_capacity)
            .copy_(state->candidate_codes);
    }
    state->candidate_starts = std::move(starts);
    state->candidate_lengths = std::move(lengths);
    state->has_value = std::move(has_value);
    state->candidate_codes = std::move(codes);
    state->group_capacity = next;
}

void EnsureArenaCapacity(tqex_grouped_string_min_state *state,
                         int64_t required) {
    if (required <= state->arena_bytes.numel()) {
        return;
    }
    auto maximum = std::numeric_limits<int64_t>::max() / 2;
    const auto next = GrowCapacity(state->arena_bytes.numel(), required,
                                   maximum, 64);
    auto grown = at::empty({next}, state->arena_bytes.options());
    if (state->arena_size > 0) {
        grown.narrow(0, 0, state->arena_size)
            .copy_(state->arena_bytes.narrow(0, 0, state->arena_size));
    }
    state->arena_bytes = std::move(grown);
}

void CompactArena(tqex_grouped_string_min_state *state) {
    auto all_live_groups = SelectRows(state->has_value);
    if (all_live_groups.numel() == 0) {
        state->arena_size = 0;
        state->live_byte_size = 0;
        return;
    }
    auto all_live_lengths =
        state->candidate_lengths.index_select(0, all_live_groups);
    auto positive_mask = all_live_lengths.gt(0);
    auto empty_groups = all_live_groups.index_select(
        0, SelectRows(positive_mask.logical_not()));
    if (empty_groups.numel() > 0) {
        // Empty VARCHAR is valid payload, but owns no byte interval. Keeping
        // it out of the source ordering avoids false overlap at a shared
        // boundary and its start is canonically reset to zero.
        state->candidate_starts.index_fill_(0, empty_groups, 0);
    }
    auto live_groups =
        all_live_groups.index_select(0, SelectRows(positive_mask));
    if (live_groups.numel() == 0) {
        state->arena_size = 0;
        state->live_byte_size = 0;
        return;
    }
    auto source_starts = state->candidate_starts.index_select(0, live_groups);
    auto source_order = at::argsort(source_starts, true, -1, false);
    live_groups = live_groups.index_select(0, source_order);
    source_starts = source_starts.index_select(0, source_order);
    auto live_lengths =
        state->candidate_lengths.index_select(0, live_groups);
    auto source_bytes =
        state->arena_bytes.narrow(0, 0, state->arena_size);
    ValidateStringSlices(source_starts, live_lengths, source_bytes);
    if (live_groups.numel() > 1) {
        auto previous_ends =
            source_starts.narrow(0, 0, live_groups.numel() - 1) +
            live_lengths.narrow(0, 0, live_groups.numel() - 1);
        auto next_starts =
            source_starts.narrow(0, 1, live_groups.numel() - 1);
        if (next_starts.lt(previous_ends).any().item<bool>()) {
            throw std::runtime_error(
                "string MIN live arena slices overlap before compaction");
        }
    }
    auto compact_offsets = BuildPackedOffsets(live_lengths);
    auto compact_starts =
        compact_offsets.narrow(0, 0, live_groups.numel());
    if (compact_starts.gt(source_starts).any().item<bool>()) {
        throw std::runtime_error(
            "string MIN in-place compaction would overwrite unread bytes");
    }
    CopyPackedBytesChunked(source_starts, live_lengths, source_bytes,
                           compact_offsets, state->arena_bytes);
    state->candidate_starts.index_copy_(0, live_groups, compact_starts);
    const auto compact_size =
        compact_offsets.select(0, live_groups.numel()).item<int64_t>();
    state->arena_size = compact_size;
    state->live_byte_size = compact_size;
}

void MaybeCompactArena(tqex_grouped_string_min_state *state) {
    const auto stale_bytes = state->arena_size - state->live_byte_size;
    if (stale_bytes >= kCompactionMinStaleBytes &&
        state->arena_size > state->live_byte_size * 2) {
        CompactArena(state);
    }
}

void AppendCandidates(tqex_grouped_string_min_state *state,
                      const at::Tensor &groups,
                      const PackedStrings &packed,
                      int64_t replaced_live_bytes) {
    const auto group_count = groups.numel();
    if (packed.offsets.numel() != group_count + 1) {
        throw std::invalid_argument("candidate TCR offsets differ from group count");
    }
    const auto appended_bytes = packed.bytes.numel();
    if (appended_bytes >
        std::numeric_limits<int64_t>::max() - state->arena_size) {
        throw std::overflow_error("string MIN arena byte count overflow");
    }
    EnsureArenaCapacity(state, state->arena_size + appended_bytes);
    if (appended_bytes > 0) {
        state->arena_bytes.narrow(0, state->arena_size, appended_bytes)
            .copy_(packed.bytes);
    }
    auto lengths = packed.offsets.narrow(0, 1, group_count) -
                   packed.offsets.narrow(0, 0, group_count);
    auto starts = packed.offsets.narrow(0, 0, group_count) +
                  state->arena_size;
    state->candidate_starts.index_copy_(0, groups, starts);
    state->candidate_lengths.index_copy_(0, groups, lengths);
    state->has_value.index_fill_(0, groups, true);
    state->arena_size += appended_bytes;
    state->live_byte_size += appended_bytes - replaced_live_bytes;
    if (state->live_byte_size < 0 || state->live_byte_size > state->arena_size) {
        throw std::runtime_error("string MIN arena live-byte accounting is invalid");
    }
    MaybeCompactArena(state);
}

void ValidateStringColumn(const TqexBatchColumn &column,
                          const at::Device &device, int64_t row_count) {
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.offsets.defined() || !column.bytes.defined() ||
        !column.validity.defined() || column.offsets.device() != device ||
        column.bytes.device() != device || column.validity.device() != device ||
        column.offsets.scalar_type() != at::kLong ||
        column.bytes.scalar_type() != at::kByte ||
        column.validity.scalar_type() != at::kBool ||
        column.offsets.numel() != row_count + 1 ||
        column.validity.numel() != row_count) {
        throw std::invalid_argument("resident grouped MIN string column is invalid");
    }
    if (column.offsets.select(0, 0).item<int64_t>() != 0 ||
        column.offsets.select(0, row_count).item<int64_t>() !=
            column.bytes.numel()) {
        throw std::invalid_argument("resident grouped MIN string offsets are invalid");
    }
}

bool IsAuthoritativeDictionaryDomain(const TqexDictionaryDomain &domain) {
    return domain.semantics ==
           TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1;
}

bool SameDictionaryDomain(const TqexDictionaryDomain &left,
                          const TqexDictionaryDomain &right) {
    return left.id == right.id &&
           left.cardinality == right.cardinality &&
           left.semantics == right.semantics;
}

StringMinInputMode ValidateInputMode(
    const tqex_grouped_string_min_state *state,
    const TqexBatchColumn &string_column,
    const TqexDictionaryDomain &domain, int64_t row_count) {
    const bool authoritative = IsAuthoritativeDictionaryDomain(domain);
    const auto desired = authoritative
                             ? StringMinInputMode::GLOBAL_DICTIONARY
                             : StringMinInputMode::RAW;
    if (state->input_mode == StringMinInputMode::RAW) {
        // Once RAW is selected, later sidecars are ignored completely and the
        // authoritative raw-byte implementation remains the semantic owner.
        return StringMinInputMode::RAW;
    }
    if (authoritative) {
        if (domain.id == 0 || domain.cardinality < 0 ||
            !string_column.dictionary_codes.defined() ||
            string_column.dictionary_codes.scalar_type() != at::kInt ||
            string_column.dictionary_codes.device() != state->device ||
            string_column.dictionary_codes.numel() != row_count) {
            throw std::invalid_argument(
                "authoritative grouped string MIN dictionary sidecar is invalid");
        }
    }
    if (state->input_mode == StringMinInputMode::UNSET) {
        return desired;
    }
    if (desired != StringMinInputMode::GLOBAL_DICTIONARY) {
        throw std::invalid_argument(
            "grouped string MIN authoritative state cannot consume raw input");
    }
    if (desired == StringMinInputMode::GLOBAL_DICTIONARY &&
        !SameDictionaryDomain(state->dictionary_domain, domain)) {
        throw std::invalid_argument(
            "grouped string MIN authoritative dictionary domain changed");
    }
    return desired;
}

void UpdateDictionaryResidentState(
    tqex_grouped_string_min_state *state, const tqex_batch_state *batch,
    const TqexBatchColumn &string_column,
    const at::Tensor &selected_rows, const at::Tensor &groups) {
    const auto device = state->device;
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    const auto int_options =
        at::TensorOptions().dtype(at::kInt).device(device);
    auto codes = string_column.dictionary_codes
                     .index_select(0, selected_rows)
                     .contiguous();

    auto local_min_codes = at::full(
        {state->group_capacity}, std::numeric_limits<int32_t>::max(),
        int_options);
    local_min_codes.scatter_reduce_(0, groups, codes, "amin", false);
    auto candidate_groups = SelectRows(
        local_min_codes.ne(std::numeric_limits<int32_t>::max()));
    if (candidate_groups.numel() == 0) {
        return;
    }
    auto candidate_codes =
        local_min_codes.index_select(0, candidate_groups);

    auto wins_local = codes.eq(
        local_min_codes.index_select(0, groups));
    auto winning_positions = SelectRows(wins_local);
    auto winning_groups = groups.index_select(0, winning_positions);
    auto winning_rows = selected_rows.index_select(0, winning_positions);
    auto first_rows = at::full(
        {state->group_capacity}, batch->row_count, long_options);
    first_rows.scatter_reduce_(
        0, winning_groups, winning_rows, "amin", false);
    auto candidate_rows = first_rows.index_select(0, candidate_groups);

    auto previous_codes =
        state->candidate_codes.index_select(0, candidate_groups);
    auto publish_mask = candidate_codes.lt(previous_codes);
    auto publish_positions = SelectRows(publish_mask);
    if (publish_positions.numel() == 0) {
        return;
    }
    auto publish_groups =
        candidate_groups.index_select(0, publish_positions);
    auto publish_codes =
        candidate_codes.index_select(0, publish_positions);
    auto publish_rows = candidate_rows.index_select(0, publish_positions);

    // The sidecar deliberately carries no dictionary handle/category TCR.
    // Capture raw bytes only for each group's new code winner so final output
    // remains self-contained without comparing or copying non-winning rows.
    auto all_starts =
        string_column.offsets.narrow(0, 0, batch->row_count);
    auto all_lengths =
        string_column.offsets.narrow(0, 1, batch->row_count) - all_starts;
    auto packed = PackStrings(
        all_starts.index_select(0, publish_rows),
        all_lengths.index_select(0, publish_rows),
        string_column.bytes);
    auto replacing = state->has_value.index_select(0, publish_groups);
    int64_t replaced_live_bytes = 0;
    auto replaced_groups = publish_groups.index_select(
        0, SelectRows(replacing));
    if (replaced_groups.numel() > 0) {
        replaced_live_bytes = state->candidate_lengths
                                  .index_select(0, replaced_groups)
                                  .sum()
                                  .item<int64_t>();
    }
    AppendCandidates(
        state, publish_groups, packed, replaced_live_bytes);
    state->candidate_codes.index_copy_(
        0, publish_groups, publish_codes);
}

at::Tensor CompareMinimumCandidates(const tqex_grouped_string_min_state &state,
                                    const at::Tensor &groups,
                                    const at::Tensor &new_starts,
                                    const at::Tensor &new_lengths,
                                    const at::Tensor &new_bytes) {
    auto old_starts = state.candidate_starts.index_select(0, groups);
    auto old_lengths = state.candidate_lengths.index_select(0, groups);
    auto old_bytes = state.arena_bytes.narrow(0, 0, state.arena_size);
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (state.device.is_cuda()) {
        // Keep the prior winner on equality; compare unsigned bytes in place.
        return RunRocmStringLess(new_starts, new_lengths, new_bytes,
                                 old_starts, old_lengths, old_bytes);
    }
#endif
    const auto count = groups.numel();
    auto old_packed = PackStrings(old_starts, old_lengths, old_bytes);
    auto new_packed = PackStrings(new_starts, new_lengths, new_bytes);
    auto combined_starts = at::cat(
        {old_packed.offsets.narrow(0, 0, count),
         new_packed.offsets.narrow(0, 0, count) + old_packed.bytes.numel()}, 0);
    auto combined_lengths = at::cat({old_lengths, new_lengths}, 0);
    auto combined_bytes = at::cat({old_packed.bytes, new_packed.bytes}, 0);
    auto combined_groups = at::cat({groups, groups}, 0);
    return SelectGroupedMinimumRows(
               combined_groups, combined_starts, combined_lengths, combined_bytes,
               state.group_capacity, state.radix_weights).ge(count);
}

void UpdateResidentState(tqex_grouped_string_min_state *state,
                         const tqex_batch_state *batch,
                         int32_t group_id_slot, int32_t string_slot,
                         const TqexStringDictionaryCategorySnapshot *snapshot = nullptr) {
    if (!state || !batch) {
        throw std::invalid_argument("string MIN state and batch must not be null");
    }
    if (batch->device != state->device) {
        throw std::invalid_argument("string MIN state and batch devices differ");
    }
    if (group_id_slot < 0 || string_slot < 0 ||
        static_cast<size_t>(group_id_slot) >= batch->columns.size() ||
        static_cast<size_t>(string_slot) >= batch->columns.size()) {
        throw std::out_of_range("grouped string MIN batch slot is out of range");
    }
    const auto &group_column =
        batch->columns[static_cast<size_t>(group_id_slot)];
    const auto &string_column =
        batch->columns[static_cast<size_t>(string_slot)];
    if ((group_column.scalar_type != TQEX_BATCH_SCALAR_INT32 &&
         group_column.scalar_type != TQEX_BATCH_SCALAR_INT64) ||
        !group_column.values.defined() || !group_column.validity.defined() ||
        group_column.values.device() != state->device ||
        group_column.validity.device() != state->device ||
        group_column.values.numel() != batch->row_count ||
        group_column.validity.numel() != batch->row_count) {
        throw std::invalid_argument("resident grouped string MIN group ids are invalid");
    }
    ValidateStringColumn(string_column, state->device, batch->row_count);
    const auto domain = TqexQueryDictionaryDomain(string_column);
    const auto desired_mode = ValidateInputMode(
        state, string_column, domain, batch->row_count);
    if (state->dictionary_offsets.defined() && !snapshot) {
        throw std::invalid_argument("dictionary-bound MIN requires a dictionary snapshot");
    }
    if (!string_column.string_raw_payload_complete &&
        (!snapshot || desired_mode != StringMinInputMode::GLOBAL_DICTIONARY)) {
        throw std::invalid_argument("code-only MIN input requires a dictionary snapshot");
    }
    // GLOBAL_EXACT_BINARY_LEX_V1 is an attachment-time proof. Public attach
    // validates every valid code; internal attach accepts only validated
    // dictionary producers/projections. As in the group-key operator, do not
    // compact and rescan the entire code column for each MIN consumer.
    if (!batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != state->device ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument("resident grouped string MIN selection is invalid");
    }

    auto selected_mask = batch->selection.logical_and(group_column.validity)
                             .logical_and(string_column.validity);
    auto selected_rows = SelectRows(selected_mask);
    if (selected_rows.numel() == 0) {
        if (state->input_mode == StringMinInputMode::UNSET) {
            state->input_mode = desired_mode;
            if (desired_mode == StringMinInputMode::GLOBAL_DICTIONARY) {
                state->dictionary_domain = domain;
            }
        }
        return;
    }
    auto groups = group_column.values.to(at::kLong).index_select(0, selected_rows);
    if (groups.lt(0).logical_or(groups.ge(state->active_group_count))
            .any().item<bool>()) {
        throw std::out_of_range(
            "grouped string MIN group id is outside the active group range");
    }
    if (state->input_mode == StringMinInputMode::UNSET) {
        state->input_mode = desired_mode;
        if (desired_mode == StringMinInputMode::GLOBAL_DICTIONARY) {
            state->dictionary_domain = domain;
        }
    }

    if (state->input_mode == StringMinInputMode::GLOBAL_DICTIONARY) {
        if (snapshot) {
            state->dictionary_offsets = snapshot->offsets;
            state->dictionary_bytes = snapshot->bytes;
            auto codes = string_column.dictionary_codes.index_select(0, selected_rows);
            state->candidate_codes.scatter_reduce_(0, groups, codes, "amin", true);
            state->has_value = state->candidate_codes.ne(std::numeric_limits<int32_t>::max());
            return;
        }
        UpdateDictionaryResidentState(
            state, batch, string_column, selected_rows, groups);
        return;
    }

    auto all_starts = string_column.offsets.narrow(0, 0, batch->row_count);
    auto all_lengths = string_column.offsets.narrow(0, 1, batch->row_count) -
                       all_starts;
    auto starts = all_starts.index_select(0, selected_rows);
    auto lengths = all_lengths.index_select(0, selected_rows);
    at::Tensor local_min_rows;
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (state->device.is_cuda() && groups.numel() <= std::numeric_limits<int32_t>::max()) {
        local_min_rows = RunRocmGroupedStringMin(
            groups, starts, lengths, string_column.bytes, state->group_capacity);
    } else
#endif
    {
        local_min_rows = SelectGroupedMinimumRows(
            groups, starts, lengths, string_column.bytes, state->group_capacity,
            state->radix_weights);
    }
    auto candidate_groups = groups.index_select(0, local_min_rows);
    auto candidate_starts = starts.index_select(0, local_min_rows);
    auto candidate_lengths = lengths.index_select(0, local_min_rows);

    auto existing_mask = state->has_value.index_select(0, candidate_groups);
    auto new_groups = candidate_groups.index_select(
        0, SelectRows(existing_mask.logical_not()));
    auto existing_groups =
        candidate_groups.index_select(0, SelectRows(existing_mask));
    auto winning_existing_groups = at::empty(
        {0}, at::TensorOptions().dtype(at::kLong).device(state->device));
    if (existing_groups.numel() > 0) {
        auto existing_positions =
            at::searchsorted(candidate_groups, existing_groups);
        auto winner_is_new = CompareMinimumCandidates(
            *state, existing_groups,
            candidate_starts.index_select(0, existing_positions),
            candidate_lengths.index_select(0, existing_positions),
            string_column.bytes);
        winning_existing_groups = existing_groups.index_select(
            0, SelectRows(winner_is_new));
    }

    auto append_groups = at::cat({new_groups, winning_existing_groups}, 0);
    if (append_groups.numel() == 0) {
        return;
    }
    auto append_positions = at::searchsorted(candidate_groups, append_groups);
    auto append_packed = PackStrings(
        candidate_starts.index_select(0, append_positions),
        candidate_lengths.index_select(0, append_positions),
        string_column.bytes);
    int64_t replaced_live_bytes = 0;
    if (winning_existing_groups.numel() > 0) {
        replaced_live_bytes = state->candidate_lengths
                                  .index_select(0, winning_existing_groups)
                                  .sum()
                                  .item<int64_t>();
    }
    AppendCandidates(state, append_groups, append_packed,
                     replaced_live_bytes);
}

at::Tensor ValidateSelectedGroups(const tqex_grouped_string_min_state *state,
                                  const int64_t *group_ids,
                                  int64_t group_id_count) {
    if (group_id_count < 0) {
        throw std::invalid_argument("selected group count must be non-negative");
    }
    if (group_id_count > 0 && !group_ids) {
        throw std::invalid_argument(
            "selected group ids must not be null when count is positive");
    }
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (group_id_count == 0) {
        return at::empty({0}, long_options);
    }
    const bool validated = ValidateShortHostGroupIds(group_ids, group_id_count, state->active_group_count,
            "selected group id is outside the active string MIN range");
    auto cpu = at::from_blob(const_cast<int64_t *>(group_ids),
                             {group_id_count},
                             at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    auto selected = state->device.is_cpu() ? cpu.clone() : cpu.to(state->device);
    if (validated) {
        return selected;
    }
    const auto minimum = selected.min().item<int64_t>();
    const auto maximum = selected.max().item<int64_t>();
    if (minimum < 0 || maximum >= state->active_group_count) {
        throw std::out_of_range(
            "selected group id is outside the active string MIN range");
    }
    if (std::get<0>(at::_unique2(selected, true, false, false)).numel() !=
        group_id_count) {
        throw std::invalid_argument("selected group ids must not contain duplicates");
    }
    return selected;
}

} // namespace

extern "C" uint32_t tqex_grouped_string_min_c_api_version(void) {
    return TQEX_GROUPED_STRING_MIN_C_API_VERSION;
}

extern "C" int32_t tqex_grouped_string_min_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        auto device = ResolveDevice(device_index);
        auto probe = at::ones(
            {1}, at::TensorOptions().dtype(at::kLong).device(device));
        (void)probe.sum().item<int64_t>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped string MIN backend error");
        return 0;
    }
}

extern "C" int32_t tqex_grouped_string_min_state_create(
    int64_t max_group_count, int32_t device_index,
    tqex_grouped_string_min_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state) {
            throw std::invalid_argument("string MIN state output must not be null");
        }
        if (max_group_count < 0) {
            throw std::invalid_argument(
                "string MIN max_group_count must be non-negative");
        }
        // Validate the exact persistent INT32 sidecar capacity contract before
        // allocating any state-owned tensor.
        (void)CandidateCodesPayloadBytes(max_group_count);
        auto created = std::make_unique<tqex_grouped_string_min_state>(
            ResolveDevice(device_index), max_group_count);
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped string MIN creation error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_string_min_state_reserve(
    tqex_grouped_string_min_state *state, int64_t active_group_count,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument("string MIN state must not be null");
        }
        if (active_group_count < 0 ||
            active_group_count > state->max_group_count) {
            throw std::out_of_range(
                "active string MIN group count exceeds its configured maximum");
        }
        if (active_group_count < state->active_group_count) {
            throw std::invalid_argument(
                "active string MIN group count must be monotonic");
        }
        EnsureMetadataCapacity(state, active_group_count);
        state->active_group_count = active_group_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped string MIN reserve error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_string_min_state_update_batch(
    tqex_grouped_string_min_state *state, const tqex_batch_state *batch,
    int32_t group_id_slot, int32_t string_slot, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        UpdateResidentState(state, batch, group_id_slot, string_slot);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped string MIN update error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_string_min_state_update_dictionary_batch(
    tqex_grouped_string_min_state *state,
    const tqex_string_dictionary_state *dictionary,
    const tqex_batch_state *batch, int32_t group_id_slot, int32_t string_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state || !batch || string_slot < 0 ||
            static_cast<size_t>(string_slot) >= batch->columns.size()) {
            throw std::invalid_argument("dictionary MIN input is unavailable");
        }
        TqexStringDictionaryCategorySnapshot snapshot;
        const auto domain = TqexQueryDictionaryDomain(batch->columns[string_slot]);
        if (!TqexStringDictionarySnapshotCategories(
                dictionary, domain, state->device, &snapshot)) {
            throw std::invalid_argument("dictionary MIN snapshot domain mismatch");
        }
        UpdateResidentState(state, batch, group_id_slot, string_slot, &snapshot);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown dictionary MIN update error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_string_min_state_finalize_selected(
    const tqex_grouped_string_min_state *state, const int64_t *group_ids,
    int64_t group_id_count, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out,
    int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *bytes_written, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (bytes_written) {
        *bytes_written = 0;
    }
    try {
        if (!state || !bytes_written) {
            throw std::invalid_argument(
                "string MIN state and bytes_written must not be null");
        }
        if (offsets_out_capacity < 0 || bytes_out_capacity < 0 ||
            validity_out_capacity < 0) {
            throw std::invalid_argument(
                "string MIN output capacities must be non-negative");
        }
        auto selected =
            ValidateSelectedGroups(state, group_ids, group_id_count);
        auto validity = state->has_value.index_select(0, selected);
        auto lengths = at::where(
            validity,
            state->candidate_lengths.index_select(0, selected),
            at::zeros({group_id_count},
                      at::TensorOptions().dtype(at::kLong).device(state->device)));
        auto starts = at::where(
            validity,
            state->candidate_starts.index_select(0, selected),
            at::zeros_like(lengths));
        const auto dictionary_backed = state->dictionary_offsets.defined();
        if (dictionary_backed) {
            if (group_id_count > std::numeric_limits<int64_t>::max() /
                    std::max<int64_t>(state->dictionary_bytes.numel(), 1)) {
                throw std::overflow_error("dictionary MIN selected payload size may overflow");
            }
            auto codes = at::where(validity,
                state->candidate_codes.index_select(0, selected),
                at::zeros({group_id_count}, state->candidate_codes.options())).to(at::kLong);
            starts = state->dictionary_offsets.index_select(0, codes);
            lengths = at::where(validity,
                state->dictionary_offsets.index_select(0, codes + 1) - starts,
                at::zeros_like(starts));
        }
        if (lengths.numel() > 0 && lengths.min().item<int64_t>() < 0) {
            throw std::runtime_error(
                "string MIN selected length is negative");
        }
        // Sizing must stay metadata-only.  In particular, do not materialize
        // selected payload bytes until the caller has enforced its byte cap
        // and supplied buffers large enough for the actual export.
        const auto required_bytes =
            lengths.numel() == 0 ? 0 : lengths.sum().item<int64_t>();
        if (required_bytes < 0 ||
            (!dictionary_backed && required_bytes > state->arena_size)) {
            throw std::runtime_error(
                "string MIN selected byte count exceeds the resident arena");
        }
        *bytes_written = required_bytes;

        const bool sizing_only = !offsets_out && !bytes_out && !validity_out &&
                                 offsets_out_capacity == 0 &&
                                 bytes_out_capacity == 0 &&
                                 validity_out_capacity == 0;
        if (sizing_only) {
            return 0;
        }
        if (!offsets_out || !validity_out ||
            (required_bytes > 0 && !bytes_out)) {
            throw std::invalid_argument(
                "string MIN output buffers must not be null");
        }
        if (offsets_out_capacity < group_id_count + 1 ||
            validity_out_capacity < group_id_count ||
            bytes_out_capacity < required_bytes) {
            throw std::invalid_argument(
                "string MIN output buffer capacity is too small");
        }

        auto packed = PackStrings(
            starts, lengths,
            dictionary_backed ? state->dictionary_bytes :
                state->arena_bytes.narrow(0, 0, state->arena_size));
        if (packed.bytes.numel() != required_bytes) {
            throw std::runtime_error(
                "string MIN packed byte count differs from sizing metadata");
        }

        auto host_offsets = packed.offsets.to(at::kCPU).contiguous();
        std::memcpy(offsets_out, host_offsets.data_ptr<int64_t>(),
                    static_cast<size_t>(group_id_count + 1) * sizeof(int64_t));
        if (required_bytes > 0) {
            auto host_bytes = packed.bytes.to(at::kCPU).contiguous();
            std::memcpy(bytes_out, host_bytes.data_ptr<uint8_t>(),
                        static_cast<size_t>(required_bytes));
        }
        if (group_id_count > 0) {
            auto host_validity =
                validity.to(at::kByte).to(at::kCPU).contiguous();
            std::memcpy(validity_out, host_validity.data_ptr<uint8_t>(),
                        static_cast<size_t>(group_id_count));
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown grouped string MIN finalize error");
        return 1;
    }
}

extern "C" void tqex_grouped_string_min_state_destroy(
    tqex_grouped_string_min_state *state) {
    delete state;
}
