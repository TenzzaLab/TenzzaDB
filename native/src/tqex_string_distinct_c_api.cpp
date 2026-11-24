#include "tqex_string_distinct_c_api.h"

#include "tqex_batch_internal.hpp"
#ifdef TQEX_ROCM_STRING_KERNELS
#include "tqex_rocm_string_kernels.hpp"
#endif

#include <ATen/ATen.h>

#include <array>
#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct StringRun {
    at::Tensor offsets;
    at::Tensor bytes;
    at::Tensor hash1;
    at::Tensor hash2;
    int64_t row_count = 0;
};

enum class StringDistinctInputMode : int32_t {
    UNBOUND = 0,
    RAW = 1,
    DICTIONARY = 2,
};

struct tqex_string_distinct_state {
    explicit tqex_string_distinct_state(at::Device device_p)
        : device(std::move(device_p)) {
    }

    at::Device device;
    std::vector<StringRun> levels;
    int64_t distinct_count = 0;
    StringDistinctInputMode input_mode = StringDistinctInputMode::UNBOUND;
    TqexDictionaryDomain dictionary_domain;
    at::Tensor dictionary_seen;
};

namespace {

constexpr int64_t kChunkWidth = 7;
constexpr int64_t kDistinctChunkRows = 1LL << 18;
constexpr int64_t kHashBase1 = 1315423911LL;
constexpr int64_t kHashBase2 = 2654435761LL;
constexpr int64_t kMaxAuthoritativeDictionaryCardinality = 16LL * 1024LL * 1024LL;
constexpr int64_t kMaxDictionaryUpdateRows = 2LL * 1024LL * 1024LL;
constexpr int64_t kMaxDictionaryLivePayloadBytes = 128LL * 1024LL * 1024LL;

at::Tensor BuildChunkKey(const at::Tensor &starts, const at::Tensor &lengths, const at::Tensor &bytes,
                         int64_t base);
std::pair<at::Tensor, at::Tensor> ExtractRows(const at::Tensor &starts, const at::Tensor &lengths,
                                              const at::Tensor &bytes);
std::pair<at::Tensor, at::Tensor> UniqueStringColumn(const at::Tensor &offsets, const at::Tensor &bytes);
at::Tensor StableArgsort(const at::Tensor &values, const at::Tensor &order, bool descending);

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

at::Device ResolveDevice(int32_t device_index) {
    if (device_index == -1) {
        return at::Device(at::kCPU);
    }
    if (device_index < -1) {
        throw std::invalid_argument("device index must be -1 for CPU or non-negative for CUDA");
    }
    return at::Device(at::kCUDA, device_index);
}

at::Tensor EmptyLong(const at::Device &device) {
    return at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(device));
}

at::Tensor EmptyByte(const at::Device &device) {
    return at::empty({0}, at::TensorOptions().dtype(at::kByte).device(device));
}

template <typename T>
at::Tensor TensorFromBlob(const T *data, int64_t count, at::ScalarType scalar_type, const at::Device &device) {
    if (count < 0) {
        throw std::invalid_argument("count must be non-negative");
    }
    if (count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(scalar_type).device(device));
    }
    if (!data) {
        throw std::invalid_argument("input buffer must not be null when count is positive");
    }
    auto cpu_tensor = at::from_blob(const_cast<T *>(data), {count},
                                    at::TensorOptions().dtype(scalar_type).device(at::kCPU));
    return device.is_cpu() ? cpu_tensor.clone() : cpu_tensor.to(device);
}

at::Tensor LoadBatchSelection(const tqex_batch_state *batch) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    return batch->selection;
}

at::Tensor LoadStringValidity(const TqexBatchColumn &column, const at::Device &device, int64_t row_count) {
    if (!column.validity.defined()) {
        return at::ones({row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    return column.validity.device() == device ? column.validity : column.validity.to(device);
}

at::Tensor SelectRowsByMask(const at::Tensor &mask) {
    if (mask.numel() == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kLong).device(mask.device()));
    }
    return mask.nonzero().reshape({-1}).to(at::kLong);
}

bool IsAuthoritativeDictionaryDomain(const TqexDictionaryDomain &domain) {
    return domain.semantics ==
               TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
           domain.id != 0 && domain.cardinality >= 0;
}

bool SameDictionaryDomain(const TqexDictionaryDomain &left,
                          const TqexDictionaryDomain &right) {
    return left.id == right.id && left.cardinality == right.cardinality &&
           left.semantics == right.semantics;
}

bool BindDictionaryMode(tqex_string_distinct_state &state,
                        const TqexBatchColumn &column,
                        int64_t row_count,
                        TqexDictionaryDomain *requested_domain) {
    if (state.input_mode == StringDistinctInputMode::RAW) {
        return false;
    }
    const auto domain = TqexQueryDictionaryDomain(column);
    if (domain.semantics ==
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
        (domain.id == 0 || domain.cardinality < 0)) {
        throw std::invalid_argument(
            "authoritative string DISTINCT dictionary metadata is invalid");
    }
    const auto authoritative = IsAuthoritativeDictionaryDomain(domain);
    if (authoritative &&
        (!column.dictionary_codes.defined() ||
         column.dictionary_codes.scalar_type() != at::kInt ||
         column.dictionary_codes.device() != state.device ||
         column.dictionary_codes.numel() != row_count)) {
        throw std::invalid_argument(
            "authoritative string DISTINCT dictionary codes are invalid");
    }
    if (state.input_mode == StringDistinctInputMode::UNBOUND) {
        if (!authoritative) {
            return false;
        }
        if (domain.cardinality >
            kMaxAuthoritativeDictionaryCardinality) {
            throw std::out_of_range(
                "string DISTINCT authoritative dictionary cardinality exceeds its bounded cap");
        }
        if (requested_domain) {
            *requested_domain = domain;
        }
        return true;
    }
    if (!authoritative ||
               !SameDictionaryDomain(state.dictionary_domain, domain)) {
        throw std::invalid_argument(
            "string DISTINCT authoritative dictionary domain mismatch");
    }
    if (requested_domain) {
        *requested_domain = domain;
    }
    return true;
}

void UpdateDictionaryDistinct(at::Tensor &dictionary_seen,
                              const TqexDictionaryDomain &dictionary_domain,
                              const TqexBatchColumn &column,
                              const at::Tensor &active) {
    const auto row_count = active.numel();
    if (row_count > kMaxDictionaryUpdateRows) {
        throw std::out_of_range(
            "string DISTINCT authoritative update exceeds its bounded row cap");
    }
    const auto persistent_bytes = dictionary_seen.numel();
    if (row_count >
        (kMaxDictionaryLivePayloadBytes - persistent_bytes) / 32) {
        throw std::runtime_error(
            "string DISTINCT authoritative update exceeds its bounded live-payload cap");
    }
    auto selected_codes = column.dictionary_codes.masked_select(active);
    if (selected_codes.numel() == 0) {
        return;
    }
    auto invalid = selected_codes.lt(0) |
                   selected_codes.ge(dictionary_domain.cardinality);
    if (invalid.any().item<bool>()) {
        throw std::out_of_range(
            "string DISTINCT authoritative dictionary code is out of range");
    }
    auto unique_codes = std::get<0>(
        at::_unique2(selected_codes, true, false, false));
    dictionary_seen.index_fill_(0, unique_codes.to(at::kLong), true);
}

bool HasRows(const StringRun &run) {
    return run.row_count > 0;
}

StringRun MakeRun(at::Tensor offsets, at::Tensor bytes, at::Tensor hash1, at::Tensor hash2) {
    StringRun run;
    run.row_count = offsets.defined() && offsets.numel() > 0 ? offsets.numel() - 1 : 0;
    run.offsets = std::move(offsets);
    run.bytes = std::move(bytes);
    run.hash1 = std::move(hash1);
    run.hash2 = std::move(hash2);
    return run;
}

StringRun EmptyRun(const at::Device &device) {
    return StringRun {
        at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(device)),
        at::empty({0}, at::TensorOptions().dtype(at::kByte).device(device)),
        at::empty({0}, at::TensorOptions().dtype(at::kLong).device(device)),
        at::empty({0}, at::TensorOptions().dtype(at::kLong).device(device)),
        0,
    };
}

at::Tensor BuildHashPowers(int64_t max_len, int64_t base, const at::Device &device) {
    if (max_len <= 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kLong).device(device));
    }
    auto powers = at::empty({max_len}, at::TensorOptions().dtype(at::kLong).device(device));
    powers[0] = 1;
    if (max_len > 1) {
        auto factors = at::full({max_len - 1}, base,
                                at::TensorOptions().dtype(at::kLong).device(device));
        powers.narrow(0, 1, max_len - 1).copy_(at::cumprod(factors, 0));
    }
    return powers;
}

at::Tensor StableArgsort(const at::Tensor &values, const at::Tensor &order, bool descending) {
    if (order.numel() <= 1) {
        return order;
    }
    auto ordered_values = values.index_select(0, order);
    auto local_order = at::argsort(ordered_values, true, -1, descending);
    return order.index_select(0, local_order);
}

std::pair<at::Tensor, at::Tensor> ConcatenateStringColumns(const at::Tensor &left_offsets,
                                                           const at::Tensor &left_bytes,
                                                           const at::Tensor &right_offsets,
                                                           const at::Tensor &right_bytes) {
    const auto left_rows = left_offsets.numel() > 0 ? left_offsets.numel() - 1 : 0;
    const auto right_rows = right_offsets.numel() > 0 ? right_offsets.numel() - 1 : 0;
    if (left_rows == 0) {
        return {right_offsets, right_bytes};
    }
    if (right_rows == 0) {
        return {left_offsets, left_bytes};
    }
    auto combined_offsets = at::cat(
        {left_offsets.narrow(0, 0, left_rows),
         left_bytes.numel() + right_offsets},
        0);
    auto combined_bytes = at::cat({left_bytes, right_bytes}, 0);
    return {combined_offsets, combined_bytes};
}

std::pair<at::Tensor, at::Tensor> BuildStringFingerprint(const at::Tensor &offsets,
                                                         const at::Tensor &bytes) {
    const auto row_count = offsets.numel() > 0 ? offsets.numel() - 1 : 0;
    if (row_count == 0) {
        auto empty = at::empty({0}, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
        return {empty, empty};
    }
    auto starts = offsets.narrow(0, 0, row_count);
    auto lengths = offsets.narrow(0, 1, row_count) - starts;
#ifdef TQEX_ROCM_STRING_KERNELS
    if (bytes.is_cuda()) {
        at::Tensor primary, secondary;
        RunRocmStringFingerprints(starts, lengths, bytes, primary, secondary);
        return {std::move(primary), std::move(secondary)};
    }
#endif
    auto total = lengths.sum().item<int64_t>();
    if (total == 0) {
        auto empty = at::zeros({row_count}, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
        return {empty, empty};
    }

    auto row_ids = at::repeat_interleave(
        at::arange(row_count, at::TensorOptions().dtype(at::kLong).device(bytes.device())), lengths);
    auto prefix = at::cumsum(lengths, 0) - lengths;
    auto within_row = at::arange(total, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    within_row = within_row - at::repeat_interleave(prefix, lengths);
    auto source_positions = starts.index_select(0, row_ids) + within_row;
    auto byte_values = bytes.index_select(0, source_positions).to(at::kLong) + 1;

    const auto max_len = lengths.max().item<int64_t>();
    auto powers1 = BuildHashPowers(max_len, kHashBase1, bytes.device());
    auto powers2 = BuildHashPowers(max_len, kHashBase2, bytes.device());
    auto contrib1 = byte_values * powers1.index_select(0, within_row);
    auto contrib2 = byte_values * powers2.index_select(0, within_row);
    auto hash1 = at::zeros({row_count}, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    auto hash2 = at::zeros({row_count}, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    hash1.scatter_add_(0, row_ids, contrib1);
    hash2.scatter_add_(0, row_ids, contrib2);
    return {hash1.contiguous(), hash2.contiguous()};
}

StringRun ConcatRuns(const StringRun &left, const StringRun &right) {
    if (!HasRows(left)) {
        return right;
    }
    if (!HasRows(right)) {
        return left;
    }
    auto combined = ConcatenateStringColumns(left.offsets, left.bytes, right.offsets, right.bytes);
    auto combined_hash1 = at::cat({left.hash1, right.hash1}, 0);
    auto combined_hash2 = at::cat({left.hash2, right.hash2}, 0);
    return MakeRun(std::move(combined.first), std::move(combined.second), std::move(combined_hash1),
                   std::move(combined_hash2));
}

StringRun DeduplicateByFingerprint(const at::Tensor &offsets, const at::Tensor &bytes,
                                   const at::Tensor &hash1, const at::Tensor &hash2) {
    const auto row_count = offsets.numel() > 0 ? offsets.numel() - 1 : 0;
    if (row_count == 0) {
        return EmptyRun(bytes.device());
    }

    auto starts = offsets.narrow(0, 0, row_count);
    auto lengths = offsets.narrow(0, 1, row_count) - starts;

#ifdef TQEX_ROCM_STRING_KERNELS
    if (bytes.is_cuda()) {
        // The bounded table only returns representatives after full byte equality.
        // A full primary collision or probe exhaustion retries the entire run below.
        auto first = TryRocmLocalRepresentatives(starts, lengths, bytes, hash1);
        if (first.defined()) {
            auto keep = first.eq(at::arange(row_count, starts.options())).nonzero().reshape({-1});
            if (keep.numel() == row_count) return MakeRun(offsets, bytes, hash1, hash2);
            auto compact = ExtractRows(starts.index_select(0, keep), lengths.index_select(0, keep), bytes);
            return MakeRun(std::move(compact.first), std::move(compact.second),
                           hash1.index_select(0, keep), hash2.index_select(0, keep));
        }
    }
#endif
    auto order = at::arange(row_count, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    order = StableArgsort(lengths, order, false);
    order = StableArgsort(hash2, order, false);
    order = StableArgsort(hash1, order, false);

    auto ordered_starts = starts.index_select(0, order);
    auto ordered_lengths = lengths.index_select(0, order);
    auto ordered_hash1 = hash1.index_select(0, order);
    auto ordered_hash2 = hash2.index_select(0, order);

    auto change = at::ones({row_count}, at::TensorOptions().dtype(at::kBool).device(bytes.device()));
    if (row_count > 1) {
        auto same_hash1 = ordered_hash1.slice(0, 1).eq(ordered_hash1.slice(0, 0, row_count - 1));
        auto same_hash2 = ordered_hash2.slice(0, 1).eq(ordered_hash2.slice(0, 0, row_count - 1));
        auto same_len = ordered_lengths.slice(0, 1).eq(ordered_lengths.slice(0, 0, row_count - 1));
        change.narrow(0, 1, row_count - 1).copy_(same_hash1.logical_and(same_hash2).logical_and(same_len).logical_not());
    }
    auto group_ids = change.to(at::kLong).cumsum(0) - 1;
    auto group_count = group_ids.numel() == 0 ? 0 : group_ids.max().item<int64_t>() + 1;
    if (group_count == 0) {
        return EmptyRun(bytes.device());
    }

    auto row_indices = at::arange(row_count, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    auto group_first = at::full({group_count}, row_count, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    group_first.scatter_reduce_(0, group_ids, row_indices, "amin", false);
    auto representative_rows = group_first.index_select(0, group_ids);
    auto representative_starts = ordered_starts.index_select(0, representative_rows);
    auto representative_lengths = ordered_lengths.index_select(0, representative_rows);

    auto total = ordered_lengths.sum().item<int64_t>();
    auto row_byte_counts = at::zeros({row_count}, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    if (total > 0) {
        auto byte_row_ids = at::repeat_interleave(row_indices, ordered_lengths);
        auto prefix = at::cumsum(ordered_lengths, 0) - ordered_lengths;
        auto within_row = at::arange(total, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
        within_row = within_row - at::repeat_interleave(prefix, ordered_lengths);
        auto source_positions = ordered_starts.index_select(0, byte_row_ids) + within_row;
        auto rep_positions = representative_starts.index_select(0, byte_row_ids) + within_row;
        auto byte_mismatch = bytes.index_select(0, source_positions).ne(bytes.index_select(0, rep_positions));
        row_byte_counts.scatter_add_(0, byte_row_ids, byte_mismatch.to(at::kLong));
    }
    auto row_is_exact = row_byte_counts.eq(0);
    auto group_collision = at::zeros({group_count}, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    group_collision.scatter_add_(0, group_ids, row_is_exact.logical_not().to(at::kLong));
    auto clean_groups = group_collision.eq(0);

    std::vector<at::Tensor> offset_parts;
    std::vector<at::Tensor> byte_parts;
    std::vector<at::Tensor> hash1_parts;
    std::vector<at::Tensor> hash2_parts;

    auto clean_group_ids = clean_groups.nonzero().reshape({-1});
    if (clean_group_ids.numel() > 0) {
        auto clean_rows = group_first.index_select(0, clean_group_ids);
        auto clean_starts = ordered_starts.index_select(0, clean_rows);
        auto clean_lengths = ordered_lengths.index_select(0, clean_rows);
        auto clean_compact = ExtractRows(clean_starts, clean_lengths, bytes);
        auto clean_hash1 = ordered_hash1.index_select(0, clean_rows);
        auto clean_hash2 = ordered_hash2.index_select(0, clean_rows);
        offset_parts.push_back(std::move(clean_compact.first));
        byte_parts.push_back(std::move(clean_compact.second));
        hash1_parts.push_back(std::move(clean_hash1));
        hash2_parts.push_back(std::move(clean_hash2));
    }

    auto collision_groups = clean_groups.logical_not().nonzero().reshape({-1});
    if (collision_groups.numel() > 0) {
        auto collision_mask = clean_groups.logical_not().index_select(0, group_ids);
        auto collision_rows = collision_mask.nonzero().reshape({-1});
        auto collision_starts = ordered_starts.index_select(0, collision_rows);
        auto collision_lengths = ordered_lengths.index_select(0, collision_rows);
        auto collision_compact = ExtractRows(collision_starts, collision_lengths, bytes);
        auto collision_unique = UniqueStringColumn(collision_compact.first, collision_compact.second);
        const auto collision_rows_out = collision_unique.first.numel() > 0 ? collision_unique.first.numel() - 1 : 0;
        if (collision_rows_out > 0) {
            auto collision_hashes = BuildStringFingerprint(collision_unique.first, collision_unique.second);
            offset_parts.push_back(std::move(collision_unique.first));
            byte_parts.push_back(std::move(collision_unique.second));
            hash1_parts.push_back(std::move(collision_hashes.first));
            hash2_parts.push_back(std::move(collision_hashes.second));
        }
    }

    if (offset_parts.empty()) {
        return EmptyRun(bytes.device());
    }

    at::Tensor combined_offsets;
    if (offset_parts.size() == 1) {
        combined_offsets = std::move(offset_parts.front());
    } else {
        std::vector<at::Tensor> adjusted_offsets;
        adjusted_offsets.reserve(offset_parts.size() + 1);
        int64_t byte_base = 0;
        for (size_t part_index = 0; part_index < offset_parts.size(); part_index++) {
            const auto part_rows = offset_parts[part_index].numel() - 1;
            adjusted_offsets.push_back(
                offset_parts[part_index].narrow(0, 0, part_rows) + byte_base);
            byte_base += byte_parts[part_index].numel();
        }
        adjusted_offsets.push_back(at::full(
            {1}, byte_base,
            at::TensorOptions().dtype(at::kLong).device(bytes.device())));
        combined_offsets = at::cat(adjusted_offsets, 0);
    }
    auto combined_bytes = byte_parts.size() == 1 ? std::move(byte_parts.front()) : at::cat(byte_parts, 0);
    auto combined_hash1 = hash1_parts.size() == 1 ? std::move(hash1_parts.front()) : at::cat(hash1_parts, 0);
    auto combined_hash2 = hash2_parts.size() == 1 ? std::move(hash2_parts.front()) : at::cat(hash2_parts, 0);
    return MakeRun(std::move(combined_offsets), std::move(combined_bytes), std::move(combined_hash1),
                   std::move(combined_hash2));
}

StringRun MergeRuns(const StringRun &left, const StringRun &right) {
    if (!HasRows(left)) {
        return right;
    }
    if (!HasRows(right)) {
        return left;
    }
    auto combined = ConcatenateStringColumns(left.offsets, left.bytes, right.offsets, right.bytes);
    auto combined_hash1 = at::cat({left.hash1, right.hash1}, 0);
    auto combined_hash2 = at::cat({left.hash2, right.hash2}, 0);
    return DeduplicateByFingerprint(combined.first, combined.second, combined_hash1, combined_hash2);
}

void InsertRun(tqex_string_distinct_state &state, StringRun run) {
    if (!HasRows(run)) {
        return;
    }
    auto carry = std::move(run);
    for (size_t level = 0;; ++level) {
        if (level >= state.levels.size()) {
            state.levels.push_back(std::move(carry));
            state.distinct_count += carry.row_count;
            return;
        }
        auto &slot = state.levels[level];
        if (!HasRows(slot)) {
            slot = std::move(carry);
            state.distinct_count += slot.row_count;
            return;
        }
        state.distinct_count -= slot.row_count;
        carry = MergeRuns(slot, carry);
        slot = StringRun {};
    }
}

StringRun BuildRunFromSelection(const TqexBatchColumn &column, const at::Tensor &selected_rows) {
    if (selected_rows.numel() == 0) {
        return EmptyRun(column.bytes.device());
    }
    if (selected_rows.numel() == column.offsets.numel() - 1) {
        auto hashes = BuildStringFingerprint(column.offsets, column.bytes);
        return DeduplicateByFingerprint(column.offsets, column.bytes, hashes.first, hashes.second);
    }
    auto selected_starts = column.offsets.index_select(0, selected_rows);
    auto selected_lengths = column.offsets.index_select(0, selected_rows + 1) - selected_starts;
    auto compact = ExtractRows(selected_starts, selected_lengths, column.bytes);
    auto hashes = BuildStringFingerprint(compact.first, compact.second);
    return DeduplicateByFingerprint(compact.first, compact.second, hashes.first, hashes.second);
}

at::Tensor BuildChunkKey(const at::Tensor &starts, const at::Tensor &lengths, const at::Tensor &bytes,
                         int64_t base) {
    const auto row_count = starts.numel();
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    }
    if (bytes.numel() == 0) {
        return at::zeros({row_count}, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    }
    auto positions = at::arange(kChunkWidth, at::TensorOptions().dtype(at::kLong).device(starts.device()))
                         .view({1, kChunkWidth});
    positions = positions + base;
    auto valid = positions < lengths.view({-1, 1});
    auto indices = starts.view({-1, 1}) + positions;
    indices = indices.clamp(0, bytes.numel() - 1);
    auto chars = bytes.index_select(0, indices.reshape({-1})).view({row_count, kChunkWidth}).to(at::kLong) + 1;
    auto weights = std::array<int64_t, 7>{48, 40, 32, 24, 16, 8, 0};
    auto key = at::zeros({row_count}, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    for (int64_t i = 0; i < kChunkWidth; ++i) {
        auto col = chars.select(1, i) * valid.select(1, i).to(at::kLong);
        key = key.bitwise_or(col.bitwise_left_shift(weights[static_cast<size_t>(i)]));
    }
    return key;
}

at::Tensor StableLexicographicOrder(const at::Tensor &starts, const at::Tensor &lengths,
                                    const at::Tensor &bytes) {
    const auto row_count = starts.numel();
    auto order = at::arange(row_count, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    if (row_count <= 1) {
        return order;
    }
    const auto max_len = lengths.max().item<int64_t>();
    const auto chunk_count = (max_len + kChunkWidth - 1) / kChunkWidth;
    for (int64_t chunk = chunk_count - 1; chunk >= 0; --chunk) {
        auto ordered_starts = starts.index_select(0, order);
        auto ordered_lengths = lengths.index_select(0, order);
        auto key = BuildChunkKey(ordered_starts, ordered_lengths, bytes, chunk * kChunkWidth);
        auto perm = at::argsort(key, true);
        order = order.index_select(0, perm);
    }
    return order;
}

at::Tensor UniqueMaskFromSortedStrings(const at::Tensor &starts, const at::Tensor &lengths,
                                      const at::Tensor &bytes) {
    const auto row_count = starts.numel();
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kBool).device(starts.device()));
    }
    auto same_tail = at::ones({row_count - 1}, at::TensorOptions().dtype(at::kBool).device(starts.device()));
    const auto max_len = lengths.max().item<int64_t>();
    const auto chunk_count = (max_len + kChunkWidth - 1) / kChunkWidth;
    for (int64_t chunk = 0; chunk < chunk_count; ++chunk) {
        auto key = BuildChunkKey(starts, lengths, bytes, chunk * kChunkWidth);
        same_tail = same_tail.logical_and(key.narrow(0, 1, row_count - 1).eq(key.narrow(0, 0, row_count - 1)));
    }
    auto unique_mask = at::ones({row_count}, at::TensorOptions().dtype(at::kBool).device(starts.device()));
    unique_mask.narrow(0, 1, row_count - 1).copy_(same_tail.logical_not());
    return unique_mask;
}

at::Tensor CompactRows(const at::Tensor &starts, const at::Tensor &lengths, const at::Tensor &bytes) {
    const auto row_count = starts.numel();
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    }
    auto cumulative = at::cumsum(lengths, 0);
    auto offsets = at::cat({at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(starts.device())),
                            cumulative}, 0);
    return offsets;
}

std::pair<at::Tensor, at::Tensor> ExtractRows(const at::Tensor &starts, const at::Tensor &lengths,
                                              const at::Tensor &bytes) {
    const auto row_count = starts.numel();
    if (row_count == 0) {
        return {EmptyLong(starts.device()), EmptyByte(starts.device())};
    }
    auto total = lengths.sum().item<int64_t>();
    auto offsets = CompactRows(starts, lengths, bytes);
    if (total == 0) {
        return {offsets, EmptyByte(starts.device())};
    }
#ifdef TQEX_ROCM_STRING_KERNELS
    if (bytes.is_cuda()) {
        auto packed = at::empty({total}, bytes.options());
        RunRocmPackStrings(starts, offsets, bytes, packed);
        return {offsets, packed};
    }
#endif
    auto row_ids = at::repeat_interleave(at::arange(row_count, at::TensorOptions().dtype(at::kLong).device(starts.device())),
                                         lengths);
    auto prefix = at::cumsum(lengths, 0) - lengths;
    auto within_row = at::arange(total, at::TensorOptions().dtype(at::kLong).device(starts.device()));
    within_row = within_row - at::repeat_interleave(prefix, lengths);
    auto source_positions = starts.index_select(0, row_ids) + within_row;
    auto compact_bytes = bytes.index_select(0, source_positions);
    return {offsets, compact_bytes};
}

std::pair<at::Tensor, at::Tensor> UniqueStringColumn(const at::Tensor &offsets, const at::Tensor &bytes) {
    const auto row_count = offsets.numel() - 1;
    if (row_count <= 0) {
        return {EmptyLong(offsets.device()), EmptyByte(offsets.device())};
    }
    auto starts = offsets.narrow(0, 0, row_count);
    auto lengths = offsets.narrow(0, 1, row_count) - starts;
    auto order = StableLexicographicOrder(starts, lengths, bytes);
    auto ordered_starts = starts.index_select(0, order);
    auto ordered_lengths = lengths.index_select(0, order);
    auto unique_mask = UniqueMaskFromSortedStrings(ordered_starts, ordered_lengths, bytes);
    auto unique_rows = order.index_select(0, unique_mask.nonzero().reshape({-1}));
    auto unique_starts = starts.index_select(0, unique_rows);
    auto unique_lengths = lengths.index_select(0, unique_rows);
    return ExtractRows(unique_starts, unique_lengths, bytes);
}

std::pair<at::Tensor, at::Tensor> DeduplicateSelectedRows(const tqex_batch_state *batch,
                                                         const TqexBatchColumn &column,
                                                         const at::Tensor &selected_rows) {
    const auto device = batch->device;
    if (selected_rows.numel() == 0) {
        return {EmptyLong(device), EmptyByte(device)};
    }
    auto row_ids = selected_rows;
    if (column.dictionary_codes.defined()) {
        auto selected_codes = column.dictionary_codes.index_select(0, row_ids);
        auto unique_result = at::_unique2(selected_codes, true, true, true);
        auto inverse = std::get<1>(unique_result).to(at::kLong);
        auto position_ids = at::arange(selected_codes.numel(), at::TensorOptions().dtype(at::kLong).device(device));
        auto first = at::full({std::get<0>(unique_result).numel()}, selected_codes.numel(),
                              at::TensorOptions().dtype(at::kLong).device(device));
        first.scatter_reduce_(0, inverse, position_ids, "amin", false);
        row_ids = row_ids.index_select(0, first);
    }

    auto starts = column.offsets.index_select(0, row_ids);
    auto lengths = column.offsets.index_select(0, row_ids + 1) - starts;
    auto selected_bytes = column.bytes;
    auto total = lengths.sum().item<int64_t>();
    auto row_count = row_ids.numel();
    if (row_count == 0) {
        return {EmptyLong(device), EmptyByte(device)};
    }
    auto compact = ExtractRows(starts, lengths, selected_bytes);
    return UniqueStringColumn(compact.first, compact.second);
}

std::pair<at::Tensor, at::Tensor> MergeColumns(const at::Tensor &left_offsets, const at::Tensor &left_bytes,
                                              const at::Tensor &right_offsets, const at::Tensor &right_bytes) {
    const auto device = left_offsets.device();
    const auto left_rows = left_offsets.numel() - 1;
    const auto right_rows = right_offsets.numel() - 1;
    if (left_rows == 0) {
        return {right_offsets, right_bytes};
    }
    if (right_rows == 0) {
        return {left_offsets, left_bytes};
    }
    auto combined_offsets = at::cat(
        {left_offsets.narrow(0, 0, left_rows),
         left_bytes.numel() + right_offsets},
        0);
    auto combined_bytes = at::cat({left_bytes, right_bytes}, 0);
    return UniqueStringColumn(combined_offsets, combined_bytes);
}

void AppendChunk(at::Tensor &state_offsets, at::Tensor &state_bytes,
                 const at::Tensor &chunk_offsets, const at::Tensor &chunk_bytes) {
    auto merged = MergeColumns(state_offsets, state_bytes, chunk_offsets, chunk_bytes);
    state_offsets = std::move(merged.first);
    state_bytes = std::move(merged.second);
}

} // namespace

extern "C" uint32_t tqex_string_distinct_c_api_version(void) {
    return TQEX_STRING_DISTINCT_C_API_VERSION;
}

extern "C" int32_t tqex_string_distinct_backend_available(int32_t device_index, char *error,
                                                           size_t error_capacity) {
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
        CopyError(error, error_capacity, "unknown native string distinct backend error");
        return 0;
    }
}

extern "C" int32_t tqex_string_distinct_state_create(int32_t device_index,
                                                      tqex_string_distinct_state **state, char *error,
                                                      size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state) {
            throw std::invalid_argument("distinct state output pointer must not be null");
        }
        const auto device = ResolveDevice(device_index);
        *state = new tqex_string_distinct_state(device);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native string distinct error");
        return 1;
    }
}

extern "C" int32_t tqex_string_distinct_state_update_batch(
    tqex_string_distinct_state *state, const tqex_batch_state *batch, int32_t column_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument("distinct state must not be null");
        }
        if (!batch) {
            throw std::invalid_argument("resident batch must not be null");
        }
        if (column_slot < 0 || static_cast<size_t>(column_slot) >= batch->columns.size()) {
            throw std::out_of_range("resident batch string slot is out of range");
        }
        if (batch->device != state->device) {
            throw std::invalid_argument("resident batch device differs from distinct state device");
        }

        const auto &column = batch->columns[static_cast<size_t>(column_slot)];
        if (column.scalar_type != TQEX_BATCH_SCALAR_STRING) {
            throw std::invalid_argument("resident batch slot is not a string column");
        }
        if (!column.offsets.defined() || !column.bytes.defined()) {
            throw std::invalid_argument("resident string slot is missing offsets or bytes");
        }

        TqexDictionaryDomain requested_domain;
        const auto dictionary_mode = BindDictionaryMode(
            *state, column, batch->row_count, &requested_domain);
        auto active = LoadBatchSelection(batch);
        if (column.validity.defined()) {
            active = active.logical_and(column.validity);
        }
        if (dictionary_mode) {
            if (state->input_mode == StringDistinctInputMode::UNBOUND) {
                auto candidate_seen = at::zeros(
                    {requested_domain.cardinality},
                    at::TensorOptions().dtype(at::kBool).device(state->device));
                UpdateDictionaryDistinct(
                    candidate_seen, requested_domain, column, active);
                state->dictionary_domain = requested_domain;
                state->dictionary_seen = std::move(candidate_seen);
                state->input_mode = StringDistinctInputMode::DICTIONARY;
            } else {
                UpdateDictionaryDistinct(
                    state->dictionary_seen, state->dictionary_domain,
                    column, active);
            }
            return 0;
        }
        if (state->input_mode == StringDistinctInputMode::UNBOUND) {
            state->input_mode = StringDistinctInputMode::RAW;
        }
        if (!active.any().item<bool>()) {
            return 0;
        }

        auto selected_rows = SelectRowsByMask(active);
        if (selected_rows.numel() == 0) {
            return 0;
        }

        auto run = BuildRunFromSelection(column, selected_rows);
        InsertRun(*state, std::move(run));
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native string distinct error");
        return 1;
    }
}

extern "C" int32_t tqex_string_distinct_state_finalize(const tqex_string_distinct_state *state,
                                                        int64_t *distinct_count, char *error,
                                                        size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (distinct_count) {
        *distinct_count = 0;
    }
    try {
        if (!state) {
            throw std::invalid_argument("distinct state must not be null");
        }
        if (!distinct_count) {
            throw std::invalid_argument("distinct count output must not be null");
        }
        if (state->input_mode == StringDistinctInputMode::DICTIONARY) {
            *distinct_count = at::count_nonzero(state->dictionary_seen)
                                  .item<int64_t>();
            return 0;
        }
        auto merged = EmptyRun(state->device);
        for (const auto &level : state->levels) {
            if (HasRows(level)) {
                merged = MergeRuns(merged, level);
            }
        }
        *distinct_count = merged.row_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native string distinct error");
        return 1;
    }
}

extern "C" void tqex_string_distinct_state_destroy(tqex_string_distinct_state *state) {
    delete state;
}
