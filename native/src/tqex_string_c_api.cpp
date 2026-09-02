#include "tqex_string_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_string_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct tqex_string_state {
    tqex_string_state(at::Device device_p, tqex_string_predicate predicate_p,
                      at::Tensor literal_bytes_p, std::vector<at::Tensor> like_segments_p,
                      bool like_has_percent_p, bool like_starts_with_percent_p,
                      bool like_ends_with_percent_p,
                      std::string predicate_lut_cache_key_p)
        : device(std::move(device_p)), predicate(predicate_p),
          literal_bytes(std::move(literal_bytes_p)),
          like_segments(std::move(like_segments_p)),
          like_has_percent(like_has_percent_p),
          like_starts_with_percent(like_starts_with_percent_p),
          like_ends_with_percent(like_ends_with_percent_p),
          predicate_lut_cache_key(std::move(predicate_lut_cache_key_p)) {
    }

    at::Device device;
    tqex_string_predicate predicate {};
    at::Tensor literal_bytes;
    std::vector<at::Tensor> like_segments;
    bool like_has_percent = false;
    bool like_starts_with_percent = false;
    bool like_ends_with_percent = false;
    std::string predicate_lut_cache_key;
};

namespace {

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

bool IsSupportedPredicateKind(int32_t kind) {
    return kind == TQEX_STRING_PREDICATE_EQ || kind == TQEX_STRING_PREDICATE_NE ||
           kind == TQEX_STRING_PREDICATE_LIKE;
}

bool IsSupportedLikeKind(int32_t like_kind) {
    return like_kind == TQEX_STRING_LIKE_EXACT || like_kind == TQEX_STRING_LIKE_PREFIX ||
           like_kind == TQEX_STRING_LIKE_SUFFIX || like_kind == TQEX_STRING_LIKE_CONTAINS ||
           like_kind == TQEX_STRING_LIKE_ORDERED_SEGMENTS;
}

void AppendCacheKeyInt32(std::string &key, int32_t value) {
    const auto *bytes = reinterpret_cast<const char *>(&value);
    key.append(bytes, sizeof(value));
}

void AppendCacheKeyInt64(std::string &key, int64_t value) {
    const auto *bytes = reinterpret_cast<const char *>(&value);
    key.append(bytes, sizeof(value));
}

std::string BuildPredicateLutCacheKey(
    const tqex_string_predicate &predicate) {
    static constexpr char kKeyVersion[] = "TQEX_STRING_PREDICATE_LUT_V1";
    const auto metadata_bytes =
        sizeof(kKeyVersion) - 1 + 3 * sizeof(int32_t) + sizeof(int64_t);
    if (predicate.literal.byte_length >
        static_cast<int64_t>(
            kTqexStringPredicateLutMaxKeyBytes - metadata_bytes)) {
        // One byte over the dictionary admission limit is a bounded sentinel.
        // The raw literal tensor remains authoritative and the LUT call will
        // safely take the raw path without copying an unbounded cache key.
        return std::string(
            kTqexStringPredicateLutMaxKeyBytes + 1, '\0');
    }
    std::string key(kKeyVersion, sizeof(kKeyVersion) - 1);
    key.reserve(
        key.size() + 3 * sizeof(int32_t) + sizeof(int64_t) +
        static_cast<size_t>(predicate.literal.byte_length));
    AppendCacheKeyInt32(key, predicate.kind);
    AppendCacheKeyInt32(key, predicate.like_kind);
    AppendCacheKeyInt32(key, predicate.negate);
    AppendCacheKeyInt64(key, predicate.literal.byte_length);
    if (predicate.literal.byte_length > 0) {
        key.append(
            reinterpret_cast<const char *>(predicate.literal.bytes),
            static_cast<size_t>(predicate.literal.byte_length));
    }
    return key;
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
    return device.is_cpu() ? cpu_tensor : cpu_tensor.to(device);
}

at::Tensor LoadValidityTensor(const uint8_t *validity, int64_t row_count, const at::Device &device) {
    if (!validity) {
        return at::ones({row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    auto cpu_validity = TensorFromBlob(validity, row_count, at::kByte, at::Device(at::kCPU));
    auto validity_tensor = cpu_validity.to(at::kBool);
    return device.is_cpu() ? validity_tensor : validity_tensor.to(device);
}

void ValidateOffsets(const at::Tensor &offsets, int64_t byte_length) {
    if (offsets.numel() == 0) {
        return;
    }
    if (offsets.narrow(0, 0, 1).item<int64_t>() != 0) {
        throw std::invalid_argument("offsets[0] must be zero");
    }
    if (offsets.narrow(0, offsets.numel() - 1, 1).item<int64_t>() != byte_length) {
        throw std::invalid_argument("last offset must match byte_length");
    }
    if (offsets.numel() > 1) {
        auto starts = offsets.narrow(0, 0, offsets.numel() - 1);
        auto ends = offsets.narrow(0, 1, offsets.numel() - 1);
        if (!starts.le(ends).all().item<bool>()) {
            throw std::invalid_argument("offsets must be nondecreasing");
        }
        if (!starts.ge(0).all().item<bool>()) {
            throw std::invalid_argument("offsets must be non-negative");
        }
    }
}

at::Tensor BuildLiteralTensor(const tqex_string_predicate &predicate, const at::Device &device) {
    if (predicate.literal.byte_length < 0) {
        throw std::invalid_argument("literal byte length must be non-negative");
    }
    if (predicate.literal.byte_length > 0 && !predicate.literal.bytes) {
        throw std::invalid_argument("literal bytes must not be null when byte length is positive");
    }
    auto cpu_literal = TensorFromBlob(predicate.literal.bytes, predicate.literal.byte_length, at::kByte,
                                      at::Device(at::kCPU));
    auto literal = device.is_cpu() ? cpu_literal.clone() : cpu_literal.to(device);
    return literal.contiguous();
}

struct OrderedLikePattern {
    std::vector<at::Tensor> segments;
    bool has_percent = false;
    bool starts_with_percent = false;
    bool ends_with_percent = false;
};

OrderedLikePattern ParseOrderedLikePattern(const tqex_string_predicate &predicate,
                                           const at::Tensor &literal) {
    OrderedLikePattern parsed;
    if (predicate.kind != TQEX_STRING_PREDICATE_LIKE ||
        predicate.like_kind != TQEX_STRING_LIKE_ORDERED_SEGMENTS) {
        return parsed;
    }
    const auto pattern_length = predicate.literal.byte_length;
    const auto *pattern = predicate.literal.bytes;
    parsed.starts_with_percent = pattern_length > 0 && pattern[0] == static_cast<uint8_t>('%');
    parsed.ends_with_percent = pattern_length > 0 &&
                               pattern[pattern_length - 1] == static_cast<uint8_t>('%');
    int64_t segment_start = 0;
    for (int64_t offset = 0; offset < pattern_length; ++offset) {
        const auto byte = pattern[offset];
        if (byte == static_cast<uint8_t>('_')) {
            throw std::invalid_argument(
                "ordered string LIKE supports '%' wildcards only; '_' is unsupported");
        }
        if (byte != static_cast<uint8_t>('%')) {
            continue;
        }
        parsed.has_percent = true;
        if (offset > segment_start) {
            parsed.segments.push_back(
                literal.narrow(0, segment_start, offset - segment_start).contiguous());
        }
        segment_start = offset + 1;
    }
    if (segment_start < pattern_length) {
        parsed.segments.push_back(
            literal.narrow(0, segment_start, pattern_length - segment_start).contiguous());
    }
    return parsed;
}

at::Tensor CompareFixedLength(const at::Tensor &bytes, const at::Tensor &starts,
                              int64_t pattern_length, const at::Tensor &pattern) {
    if (pattern_length == 0) {
        return at::ones({starts.numel()}, at::TensorOptions().dtype(at::kBool).device(bytes.device()));
    }
    auto positions = at::arange(pattern_length, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    auto flat_indices = (starts.unsqueeze(1) + positions).reshape({-1});
    auto gathered = at::index_select(bytes, 0, flat_indices).reshape({starts.numel(), pattern_length});
    return gathered.eq(pattern).all(1);
}

at::Tensor EvaluateContains(const at::Tensor &bytes, const at::Tensor &starts,
                            const at::Tensor &lengths, const at::Tensor &pattern,
                            const at::Tensor &active_mask = at::Tensor()) {
    const auto pattern_length = pattern.numel();
    const auto row_count = starts.numel();
    const auto bool_options = at::TensorOptions().dtype(at::kBool).device(bytes.device());
    if (active_mask.defined() &&
        (active_mask.scalar_type() != at::kBool || active_mask.device() != bytes.device() ||
         active_mask.numel() != row_count)) {
        throw std::invalid_argument("active string selection must be a same-device BOOL row mask");
    }
    if (pattern_length == 0) {
        return active_mask.defined() ? active_mask.clone() : at::ones({row_count}, bool_options);
    }
    if (pattern_length > bytes.numel()) {
        return at::zeros({row_count}, bool_options);
    }
    auto valid_rows = lengths.ge(pattern_length);
    if (active_mask.defined()) {
        valid_rows = valid_rows.logical_and(active_mask);
    }
    if (!valid_rows.any().item<bool>()) {
        return at::zeros({row_count}, bool_options);
    }
    auto valid_row_ids = valid_rows.nonzero().view(-1);
    auto valid_lengths = lengths.index_select(0, valid_row_ids);
    auto candidate_counts = valid_lengths - pattern_length + 1;
    const auto total_candidates = candidate_counts.sum().item<int64_t>();
    if (total_candidates <= 0) {
        return at::zeros({row_count}, bool_options);
    }
    auto candidate_ends = at::cumsum(candidate_counts, 0);
    auto candidate_begins = candidate_ends - candidate_counts;
    auto valid_starts = starts.index_select(0, valid_row_ids);
    auto found = at::zeros({row_count}, bool_options);

    // Keep the candidate-position matrix bounded independently of the full
    // pattern length. Short ClickBench literals use one broadcast compare;
    // longer literals advance in bounded 64-byte tiles without per-byte ATen
    // dispatch. The largest INT64 position matrix owns 8 Mi elements (64 MiB).
    constexpr int64_t kContainsCandidateChunk = 1LL << 20;
    constexpr int64_t kContainsMatrixElementCap = 8LL << 20;
    constexpr int64_t kContainsPatternByteChunk = 64;
    const auto pattern_tile_width =
        std::min(pattern_length, kContainsPatternByteChunk);
    const auto candidate_chunk = std::max<int64_t>(
        1, std::min(kContainsCandidateChunk,
                    kContainsMatrixElementCap / pattern_tile_width));
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(bytes.device());
    for (int64_t candidate_offset = 0; candidate_offset < total_candidates;
         candidate_offset += candidate_chunk) {
        const auto candidate_end =
            std::min(total_candidates, candidate_offset + candidate_chunk);
        auto linear_candidates = at::arange(candidate_offset, candidate_end, long_options);
        auto local_row_ids =
            at::searchsorted(candidate_ends, linear_candidates, false, true);
        auto within_row = linear_candidates - candidate_begins.index_select(0, local_row_ids);
        auto candidate_starts = valid_starts.index_select(0, local_row_ids) + within_row;
        auto matched = at::ones({candidate_end - candidate_offset}, bool_options);
        for (int64_t pattern_offset = 0; pattern_offset < pattern_length;
             pattern_offset += kContainsPatternByteChunk) {
            const auto pattern_end = std::min(
                pattern_length, pattern_offset + kContainsPatternByteChunk);
            const auto pattern_bytes = pattern_end - pattern_offset;
            auto pattern_offsets =
                at::arange(pattern_offset, pattern_end, long_options)
                    .reshape({1, pattern_bytes});
            auto candidate_positions =
                candidate_starts.unsqueeze(1) + pattern_offsets;
            auto candidate_bytes =
                bytes.index_select(0, candidate_positions.reshape({-1}))
                    .reshape({candidate_end - candidate_offset,
                              pattern_bytes});
            auto pattern_tile =
                pattern.narrow(0, pattern_offset, pattern_bytes)
                    .reshape({1, pattern_bytes});
            matched = matched.logical_and(
                candidate_bytes.eq(pattern_tile).all(1));
        }
        auto matched_positions = matched.nonzero().view(-1);
        if (matched_positions.numel() > 0) {
            auto matched_rows = valid_row_ids.index_select(
                0, local_row_ids.index_select(0, matched_positions));
            found.index_fill_(0, matched_rows, true);
        }
    }
    return found;
}

at::Tensor CompareAtPositions(const at::Tensor &bytes, const at::Tensor &candidate_starts,
                              const at::Tensor &pattern, const at::Tensor &valid_rows) {
    const auto row_count = candidate_starts.numel();
    const auto bool_options = at::TensorOptions().dtype(at::kBool).device(bytes.device());
    auto result = at::zeros({row_count}, bool_options);
    if (!valid_rows.any().item<bool>()) {
        return result;
    }
    auto row_ids = valid_rows.nonzero().view(-1);
    auto selected_starts = candidate_starts.index_select(0, row_ids);
    auto matched = at::ones({row_ids.numel()}, bool_options);
    for (int64_t pattern_offset = 0; pattern_offset < pattern.numel(); ++pattern_offset) {
        matched = matched.logical_and(
            bytes.index_select(0, selected_starts + pattern_offset)
                .eq(pattern.select(0, pattern_offset)));
    }
    auto matched_positions = matched.nonzero().view(-1);
    if (matched_positions.numel() > 0) {
        result.index_fill_(0, row_ids.index_select(0, matched_positions), true);
    }
    return result;
}

std::pair<at::Tensor, at::Tensor> FindFirstSegment(
    const at::Tensor &bytes, const at::Tensor &search_starts,
    const at::Tensor &row_ends, const at::Tensor &pattern,
    const at::Tensor &active_mask) {
    const auto row_count = search_starts.numel();
    const auto pattern_length = pattern.numel();
    const auto bool_options = at::TensorOptions().dtype(at::kBool).device(bytes.device());
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(bytes.device());
    auto found = at::zeros({row_count}, bool_options);
    auto next_starts = search_starts.clone();
    auto valid_rows = active_mask.logical_and((row_ends - search_starts).ge(pattern_length));
    if (!valid_rows.any().item<bool>()) {
        return {std::move(found), std::move(next_starts)};
    }

    auto valid_row_ids = valid_rows.nonzero().view(-1);
    auto valid_starts = search_starts.index_select(0, valid_row_ids);
    auto candidate_counts = row_ends.index_select(0, valid_row_ids) - valid_starts -
                            pattern_length + 1;
    auto candidate_ends = at::cumsum(candidate_counts, 0);
    auto candidate_begins = candidate_ends - candidate_counts;
    const auto total_candidates = candidate_ends.select(0, candidate_ends.numel() - 1).item<int64_t>();

    // Each pass owns only O(candidate chunk) indices and comparison values.
    // Pattern bytes are compared serially, never as candidates x pattern.
    constexpr int64_t kCandidateChunk = 1LL << 20;
    for (int64_t candidate_offset = 0; candidate_offset < total_candidates;
         candidate_offset += kCandidateChunk) {
        const auto candidate_end =
            std::min(total_candidates, candidate_offset + kCandidateChunk);
        auto linear_candidates = at::arange(candidate_offset, candidate_end, long_options);
        auto local_row_ids = at::searchsorted(candidate_ends, linear_candidates, false, true);
        auto pending = found.index_select(0, valid_row_ids.index_select(0, local_row_ids))
                           .logical_not();
        if (!pending.any().item<bool>()) {
            continue;
        }
        auto within_row = linear_candidates - candidate_begins.index_select(0, local_row_ids);
        auto candidate_starts = valid_starts.index_select(0, local_row_ids) + within_row;
        auto matched = pending;
        for (int64_t pattern_offset = 0; pattern_offset < pattern_length;
             ++pattern_offset) {
            matched = matched.logical_and(
                bytes.index_select(0, candidate_starts + pattern_offset)
                    .eq(pattern.select(0, pattern_offset)));
        }
        auto matched_positions = matched.nonzero().view(-1);
        if (matched_positions.numel() == 0) {
            continue;
        }

        auto matched_local_rows = local_row_ids.index_select(0, matched_positions);
        auto first_in_row = at::ones({matched_local_rows.numel()}, bool_options);
        if (matched_local_rows.numel() > 1) {
            first_in_row.narrow(0, 1, matched_local_rows.numel() - 1)
                .copy_(matched_local_rows.narrow(0, 1, matched_local_rows.numel() - 1)
                           .ne(matched_local_rows.narrow(0, 0, matched_local_rows.numel() - 1)));
        }
        auto first_positions = first_in_row.nonzero().view(-1);
        auto first_candidate_positions = matched_positions.index_select(0, first_positions);
        auto first_local_rows = matched_local_rows.index_select(0, first_positions);
        auto first_rows = valid_row_ids.index_select(0, first_local_rows);
        auto first_starts = candidate_starts.index_select(0, first_candidate_positions);
        found.index_fill_(0, first_rows, true);
        next_starts.index_copy_(0, first_rows, first_starts + pattern_length);
    }
    return {std::move(found), std::move(next_starts)};
}

at::Tensor EvaluateOrderedLike(const tqex_string_state &state, const at::Tensor &bytes,
                               const at::Tensor &starts, const at::Tensor &lengths,
                               const at::Tensor &active_mask) {
    const auto row_count = starts.numel();
    const auto bool_options = at::TensorOptions().dtype(at::kBool).device(bytes.device());
    auto matched = active_mask.defined() ? active_mask.clone()
                                        : at::ones({row_count}, bool_options);
    auto row_ends = starts + lengths;
    if (state.like_segments.empty()) {
        return state.like_has_percent ? matched : matched.logical_and(lengths.eq(0));
    }

    auto cursor = starts.clone();
    for (size_t segment_index = 0; segment_index < state.like_segments.size();
         ++segment_index) {
        const auto &segment = state.like_segments[segment_index];
        const auto segment_length = segment.numel();
        const bool first_segment = segment_index == 0;
        const bool last_segment = segment_index + 1 == state.like_segments.size();

        if (first_segment && !state.like_starts_with_percent) {
            auto valid = matched.logical_and(lengths.ge(segment_length));
            auto segment_match = CompareAtPositions(bytes, starts, segment, valid);
            matched = matched.logical_and(segment_match);
            cursor = at::where(matched, starts + segment_length, cursor);
            if (last_segment && !state.like_ends_with_percent) {
                matched = matched.logical_and(cursor.eq(row_ends));
            }
            continue;
        }

        if (last_segment && !state.like_ends_with_percent) {
            auto candidate_starts = row_ends - segment_length;
            auto valid = matched.logical_and(candidate_starts.ge(cursor));
            matched = matched.logical_and(
                CompareAtPositions(bytes, candidate_starts, segment, valid));
            cursor = at::where(matched, row_ends, cursor);
            continue;
        }

        auto first_match = FindFirstSegment(bytes, cursor, row_ends, segment, matched);
        matched = matched.logical_and(first_match.first);
        cursor = std::move(first_match.second);
    }
    return matched;
}

at::Tensor EvaluateResidentStringPredicateValues(const tqex_string_state &state,
                                                 const at::Tensor &offsets,
                                                 const at::Tensor &bytes,
                                                 const at::Tensor &dictionary_codes,
                                                 const at::Tensor &active_mask = at::Tensor()) {
    const auto row_count = offsets.numel() - 1;
    auto starts = offsets.narrow(0, 0, row_count);
    auto lengths = offsets.narrow(0, 1, row_count) - starts;
    const auto literal_length = state.literal_bytes.numel();
    const auto predicate_kind = state.predicate.kind;
    const auto like_kind = state.predicate.like_kind;
    auto finish = [&](at::Tensor result) {
        return state.predicate.negate != 0 ? result.logical_not() : result;
    };
    if (predicate_kind == TQEX_STRING_PREDICATE_LIKE &&
        like_kind == TQEX_STRING_LIKE_ORDERED_SEGMENTS) {
        return finish(EvaluateOrderedLike(state, bytes, starts, lengths, active_mask));
    }
    if (literal_length > bytes.numel()) {
        return finish(at::zeros(
            {row_count}, at::TensorOptions().dtype(at::kBool).device(bytes.device())));
    }
    const auto code_fast_path = state.predicate.dictionary_code_valid != 0 &&
                                (predicate_kind == TQEX_STRING_PREDICATE_EQ ||
                                 predicate_kind == TQEX_STRING_PREDICATE_NE ||
                                 (predicate_kind == TQEX_STRING_PREDICATE_LIKE &&
                                  like_kind == TQEX_STRING_LIKE_EXACT));
    if (code_fast_path && dictionary_codes.defined()) {
        auto matched = dictionary_codes.eq(state.predicate.dictionary_code);
        if (predicate_kind == TQEX_STRING_PREDICATE_NE) {
            matched = matched.logical_not();
        }
        return finish(std::move(matched));
    }
    if (predicate_kind == TQEX_STRING_PREDICATE_EQ || predicate_kind == TQEX_STRING_PREDICATE_NE ||
        (predicate_kind == TQEX_STRING_PREDICATE_LIKE && like_kind == TQEX_STRING_LIKE_EXACT)) {
        auto same_length = lengths.eq(literal_length);
        auto exact_starts = at::where(same_length, starts, at::zeros_like(starts));
        auto exact = CompareFixedLength(bytes, exact_starts, literal_length, state.literal_bytes);
        exact = exact.logical_and(same_length);
        if (predicate_kind == TQEX_STRING_PREDICATE_NE) {
            exact = same_length.logical_and(exact.logical_not()).logical_or(same_length.logical_not());
        }
        return finish(std::move(exact));
    }
    if (predicate_kind == TQEX_STRING_PREDICATE_LIKE) {
        switch (like_kind) {
        case TQEX_STRING_LIKE_PREFIX: {
            auto valid = lengths.ge(literal_length);
            auto prefix_starts = at::where(valid, starts, at::zeros_like(starts));
            return finish(CompareFixedLength(bytes, prefix_starts, literal_length,
                                             state.literal_bytes)
                              .logical_and(valid));
        }
        case TQEX_STRING_LIKE_SUFFIX: {
            auto valid = lengths.ge(literal_length);
            auto suffix_starts = at::where(valid, starts + lengths - literal_length,
                                           at::zeros_like(starts));
            return finish(CompareFixedLength(bytes, suffix_starts, literal_length,
                                             state.literal_bytes)
                              .logical_and(valid));
        }
        case TQEX_STRING_LIKE_CONTAINS:
            return finish(EvaluateContains(bytes, starts, lengths,
                                           state.literal_bytes, active_mask));
        default:
            throw std::invalid_argument("unsupported string LIKE kind");
        }
    }
    throw std::invalid_argument("unsupported string predicate kind");
}

at::Tensor EvaluateStringPredicate(const tqex_string_state &state, const tqex_string_column *column,
                                   int64_t row_count, const at::Device &device) {
    if (row_count < 0) {
        throw std::invalid_argument("row count must be non-negative");
    }
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    if (!column) {
        throw std::invalid_argument("string column must not be null");
    }
    if (!column->offsets) {
        throw std::invalid_argument("string column offsets must not be null");
    }
    if (column->byte_length < 0) {
        throw std::invalid_argument("string column byte length must be non-negative");
    }
    if (column->byte_length > 0 && !column->bytes) {
        throw std::invalid_argument("string column bytes must not be null when byte length is positive");
    }

    auto offsets_cpu = TensorFromBlob(column->offsets, row_count + 1, at::kLong, at::Device(at::kCPU));
    ValidateOffsets(offsets_cpu, column->byte_length);

    auto bytes_cpu = TensorFromBlob(column->bytes, column->byte_length, at::kByte, at::Device(at::kCPU));
    auto validity = LoadValidityTensor(column->validity, row_count, at::Device(at::kCPU));

    auto offsets = device.is_cpu() ? offsets_cpu : offsets_cpu.to(device);
    auto bytes = device.is_cpu() ? bytes_cpu : bytes_cpu.to(device);
    auto validity_device = device.is_cpu() ? validity : validity.to(device);
    at::Tensor codes;
    if (column->dictionary_codes) {
        auto codes_cpu = TensorFromBlob(column->dictionary_codes, row_count, at::kInt, at::Device(at::kCPU));
        codes = device.is_cpu() ? codes_cpu : codes_cpu.to(device);
    }
    return EvaluateResidentStringPredicateValues(state, offsets, bytes, codes).logical_and(validity_device);
}

void WriteMaskToOutput(const at::Tensor &mask, uint8_t *output_mask, int64_t row_count) {
    if (row_count == 0) {
        return;
    }
    if (!output_mask) {
        throw std::invalid_argument("output mask must not be null when row count is non-zero");
    }
    auto bytes = mask.to(at::kByte);
    if (!bytes.device().is_cpu()) {
        bytes = bytes.to(at::kCPU);
    }
    bytes = bytes.contiguous();
    std::memcpy(output_mask, bytes.data_ptr<uint8_t>(), static_cast<size_t>(row_count));
}

} // namespace

const at::Device &TqexStringStateDevice(
    const tqex_string_state *state) {
    if (!state) {
        throw std::invalid_argument("string state must not be null");
    }
    return state->device;
}

const std::string &TqexStringStatePredicateLutCacheKey(
    const tqex_string_state *state) {
    if (!state) {
        throw std::invalid_argument("string state must not be null");
    }
    return state->predicate_lut_cache_key;
}

at::Tensor TqexEvaluateResidentStringPredicateValues(
    const tqex_string_state *state, const at::Tensor &offsets,
    const at::Tensor &bytes, const at::Tensor &dictionary_codes,
    const at::Tensor &active_mask) {
    if (!state) {
        throw std::invalid_argument("string state must not be null");
    }
    return EvaluateResidentStringPredicateValues(
        *state, offsets, bytes, dictionary_codes, active_mask);
}

extern "C" uint32_t tqex_string_c_api_version(void) {
    return TQEX_STRING_C_API_VERSION;
}

extern "C" int32_t tqex_string_backend_available(int32_t device_index, char *error, size_t error_capacity) {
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
        CopyError(error, error_capacity, "unknown native string backend error");
        return 0;
    }
}

extern "C" int32_t tqex_string_state_create(const tqex_string_predicate *predicate, int32_t device_index,
                                             tqex_string_state **state, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!predicate) {
            throw std::invalid_argument("predicate must not be null");
        }
        if (!state) {
            throw std::invalid_argument("state output pointer must not be null");
        }
        if (!IsSupportedPredicateKind(predicate->kind)) {
            throw std::invalid_argument("unsupported string predicate kind");
        }
        if (predicate->dictionary_code_valid != 0 && predicate->dictionary_code_valid != 1) {
            throw std::invalid_argument("dictionary_code_valid must be 0 or 1");
        }
        if (predicate->negate != 0 && predicate->negate != 1) {
            throw std::invalid_argument("negate must be 0 or 1");
        }
        if (predicate->reserved2 != 0) {
            throw std::invalid_argument("reserved2 must be zero");
        }
        if (predicate->kind == TQEX_STRING_PREDICATE_LIKE && !IsSupportedLikeKind(predicate->like_kind)) {
            throw std::invalid_argument("unsupported string LIKE kind");
        }
        if (predicate->kind == TQEX_STRING_PREDICATE_LIKE &&
            predicate->like_kind == TQEX_STRING_LIKE_ORDERED_SEGMENTS &&
            predicate->dictionary_code_valid != 0) {
            throw std::invalid_argument(
                "ordered string LIKE does not support a dictionary-code fast path");
        }
        if (predicate->kind != TQEX_STRING_PREDICATE_LIKE) {
            if (predicate->like_kind != 0 && predicate->like_kind != TQEX_STRING_LIKE_EXACT) {
                throw std::invalid_argument("like_kind must be zero for non-LIKE predicates");
            }
        }

        const auto device = ResolveDevice(device_index);
        auto literal = BuildLiteralTensor(*predicate, device);
        auto ordered_like = ParseOrderedLikePattern(*predicate, literal);
        auto predicate_lut_cache_key =
            BuildPredicateLutCacheKey(*predicate);
        *state = new tqex_string_state(
            device, *predicate, std::move(literal), std::move(ordered_like.segments),
            ordered_like.has_percent, ordered_like.starts_with_percent,
            ordered_like.ends_with_percent,
            std::move(predicate_lut_cache_key));
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native string error");
        return 1;
    }
}

extern "C" int32_t tqex_string_state_evaluate(const tqex_string_state *state,
                                               const tqex_string_column *column, int64_t row_count,
                                               uint8_t *output_mask, char *error,
                                               size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument("state must not be null");
        }
        const auto mask = EvaluateStringPredicate(*state, column, row_count, state->device);
        WriteMaskToOutput(mask, output_mask, row_count);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native string error");
        return 1;
    }
}

extern "C" int32_t tqex_string_state_evaluate_batch(
    const tqex_string_state *state, tqex_batch_state *batch, int32_t column_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state || !batch) {
            throw std::invalid_argument("string state and resident batch must not be null");
        }
        if (column_slot < 0 || static_cast<size_t>(column_slot) >= batch->columns.size()) {
            throw std::out_of_range("resident string column slot is out of range");
        }
        const auto &column = batch->columns[static_cast<size_t>(column_slot)];
        if (column.scalar_type != TQEX_BATCH_SCALAR_STRING) {
            throw std::invalid_argument("resident column is not a string column");
        }
        if (column.bytes.device() != state->device) {
            throw std::invalid_argument("resident string batch and predicate devices differ");
        }
        auto active_mask = batch->selection.logical_and(column.validity);
        auto predicate = EvaluateResidentStringPredicateValues(
            *state, column.offsets, column.bytes, column.dictionary_codes,
            active_mask).logical_and(column.validity);
        batch->selection = at::logical_and(batch->selection, predicate);
        batch->selection_pristine = false;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown resident string evaluation error");
        return 1;
    }
}

extern "C" int32_t tqex_string_state_evaluate_batch_append_bool_column(
    const tqex_string_state *state, tqex_batch_state *batch, int32_t column_slot, int32_t *output_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        if (!state || !batch) {
            throw std::invalid_argument("string state and resident batch must not be null");
        }
        if (!output_slot) {
            throw std::invalid_argument("resident string output slot must not be null");
        }
        if (column_slot < 0 || static_cast<size_t>(column_slot) >= batch->columns.size()) {
            throw std::out_of_range("resident string column slot is out of range");
        }
        const auto &column = batch->columns[static_cast<size_t>(column_slot)];
        if (column.scalar_type != TQEX_BATCH_SCALAR_STRING) {
            throw std::invalid_argument("resident column is not a string column");
        }
        if (column.bytes.device() != state->device) {
            throw std::invalid_argument("resident string batch and predicate devices differ");
        }

        auto values = EvaluateResidentStringPredicateValues(
            *state, column.offsets, column.bytes, column.dictionary_codes);
        auto validity = column.validity;
        if (values.device() != validity.device()) {
            validity = validity.to(values.device());
        }
        if (values.numel() != validity.numel()) {
            throw std::invalid_argument("resident string predicate row count mismatch");
        }
        if (batch->columns.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::overflow_error("resident batch column count exceeds int32 range");
        }

        TqexBatchColumn output_column;
        output_column.scalar_type = TQEX_BATCH_SCALAR_BOOL;
        output_column.values = std::move(values);
        output_column.validity = std::move(validity);
        output_column.offsets = at::Tensor();
        output_column.bytes = at::Tensor();
        output_column.dictionary_codes = at::Tensor();
        *output_slot = static_cast<int32_t>(batch->columns.size());
        batch->columns.push_back(std::move(output_column));
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown resident string append evaluation error");
        return 1;
    }
}

extern "C" void tqex_string_state_destroy(tqex_string_state *state) {
    delete state;
}
