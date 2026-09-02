// SPDX-License-Identifier: Apache-2.0
#include "tqex_string_transform_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_string_dictionary_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

struct tqex_string_transform_state {
    tqex_string_transform_state(int32_t kind_p, int64_t start_p,
                                int64_t length_p,
                                int64_t max_output_payload_bytes_p,
                                int64_t max_temporary_payload_bytes_p,
                                at::Device device_p)
        : kind(kind_p), start(start_p), length(length_p),
          max_output_payload_bytes(max_output_payload_bytes_p),
          max_temporary_payload_bytes(max_temporary_payload_bytes_p),
          device(std::move(device_p)) {
    }

    int32_t kind;
    int64_t start;
    int64_t length;
    int64_t max_output_payload_bytes;
    int64_t max_temporary_payload_bytes;
    at::Device device;
};

namespace {

// All byte-to-row maps are bounded by this chunk. In particular, neither
// transform creates the old global INT64 row-id tensor for the whole payload.
constexpr int64_t kByteChunk = 1LL << 20;
constexpr int64_t kRowChunk = 1LL << 18;
constexpr int64_t kSubstringTemporaryBaseBytes = 4096;
constexpr int64_t kSubstringTemporaryBytesPerInputByte = 96;
constexpr int64_t kSubstringTemporaryBytesPerRow = 160;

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

bool IsSupportedKind(int32_t kind) {
    return kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH ||
           kind == TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN ||
           kind == TQEX_STRING_TRANSFORM_UTF8_SUBSTRING;
}

int64_t CheckedPayloadAdd(int64_t left, int64_t right,
                          const char *label) {
    if (left < 0 || right < 0 ||
        left > std::numeric_limits<int64_t>::max() - right) {
        throw std::overflow_error(std::string(label) +
                                  " payload byte count overflow");
    }
    return left + right;
}

int64_t CheckedPayloadMultiply(int64_t value, int64_t multiplier,
                               const char *label) {
    if (value < 0 || multiplier < 0 ||
        (value != 0 &&
         multiplier > std::numeric_limits<int64_t>::max() / value)) {
        throw std::overflow_error(std::string(label) +
                                  " payload byte count overflow");
    }
    return value * multiplier;
}

int64_t SubstringTemporaryPayloadUpper(int64_t row_count,
                                       int64_t input_byte_count) {
    auto result = kSubstringTemporaryBaseBytes;
    result = CheckedPayloadAdd(
        result,
        CheckedPayloadMultiply(input_byte_count,
                               kSubstringTemporaryBytesPerInputByte,
                               "UTF8_SUBSTRING temporary"),
        "UTF8_SUBSTRING temporary");
    return CheckedPayloadAdd(
        result,
        CheckedPayloadMultiply(row_count, kSubstringTemporaryBytesPerRow,
                               "UTF8_SUBSTRING temporary"),
        "UTF8_SUBSTRING temporary");
}

int64_t SubstringOutputPayload(int64_t row_count,
                               int64_t output_byte_count) {
    auto result = CheckedPayloadMultiply(
        CheckedPayloadAdd(row_count, 1, "UTF8_SUBSTRING output"),
        static_cast<int64_t>(sizeof(int64_t)), "UTF8_SUBSTRING output");
    result = CheckedPayloadAdd(result, output_byte_count,
                               "UTF8_SUBSTRING output");
    return CheckedPayloadAdd(result, row_count,
                             "UTF8_SUBSTRING output");
}

const TqexBatchColumn &ValidateInput(
    const tqex_string_transform_state *state, const tqex_batch_state *batch,
    int32_t input_slot) {
    if (!state || !batch) {
        throw std::invalid_argument(
            "string transform state and resident batch must not be null");
    }
    if (batch->device != state->device) {
        throw std::invalid_argument(
            "resident string batch and transform devices differ");
    }
    if (input_slot < 0 ||
        static_cast<size_t>(input_slot) >= batch->columns.size()) {
        throw std::out_of_range(
            "resident string transform input slot is out of range");
    }
    const auto &column = batch->columns[static_cast<size_t>(input_slot)];
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.offsets.defined() || !column.bytes.defined()) {
        throw std::invalid_argument(
            "resident string transform input is not a complete VARCHAR column");
    }
    if (column.offsets.device() != state->device ||
        column.bytes.device() != state->device ||
        column.offsets.scalar_type() != at::kLong ||
        column.bytes.scalar_type() != at::kByte ||
        column.offsets.numel() != batch->row_count + 1 ||
        column.offsets.dim() != 1 || column.bytes.dim() != 1) {
        throw std::invalid_argument(
            "resident VARCHAR offsets or bytes have an invalid layout");
    }
    if (!column.validity.defined() ||
        column.validity.device() != state->device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "resident VARCHAR validity must be a row-aligned BOOL tensor");
    }
    if (!batch->selection.defined() ||
        batch->selection.device() != state->device ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "resident batch selection must be a row-aligned BOOL tensor");
    }
    return column;
}

void ReserveOutputSlot(const tqex_batch_state *batch, int32_t *output_slot) {
    if (!output_slot) {
        throw std::invalid_argument(
            "resident string transform output slot must not be null");
    }
    if (batch->columns.size() >=
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error(
            "resident batch column count exceeds int32 range");
    }
}

// Exact old-TQEX length semantics: one character for every byte that is not a
// UTF-8 continuation byte. This deliberately does not validate lead bytes.
at::Tensor Utf8CodepointLength(const TqexBatchColumn &column) {
    const auto row_count = column.offsets.numel() - 1;
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(column.offsets.device());
    auto starts = column.offsets.narrow(0, 0, row_count);
    auto row_ends = column.offsets.narrow(0, 1, row_count);
    auto byte_lengths = row_ends - starts;
    auto continuation_counts = at::zeros({row_count}, long_options);

    for (int64_t byte_begin = 0; byte_begin < column.bytes.numel();
         byte_begin += kByteChunk) {
        const auto byte_count =
            std::min(kByteChunk, column.bytes.numel() - byte_begin);
        auto chunk = column.bytes.narrow(0, byte_begin, byte_count);
        auto continuation_positions =
            at::bitwise_and(chunk, at::Scalar(int64_t(0xC0)))
                .eq(0x80)
                .nonzero()
                .reshape({-1})
                .to(at::kLong);
        if (continuation_positions.numel() == 0) {
            continue;
        }
        auto absolute_positions = continuation_positions + byte_begin;
        auto row_ids =
            at::searchsorted(row_ends, absolute_positions, false, true);
        continuation_counts.index_add_(0, row_ids, at::ones_like(row_ids));
    }
    return byte_lengths - continuation_counts;
}

struct DomainSlices {
    at::Tensor starts;
    at::Tensor lengths;
};

at::Tensor ShiftMaskRight(const at::Tensor &mask, int64_t distance) {
    const auto count = mask.numel();
    auto prefix = at::zeros(
        {std::min(distance, count)},
        at::TensorOptions().dtype(at::kBool).device(mask.device()));
    if (count <= distance) {
        return prefix;
    }
    return at::cat({prefix, mask.narrow(0, 0, count - distance)}, 0);
}

at::Tensor ShiftBytesLeft(const at::Tensor &bytes, int64_t distance) {
    const auto count = bytes.numel();
    auto suffix = at::zeros(
        {std::min(distance, count)},
        at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    if (count <= distance) {
        return suffix;
    }
    return at::cat({bytes.narrow(0, distance, count - distance), suffix}, 0);
}

void RequireUtf8LeadFitsRow(const at::Tensor &lead_mask,
                            const at::Tensor &row_ends, int64_t width) {
    auto positions = lead_mask.nonzero().reshape({-1}).to(at::kLong);
    if (positions.numel() == 0) {
        return;
    }
    auto rows = at::searchsorted(row_ends, positions, false, true);
    auto fits = positions.le(row_ends.index_select(0, rows) - width);
    if (!fits.all().item<bool>()) {
        throw std::invalid_argument(
            "UTF8_SUBSTRING input contains truncated UTF-8");
    }
}

at::Tensor StrictUtf8CodepointStarts(const TqexBatchColumn &column) {
    const auto byte_count = column.bytes.numel();
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(column.bytes.device());
    if (byte_count == 0) {
        return at::empty({0}, bool_options);
    }

    auto bytes = column.bytes.to(at::kLong);
    auto ascii = bytes.le(0x7F);
    auto continuation = bytes.ge(0x80).logical_and(bytes.le(0xBF));
    auto lead2 = bytes.ge(0xC2).logical_and(bytes.le(0xDF));
    auto lead3 = bytes.ge(0xE0).logical_and(bytes.le(0xEF));
    auto lead4 = bytes.ge(0xF0).logical_and(bytes.le(0xF4));

    auto next1 = ShiftBytesLeft(bytes, 1);
    auto next2 = ShiftBytesLeft(bytes, 2);
    auto next3 = ShiftBytesLeft(bytes, 3);
    auto next1_cont = next1.ge(0x80).logical_and(next1.le(0xBF));
    auto next2_cont = next2.ge(0x80).logical_and(next2.le(0xBF));
    auto next3_cont = next3.ge(0x80).logical_and(next3.le(0xBF));

    auto valid_lead2 = lead2.logical_and(next1_cont);
    auto valid_lead3 = lead3.logical_and(next1_cont).logical_and(next2_cont);
    valid_lead3 = valid_lead3.logical_and(
        bytes.ne(0xE0).logical_or(next1.ge(0xA0)));
    valid_lead3 = valid_lead3.logical_and(
        bytes.ne(0xED).logical_or(next1.le(0x9F)));
    auto valid_lead4 = lead4.logical_and(next1_cont)
                           .logical_and(next2_cont)
                           .logical_and(next3_cont);
    valid_lead4 = valid_lead4.logical_and(
        bytes.ne(0xF0).logical_or(next1.ge(0x90)));
    valid_lead4 = valid_lead4.logical_and(
        bytes.ne(0xF4).logical_or(next1.le(0x8F)));

    auto expected_continuation =
        ShiftMaskRight(lead2.logical_or(lead3).logical_or(lead4), 1)
            .logical_or(ShiftMaskRight(lead3.logical_or(lead4), 2))
            .logical_or(ShiftMaskRight(lead4, 3));
    auto valid = ascii.logical_or(valid_lead2)
                     .logical_or(valid_lead3)
                     .logical_or(valid_lead4)
                     .logical_or(continuation.logical_and(
                         expected_continuation));

    auto row_ends = column.offsets.narrow(0, 1, column.offsets.numel() - 1);
    RequireUtf8LeadFitsRow(lead2, row_ends, 2);
    RequireUtf8LeadFitsRow(lead3, row_ends, 3);
    RequireUtf8LeadFitsRow(lead4, row_ends, 4);
    if (!valid.all().item<bool>()) {
        throw std::invalid_argument(
            "UTF8_SUBSTRING input contains malformed UTF-8");
    }
    return ascii.logical_or(lead2).logical_or(lead3).logical_or(lead4);
}

DomainSlices Utf8SubstringSlices(const TqexBatchColumn &column,
                                 int64_t start, int64_t length) {
    const auto row_count = column.offsets.numel() - 1;
    auto row_starts = column.offsets.narrow(0, 0, row_count);
    auto row_ends = column.offsets.narrow(0, 1, row_count);
    if (row_count == 0) {
        return {row_starts, row_starts};
    }

    auto codepoint_starts = StrictUtf8CodepointStarts(column);
    auto codepoint_positions =
        codepoint_starts.nonzero().reshape({-1}).to(at::kLong);
    auto row_codepoint_begin =
        at::searchsorted(codepoint_positions, row_starts, false, false);
    auto row_codepoint_end =
        at::searchsorted(codepoint_positions, row_ends, false, false);
    auto row_codepoint_count = row_codepoint_end - row_codepoint_begin;
    const auto start_ordinal = start - 1;
    const auto end_ordinal = start_ordinal + length;
    auto has_start = row_codepoint_count.gt(start_ordinal);

    auto padded_positions = at::cat(
        {codepoint_positions,
         at::zeros({1}, at::TensorOptions()
                            .dtype(at::kLong)
                            .device(column.offsets.device()))},
        0);
    auto start_indices = row_codepoint_begin + at::where(
        has_start, at::full_like(row_codepoint_begin, start_ordinal),
        at::zeros_like(row_codepoint_begin));
    auto safe_start_indices = at::where(
        has_start, start_indices,
        at::full_like(start_indices, codepoint_positions.numel()));
    auto substring_starts = at::where(
        has_start, padded_positions.index_select(0, safe_start_indices),
        row_ends);

    auto bounded_end_ordinal = at::minimum(
        row_codepoint_count,
        at::full_like(row_codepoint_count, end_ordinal));
    auto end_before_row =
        has_start.logical_and(bounded_end_ordinal.lt(row_codepoint_count));
    auto end_indices = row_codepoint_begin + bounded_end_ordinal;
    auto safe_end_indices = at::where(
        end_before_row, end_indices,
        at::full_like(end_indices, codepoint_positions.numel()));
    auto substring_ends = at::where(
        end_before_row, padded_positions.index_select(0, safe_end_indices),
        row_ends);
    return {substring_starts, substring_ends - substring_starts};
}

at::Tensor GatherFixedWidth(const at::Tensor &bytes, const at::Tensor &starts,
                            const at::Tensor &lengths, int64_t width) {
    const auto row_count = starts.numel();
    if (row_count == 0) {
        return at::empty(
            {0, width},
            at::TensorOptions().dtype(at::kByte).device(bytes.device()));
    }
    if (bytes.numel() == 0) {
        return at::zeros(
            {row_count, width},
            at::TensorOptions().dtype(at::kByte).device(bytes.device()));
    }
    auto relative = at::arange(
        width, at::TensorOptions().dtype(at::kLong).device(bytes.device()));
    auto safe_last = (lengths - 1).clamp_min(0).unsqueeze(1);
    auto safe_relative = at::minimum(relative.unsqueeze(0), safe_last);
    auto indices = (starts.unsqueeze(1) + safe_relative)
                       .clamp_max(bytes.numel() - 1)
                       .reshape({-1});
    return bytes.index_select(0, indices).reshape({row_count, width});
}

void DetectSchemes(const at::Tensor &starts, const at::Tensor &lengths,
                   const at::Tensor &bytes, at::Tensor *is_http,
                   at::Tensor *is_https) {
    const auto row_count = starts.numel();
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(bytes.device());
    *is_http = at::zeros({row_count}, bool_options);
    *is_https = at::zeros({row_count}, bool_options);
    for (int64_t row_begin = 0; row_begin < row_count;
         row_begin += kRowChunk) {
        const auto count = std::min(kRowChunk, row_count - row_begin);
        auto chunk_lengths = lengths.narrow(0, row_begin, count);
        auto chars = GatherFixedWidth(
            bytes, starts.narrow(0, row_begin, count), chunk_lengths, 8);
        auto http = chunk_lengths.ge(7)
                        .logical_and(chars.select(1, 0).eq('h'))
                        .logical_and(chars.select(1, 1).eq('t'))
                        .logical_and(chars.select(1, 2).eq('t'))
                        .logical_and(chars.select(1, 3).eq('p'))
                        .logical_and(chars.select(1, 4).eq(':'))
                        .logical_and(chars.select(1, 5).eq('/'))
                        .logical_and(chars.select(1, 6).eq('/'));
        auto https = chunk_lengths.ge(8)
                         .logical_and(chars.select(1, 0).eq('h'))
                         .logical_and(chars.select(1, 1).eq('t'))
                         .logical_and(chars.select(1, 2).eq('t'))
                         .logical_and(chars.select(1, 3).eq('p'))
                         .logical_and(chars.select(1, 4).eq('s'))
                         .logical_and(chars.select(1, 5).eq(':'))
                         .logical_and(chars.select(1, 6).eq('/'))
                         .logical_and(chars.select(1, 7).eq('/'));
        is_http->narrow(0, row_begin, count).copy_(http);
        is_https->narrow(0, row_begin, count).copy_(https);
    }
}

at::Tensor DetectWww(const at::Tensor &starts, const at::Tensor &lengths,
                     const at::Tensor &bytes, const at::Tensor &domain_start) {
    const auto row_count = starts.numel();
    auto has_www = at::zeros(
        {row_count},
        at::TensorOptions().dtype(at::kBool).device(bytes.device()));
    for (int64_t row_begin = 0; row_begin < row_count;
         row_begin += kRowChunk) {
        const auto count = std::min(kRowChunk, row_count - row_begin);
        auto chunk_domain = domain_start.narrow(0, row_begin, count);
        auto chunk_lengths = lengths.narrow(0, row_begin, count);
        auto chars = GatherFixedWidth(
            bytes,
            starts.narrow(0, row_begin, count) + chunk_domain,
            (chunk_lengths - chunk_domain).clamp_min(0), 4);
        auto matched = chunk_lengths.ge(chunk_domain + 4)
                           .logical_and(chars.select(1, 0).eq('w'))
                           .logical_and(chars.select(1, 1).eq('w'))
                           .logical_and(chars.select(1, 2).eq('w'))
                           .logical_and(chars.select(1, 3).eq('.'));
        has_www.narrow(0, row_begin, count).copy_(matched);
    }
    return has_www;
}

DomainSlices ClickBenchRefererDomain(const TqexBatchColumn &column) {
    const auto row_count = column.offsets.numel() - 1;
    auto starts = column.offsets.narrow(0, 0, row_count);
    auto row_ends = column.offsets.narrow(0, 1, row_count);
    auto lengths = row_ends - starts;
    if (row_count == 0) {
        return {starts, lengths};
    }

    at::Tensor is_http;
    at::Tensor is_https;
    DetectSchemes(starts, lengths, column.bytes, &is_http, &is_https);
    auto has_scheme = is_http.logical_or(is_https);
    auto domain_start = at::where(
        is_https, at::full_like(lengths, 8), at::full_like(lengths, 7));

    // Keep master's tensorized first-slash strategy. DuckDB/RE2 permits LF in
    // the [^/]+ host capture, but '.' does not consume LF in the path, so only
    // an LF after the first slash makes the anchored full match fail.
    auto first_slash = lengths.clone();
    auto last_newline = at::full(
        {row_count}, -1,
        at::TensorOptions().dtype(at::kLong).device(column.bytes.device()));
    for (int64_t byte_begin = 0; byte_begin < column.bytes.numel();
         byte_begin += kByteChunk) {
        const auto byte_count =
            std::min(kByteChunk, column.bytes.numel() - byte_begin);
        auto chunk = column.bytes.narrow(0, byte_begin, byte_count);

        auto newline_positions =
            chunk.eq('\n').nonzero().reshape({-1}).to(at::kLong);
        if (newline_positions.numel() > 0) {
            auto absolute = newline_positions + byte_begin;
            auto rows = at::searchsorted(row_ends, absolute, false, true);
            auto relative = absolute - starts.index_select(0, rows);
            last_newline.scatter_reduce_(0, rows, relative, "amax", true);
        }

        auto slash_positions =
            chunk.eq('/').nonzero().reshape({-1}).to(at::kLong);
        if (slash_positions.numel() == 0) {
            continue;
        }
        auto absolute = slash_positions + byte_begin;
        auto rows = at::searchsorted(row_ends, absolute, false, true);
        auto relative = absolute - starts.index_select(0, rows);
        auto candidates = has_scheme.index_select(0, rows).logical_and(
            relative.ge(domain_start.index_select(0, rows)));
        auto candidate_indices = candidates.nonzero().reshape({-1});
        if (candidate_indices.numel() > 0) {
            auto candidate_rows = rows.index_select(0, candidate_indices);
            auto candidate_relative =
                relative.index_select(0, candidate_indices);
            first_slash.scatter_reduce_(0, candidate_rows,
                                        candidate_relative, "amin", true);
        }
    }

    auto has_www =
        DetectWww(starts, lengths, column.bytes, domain_start);
    // RE2 may backtrack out of (?:www\.)? when no non-empty capture follows;
    // preserve the old TQEX result `www.` for http://www./x.
    auto skip_www =
        has_www.logical_and(first_slash.gt(domain_start + 4));
    auto host_start =
        at::where(skip_www, domain_start + 4, domain_start);
    auto matched = has_scheme.logical_and(first_slash.lt(lengths))
                       .logical_and(first_slash.gt(host_start))
                       .logical_and(last_newline.le(first_slash));

    return {
        starts + at::where(matched, host_start, at::zeros_like(lengths)),
        at::where(matched, first_slash - host_start, lengths),
    };
}

std::pair<at::Tensor, at::Tensor> CompactSlices(
    const at::Tensor &source_bytes, const DomainSlices &slices) {
    const auto row_count = slices.starts.numel();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(source_bytes.device());
    auto cumulative = at::cumsum(slices.lengths, 0);
    auto output_offsets = at::cat({at::zeros({1}, long_options), cumulative}, 0);
    if (row_count == 0) {
        return {output_offsets,
                at::empty({0}, at::TensorOptions()
                                   .dtype(at::kByte)
                                   .device(source_bytes.device()))};
    }

    // One scalar synchronizes allocation size; no string payload leaves the
    // device. Destination-to-source row maps stay byte-chunk bounded.
    const auto output_byte_count =
        cumulative.narrow(0, row_count - 1, 1).item<int64_t>();
    auto output_bytes = at::empty(
        {output_byte_count},
        at::TensorOptions().dtype(at::kByte).device(source_bytes.device()));
    if (output_byte_count == 0) {
        return {output_offsets, output_bytes};
    }
    auto output_ends = output_offsets.narrow(0, 1, row_count);
    for (int64_t byte_begin = 0; byte_begin < output_byte_count;
         byte_begin += kByteChunk) {
        const auto byte_count =
            std::min(kByteChunk, output_byte_count - byte_begin);
        auto destination = at::arange(byte_begin, byte_begin + byte_count,
                                      long_options);
        auto rows =
            at::searchsorted(output_ends, destination, false, true);
        auto within_row =
            destination - output_offsets.index_select(0, rows);
        auto source_positions =
            slices.starts.index_select(0, rows) + within_row;
        output_bytes.narrow(0, byte_begin, byte_count)
            .copy_(source_bytes.index_select(0, source_positions));
    }
    return {output_offsets, output_bytes};
}

void AppendLengthColumn(tqex_batch_state *batch,
                        const TqexBatchColumn &input, int32_t *output_slot) {
    TqexBatchColumn output;
    output.scalar_type = TQEX_BATCH_SCALAR_INT64;
    output.values = Utf8CodepointLength(input);
    output.validity = input.validity.clone();
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(output));
}

void AppendDictionaryLengthColumn(
    tqex_batch_state *batch, const TqexBatchColumn &input,
    const at::Tensor &category_lengths, int32_t *output_slot) {
    TqexBatchColumn output;
    output.scalar_type = TQEX_BATCH_SCALAR_INT64;
    if (category_lengths.numel() == 0) {
        output.values = at::zeros(
            {batch->row_count},
            at::TensorOptions().dtype(at::kLong).device(batch->device));
    } else {
        auto safe_codes = at::where(
            input.validity, input.dictionary_codes,
            at::zeros_like(input.dictionary_codes));
        output.values = category_lengths.index_select(
            0, safe_codes.to(at::kLong));
    }
    output.validity = input.validity.clone();
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(output));
}

void AppendDomainColumn(tqex_batch_state *batch,
                        const TqexBatchColumn &input, int32_t *output_slot) {
    auto slices = ClickBenchRefererDomain(input);
    auto compact = CompactSlices(input.bytes, slices);
    TqexBatchColumn output;
    output.scalar_type = TQEX_BATCH_SCALAR_STRING;
    output.offsets = std::move(compact.first);
    output.bytes = std::move(compact.second);
    output.validity = input.validity.clone();
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(output));
}

void AppendSubstringColumn(const tqex_string_transform_state &state,
                           tqex_batch_state *batch,
                           const TqexBatchColumn &input,
                           int32_t *output_slot) {
    const auto row_count = batch->row_count;
    const auto temporary_payload =
        SubstringTemporaryPayloadUpper(row_count, input.bytes.numel());
    if (temporary_payload > state.max_temporary_payload_bytes) {
        throw std::invalid_argument(
            "UTF8_SUBSTRING temporary payload budget exceeded: requires " +
            std::to_string(temporary_payload) + " bytes, budget is " +
            std::to_string(state.max_temporary_payload_bytes));
    }

    auto slices = Utf8SubstringSlices(input, state.start, state.length);
    const auto output_byte_count =
        slices.lengths.sum().item<int64_t>();
    const auto output_payload =
        SubstringOutputPayload(row_count, output_byte_count);
    if (output_payload > state.max_output_payload_bytes) {
        throw std::invalid_argument(
            "UTF8_SUBSTRING output payload budget exceeded: requires " +
            std::to_string(output_payload) + " bytes, budget is " +
            std::to_string(state.max_output_payload_bytes));
    }

    auto compact = CompactSlices(input.bytes, slices);
    if (compact.second.numel() != output_byte_count) {
        throw std::runtime_error(
            "UTF8_SUBSTRING compact output byte count is inconsistent");
    }
    TqexBatchColumn output;
    output.scalar_type = TQEX_BATCH_SCALAR_STRING;
    output.offsets = std::move(compact.first);
    output.bytes = std::move(compact.second);
    output.validity = input.validity.clone();
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(output));
}

} // namespace

extern "C" uint32_t tqex_string_transform_c_api_version(void) {
    return TQEX_STRING_TRANSFORM_C_API_VERSION;
}

extern "C" int32_t tqex_string_transform_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        const auto device = ResolveDevice(device_index);
        auto probe =
            at::ones({1}, at::TensorOptions().dtype(at::kLong).device(device));
        (void)probe.sum().item<int64_t>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native string transform backend error");
        return 0;
    }
}

extern "C" int32_t tqex_string_transform_state_create(
    const tqex_string_transform_spec *spec, int32_t device_index,
    tqex_string_transform_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!spec || !state) {
            throw std::invalid_argument(
                "string transform spec and state output must not be null");
        }
        if (!IsSupportedKind(spec->kind)) {
            throw std::invalid_argument("unsupported string transform kind");
        }
        if (spec->reserved != 0) {
            throw std::invalid_argument(
                "string transform reserved field must be zero");
        }
        if (spec->kind == TQEX_STRING_TRANSFORM_UTF8_SUBSTRING) {
            if (spec->start <= 0) {
                throw std::invalid_argument(
                    "UTF8_SUBSTRING start must be positive");
            }
            if (spec->length < 0) {
                throw std::invalid_argument(
                    "UTF8_SUBSTRING length must be non-negative");
            }
            if (spec->max_output_payload_bytes < 0 ||
                spec->max_temporary_payload_bytes < 0) {
                throw std::invalid_argument(
                    "UTF8_SUBSTRING payload budgets must be non-negative");
            }
            if (spec->start - 1 >
                std::numeric_limits<int64_t>::max() - spec->length) {
                throw std::invalid_argument(
                    "UTF8_SUBSTRING start plus length exceeds int64 range");
            }
        } else if (spec->start != 0 || spec->length != 0 ||
                   spec->max_output_payload_bytes != 0 ||
                   spec->max_temporary_payload_bytes != 0) {
            throw std::invalid_argument(
                "non-substring transform parameters must be zero");
        }
        auto created = std::make_unique<tqex_string_transform_state>(
            spec->kind, spec->start, spec->length,
            spec->max_output_payload_bytes,
            spec->max_temporary_payload_bytes,
            ResolveDevice(device_index));
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native string transform creation error");
        return 1;
    }
}

extern "C" int32_t tqex_string_transform_state_evaluate_batch(
    const tqex_string_transform_state *state, tqex_batch_state *batch,
    int32_t input_slot, int32_t *output_slot, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        const auto &input = ValidateInput(state, batch, input_slot);
        ReserveOutputSlot(batch, output_slot);
        if (state->kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH) {
            AppendLengthColumn(batch, input, output_slot);
        } else if (state->kind ==
                   TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN) {
            AppendDomainColumn(batch, input, output_slot);
        } else if (state->kind ==
                   TQEX_STRING_TRANSFORM_UTF8_SUBSTRING) {
            AppendSubstringColumn(*state, batch, input, output_slot);
        } else {
            throw std::invalid_argument("unsupported string transform kind");
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown resident string transform error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_transform_state_evaluate_dictionary_batch(
    const tqex_string_transform_state *state,
    tqex_string_dictionary_state *dictionary, tqex_batch_state *batch,
    int32_t input_slot, int64_t max_transform_lut_cache_bytes,
    int32_t *output_slot, int32_t *used_transform_lut, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    if (used_transform_lut) {
        *used_transform_lut = 0;
    }
    try {
        if (!used_transform_lut) {
            throw std::invalid_argument(
                "string transform LUT usage output must not be null");
        }
        if (max_transform_lut_cache_bytes < 0) {
            throw std::invalid_argument(
                "max_transform_lut_cache_bytes must be non-negative");
        }
        const auto &input = ValidateInput(state, batch, input_slot);
        ReserveOutputSlot(batch, output_slot);

        at::Tensor transform_lut;
        if (state->kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH) {
            const auto domain = TqexQueryDictionaryDomain(input);
            const auto authoritative =
                domain.semantics ==
                    TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
                domain.id != 0 && domain.cardinality >= 0 &&
                input.dictionary_codes.defined() &&
                input.dictionary_codes.scalar_type() == at::kInt &&
                input.dictionary_codes.device() == state->device &&
                input.dictionary_codes.numel() == batch->row_count;
            bool codes_in_range = authoritative;
            if (codes_in_range && batch->row_count > 0) {
                auto invalid_codes = input.validity.logical_and(
                    input.dictionary_codes.lt(0).logical_or(
                        input.dictionary_codes.ge(domain.cardinality)));
                codes_in_range = !invalid_codes.any().item<bool>();
            }
            if (codes_in_range) {
                auto acquired = TqexStringDictionaryAcquireTransformLut(
                    dictionary, domain, state->device,
                    "transform:utf8-codepoint-length:v1", at::kLong,
                    static_cast<int64_t>(sizeof(int64_t)),
                    max_transform_lut_cache_bytes,
                    [&](const at::Tensor &category_offsets,
                        const at::Tensor &category_bytes) {
                        TqexBatchColumn categories;
                        categories.scalar_type = TQEX_BATCH_SCALAR_STRING;
                        categories.offsets = category_offsets;
                        categories.bytes = category_bytes;
                        return Utf8CodepointLength(categories).contiguous();
                    });
                transform_lut = std::move(acquired.values);
            }
        }

        if (transform_lut.defined()) {
            AppendDictionaryLengthColumn(
                batch, input, transform_lut, output_slot);
            *used_transform_lut = 1;
            return 0;
        }
        if (!input.string_raw_payload_complete) {
            throw std::runtime_error(
                "dictionary transform LUT is unavailable and raw VARCHAR payload is unavailable");
        }
        if (state->kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH) {
            AppendLengthColumn(batch, input, output_slot);
        } else if (state->kind ==
                   TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN) {
            AppendDomainColumn(batch, input, output_slot);
        } else if (state->kind == TQEX_STRING_TRANSFORM_UTF8_SUBSTRING) {
            AppendSubstringColumn(*state, batch, input, output_slot);
        } else {
            throw std::invalid_argument("unsupported string transform kind");
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown resident dictionary string transform error");
        return 1;
    }
}

extern "C" void tqex_string_transform_state_destroy(
    tqex_string_transform_state *state) {
    delete state;
}
