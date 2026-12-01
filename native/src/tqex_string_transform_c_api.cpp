// SPDX-License-Identifier: Apache-2.0
#include "tqex_string_transform_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_string_dictionary_internal.hpp"
#include "tqex_string_tcr_internal.hpp"

#include <ATen/ATen.h>

#if defined(TQEX_ROCM_STRING_KERNELS)
#include "tqex_rocm_string_kernels.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct TqexStringTransformDictionaryPayload {
    TqexDictionaryDomain source_domain;
    uint64_t derived_domain_id = 0;
    int32_t transform_kind = 0;
    at::Device device = at::Device(at::kCPU);
    at::Tensor source_to_derived;
    at::Tensor source_lengths;
    at::Tensor derived_offsets;
    at::Tensor derived_bytes;
    int64_t resident_payload_bytes = 0;
};

struct tqex_string_transform_dictionary_result {
    explicit tqex_string_transform_dictionary_result(
        std::shared_ptr<const TqexStringTransformDictionaryPayload> payload_p)
        : payload(std::move(payload_p)) {
    }

    std::shared_ptr<const TqexStringTransformDictionaryPayload> payload;
};

struct tqex_string_transform_dictionary_selected_export {
    std::vector<int64_t> offsets {0};
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> validity;
};

struct tqex_string_transform_state {
    tqex_string_transform_state(int32_t kind_p, int64_t start_p,
                                int64_t length_p,
                                int64_t max_output_payload_bytes_p,
                                int64_t max_temporary_payload_bytes_p,
                                at::Device device_p, uint64_t instance_id_p)
        : kind(kind_p), start(start_p), length(length_p),
          max_output_payload_bytes(max_output_payload_bytes_p),
          max_temporary_payload_bytes(max_temporary_payload_bytes_p),
          device(std::move(device_p)), instance_id(instance_id_p) {
    }

    int32_t kind;
    int64_t start;
    int64_t length;
    int64_t max_output_payload_bytes;
    int64_t max_temporary_payload_bytes;
    at::Device device;
    uint64_t instance_id;
    mutable std::mutex dictionary_result_mutex;
    mutable std::vector<
        std::shared_ptr<const TqexStringTransformDictionaryPayload>>
        dictionary_results;
};

namespace {

// All byte-to-row maps are bounded by this chunk. In particular, neither
// transform creates the old global INT64 row-id tensor for the whole payload.
constexpr int64_t kByteChunk = 1LL << 20;
constexpr int64_t kRowChunk = 1LL << 18;
constexpr int64_t kSubstringTemporaryBaseBytes = 4096;
constexpr int64_t kSubstringTemporaryBytesPerInputByte = 96;
constexpr int64_t kSubstringTemporaryBytesPerRow = 160;
std::atomic<uint64_t> g_next_transform_state_instance_id {1};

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
           kind == TQEX_STRING_TRANSFORM_UTF8_SUBSTRING ||
           kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH;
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

#if defined(TQEX_ROCM_STRING_KERNELS)
bool UseRocmStringRows(const TqexBatchColumn &column) {
    return column.bytes.is_cuda() && column.bytes.is_contiguous() &&
           column.offsets.is_contiguous();
}

#endif

// Exact old-TQEX length semantics: one character for every byte that is not a
// UTF-8 continuation byte. This deliberately does not validate lead bytes.
at::Tensor Utf8CodepointLength(const TqexBatchColumn &column) {
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (UseRocmStringRows(column)) {
        at::Tensor lengths;
        RunRocmStringRows(column.offsets, column.bytes, nullptr, nullptr, &lengths);
        return lengths;
    }
#endif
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

DomainSlices ClickBenchRefererDomain(
    const TqexBatchColumn &column,
    at::Tensor *utf8_codepoint_lengths = nullptr) {
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (UseRocmStringRows(column)) {
        DomainSlices slices;
        RunRocmStringRows(column.offsets, column.bytes, &slices.starts, &slices.lengths,
                          utf8_codepoint_lengths);
        return slices;
    }
#endif
    const auto row_count = column.offsets.numel() - 1;
    auto starts = column.offsets.narrow(0, 0, row_count);
    auto row_ends = column.offsets.narrow(0, 1, row_count);
    auto lengths = row_ends - starts;
    at::Tensor continuation_counts;
    if (utf8_codepoint_lengths) {
        continuation_counts = at::zeros_like(lengths);
    }
    if (row_count == 0) {
        if (utf8_codepoint_lengths) {
            *utf8_codepoint_lengths = lengths;
        }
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

        if (utf8_codepoint_lengths) {
            auto continuation_positions =
                at::bitwise_and(chunk, at::Scalar(int64_t(0xC0)))
                    .eq(0x80)
                    .nonzero()
                    .reshape({-1})
                    .to(at::kLong);
            if (continuation_positions.numel() > 0) {
                auto absolute = continuation_positions + byte_begin;
                auto rows =
                    at::searchsorted(row_ends, absolute, false, true);
                continuation_counts.index_add_(
                    0, rows, at::ones_like(rows));
            }
        }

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

    if (utf8_codepoint_lengths) {
        *utf8_codepoint_lengths = lengths - continuation_counts;
    }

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

bool SameDictionaryDomain(const TqexDictionaryDomain &left,
                          const TqexDictionaryDomain &right) {
    return left.id == right.id &&
           left.cardinality == right.cardinality &&
           left.semantics == right.semantics;
}

uint64_t DerivedDomainId(const TqexDictionaryDomain &source_domain,
                         int32_t transform_kind) {
    // SplitMix64 over the complete lineage discriminator. The lineage fields
    // remain authoritative; this non-zero id is its compact query-local tag.
    uint64_t value = source_domain.id;
    value ^= static_cast<uint64_t>(
                 static_cast<uint32_t>(transform_kind))
             << 32;
    value ^= static_cast<uint64_t>(
        TQEX_STRING_TRANSFORM_DICTIONARY_LINEAGE_VERSION);
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return value == 0 ? 1 : value;
}

int64_t DictionaryResultPayloadBytes(
    const TqexStringTransformDictionaryPayload &payload) {
    auto total = int64_t {0};
    for (const auto &tensor : {
             payload.source_to_derived, payload.source_lengths,
             payload.derived_offsets, payload.derived_bytes}) {
        total = CheckedPayloadAdd(
            total, tqex::string_tcr::TensorPayloadBytes(tensor),
            "string transform dictionary result");
    }
    return total;
}

std::shared_ptr<TqexStringTransformDictionaryPayload>
BuildRefererDictionaryPayload(
    const TqexDictionaryDomain &source_domain,
    const at::Tensor &category_offsets, const at::Tensor &category_bytes,
    const at::Device &device, int64_t max_resident_payload_bytes) {
    if (category_offsets.numel() != source_domain.cardinality + 1) {
        throw std::runtime_error(
            "authoritative dictionary category cardinality changed during transform preparation");
    }
    TqexBatchColumn source_categories;
    source_categories.scalar_type = TQEX_BATCH_SCALAR_STRING;
    source_categories.offsets = category_offsets;
    source_categories.bytes = category_bytes;

    at::Tensor source_lengths;
    auto slices = ClickBenchRefererDomain(
        source_categories, &source_lengths);
    auto transformed = CompactSlices(category_bytes, slices);
    tqex::string_tcr::ResidentStringBuffer transformed_categories {
        std::move(transformed.first), std::move(transformed.second)};
    auto exact = tqex::string_tcr::ExactLexEncode(
        transformed_categories);
    if (exact.representatives.numel() >
        std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error(
            "derived string transform category count exceeds INT32 range");
    }
    auto derived_categories = tqex::string_tcr::GatherStrings(
        transformed_categories.offsets, transformed_categories.bytes,
        exact.representatives);

    auto payload =
        std::make_shared<TqexStringTransformDictionaryPayload>();
    payload->source_domain = source_domain;
    payload->derived_domain_id = DerivedDomainId(
        source_domain, TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN);
    payload->transform_kind =
        TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN;
    payload->device = device;
    payload->source_to_derived = exact.codes.to(at::kInt).contiguous();
    payload->source_lengths = source_lengths.contiguous();
    payload->derived_offsets =
        std::move(derived_categories.offsets);
    payload->derived_bytes = std::move(derived_categories.bytes);
    payload->resident_payload_bytes =
        DictionaryResultPayloadBytes(*payload);
    if (payload->resident_payload_bytes > max_resident_payload_bytes) {
        throw std::runtime_error(
            "string transform dictionary result payload budget exceeded: requires " +
            std::to_string(payload->resident_payload_bytes) +
            " bytes, budget is " +
            std::to_string(max_resident_payload_bytes));
    }
    return payload;
}

const TqexBatchColumn &ValidatePreparedSource(
    const tqex_string_transform_dictionary_result *result,
    const tqex_batch_state *batch, int32_t source_slot) {
    if (!result || !result->payload || !batch) {
        throw std::invalid_argument(
            "dictionary transform result and resident batch must not be null");
    }
    const auto &payload = *result->payload;
    if (batch->device != payload.device) {
        throw std::invalid_argument(
            "resident batch and dictionary transform result devices differ");
    }
    if (source_slot < 0 ||
        static_cast<size_t>(source_slot) >= batch->columns.size()) {
        throw std::out_of_range(
            "dictionary transform source slot is out of range");
    }
    const auto &column =
        batch->columns[static_cast<size_t>(source_slot)];
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.validity.defined() ||
        column.validity.device() != payload.device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.numel() != batch->row_count ||
        !column.dictionary_codes.defined() ||
        column.dictionary_codes.device() != payload.device ||
        column.dictionary_codes.scalar_type() != at::kInt ||
        column.dictionary_codes.numel() != batch->row_count) {
        throw std::invalid_argument(
            "dictionary transform source requires row-aligned authoritative VARCHAR codes and validity");
    }
    const auto domain = TqexQueryDictionaryDomain(column);
    if (!SameDictionaryDomain(domain, payload.source_domain) ||
        domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
        throw std::invalid_argument(
            "dictionary transform source domain lineage mismatch");
    }
    return column;
}

void AppendPreparedLookupColumn(
    tqex_batch_state *batch, const TqexBatchColumn &source,
    const at::Tensor &category_lut, int32_t scalar_type,
    at::ScalarType tensor_type, int32_t *output_slot) {
    ReserveOutputSlot(batch, output_slot);
    TqexBatchColumn output;
    output.scalar_type = scalar_type;
    if (category_lut.numel() == 0) {
        output.values = at::zeros(
            {batch->row_count}, at::TensorOptions()
                                    .dtype(tensor_type)
                                    .device(batch->device));
    } else {
        auto safe_codes = at::where(
            source.validity, source.dictionary_codes,
            at::zeros_like(source.dictionary_codes));
        output.values = category_lut.index_select(
            0, safe_codes.to(at::kLong));
    }
    output.validity = source.validity.clone();
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(output));
}

void AppendLengthColumn(tqex_batch_state *batch, const TqexBatchColumn &input,
                        int32_t kind, int32_t *output_slot) {
    TqexBatchColumn output;
    output.scalar_type = TQEX_BATCH_SCALAR_INT64;
    if (kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH) {
        const auto row_count = input.offsets.numel() - 1;
        output.values = input.offsets.narrow(0, 1, row_count) -
                        input.offsets.narrow(0, 0, row_count);
    } else {
        output.values = Utf8CodepointLength(input);
    }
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
        // Authoritative attachment proves valid codes are in range and NULL
        // codes are canonical zero. INT32 index_select accepts that immutable
        // sidecar directly, without a row-sized mask or INT64 conversion.
        output.values = category_lengths.index_select(
            0, input.dictionary_codes);
    }
    // Batch validity tensors are immutable; keep their shared owner just as
    // resident column pages do rather than copying it for each transform.
    output.validity = input.validity;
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

bool AppendDictionaryDomainColumn(
    const tqex_string_transform_state &state,
    tqex_string_dictionary_state *dictionary, tqex_batch_state *batch,
    const TqexBatchColumn &input, int64_t cache_budget,
    int32_t *output_slot) {
    const auto domain = TqexQueryDictionaryDomain(input);
    TqexStringDictionaryCategorySnapshot categories;
    if (domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        !input.dictionary_codes.defined() ||
        !TqexStringDictionarySnapshotCategories(
            dictionary, domain, state.device, &categories)) {
        return false;
    }
    auto invalid = input.validity.logical_and(
        input.dictionary_codes.lt(0).logical_or(
            input.dictionary_codes.ge(domain.cardinality)));
    if (invalid.any().item<bool>()) {
        return false;
    }
    // These dictionary-owned slices survive SQL re-preparation. Raw output
    // remains complete for generic grouping and MIN consumers.
    DomainSlices built;
    const auto acquire = [&](bool starts) {
        return TqexStringDictionaryAcquireTransformLut(
            dictionary, domain, state.device,
            starts ? "transform:referer-domain:starts:v1"
                   : "transform:referer-domain:lengths:v1",
            at::kLong, sizeof(int64_t), cache_budget,
            [&](const at::Tensor &offsets, const at::Tensor &bytes) {
                if (!built.starts.defined()) {
                    TqexBatchColumn source;
                    source.offsets = offsets;
                    source.bytes = bytes;
                    built = ClickBenchRefererDomain(source);
                }
                return (starts ? built.starts : built.lengths).contiguous();
            });
    };
    auto starts = acquire(true);
    auto lengths = acquire(false);
    if (!starts.values.defined() || !lengths.values.defined()) {
        return false;
    }
    const auto options = at::TensorOptions().dtype(at::kLong).device(state.device);
    DomainSlices rows;
    if (domain.cardinality == 0) {
        rows.starts = at::zeros({batch->row_count}, options);
        rows.lengths = at::zeros_like(rows.starts);
    } else {
        auto codes = at::where(input.validity, input.dictionary_codes,
                               at::zeros_like(input.dictionary_codes)).to(at::kLong);
        rows.starts = starts.values.index_select(0, codes);
        rows.lengths = at::where(input.validity,
                                 lengths.values.index_select(0, codes),
                                 at::zeros({batch->row_count}, options));
    }
    auto compact = CompactSlices(categories.bytes, rows);
    TqexBatchColumn output;
    output.scalar_type = TQEX_BATCH_SCALAR_STRING;
    output.offsets = std::move(compact.first);
    output.bytes = std::move(compact.second);
    output.validity = input.validity.clone();
    auto category_codes = TqexStringDictionaryAcquireTransformLut(
        dictionary, domain, state.device,
        "transform:referer-domain:exact-lex-codes:v1",
        at::kInt, sizeof(int32_t), cache_budget,
        [&](const at::Tensor &, const at::Tensor &bytes) {
            DomainSlices slices {starts.values, lengths.values};
            auto strings = CompactSlices(bytes, slices);
            tqex::string_tcr::ResidentStringBuffer transformed {
                std::move(strings.first), std::move(strings.second)};
            return tqex::string_tcr::ExactLexEncode(transformed)
                .codes.to(at::kInt).contiguous();
        });
    if (category_codes.values.defined()) {
        // The LUT is immutable and dictionary-owned, so its cardinality was
        // computed once at build time. Rereading it here used to force a
        // blocking device reduction on every replay of every morsel.
        const auto cardinality = category_codes.derived_cardinality;
        auto codes = at::zeros({batch->row_count},
            at::TensorOptions().dtype(at::kInt).device(state.device));
        if (domain.cardinality > 0) {
            const auto source_codes = at::where(input.validity,
                input.dictionary_codes, at::zeros_like(input.dictionary_codes));
            codes = at::where(input.validity,
                category_codes.values.index_select(0, source_codes.to(at::kLong)),
                codes);
        }
        TqexAttachValidatedDictionaryDomain(output, std::move(codes),
            {DerivedDomainId(domain, state.kind), cardinality,
             TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1});
    }
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(output));
    return true;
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
            ResolveDevice(device_index),
            g_next_transform_state_instance_id.fetch_add(
                1, std::memory_order_relaxed));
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
        if (state->kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH &&
            !input.string_raw_payload_complete) {
            throw std::invalid_argument("byte length requires raw VARCHAR offsets");
        }
        ReserveOutputSlot(batch, output_slot);
        if (state->kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH ||
            state->kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH) {
            AppendLengthColumn(batch, input, state->kind, output_slot);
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

        if (state->kind == TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN &&
            AppendDictionaryDomainColumn(*state, dictionary, batch, input,
                                         max_transform_lut_cache_bytes,
                                         output_slot)) {
            *used_transform_lut = 1;
            return 0;
        }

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
            // Public attachment validates codes; internal authoritative
            // producers and projections preserve that proof. Rechecking the
            // immutable sidecar here would synchronize every warm execution.
            if (authoritative) {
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
        if (state->kind == TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH ||
            state->kind == TQEX_STRING_TRANSFORM_BYTE_LENGTH) {
            AppendLengthColumn(batch, input, state->kind, output_slot);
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

extern "C" int32_t
tqex_string_transform_state_prepare_dictionary_result(
    const tqex_string_transform_state *state,
    tqex_string_dictionary_state *dictionary,
    const tqex_batch_state *source_batch, int32_t source_slot,
    int64_t max_resident_payload_bytes,
    tqex_string_transform_dictionary_result **result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        *result = nullptr;
    }
    try {
        if (!result) {
            throw std::invalid_argument(
                "dictionary transform result output must not be null");
        }
        if (max_resident_payload_bytes < 0) {
            throw std::invalid_argument(
                "dictionary transform result payload budget must be non-negative");
        }
        if (!state || !dictionary || !source_batch) {
            throw std::invalid_argument(
                "transform state, source dictionary, and resident batch must not be null");
        }
        if (state->kind !=
            TQEX_STRING_TRANSFORM_CLICKBENCH_REFERER_DOMAIN) {
            throw std::invalid_argument(
                "dictionary result preparation requires the ClickBench referer-domain transform");
        }
        const auto &source = ValidateInput(
            state, source_batch, source_slot);
        const auto source_domain = TqexQueryDictionaryDomain(source);
        if (source_domain.semantics !=
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
            source_domain.id == 0 || source_domain.cardinality < 0 ||
            !source.dictionary_codes.defined() ||
            source.dictionary_codes.scalar_type() != at::kInt ||
            source.dictionary_codes.device() != state->device ||
            source.dictionary_codes.numel() != source_batch->row_count) {
            throw std::invalid_argument(
                "dictionary result preparation requires an authoritative source VARCHAR domain");
        }

        std::shared_ptr<const TqexStringTransformDictionaryPayload> payload;
        std::lock_guard<std::mutex> guard(
            state->dictionary_result_mutex);
        for (const auto &candidate : state->dictionary_results) {
            if (candidate->transform_kind == state->kind &&
                SameDictionaryDomain(candidate->source_domain,
                                     source_domain)) {
                if (candidate->resident_payload_bytes >
                    max_resident_payload_bytes) {
                    throw std::runtime_error(
                        "cached string transform dictionary result exceeds the requested payload budget");
                }
                payload = candidate;
                break;
            }
        }
        if (!payload) {
            std::shared_ptr<TqexStringTransformDictionaryPayload> built;
            const auto cache_key =
                std::string("transform:clickbench-referer-domain:v1:state=") +
                std::to_string(state->instance_id) + ":domain=" +
                std::to_string(source_domain.id);
            auto acquired = TqexStringDictionaryAcquireTransformLut(
                dictionary, source_domain, state->device, cache_key,
                at::kInt, static_cast<int64_t>(sizeof(int32_t)),
                max_resident_payload_bytes,
                [&](const at::Tensor &category_offsets,
                    const at::Tensor &category_bytes) {
                    built = BuildRefererDictionaryPayload(
                        source_domain, category_offsets, category_bytes,
                        state->device, max_resident_payload_bytes);
                    return built->source_to_derived;
                });
            if (!acquired.values.defined() || !built) {
                throw std::runtime_error(
                    "dictionary result preparation failed: domain mismatch or payload budget admission rejection");
            }
            built->source_to_derived = std::move(acquired.values);
            payload = built;
            state->dictionary_results.push_back(payload);
        }
        auto prepared =
            std::make_unique<tqex_string_transform_dictionary_result>(
                std::move(payload));
        *result = prepared.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary string transform preparation error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_transform_dictionary_result_apply_codes_batch(
    const tqex_string_transform_dictionary_result *result,
    tqex_batch_state *batch, int32_t source_slot, int32_t *output_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        const auto &source = ValidatePreparedSource(
            result, batch, source_slot);
        AppendPreparedLookupColumn(
            batch, source, result->payload->source_to_derived,
            TQEX_BATCH_SCALAR_INT32, at::kInt, output_slot);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary transform code application error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_transform_dictionary_result_apply_source_lengths_batch(
    const tqex_string_transform_dictionary_result *result,
    tqex_batch_state *batch, int32_t source_slot, int32_t *output_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        const auto &source = ValidatePreparedSource(
            result, batch, source_slot);
        AppendPreparedLookupColumn(
            batch, source, result->payload->source_lengths,
            TQEX_BATCH_SCALAR_INT64, at::kLong, output_slot);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary transform length application error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_transform_dictionary_result_info(
    const tqex_string_transform_dictionary_result *result,
    tqex_string_transform_dictionary_info *info, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (info) {
        *info = {};
    }
    try {
        if (!result || !result->payload || !info) {
            throw std::invalid_argument(
                "dictionary transform result and info output must not be null");
        }
        const auto &payload = *result->payload;
        info->source_domain_id = payload.source_domain.id;
        info->derived_domain_id = payload.derived_domain_id;
        info->source_cardinality = payload.source_domain.cardinality;
        info->derived_cardinality =
            payload.derived_offsets.numel() - 1;
        info->derived_string_bytes = payload.derived_bytes.numel();
        info->resident_payload_bytes = payload.resident_payload_bytes;
        info->source_semantics = payload.source_domain.semantics;
        info->derived_semantics =
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1;
        info->transform_kind = payload.transform_kind;
        info->lineage_version =
            TQEX_STRING_TRANSFORM_DICTIONARY_LINEAGE_VERSION;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary transform result info error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_transform_dictionary_result_copy_categories(
    const tqex_string_transform_dictionary_result *result,
    int64_t *offsets_out, int64_t offsets_capacity,
    uint8_t *bytes_out, int64_t bytes_capacity, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!result || !result->payload) {
            throw std::invalid_argument(
                "dictionary transform result must not be null");
        }
        if (offsets_capacity < 0 || bytes_capacity < 0) {
            throw std::invalid_argument(
                "dictionary transform category capacities must be non-negative");
        }
        const auto required_offsets =
            result->payload->derived_offsets.numel();
        const auto required_bytes = result->payload->derived_bytes.numel();
        if (offsets_capacity < required_offsets ||
            bytes_capacity < required_bytes) {
            throw std::invalid_argument(
                "dictionary transform category output capacity is too small");
        }
        if ((required_offsets > 0 && !offsets_out) ||
            (required_bytes > 0 && !bytes_out)) {
            throw std::invalid_argument(
                "dictionary transform category output buffer must not be null");
        }
        if (required_offsets > 0) {
            auto output_offsets = at::from_blob(
                offsets_out, {required_offsets},
                at::TensorOptions().dtype(at::kLong).device(at::kCPU));
            output_offsets.copy_(result->payload->derived_offsets);
        }
        if (required_bytes > 0) {
            auto output_bytes = at::from_blob(
                bytes_out, {required_bytes},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            output_bytes.copy_(result->payload->derived_bytes);
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary transform category export error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_transform_dictionary_result_export_selected(
    const tqex_string_transform_dictionary_result *result,
    const int32_t *category_codes, const uint8_t *validity,
    int64_t row_count, int64_t max_selected_string_bytes,
    tqex_string_transform_dictionary_selected_export **selected,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (selected) {
        *selected = nullptr;
    }
    try {
        if (!result || !result->payload || !selected) {
            throw std::invalid_argument(
                "dictionary transform result and selected export output must not be null");
        }
        if (row_count < 0 ||
            row_count > static_cast<int64_t>(
                            TQEX_STRING_TRANSFORM_DICTIONARY_SELECTED_MAX_ROWS)) {
            throw std::invalid_argument(
                "dictionary transform selected export row count exceeds 10000");
        }
        if (max_selected_string_bytes < 0) {
            throw std::invalid_argument(
                "dictionary transform selected byte budget must be non-negative");
        }
        if (row_count > 0 && !category_codes) {
            throw std::invalid_argument(
                "dictionary transform selected category codes must not be null");
        }
        const auto &payload = *result->payload;
        const auto long_options = at::TensorOptions()
                                      .dtype(at::kLong)
                                      .device(payload.device);
        const auto bool_options = at::TensorOptions()
                                      .dtype(at::kBool)
                                      .device(payload.device);
        at::Tensor resident_codes;
        at::Tensor resident_validity;
        if (row_count == 0) {
            resident_codes = at::empty({0}, long_options);
            resident_validity = at::empty({0}, bool_options);
        } else {
            auto host_codes = at::from_blob(
                const_cast<int32_t *>(category_codes), {row_count},
                at::TensorOptions().dtype(at::kInt).device(at::kCPU));
            resident_codes = host_codes.to(payload.device, at::kLong);
            if (validity) {
                auto host_validity = at::from_blob(
                    const_cast<uint8_t *>(validity), {row_count},
                    at::TensorOptions().dtype(at::kByte).device(at::kCPU));
                resident_validity =
                    host_validity.to(payload.device, at::kBool);
            } else {
                resident_validity = at::ones({row_count}, bool_options);
            }
        }

        const auto category_count =
            payload.derived_offsets.numel() - 1;
        if (row_count > 0) {
            auto invalid_codes = resident_validity.logical_and(
                resident_codes.lt(0).logical_or(
                    resident_codes.ge(category_count)));
            if (invalid_codes.any().item<bool>()) {
                throw std::invalid_argument(
                    "dictionary transform selected category code is out of range");
            }
        }
        auto safe_codes = at::where(
            resident_validity, resident_codes,
            at::zeros_like(resident_codes));

        tqex::string_tcr::ResidentStringBuffer gathered;
        if (category_count == 0) {
            gathered.offsets = at::zeros({row_count + 1}, long_options);
            gathered.bytes = at::empty(
                {0}, at::TensorOptions()
                         .dtype(at::kByte)
                         .device(payload.device));
        } else {
            auto starts = payload.derived_offsets.index_select(
                0, safe_codes);
            auto lengths = payload.derived_offsets.index_select(
                               0, safe_codes + 1) -
                           starts;
            lengths = at::where(
                resident_validity, lengths, at::zeros_like(lengths));
            const auto selected_byte_count =
                lengths.sum().item<int64_t>();
            if (selected_byte_count > max_selected_string_bytes) {
                throw std::runtime_error(
                    "dictionary transform selected byte budget exceeded: requires " +
                    std::to_string(selected_byte_count) +
                    " bytes, budget is " +
                    std::to_string(max_selected_string_bytes));
            }
            gathered = tqex::string_tcr::GatherStrings(
                payload.derived_offsets, payload.derived_bytes,
                safe_codes, resident_validity);
        }
        if (gathered.bytes.numel() > max_selected_string_bytes) {
            throw std::runtime_error(
                "dictionary transform selected byte budget was exceeded after gather");
        }

        auto created = std::make_unique<
            tqex_string_transform_dictionary_selected_export>();
        created->offsets.resize(static_cast<size_t>(row_count + 1));
        created->bytes.resize(
            static_cast<size_t>(gathered.bytes.numel()));
        created->validity.resize(static_cast<size_t>(row_count));
        auto host_offsets = at::from_blob(
            created->offsets.data(), {row_count + 1},
            at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        host_offsets.copy_(gathered.offsets);
        if (!created->bytes.empty()) {
            auto host_bytes = at::from_blob(
                created->bytes.data(),
                {static_cast<int64_t>(created->bytes.size())},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            host_bytes.copy_(gathered.bytes);
        }
        if (!created->validity.empty()) {
            auto host_validity = at::from_blob(
                created->validity.data(), {row_count},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            host_validity.copy_(resident_validity);
        }
        *selected = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary transform selected export error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_transform_dictionary_selected_export_view(
    const tqex_string_transform_dictionary_selected_export *selected,
    tqex_string_transform_dictionary_selected_view *view, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (view) {
        *view = {};
    }
    try {
        if (!selected || !view) {
            throw std::invalid_argument(
                "dictionary transform selected export and view must not be null");
        }
        view->offsets = selected->offsets.data();
        view->bytes = selected->bytes.empty()
                          ? nullptr
                          : selected->bytes.data();
        view->validity = selected->validity.empty()
                             ? nullptr
                             : selected->validity.data();
        view->row_count =
            static_cast<int64_t>(selected->validity.size());
        view->byte_count =
            static_cast<int64_t>(selected->bytes.size());
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dictionary transform selected view error");
        return 1;
    }
}

extern "C" void
tqex_string_transform_dictionary_selected_export_destroy(
    tqex_string_transform_dictionary_selected_export *selected) {
    delete selected;
}

extern "C" void
tqex_string_transform_dictionary_result_destroy(
    tqex_string_transform_dictionary_result *result) {
    delete result;
}

extern "C" void tqex_string_transform_state_destroy(
    tqex_string_transform_state *state) {
    delete state;
}
