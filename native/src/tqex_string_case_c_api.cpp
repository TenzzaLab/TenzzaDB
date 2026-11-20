// SPDX-License-Identifier: Apache-2.0
#include "tqex_string_case_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_string_case_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

struct tqex_string_case_state {
    explicit tqex_string_case_state(at::Device device_p)
        : device(std::move(device_p)) {
    }

    at::Device device;
};

const at::Device &TqexStringCaseStateDevice(
    const tqex_string_case_state *state) {
    if (!state) {
        throw std::invalid_argument("string CASE state must not be null");
    }
    return state->device;
}

namespace {

// Old TQEX keeps the constant branch as a tensor mask and materializes string
// bytes late. This resident port preserves that design: it first derives the
// CASE mask, then compacts only valid Referer bytes selected by the true branch.
// Byte-to-row maps are bounded, so an 18 MiB string never creates an 18 MiB
// global INT64 position tensor. No operator-owned worker threads are created;
// the query-wide executor is responsible for the configured <=8 CPU cap.
constexpr int64_t kByteChunk = 1LL << 20;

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

void ValidateResidentMask(const tqex_batch_state &batch,
                          const at::Device &device) {
    if (!batch.selection.defined() || batch.selection.device() != device ||
        batch.selection.scalar_type() != at::kBool ||
        batch.selection.dim() != 1 ||
        batch.selection.numel() != batch.row_count) {
        throw std::invalid_argument(
            "resident batch selection must be a row-aligned BOOL tensor");
    }
}

const TqexBatchColumn &ValidateIntegerColumn(
    const tqex_batch_state &batch, int32_t slot, const at::Device &device,
    const char *name) {
    if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
        throw std::out_of_range(std::string(name) +
                                " resident slot is out of range");
    }
    const auto &column = batch.columns[static_cast<size_t>(slot)];
    const bool int32_column =
        column.values.defined() &&
        column.scalar_type == TQEX_BATCH_SCALAR_INT32 &&
        column.values.scalar_type() == at::kInt;
    const bool int64_column =
        column.values.defined() &&
        column.scalar_type == TQEX_BATCH_SCALAR_INT64 &&
        column.values.scalar_type() == at::kLong;
    if ((!int32_column && !int64_column) ||
        !column.values.defined() || column.values.device() != device ||
        column.values.dim() != 1 ||
        column.values.numel() != batch.row_count) {
        throw std::invalid_argument(std::string(name) +
                                    " must be a row-aligned resident integer column");
    }
    if (!column.validity.defined() || column.validity.device() != device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.dim() != 1 ||
        column.validity.numel() != batch.row_count) {
        throw std::invalid_argument(std::string(name) +
                                    " validity must be a row-aligned BOOL tensor");
    }
    return column;
}

const TqexBatchColumn &ValidateStringColumn(
    const tqex_batch_state &batch, int32_t slot, const at::Device &device) {
    if (slot < 0 || static_cast<size_t>(slot) >= batch.columns.size()) {
        throw std::out_of_range("Referer resident slot is out of range");
    }
    const auto &column = batch.columns[static_cast<size_t>(slot)];
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.offsets.defined() || !column.bytes.defined() ||
        column.offsets.device() != device || column.bytes.device() != device ||
        column.offsets.scalar_type() != at::kLong ||
        column.bytes.scalar_type() != at::kByte || column.offsets.dim() != 1 ||
        column.bytes.dim() != 1 ||
        column.offsets.numel() != batch.row_count + 1) {
        throw std::invalid_argument(
            "Referer must be a complete resident VARCHAR column");
    }
    if (!column.validity.defined() || column.validity.device() != device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.dim() != 1 ||
        column.validity.numel() != batch.row_count) {
        throw std::invalid_argument(
            "Referer validity must be a row-aligned BOOL tensor");
    }

    // The opaque NativeBatch constructors validate offset monotonicity and
    // payload span once. Repeating those scalar GPU synchronizations in every
    // transform morsel would add three redundant D2H control points.
    return column;
}

void ReserveOutputSlot(const tqex_batch_state &batch, int32_t *output_slot) {
    if (!output_slot) {
        throw std::invalid_argument(
            "resident string CASE output slot must not be null");
    }
    if (batch.columns.size() >=
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error(
            "resident batch column count exceeds int32 range");
    }
}

std::pair<at::Tensor, at::Tensor> CompactTruePayload(
    const TqexBatchColumn &referer, const at::Tensor &copy_mask) {
    const auto row_count = copy_mask.numel();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(referer.bytes.device());
    const auto starts = referer.offsets.narrow(0, 0, row_count);
    const auto source_ends = referer.offsets.narrow(0, 1, row_count);
    const auto source_lengths = source_ends - starts;
    const auto output_lengths =
        at::where(copy_mask, source_lengths, at::zeros_like(source_lengths));
    const auto cumulative = at::cumsum(output_lengths, 0);
    auto output_offsets =
        at::cat({at::zeros({1}, long_options), cumulative}, 0);
    if (row_count == 0) {
        return {std::move(output_offsets),
                at::empty({0}, at::TensorOptions()
                                   .dtype(at::kByte)
                                   .device(referer.bytes.device()))};
    }

    // One resident scalar synchronizes allocation size. Payload data never
    // crosses the device boundary, and each byte-to-row map is <=1 MiB.
    const auto output_byte_count =
        cumulative.narrow(0, row_count - 1, 1).item<int64_t>();
    if (output_byte_count < 0 || output_byte_count > referer.bytes.numel()) {
        throw std::overflow_error(
            "resident string CASE payload length is invalid");
    }
    auto output_bytes = at::empty(
        {output_byte_count},
        at::TensorOptions().dtype(at::kByte).device(referer.bytes.device()));
    if (output_byte_count == 0) {
        return {std::move(output_offsets), std::move(output_bytes)};
    }

    const auto output_ends = output_offsets.narrow(0, 1, row_count);
    for (int64_t byte_begin = 0; byte_begin < output_byte_count;
         byte_begin += kByteChunk) {
        const auto byte_count =
            std::min(kByteChunk, output_byte_count - byte_begin);
        auto destination =
            at::arange(byte_begin, byte_begin + byte_count, long_options);
        auto rows = at::searchsorted(output_ends, destination, false, true);
        auto within_row =
            destination - output_offsets.index_select(0, rows);
        auto source_positions = starts.index_select(0, rows) + within_row;
        output_bytes.narrow(0, byte_begin, byte_count)
            .copy_(referer.bytes.index_select(0, source_positions));
    }
    return {std::move(output_offsets), std::move(output_bytes)};
}

void AppendCaseColumn(tqex_batch_state &batch,
                      const TqexBatchColumn &search_engine,
                      const TqexBatchColumn &adv_engine,
                      const TqexBatchColumn &referer,
                      int32_t *output_slot) {
    // SQL three-valued logic: AND is true only when both nullable comparisons
    // are valid and true. Any NULL condition therefore selects valid ''.
    const auto true_condition =
        search_engine.validity.logical_and(adv_engine.validity)
            .logical_and(search_engine.values.eq(0))
            .logical_and(adv_engine.values.eq(0));
    const auto active_true = batch.selection.logical_and(true_condition);
    const auto copy_mask = active_true.logical_and(referer.validity);
    auto compact = CompactTruePayload(referer, copy_mask);

    TqexBatchColumn output;
    output.scalar_type = TQEX_BATCH_SCALAR_STRING;
    output.offsets = std::move(compact.first);
    output.bytes = std::move(compact.second);
    // True + NULL Referer is NULL. Every false/unknown condition is valid ''.
    output.validity = batch.selection
                          .logical_and(true_condition.logical_not().logical_or(
                              referer.validity))
                          .clone();
    *output_slot = static_cast<int32_t>(batch.columns.size());
    batch.columns.push_back(std::move(output));
}

} // namespace

extern "C" uint32_t tqex_string_case_c_api_version(void) {
    return TQEX_STRING_CASE_C_API_VERSION;
}

extern "C" int32_t tqex_string_case_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        const auto device = ResolveDevice(device_index);
        auto probe =
            at::ones({1}, at::TensorOptions().dtype(at::kInt).device(device));
        // The device fill and synchronous readback exercise the selected device.
        // A one-element probe does not need a separate reduction kernel.
        if (probe.item<int32_t>() != 1) {
            throw std::runtime_error("string CASE device probe returned an unexpected value");
        }
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native string CASE backend error");
        return 0;
    }
}

extern "C" int32_t tqex_string_case_state_create(
    int32_t device_index, tqex_string_case_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state) {
            throw std::invalid_argument(
                "string CASE state output must not be null");
        }
        auto created = std::make_unique<tqex_string_case_state>(
            ResolveDevice(device_index));
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native string CASE state creation error");
        return 1;
    }
}

extern "C" int32_t tqex_string_case_state_evaluate_batch(
    const tqex_string_case_state *state, tqex_batch_state *batch,
    int32_t search_engine_slot, int32_t adv_engine_slot,
    int32_t referer_slot, int32_t *output_slot, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        if (!state || !batch) {
            throw std::invalid_argument(
                "string CASE state and resident batch must not be null");
        }
        if (batch->device != state->device) {
            throw std::invalid_argument(
                "resident batch and string CASE devices differ");
        }
        ValidateResidentMask(*batch, state->device);
        const auto &search_engine = ValidateIntegerColumn(
            *batch, search_engine_slot, state->device, "SearchEngineID");
        const auto &adv_engine = ValidateIntegerColumn(
            *batch, adv_engine_slot, state->device, "AdvEngineID");
        const auto &referer =
            ValidateStringColumn(*batch, referer_slot, state->device);
        ReserveOutputSlot(*batch, output_slot);
        AppendCaseColumn(*batch, search_engine, adv_engine, referer,
                         output_slot);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown resident string CASE evaluation error");
        return 1;
    }
}

extern "C" void tqex_string_case_state_destroy(
    tqex_string_case_state *state) {
    delete state;
}
