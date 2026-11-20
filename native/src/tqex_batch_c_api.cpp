#include "tqex_batch_c_api.h"
#ifdef TQEX_ROCM_STRING_KERNELS
#include "tqex_rocm_selection_export.hpp"
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#endif
#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

#ifdef TQEX_ROCM_STRING_KERNELS
void CheckTransfer(hipError_t result) {
    if (result != hipSuccess)
        throw std::runtime_error(hipGetErrorString(result));
}

bool IsSmallDeviceBatch(at::Device device, int64_t rows) {
    if (!device.is_cuda() || rows <= 0 || rows > TQEX_SMALL_SELECTION_ROWS)
        return false;
    const c10::hip::HIPGuard guard(device.index());
    hipStreamCaptureStatus capture;
    CheckTransfer(hipStreamIsCapturing(c10::hip::getCurrentHIPStream(device.index()).stream(), &capture));
    return capture == hipStreamCaptureStatusNone;
}

at::Tensor NewSmallMask(at::Device device, int64_t rows, const uint8_t *validity = nullptr) {
    const c10::hip::HIPGuard guard(device.index());
    auto stream = c10::hip::getCurrentHIPStream(device.index()).stream();
    auto mask = at::empty({rows}, at::TensorOptions().dtype(at::kBool).device(device));
    if (!validity) {
        CheckTransfer(hipMemsetAsync(mask.data_ptr<bool>(), 1, rows, stream));
    } else {
        std::array<uint8_t, TQEX_SMALL_SELECTION_ROWS> normalized;
        std::transform(validity, validity + rows, normalized.begin(), [](uint8_t x) { return x != 0; });
        CheckTransfer(hipMemcpyAsync(mask.data_ptr<bool>(), normalized.data(), rows, hipMemcpyHostToDevice, stream));
        CheckTransfer(hipStreamSynchronize(stream));
    }
    return mask;
}
#endif

constexpr int32_t kMaxCpuThreads = 8;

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

void EnsureCpuThreadCap() {
    const auto configured = ConfiguredCpuThreadCap();
    if (at::get_num_threads() != configured) {
        at::set_num_threads(configured);
    }
    TqexInitializeInteropThreadCapOnce();
    if (at::get_num_interop_threads() > kMaxCpuThreads) {
        throw std::runtime_error("ATen inter-op thread pool exceeds the 8-thread TQEX cap");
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

at::Device ResolveDevice(int32_t device_index) {
    if (device_index == -1) {
        return at::Device(at::kCPU);
    }
    if (device_index < -1) {
        throw std::invalid_argument("device index must be -1 for CPU or non-negative for CUDA");
    }
    return at::Device(at::kCUDA, device_index);
}

at::ScalarType ResolveScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_BATCH_SCALAR_INT32:
        return at::kInt;
    case TQEX_BATCH_SCALAR_INT64:
        return at::kLong;
    case TQEX_BATCH_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_BATCH_SCALAR_FLOAT64:
        return at::kDouble;
    case TQEX_BATCH_SCALAR_BOOL:
        return at::kBool;
    default:
        throw std::invalid_argument("unsupported batch scalar type");
    }
}

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what()) : std::string("unknown native exception");
}

int64_t CheckedAddBytes(int64_t left, int64_t right) {
    if (left < 0 || right < 0 ||
        right > std::numeric_limits<int64_t>::max() - left) {
        throw std::overflow_error("resident column page byte size exceeds int64 range");
    }
    return left + right;
}

int64_t CheckedMultiplyBytes(int64_t count, int64_t width) {
    if (count < 0 || width < 0 ||
        (count != 0 && width > std::numeric_limits<int64_t>::max() / count)) {
        throw std::overflow_error("resident column page byte size exceeds int64 range");
    }
    return count * width;
}

int64_t ScalarTypeByteWidth(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_BATCH_SCALAR_INT32:
    case TQEX_BATCH_SCALAR_FLOAT32:
        return 4;
    case TQEX_BATCH_SCALAR_INT64:
    case TQEX_BATCH_SCALAR_FLOAT64:
        return 8;
    case TQEX_BATCH_SCALAR_BOOL:
        return 1;
    case TQEX_BATCH_SCALAR_STRING:
        return 0;
    default:
        throw std::invalid_argument("unsupported batch scalar type");
    }
}

void ValidateResidentColumnLayout(const TqexBatchColumn &column,
                                  int64_t row_count,
                                  const at::Device &device) {
    if (!column.validity.defined() ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.device() != device ||
        column.validity.dim() != 1 ||
        column.validity.numel() != row_count ||
        !column.validity.is_contiguous()) {
        throw std::invalid_argument(
            "resident column validity layout is invalid");
    }
    if (column.scalar_type == TQEX_BATCH_SCALAR_STRING) {
        if (!column.offsets.defined() ||
            column.offsets.scalar_type() != at::kLong ||
            column.offsets.device() != device || column.offsets.dim() != 1 ||
            column.offsets.numel() != row_count + 1 ||
            !column.offsets.is_contiguous() || !column.bytes.defined() ||
            column.bytes.scalar_type() != at::kByte ||
            column.bytes.device() != device || column.bytes.dim() != 1 ||
            !column.bytes.is_contiguous()) {
            throw std::invalid_argument(
                "resident VARCHAR column page layout is invalid");
        }
        if (column.offsets[0].item<int64_t>() != 0 ||
            column.offsets[row_count].item<int64_t>() !=
                column.bytes.numel() ||
            (row_count > 0 &&
             !column.offsets.narrow(0, 0, row_count)
                  .le(column.offsets.narrow(0, 1, row_count))
                  .all()
                  .item<bool>())) {
            throw std::invalid_argument(
                "resident VARCHAR column page offsets are invalid");
        }
        return;
    }
    if (!column.values.defined() ||
        column.values.scalar_type() != ResolveScalarType(column.scalar_type) ||
        column.values.device() != device || column.values.dim() != 1 ||
        column.values.numel() != row_count ||
        !column.values.is_contiguous()) {
        throw std::invalid_argument(
            "resident fixed-width column page layout is invalid");
    }
}

int64_t ResidentColumnBytes(const TqexBatchColumn &column,
                            int64_t row_count) {
    auto bytes = row_count;
    if (column.scalar_type == TQEX_BATCH_SCALAR_STRING) {
        bytes = CheckedAddBytes(
            bytes, CheckedMultiplyBytes(row_count + 1, sizeof(int64_t)));
        return CheckedAddBytes(bytes, column.bytes.numel());
    }
    return CheckedAddBytes(
        bytes,
        CheckedMultiplyBytes(row_count,
                             ScalarTypeByteWidth(column.scalar_type)));
}

TqexBatchColumn RawColumnAlias(const TqexBatchColumn &source) {
    TqexBatchColumn result;
    result.scalar_type = source.scalar_type;
    result.values = source.values;
    result.validity = source.validity;
    result.offsets = source.offsets;
    result.bytes = source.bytes;
    return result;
}

at::Tensor ResolveGatherRows(const tqex_batch_state *state,
                             int32_t gather_mode,
                             const int64_t *row_indices,
                             int64_t row_indices_count) {
    const auto options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (gather_mode == TQEX_BATCH_GATHER_SELECTION) {
        if (row_indices || row_indices_count != 0) {
            throw std::invalid_argument(
                "selection mode requires no explicit row indices");
        }
        if (!state->selection.defined() ||
            state->selection.scalar_type() != at::kBool ||
            state->selection.device() != state->device ||
            state->selection.numel() != state->row_count) {
            throw std::invalid_argument(
                "resident batch selection layout is invalid");
        }
        return state->selection.nonzero().reshape({-1}).to(at::kLong);
    }
    if (gather_mode != TQEX_BATCH_GATHER_ROW_INDICES) {
        throw std::invalid_argument("batch column gather mode is invalid");
    }
    if (row_indices_count < 0 ||
        (row_indices_count > 0 && !row_indices)) {
        throw std::invalid_argument(
            "explicit row-index gather arguments are invalid");
    }
    if (row_indices_count == 0) {
        return at::empty({0}, options);
    }
    auto cpu_rows = at::from_blob(
        const_cast<int64_t *>(row_indices), {row_indices_count},
        at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    auto rows = state->device.is_cpu() ? cpu_rows.clone()
                                        : cpu_rows.to(state->device);
    if (rows.lt(0).logical_or(rows.ge(state->row_count)).any().item<bool>()) {
        throw std::out_of_range(
            "explicit batch column gather row index is out of range");
    }
    return rows;
}

struct PreparedColumnGather {
    tqex_batch_column_export metadata {};
    at::Tensor values;
    at::Tensor validity;
    at::Tensor offsets;
    at::Tensor bytes;
};

PreparedColumnGather PrepareColumnGatherWithRows(
    const tqex_batch_state *state, int32_t column_slot, const at::Tensor &rows,
    bool materialize_output) {
    if (!state || column_slot < 0 ||
        static_cast<size_t>(column_slot) >= state->columns.size()) {
        throw std::out_of_range(
            "batch column gather slot is out of range");
    }
    const auto &column = state->columns[static_cast<size_t>(column_slot)];
    ValidateResidentColumnLayout(column, state->row_count, state->device);

    PreparedColumnGather result;
    result.metadata.scalar_type = column.scalar_type;
    result.metadata.row_count = rows.numel();
    result.metadata.validity_bytes = rows.numel();
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING) {
        result.metadata.values_bytes = CheckedMultiplyBytes(
            rows.numel(), ScalarTypeByteWidth(column.scalar_type));
        if (materialize_output) {
            result.validity = column.validity.index_select(0, rows);
            result.values = column.values.index_select(0, rows);
        }
        return result;
    }

    result.validity = column.validity.index_select(0, rows);
    auto starts = column.offsets.index_select(0, rows);
    auto lengths = column.offsets.index_select(0, rows + 1) - starts;
    lengths = at::where(result.validity, lengths, at::zeros_like(lengths));
    result.offsets = at::cat(
        {at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(state->device)),
         at::cumsum(lengths, 0)},
        0);
    result.metadata.offsets_count = CheckedAddBytes(rows.numel(), 1);
    result.metadata.string_bytes =
        result.offsets[-1].item<int64_t>();
    if (result.metadata.string_bytes == 0) {
        if (materialize_output) {
            result.bytes = at::empty(
                {0}, at::TensorOptions().dtype(at::kByte).device(state->device));
        }
        return result;
    }
    if (!materialize_output) {
        return result;
    }

    auto owners = at::repeat_interleave(
        at::arange(rows.numel(),
                   at::TensorOptions().dtype(at::kLong).device(state->device)),
        lengths);
    auto prefix = at::cumsum(lengths, 0) - lengths;
    auto ordinals =
        at::arange(result.metadata.string_bytes,
                   at::TensorOptions().dtype(at::kLong).device(state->device)) -
        at::repeat_interleave(prefix, lengths);
    auto positions = starts.index_select(0, owners) + ordinals;
    result.bytes = column.bytes.index_select(0, positions);
    return result;
}

PreparedColumnGather PrepareColumnGather(
    const tqex_batch_state *state, int32_t column_slot, int32_t gather_mode,
    const int64_t *row_indices, int64_t row_indices_count,
    bool materialize_output) {
    auto rows = ResolveGatherRows(state, gather_mode, row_indices,
                                  row_indices_count);
    return PrepareColumnGatherWithRows(state, column_slot, rows,
                                       materialize_output);
}

void ValidateGatherCapacities(const PreparedColumnGather &gather,
                              const void *values,
                              int64_t values_capacity,
                              const uint8_t *validity,
                              int64_t validity_capacity,
                              const int64_t *offsets,
                              int64_t offsets_capacity,
                              const uint8_t *string_bytes,
                              int64_t string_bytes_capacity) {
    if (values_capacity < 0 || validity_capacity < 0 ||
        offsets_capacity < 0 || string_bytes_capacity < 0) {
        throw std::invalid_argument(
            "batch column gather capacity must be non-negative");
    }
    if (gather.metadata.validity_bytes > validity_capacity ||
        (gather.metadata.validity_bytes > 0 && !validity)) {
        throw std::invalid_argument(
            "batch column gather validity capacity is too small");
    }
    if (gather.metadata.scalar_type != TQEX_BATCH_SCALAR_STRING) {
        if (gather.metadata.values_bytes > values_capacity ||
            (gather.metadata.values_bytes > 0 && !values)) {
            throw std::invalid_argument(
                "batch column gather values capacity is too small");
        }
        return;
    }
    if (gather.metadata.offsets_count > offsets_capacity ||
        (gather.metadata.offsets_count > 0 && !offsets)) {
        throw std::invalid_argument(
            "batch column gather offsets capacity is too small");
    }
    if (gather.metadata.string_bytes > string_bytes_capacity ||
        (gather.metadata.string_bytes > 0 && !string_bytes)) {
        throw std::invalid_argument(
            "batch column gather string capacity is too small");
    }
}

} // namespace

void TqexAttachDictionaryDomain(TqexBatchColumn &column,
                                at::Tensor dictionary_codes,
                                TqexDictionaryDomain domain) {
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.validity.defined()) {
        throw std::invalid_argument(
            "dictionary domain requires a resident VARCHAR column");
    }
    if (!dictionary_codes.defined() ||
        dictionary_codes.scalar_type() != at::kInt ||
        dictionary_codes.device() != column.validity.device() ||
        dictionary_codes.numel() != column.validity.numel()) {
        throw std::invalid_argument(
            "dictionary domain codes must be resident INT32 at row cardinality");
    }
    if (domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        domain.id == 0 || domain.cardinality < 0 ||
        domain.cardinality > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument(
            "authoritative dictionary domain metadata is invalid");
    }
    auto validity = column.validity.to(at::kBool);
    auto valid_out_of_range = validity.logical_and(
        dictionary_codes.lt(0).logical_or(
            dictionary_codes.ge(domain.cardinality)));
    if (valid_out_of_range.any().item<bool>()) {
        throw std::out_of_range(
            "authoritative dictionary code is outside the domain range");
    }
    if (validity.logical_not()
            .logical_and(dictionary_codes.ne(0))
            .any()
            .item<bool>()) {
        throw std::invalid_argument(
            "NULL dictionary code payload must be canonical zero");
    }
    TqexAttachValidatedDictionaryDomain(column, std::move(dictionary_codes),
                                        domain);
}

void TqexAttachValidatedDictionaryDomain(TqexBatchColumn &column,
                                         at::Tensor dictionary_codes,
                                         TqexDictionaryDomain domain) {
    EnsureCpuThreadCap();
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.validity.defined() || !dictionary_codes.defined() ||
        dictionary_codes.scalar_type() != at::kInt ||
        dictionary_codes.device() != column.validity.device() ||
        dictionary_codes.numel() != column.validity.numel() ||
        domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        domain.id == 0 || domain.cardinality < 0 ||
        domain.cardinality > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument(
            "validated authoritative dictionary attachment is invalid");
    }
    column.dictionary_codes = std::move(dictionary_codes);
    column.dictionary_domain = domain;
}

void TqexPropagateDictionaryDomain(const TqexBatchColumn &source,
                                   TqexBatchColumn &target,
                                   at::Tensor projected_codes) {
    if (!source.dictionary_codes.defined()) {
        TqexClearDictionaryDomain(target);
        return;
    }
    if (source.dictionary_domain.semantics ==
        TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
        TqexAttachValidatedDictionaryDomain(
            target, std::move(projected_codes), source.dictionary_domain);
        return;
    }
    if (target.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !projected_codes.defined() ||
        projected_codes.scalar_type() != at::kInt ||
        !target.validity.defined() ||
        projected_codes.device() != target.validity.device() ||
        projected_codes.numel() != target.validity.numel()) {
        throw std::invalid_argument(
            "batch-local dictionary propagation layout is invalid");
    }
    target.dictionary_codes = std::move(projected_codes);
    target.dictionary_domain = source.dictionary_domain;
}

void TqexClearDictionaryDomain(TqexBatchColumn &column) {
    column.dictionary_codes = at::Tensor();
    column.dictionary_domain = {};
}

TqexDictionaryDomain TqexQueryDictionaryDomain(
    const TqexBatchColumn &column) {
    return column.dictionary_domain;
}

extern "C" uint32_t tqex_batch_c_api_version(void) {
    return TQEX_BATCH_C_API_VERSION;
}

extern "C" int32_t tqex_batch_create(int64_t row_count, int32_t device_index,
                                      tqex_batch_state **state, char *error,
                                      size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (!state) {
        CopyError(error, error_capacity, "batch state output must not be null");
        return 1;
    }
    *state = nullptr;
    try {
        EnsureCpuThreadCap();
        if (row_count < 0) {
            throw std::invalid_argument("batch row count must be non-negative");
        }
        auto created = std::unique_ptr<tqex_batch_state>(
            new tqex_batch_state(row_count, device_index, ResolveDevice(device_index)));
#ifdef TQEX_ROCM_STRING_KERNELS
        if (IsSmallDeviceBatch(created->device, row_count)) {
            created->selection = NewSmallMask(created->device, row_count);
        } else
#endif
        {
            created->selection = at::ones(
                {row_count}, at::TensorOptions().dtype(at::kBool).device(created->device));
        }
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native batch creation error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_add_column(tqex_batch_state *state, const void *data,
                                          int32_t scalar_type, const uint8_t *validity,
                                          int32_t *slot, char *error,
                                          size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (slot) {
        *slot = -1;
    }
    try {
        if (!state) {
            throw std::invalid_argument("batch state must not be null");
        }
        if (!slot) {
            throw std::invalid_argument("batch slot output must not be null");
        }
        if (state->row_count > 0 && !data) {
            throw std::invalid_argument("batch column data must not be null for a non-empty batch");
        }
        const auto aten_type = ResolveScalarType(scalar_type);
        at::Tensor resident_values;
#ifdef TQEX_ROCM_STRING_KERNELS
        const bool small_device_batch = IsSmallDeviceBatch(state->device, state->row_count);
        if (small_device_batch) {
            const c10::hip::HIPGuard guard(state->device.index());
            auto stream = c10::hip::getCurrentHIPStream(state->device.index()).stream();
            resident_values = at::empty({state->row_count}, at::TensorOptions().dtype(aten_type).device(state->device));
            CheckTransfer(hipMemcpyAsync(resident_values.data_ptr(), data, resident_values.nbytes(), hipMemcpyHostToDevice, stream));
            // The caller may immediately reuse this host buffer after add_column returns.
            CheckTransfer(hipStreamSynchronize(stream));
        } else
#endif
        if (state->row_count == 0) {
            resident_values = at::empty(
                {0}, at::TensorOptions().dtype(aten_type).device(state->device));
        } else {
            auto cpu_values = at::from_blob(const_cast<void *>(data), {state->row_count},
                                            at::TensorOptions().dtype(aten_type).device(at::kCPU));
            resident_values = state->device.is_cpu() ? cpu_values.clone() : cpu_values.to(state->device);
        }

        at::Tensor resident_validity;
#ifdef TQEX_ROCM_STRING_KERNELS
        if (small_device_batch) {
            resident_validity = NewSmallMask(state->device, state->row_count, validity);
        } else
#endif
        if (state->row_count == 0) {
            resident_validity = at::empty(
                {0}, at::TensorOptions().dtype(at::kBool).device(state->device));
        } else if (validity) {
            auto cpu_validity = at::from_blob(
                const_cast<uint8_t *>(validity), {state->row_count},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            resident_validity = state->device.is_cpu()
                                    ? cpu_validity.to(at::kBool).clone()
                                    : cpu_validity.to(state->device).to(at::kBool);
        } else {
            resident_validity = at::ones(
                {state->row_count}, at::TensorOptions().dtype(at::kBool).device(state->device));
        }

        TqexBatchColumn column;
        column.scalar_type = scalar_type;
        column.values = std::move(resident_values);
        column.validity = std::move(resident_validity);
        if (state->columns.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::overflow_error("batch column count exceeds int32 range");
        }
        *slot = static_cast<int32_t>(state->columns.size());
        state->columns.push_back(std::move(column));
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native batch column error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_append_scalar(
    tqex_batch_state *state, const tqex_batch_scalar_value *value,
    int32_t *slot, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (slot) {
        *slot = -1;
    }
    try {
        EnsureCpuThreadCap();
        if (!state || !value || !slot) {
            throw std::invalid_argument(
                "batch scalar state, value, and slot output must not be null");
        }
        if (value->is_null != 0 && value->is_null != 1) {
            throw std::invalid_argument(
                "batch scalar is_null must be a boolean flag");
        }
        if (value->scalar_type != TQEX_BATCH_SCALAR_FLOAT64 &&
            value->scalar_type != TQEX_BATCH_SCALAR_INT64) {
            throw std::invalid_argument(
                "batch scalar broadcast supports FLOAT64 or INT64");
        }
        if (state->columns.size() >=
            static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::overflow_error(
                "batch column count exceeds int32 range");
        }

        TqexBatchColumn column;
        column.scalar_type = value->scalar_type;
        if (value->scalar_type == TQEX_BATCH_SCALAR_FLOAT64) {
            const auto options = at::TensorOptions()
                                     .dtype(at::kDouble)
                                     .device(state->device);
            column.values = value->is_null != 0
                                ? at::zeros({state->row_count}, options)
                                : at::full({state->row_count},
                                           value->double_value, options);
        } else {
            const auto options = at::TensorOptions()
                                     .dtype(at::kLong)
                                     .device(state->device);
            column.values = value->is_null != 0
                                ? at::zeros({state->row_count}, options)
                                : at::full({state->row_count},
                                           value->int64_value, options);
        }
        column.validity = value->is_null != 0
                              ? at::zeros(
                                    {state->row_count},
                                    at::TensorOptions()
                                        .dtype(at::kBool)
                                        .device(state->device))
                              : at::ones(
                                    {state->row_count},
                                    at::TensorOptions()
                                        .dtype(at::kBool)
                                        .device(state->device));
        *slot = static_cast<int32_t>(state->columns.size());
        state->columns.push_back(std::move(column));
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native batch scalar broadcast error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_add_string_column(
    tqex_batch_state *state, const int64_t *offsets, const uint8_t *bytes,
    int64_t byte_length, const uint8_t *validity, const int32_t *dictionary_codes,
    int32_t *slot, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (slot) {
        *slot = -1;
    }
    try {
        if (!state || !slot) {
            throw std::invalid_argument("batch state and string slot output must not be null");
        }
        if (!offsets) {
            throw std::invalid_argument("string offsets must not be null");
        }
        if (byte_length < 0 || (byte_length > 0 && !bytes)) {
            throw std::invalid_argument("string byte buffer is invalid");
        }
        auto cpu_offsets = at::from_blob(
            const_cast<int64_t *>(offsets), {state->row_count + 1},
            at::TensorOptions().dtype(at::kLong).device(at::kCPU));
        if (cpu_offsets[0].item<int64_t>() != 0 ||
            cpu_offsets[state->row_count].item<int64_t>() != byte_length) {
            throw std::invalid_argument("string offsets do not span the byte buffer");
        }
        if (state->row_count > 0 &&
            !cpu_offsets.narrow(0, 0, state->row_count)
                 .le(cpu_offsets.narrow(0, 1, state->row_count))
                 .all()
                 .item<bool>()) {
            throw std::invalid_argument("string offsets must be nondecreasing");
        }
        at::Tensor resident_bytes;
        if (byte_length == 0) {
            resident_bytes = at::empty(
                {0}, at::TensorOptions().dtype(at::kByte).device(state->device));
        } else {
            auto cpu_bytes = at::from_blob(
                const_cast<uint8_t *>(bytes), {byte_length},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            resident_bytes = state->device.is_cpu() ? cpu_bytes.clone() : cpu_bytes.to(state->device);
        }
        auto resident_offsets = state->device.is_cpu() ? cpu_offsets.clone()
                                                       : cpu_offsets.to(state->device);
        at::Tensor resident_validity;
        if (state->row_count == 0) {
            resident_validity = at::empty(
                {0}, at::TensorOptions().dtype(at::kBool).device(state->device));
        } else if (validity) {
            auto cpu_validity = at::from_blob(
                const_cast<uint8_t *>(validity), {state->row_count},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            resident_validity = state->device.is_cpu()
                                    ? cpu_validity.to(at::kBool).clone()
                                    : cpu_validity.to(state->device).to(at::kBool);
        } else {
            resident_validity = at::ones(
                {state->row_count}, at::TensorOptions().dtype(at::kBool).device(state->device));
        }
        at::Tensor resident_codes;
        if (dictionary_codes) {
            auto cpu_codes = at::from_blob(
                const_cast<int32_t *>(dictionary_codes), {state->row_count},
                at::TensorOptions().dtype(at::kInt).device(at::kCPU));
            resident_codes = state->device.is_cpu() ? cpu_codes.clone() : cpu_codes.to(state->device);
        }
        TqexBatchColumn column;
        column.scalar_type = TQEX_BATCH_SCALAR_STRING;
        column.validity = std::move(resident_validity);
        column.offsets = std::move(resident_offsets);
        column.bytes = std::move(resident_bytes);
        column.dictionary_codes = std::move(resident_codes);
        if (column.dictionary_codes.defined()) {
            column.dictionary_domain = TqexDictionaryDomain {
                0, 0, TQEX_DICTIONARY_SEMANTICS_BATCH_LOCAL_HINT};
        }
        if (state->columns.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::overflow_error("batch column count exceeds int32 range");
        }
        *slot = static_cast<int32_t>(state->columns.size());
        state->columns.push_back(std::move(column));
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native string batch error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_capture_column_page(
    const tqex_batch_state *state, int32_t column_slot,
    tqex_column_page **page, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (page) {
        *page = nullptr;
    }
    try {
        EnsureCpuThreadCap();
        if (!state || !page) {
            throw std::invalid_argument(
                "batch state and column page output must not be null");
        }
        if (column_slot < 0 ||
            static_cast<size_t>(column_slot) >= state->columns.size()) {
            throw std::out_of_range(
                "column page capture slot is out of range");
        }
        const auto &source =
            state->columns[static_cast<size_t>(column_slot)];
        ValidateResidentColumnLayout(source, state->row_count, state->device);
        auto column = RawColumnAlias(source);
        const auto resident_bytes =
            ResidentColumnBytes(column, state->row_count);
        auto captured = std::make_unique<tqex_column_page>(
            state->row_count, state->device_index, std::move(column),
            resident_bytes);
        *page = captured.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown column page capture error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_attach_column_page(
    tqex_batch_state *state, const tqex_column_page *page, int32_t *slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (slot) {
        *slot = -1;
    }
    try {
        if (!state || !page || !slot) {
            throw std::invalid_argument(
                "batch state, column page, and slot output must not be null");
        }
        if (state->row_count != page->row_count) {
            throw std::invalid_argument(
                "column page row count differs from batch row count");
        }
        if (state->device_index != page->device_index) {
            throw std::invalid_argument(
                "column page device differs from batch device");
        }
        ValidateResidentColumnLayout(page->column, page->row_count,
                                     state->device);
        if (state->columns.size() >=
            static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::overflow_error(
                "batch column count exceeds int32 range");
        }
        auto column = RawColumnAlias(page->column);
        *slot = static_cast<int32_t>(state->columns.size());
        state->columns.push_back(std::move(column));
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown column page attachment error");
        return 1;
    }
}

extern "C" int64_t tqex_column_page_row_count(
    const tqex_column_page *page) {
    return page ? page->row_count : -1;
}

extern "C" int32_t tqex_column_page_device_index(
    const tqex_column_page *page) {
    return page ? page->device_index : -2;
}

extern "C" int32_t tqex_column_page_scalar_type(
    const tqex_column_page *page) {
    return page ? page->column.scalar_type : 0;
}

extern "C" int64_t tqex_column_page_resident_bytes(
    const tqex_column_page *page) {
    return page ? page->resident_bytes : -1;
}

extern "C" void tqex_column_page_destroy(tqex_column_page *page) {
    delete page;
}

extern "C" int32_t tqex_batch_attach_dictionary_domain(
    tqex_batch_state *state, int32_t string_slot, const int32_t *codes,
    int64_t code_count, const tqex_dictionary_domain *domain, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        EnsureCpuThreadCap();
        if (!state || !domain || string_slot < 0 ||
            static_cast<size_t>(string_slot) >= state->columns.size()) {
            throw std::invalid_argument(
                "batch dictionary attach arguments are invalid");
        }
        if (code_count != state->row_count ||
            (code_count > 0 && !codes)) {
            throw std::invalid_argument(
                "batch dictionary code count differs from row cardinality");
        }
        if (domain->semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
            throw std::invalid_argument(
                "batch dictionary attach requires authoritative exact-lex semantics");
        }
        at::Tensor resident_codes;
        if (code_count == 0) {
            resident_codes = at::empty(
                {0}, at::TensorOptions().dtype(at::kInt).device(state->device));
        } else {
            auto cpu_codes = at::from_blob(
                const_cast<int32_t *>(codes), {code_count},
                at::TensorOptions().dtype(at::kInt).device(at::kCPU));
            resident_codes = state->device.is_cpu()
                                 ? cpu_codes.clone()
                                 : cpu_codes.to(state->device);
        }
        TqexAttachDictionaryDomain(
            state->columns[static_cast<size_t>(string_slot)],
            std::move(resident_codes),
            TqexDictionaryDomain {domain->id, domain->cardinality,
                                  domain->semantics});
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown batch dictionary attach error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_query_dictionary_domain(
    const tqex_batch_state *state, int32_t string_slot,
    tqex_dictionary_domain *domain, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (domain) {
        *domain = tqex_dictionary_domain {0, 0,
                                          TQEX_DICTIONARY_SEMANTICS_NONE};
    }
    try {
        if (!state || !domain || string_slot < 0 ||
            static_cast<size_t>(string_slot) >= state->columns.size()) {
            throw std::invalid_argument(
                "batch dictionary query arguments are invalid");
        }
        const auto &column =
            state->columns[static_cast<size_t>(string_slot)];
        if (column.scalar_type != TQEX_BATCH_SCALAR_STRING) {
            throw std::invalid_argument(
                "batch dictionary query requires a VARCHAR column");
        }
        const auto value = TqexQueryDictionaryDomain(column);
        *domain = tqex_dictionary_domain {value.id, value.cardinality,
                                          value.semantics};
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown batch dictionary query error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_clear_dictionary_domain(
    tqex_batch_state *state, int32_t string_slot, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state || string_slot < 0 ||
            static_cast<size_t>(string_slot) >= state->columns.size()) {
            throw std::invalid_argument(
                "batch dictionary clear arguments are invalid");
        }
        auto &column = state->columns[static_cast<size_t>(string_slot)];
        if (column.scalar_type != TQEX_BATCH_SCALAR_STRING) {
            throw std::invalid_argument(
                "batch dictionary clear requires a VARCHAR column");
        }
        TqexClearDictionaryDomain(column);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown batch dictionary clear error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_export_column_metadata(
    const tqex_batch_state *state, int32_t column_slot, int32_t gather_mode,
    const int64_t *row_indices, int64_t row_indices_count,
    tqex_batch_column_export *result, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        *result = tqex_batch_column_export {};
    }
    try {
        EnsureCpuThreadCap();
        if (!result) {
            throw std::invalid_argument(
                "batch column export metadata output must not be null");
        }
        auto gather = PrepareColumnGather(
            state, column_slot, gather_mode, row_indices,
            row_indices_count, false);
        *result = gather.metadata;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown batch column metadata export error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_gather_column(
    const tqex_batch_state *state, int32_t column_slot, int32_t gather_mode,
    const int64_t *row_indices, int64_t row_indices_count, void *values,
    int64_t values_capacity, uint8_t *validity, int64_t validity_capacity,
    int64_t *offsets, int64_t offsets_capacity, uint8_t *string_bytes,
    int64_t string_bytes_capacity, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        EnsureCpuThreadCap();
        auto gather = PrepareColumnGather(
            state, column_slot, gather_mode, row_indices,
            row_indices_count, true);
        ValidateGatherCapacities(
            gather, values, values_capacity, validity, validity_capacity,
            offsets, offsets_capacity, string_bytes, string_bytes_capacity);

        if (gather.metadata.validity_bytes > 0) {
            auto cpu_validity =
                gather.validity.to(at::kByte).to(at::kCPU).contiguous();
            std::memcpy(validity, cpu_validity.data_ptr(),
                        static_cast<size_t>(
                            gather.metadata.validity_bytes));
        }
        if (gather.metadata.scalar_type != TQEX_BATCH_SCALAR_STRING) {
            if (gather.metadata.values_bytes > 0) {
                auto cpu_values = gather.values.to(at::kCPU).contiguous();
                std::memcpy(values, cpu_values.data_ptr(),
                            static_cast<size_t>(
                                gather.metadata.values_bytes));
            }
            return 0;
        }

        auto cpu_offsets = gather.offsets.to(at::kCPU).contiguous();
        std::memcpy(offsets, cpu_offsets.data_ptr(),
                    static_cast<size_t>(gather.metadata.offsets_count) *
                        sizeof(int64_t));
        if (gather.metadata.string_bytes > 0) {
            auto cpu_bytes = gather.bytes.to(at::kCPU).contiguous();
            std::memcpy(string_bytes, cpu_bytes.data_ptr(),
                        static_cast<size_t>(
                            gather.metadata.string_bytes));
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown batch column gather error");
        return 1;
    }
}

extern "C" int64_t tqex_batch_row_count(const tqex_batch_state *state) {
    return state ? state->row_count : -1;
}

extern "C" int32_t tqex_batch_compact(
    const tqex_batch_state *state, int32_t gather_mode,
    const int64_t *row_indices, int64_t row_indices_count,
    tqex_batch_state **out, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (out) {
        *out = nullptr;
    }
    try {
        EnsureCpuThreadCap();
        if (!state || !out) {
            throw std::invalid_argument(
                "batch compact state and output must not be null");
        }
        const auto rows = ResolveGatherRows(state, gather_mode, row_indices,
                                            row_indices_count);
        auto created = std::unique_ptr<tqex_batch_state>(new tqex_batch_state(
            rows.numel(), state->device_index, state->device));
        created->columns.reserve(state->columns.size());
        for (size_t slot = 0; slot < state->columns.size(); ++slot) {
            const auto &source = state->columns[slot];
            TqexBatchColumn column;
            // A dictionary code-only VARCHAR sidecar carries no row payload:
            // its offsets/bytes alias the immutable dictionary (the empty
            // offset view is deliberately non-contiguous), so there is nothing
            // row-shaped to gather beyond validity and the code projection.
            const bool code_only_varchar =
                source.scalar_type == TQEX_BATCH_SCALAR_STRING &&
                !source.string_raw_payload_complete;
            if (code_only_varchar) {
                if (!source.validity.defined() ||
                    source.validity.numel() != state->row_count ||
                    !source.dictionary_codes.defined()) {
                    throw std::invalid_argument(
                        "resident dictionary code-only VARCHAR sidecar is invalid");
                }
                const auto long_options =
                    at::TensorOptions().dtype(at::kLong).device(state->device);
                column.scalar_type = source.scalar_type;
                column.validity = source.validity.index_select(0, rows);
                column.offsets =
                    source.offsets.defined() && source.offsets.numel() >= 1
                        ? source.offsets.narrow(0, 0, 1).expand({rows.numel() + 1})
                        : at::zeros({rows.numel() + 1}, long_options);
                column.bytes = source.bytes.defined() && source.bytes.numel() == 0
                                   ? source.bytes
                                   : at::empty({0}, at::TensorOptions()
                                                        .dtype(at::kByte)
                                                        .device(state->device));
                column.string_raw_payload_complete = false;
                TqexPropagateDictionaryDomain(
                    source, column,
                    source.dictionary_codes.index_select(0, rows));
            } else {
                auto gather = PrepareColumnGatherWithRows(
                    state, static_cast<int32_t>(slot), rows, true);
                column.scalar_type = source.scalar_type;
                column.values = std::move(gather.values);
                column.validity = std::move(gather.validity);
                column.offsets = std::move(gather.offsets);
                column.bytes = std::move(gather.bytes);
                column.string_raw_payload_complete =
                    source.string_raw_payload_complete;
                if (source.dictionary_codes.defined()) {
                    TqexPropagateDictionaryDomain(
                        source, column,
                        source.dictionary_codes.index_select(0, rows));
                }
                ValidateResidentColumnLayout(column, created->row_count,
                                             created->device);
            }
            created->columns.push_back(std::move(column));
        }
        // A freshly allocated all-true selection is the same state
        // ``tqex_batch_create`` publishes for an unfiltered batch.
        created->selection = at::ones(
            {created->row_count},
            at::TensorOptions().dtype(at::kBool).device(created->device));
        *out = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native batch compaction error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_column_count(const tqex_batch_state *state) {
    if (!state || state->columns.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return -1;
    }
    return static_cast<int32_t>(state->columns.size());
}

extern "C" int32_t tqex_batch_device_index(const tqex_batch_state *state) {
    return state ? state->device_index : -2;
}

extern "C" int32_t tqex_batch_export_selection(
    const tqex_batch_state *state, int64_t *row_indices, int64_t row_indices_capacity,
    int64_t *row_indices_count, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (row_indices_count) {
        *row_indices_count = 0;
    }
    try {
        if (!state || !row_indices_count || row_indices_capacity < 0) {
            throw std::invalid_argument("selection export arguments are invalid");
        }
#ifdef TQEX_ROCM_STRING_KERNELS
        const auto &mask = state->selection;
        if (mask.is_cuda() && mask.scalar_type() == at::kBool && mask.dim() == 1 &&
            mask.is_contiguous() && mask.numel() > 0 && mask.numel() <= TQEX_SMALL_SELECTION_ROWS) {
            const c10::hip::HIPGuard guard(mask.get_device());
            auto packed = at::empty({1 + mask.numel()}, mask.options().dtype(at::kInt));
            auto rc = TqexPackSmallSelection(mask.const_data_ptr<bool>(), static_cast<unsigned>(mask.numel()),
                                            packed.data_ptr<int>(), c10::hip::getCurrentHIPStream(mask.get_device()).stream());
            if (rc != hipSuccess)
                throw std::runtime_error(hipGetErrorString(rc));
            auto host = packed.to(at::kCPU);
            const int *indices = host.const_data_ptr<int>();
            const auto count = indices[0];
            if (count > row_indices_capacity || (count > 0 && !row_indices))
                throw std::invalid_argument("selection output buffer is too small");
            if (count)
                std::copy_n(indices + 1, count, row_indices);
            *row_indices_count = count;
            return 0;
        }
#endif
        auto selected = state->selection.nonzero().reshape({-1});
        const auto count = selected.numel();
        if (count > row_indices_capacity || (count > 0 && !row_indices)) {
            throw std::invalid_argument("selection output buffer is too small");
        }
        if (count > 0) {
            auto cpu_selected = selected.to(at::kCPU).contiguous();
            std::memcpy(row_indices, cpu_selected.data_ptr<int64_t>(),
                        static_cast<size_t>(count) * sizeof(int64_t));
        }
        *row_indices_count = count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown selection export error");
        return 1;
    }
}

namespace {
void ResetSelection(tqex_batch_state &state) {
    const bool valid_layout = state.selection.defined() && state.selection.dim() == 1 &&
        state.selection.scalar_type() == at::kBool && state.selection.device() == state.device &&
        state.selection.numel() == state.row_count;
    // Keep an actual write: a host flag alone does not prove readiness after
    // arbitrary external graph replay. The speculative skip-fill path is not
    // promoted; retain the established reset semantics.
    state.selection_pristine = false;
    if (valid_layout) state.selection.fill_(true);
    else state.selection = at::ones({state.row_count},
        at::TensorOptions().dtype(at::kBool).device(state.device));
    state.selection_pristine = true;
}
} // namespace

extern "C" int32_t tqex_batch_reset_selection(tqex_batch_state *state, char *error,
                                              size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument("batch state must not be null");
        }
        ResetSelection(*state);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown selection reset error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_truncate_columns(
    tqex_batch_state *state, int32_t raw_column_count, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument("batch state must not be null");
        }
        if (raw_column_count < 0 ||
            static_cast<size_t>(raw_column_count) > state->columns.size()) {
            throw std::out_of_range(
                "raw_column_count exceeds resident batch columns");
        }
        state->columns.resize(static_cast<size_t>(raw_column_count));
        state->filter_graph_cache.reset();
        ResetSelection(*state);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown batch column truncation error");
        return 1;
    }
}

extern "C" int32_t tqex_batch_intersect_selection_bool_slot(
    tqex_batch_state *state, int32_t bool_slot, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument("batch state must not be null");
        }
        if (bool_slot < 0 ||
            static_cast<size_t>(bool_slot) >= state->columns.size()) {
            throw std::out_of_range("batch BOOL selection slot is out of range");
        }
        if (!state->selection.defined() ||
            state->selection.scalar_type() != at::kBool ||
            state->selection.device() != state->device ||
            state->selection.numel() != state->row_count) {
            throw std::invalid_argument(
                "resident batch selection physical layout is invalid");
        }
        const auto &column = state->columns[static_cast<size_t>(bool_slot)];
        if (column.scalar_type != TQEX_BATCH_SCALAR_BOOL ||
            !column.values.defined() ||
            column.values.scalar_type() != at::kBool ||
            column.values.device() != state->device ||
            column.values.numel() != state->row_count ||
            !column.validity.defined() ||
            column.validity.scalar_type() != at::kBool ||
            column.validity.device() != state->device ||
            column.validity.numel() != state->row_count) {
            throw std::invalid_argument(
                "batch BOOL selection slot physical layout is invalid");
        }
        state->selection = state->selection.logical_and(column.validity)
                               .logical_and(column.values);
        state->selection_pristine = false;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown BOOL selection intersection error");
        return 1;
    }
}

extern "C" void tqex_batch_destroy(tqex_batch_state *state) {
    delete state;
}
