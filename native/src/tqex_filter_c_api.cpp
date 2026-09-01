#include "tqex_filter_c_api.h"
#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct CompiledClause {
    tqex_filter_clause spec {};
    at::Tensor scalar_value;
    at::Tensor in_values;
};

struct tqex_filter_state {
    explicit tqex_filter_state(at::Device device_p, int64_t root_p, std::vector<CompiledClause> clauses_p)
        : device(std::move(device_p)), root(root_p), clauses(std::move(clauses_p)) {
    }

    at::Device device;
    int64_t root;
    std::vector<CompiledClause> clauses;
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

void ResetResultBuffer(char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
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

at::ScalarType NormalizeScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_FILTER_SCALAR_INT32:
    case TQEX_FILTER_SCALAR_DATE:
        return at::kInt;
    case TQEX_FILTER_SCALAR_INT64:
    case TQEX_FILTER_SCALAR_TIMESTAMP:
        return at::kLong;
    case TQEX_FILTER_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_FILTER_SCALAR_FLOAT64:
        return at::kDouble;
    default:
        throw std::invalid_argument("unsupported filter scalar type");
    }
}

bool IsIntegralFilterType(int32_t scalar_type) {
    return scalar_type == TQEX_FILTER_SCALAR_INT32 || scalar_type == TQEX_FILTER_SCALAR_INT64 ||
           scalar_type == TQEX_FILTER_SCALAR_DATE || scalar_type == TQEX_FILTER_SCALAR_TIMESTAMP;
}

bool IsFloatingFilterType(int32_t scalar_type) {
    return scalar_type == TQEX_FILTER_SCALAR_FLOAT32 || scalar_type == TQEX_FILTER_SCALAR_FLOAT64;
}

at::TensorOptions TensorOptionsFor(int32_t scalar_type, const at::Device &device) {
    return at::TensorOptions().dtype(NormalizeScalarType(scalar_type)).device(device);
}

at::Tensor CopyTensorFromBlob(const void *data, int64_t count, int32_t scalar_type, const at::Device &device) {
    if (count < 0) {
        throw std::invalid_argument("row count must be non-negative");
    }
    if (count == 0) {
        return at::empty({0}, TensorOptionsFor(scalar_type, device));
    }
    if (!data) {
        throw std::invalid_argument("data pointer must not be null when row count is non-zero");
    }
    auto cpu_tensor = at::from_blob(const_cast<void *>(data), {count},
                                    TensorOptionsFor(scalar_type, at::Device(at::kCPU)));
    return device.is_cpu() ? cpu_tensor.clone() : cpu_tensor.to(device);
}

at::Tensor CopyValidityFromBlob(const uint8_t *validity, int64_t count, const at::Device &device) {
    if (count < 0) {
        throw std::invalid_argument("row count must be non-negative");
    }
    if (count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    if (!validity) {
        return at::ones({count}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    auto cpu_tensor = at::from_blob(const_cast<uint8_t *>(validity), {count},
                                    at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    auto bool_tensor = cpu_tensor.to(at::kBool);
    return device.is_cpu() ? bool_tensor.clone() : bool_tensor.to(device);
}

at::Tensor MaterializeByteMask(const at::Tensor &mask, uint8_t *output_mask, int64_t row_count) {
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    }
    auto bytes = mask.to(at::kByte);
    if (!bytes.device().is_cpu()) {
        bytes = bytes.to(at::kCPU);
    }
    bytes = bytes.contiguous();
    std::memcpy(output_mask, bytes.data_ptr<uint8_t>(), static_cast<size_t>(row_count));
    return bytes;
}

at::Tensor CompareTensor(const at::Tensor &data, const at::Tensor &scalar, int32_t compare_kind) {
    switch (compare_kind) {
    case TQEX_FILTER_COMPARE_EQ:
        return data.eq(scalar);
    case TQEX_FILTER_COMPARE_NE:
        return data.ne(scalar);
    case TQEX_FILTER_COMPARE_LT:
        return data.lt(scalar);
    case TQEX_FILTER_COMPARE_LE:
        return data.le(scalar);
    case TQEX_FILTER_COMPARE_GT:
        return data.gt(scalar);
    case TQEX_FILTER_COMPARE_GE:
        return data.ge(scalar);
    default:
        throw std::invalid_argument("unsupported filter compare kind");
    }
}

at::Tensor EvaluateIn(const at::Tensor &data, const at::Tensor &values) {
    if (values.numel() == 0) {
        return at::zeros_like(data, data.options().dtype(at::kBool));
    }
    return at::isin(data, values);
}

CompiledClause CompileClause(const tqex_filter_clause &spec, const at::Device &device) {
    CompiledClause clause;
    clause.spec = spec;
    if (spec.kind == TQEX_FILTER_CLAUSE_COMPARE) {
        if (!spec.scalar_value) {
            throw std::invalid_argument("compare clause requires scalar_value");
        }
        clause.scalar_value = CopyTensorFromBlob(spec.scalar_value, 1, spec.scalar_type, device);
    } else if (spec.kind == TQEX_FILTER_CLAUSE_IN) {
        if (spec.in_value_count < 0) {
            throw std::invalid_argument("in clause value count must be non-negative");
        }
        if (spec.in_value_count > 0 && !spec.in_values) {
            throw std::invalid_argument("in clause requires value buffer when count is non-zero");
        }
        clause.in_values = CopyTensorFromBlob(spec.in_values, spec.in_value_count, spec.scalar_type, device);
    }
    return clause;
}

void ValidateClause(const tqex_filter_clause &spec, int64_t clause_count, int64_t clause_index) {
    switch (spec.kind) {
    case TQEX_FILTER_CLAUSE_COMPARE:
        if (spec.column_index < 0) {
            throw std::invalid_argument("compare clause requires a non-negative column index");
        }
        if (!IsIntegralFilterType(spec.scalar_type) && !IsFloatingFilterType(spec.scalar_type)) {
            throw std::invalid_argument("compare clause requires a numeric/date/timestamp scalar type");
        }
        if (spec.compare_kind < TQEX_FILTER_COMPARE_EQ || spec.compare_kind > TQEX_FILTER_COMPARE_GE) {
            throw std::invalid_argument("compare clause uses an unsupported comparison kind");
        }
        break;
    case TQEX_FILTER_CLAUSE_IS_NULL:
    case TQEX_FILTER_CLAUSE_IS_NOT_NULL:
        if (spec.column_index < 0) {
            throw std::invalid_argument("null-check clause requires a non-negative column index");
        }
        break;
    case TQEX_FILTER_CLAUSE_IN:
        if (spec.column_index < 0) {
            throw std::invalid_argument("in clause requires a non-negative column index");
        }
        if (!IsIntegralFilterType(spec.scalar_type) && !IsFloatingFilterType(spec.scalar_type)) {
            throw std::invalid_argument("in clause requires a numeric/date/timestamp scalar type");
        }
        if (spec.in_value_count < 0) {
            throw std::invalid_argument("in clause value count must be non-negative");
        }
        break;
    case TQEX_FILTER_CLAUSE_AND:
    case TQEX_FILTER_CLAUSE_OR:
        if (spec.left_index < 0 || spec.right_index < 0) {
            throw std::invalid_argument("logical clause requires both child indices");
        }
        if (spec.left_index >= clause_index || spec.right_index >= clause_index) {
            throw std::invalid_argument("logical clause children must appear before the parent");
        }
        if (spec.left_index >= clause_count || spec.right_index >= clause_count) {
            throw std::invalid_argument("logical clause child index is out of range");
        }
        break;
    default:
        throw std::invalid_argument("unsupported filter clause kind");
    }
}

at::Tensor EvaluateCompiled(const tqex_filter_state &state,
                            const std::vector<at::Tensor> &column_data,
                            const std::vector<at::Tensor> &column_validity) {
    std::vector<at::Tensor> results(state.clauses.size());
    for (size_t index = 0; index < state.clauses.size(); ++index) {
        const auto &compiled = state.clauses[index];
        const auto &spec = compiled.spec;
        if (spec.column_index >= static_cast<int32_t>(column_data.size()) &&
            spec.kind != TQEX_FILTER_CLAUSE_AND && spec.kind != TQEX_FILTER_CLAUSE_OR) {
            throw std::invalid_argument("filter clause column index is out of range");
        }
        switch (spec.kind) {
        case TQEX_FILTER_CLAUSE_COMPARE: {
            const auto &data = column_data[static_cast<size_t>(spec.column_index)];
            if (NormalizeScalarType(spec.scalar_type) != data.scalar_type()) {
                throw std::invalid_argument("compare clause scalar type does not match column");
            }
            results[index] = at::logical_and(
                CompareTensor(data, compiled.scalar_value, spec.compare_kind),
                column_validity[static_cast<size_t>(spec.column_index)]);
            break;
        }
        case TQEX_FILTER_CLAUSE_IS_NULL:
            results[index] =
                at::logical_not(column_validity[static_cast<size_t>(spec.column_index)]);
            break;
        case TQEX_FILTER_CLAUSE_IS_NOT_NULL:
            results[index] = column_validity[static_cast<size_t>(spec.column_index)];
            break;
        case TQEX_FILTER_CLAUSE_IN: {
            const auto &data = column_data[static_cast<size_t>(spec.column_index)];
            if (NormalizeScalarType(spec.scalar_type) != data.scalar_type()) {
                throw std::invalid_argument("in clause scalar type does not match column");
            }
            results[index] = at::logical_and(
                EvaluateIn(data, compiled.in_values),
                column_validity[static_cast<size_t>(spec.column_index)]);
            break;
        }
        case TQEX_FILTER_CLAUSE_AND:
            results[index] = at::logical_and(
                results[static_cast<size_t>(spec.left_index)],
                results[static_cast<size_t>(spec.right_index)]);
            break;
        case TQEX_FILTER_CLAUSE_OR:
            results[index] = at::logical_or(
                results[static_cast<size_t>(spec.left_index)],
                results[static_cast<size_t>(spec.right_index)]);
            break;
        default:
            throw std::invalid_argument("unsupported filter clause kind");
        }
    }
    return results[static_cast<size_t>(state.root)];
}

} // namespace

extern "C" uint32_t tqex_filter_c_api_version(void) {
    return TQEX_FILTER_C_API_VERSION;
}

extern "C" int32_t tqex_filter_backend_available(int32_t device_index, char *error, size_t error_capacity) {
    ResetResultBuffer(error, error_capacity);
    try {
        const auto device = ResolveDevice(device_index);
        auto probe = at::ones({1}, at::TensorOptions().dtype(at::kFloat).device(device));
        (void)probe.sum().item<float>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native filter backend error");
        return 0;
    }
}

extern "C" int32_t tqex_filter_state_create(const tqex_filter_clause *clauses, int64_t clause_count,
                                             int32_t root_index, int32_t device_index,
                                             tqex_filter_state **state, char *error,
                                             size_t error_capacity) {
    ResetResultBuffer(error, error_capacity);
    if (!state) {
        return 1;
    }
    *state = nullptr;
    try {
        if (!clauses && clause_count > 0) {
            throw std::invalid_argument("clauses pointer must not be null when clause_count is non-zero");
        }
        if (clause_count <= 0) {
            throw std::invalid_argument("clause_count must be positive");
        }
        if (root_index < 0 || root_index >= clause_count) {
            throw std::invalid_argument("root_index is out of range");
        }

        const auto device = ResolveDevice(device_index);
        std::vector<CompiledClause> compiled;
        compiled.reserve(static_cast<size_t>(clause_count));
        for (int64_t index = 0; index < clause_count; ++index) {
            ValidateClause(clauses[index], clause_count, index);
            compiled.push_back(CompileClause(clauses[index], device));
        }
        *state = new tqex_filter_state(device, root_index, std::move(compiled));
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native filter state creation error");
        return 1;
    }
}

extern "C" int32_t tqex_filter_state_evaluate(const tqex_filter_state *state,
                                               const tqex_filter_column *columns,
                                               int64_t column_count, int64_t row_count,
                                               uint8_t *output_mask, char *error,
                                               size_t error_capacity) {
    ResetResultBuffer(error, error_capacity);
    try {
        if (!state) {
            throw std::invalid_argument("filter state must not be null");
        }
        if (!output_mask && row_count > 0) {
            throw std::invalid_argument("output mask must not be null when row_count is non-zero");
        }
        if (row_count < 0) {
            throw std::invalid_argument("row_count must be non-negative");
        }
        if (!columns && column_count > 0) {
            throw std::invalid_argument("columns pointer must not be null when column_count is non-zero");
        }

        std::vector<at::Tensor> column_data;
        std::vector<at::Tensor> column_validity;
        column_data.reserve(static_cast<size_t>(column_count));
        column_validity.reserve(static_cast<size_t>(column_count));
        for (int64_t i = 0; i < column_count; ++i) {
            const auto &column = columns[i];
            auto data = CopyTensorFromBlob(column.data, row_count, column.scalar_type, state->device);
            auto validity = CopyValidityFromBlob(column.validity, row_count, state->device);
            column_data.push_back(std::move(data));
            column_validity.push_back(std::move(validity));
        }

        auto output = EvaluateCompiled(*state, column_data, column_validity);
        MaterializeByteMask(output, output_mask, row_count);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native filter evaluation error");
        return 1;
    }
}

extern "C" int32_t tqex_filter_state_evaluate_batch(
    const tqex_filter_state *state, tqex_batch_state *batch,
    const int32_t *column_slots, int64_t column_count, char *error,
    size_t error_capacity) {
    ResetResultBuffer(error, error_capacity);
    try {
        if (!state || !batch) {
            throw std::invalid_argument("filter state and resident batch must not be null");
        }
        if (column_count < 0 || (column_count > 0 && !column_slots)) {
            throw std::invalid_argument("resident filter column mapping is invalid");
        }
        if (state->device != batch->device) {
            throw std::invalid_argument("resident batch device differs from filter state device");
        }
        std::vector<at::Tensor> column_data;
        std::vector<at::Tensor> column_validity;
        column_data.reserve(static_cast<size_t>(column_count));
        column_validity.reserve(static_cast<size_t>(column_count));
        for (int64_t index = 0; index < column_count; index++) {
            const auto slot = column_slots[index];
            if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
                throw std::out_of_range("resident filter column slot is out of range");
            }
            const auto &column = batch->columns[static_cast<size_t>(slot)];
            column_data.push_back(column.values);
            column_validity.push_back(column.validity);
        }
        auto predicate = EvaluateCompiled(*state, column_data, column_validity);
        batch->selection = at::logical_and(batch->selection, predicate);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown resident filter evaluation error");
        return 1;
    }
}

extern "C" void tqex_filter_state_destroy(tqex_filter_state *state) {
    delete state;
}
