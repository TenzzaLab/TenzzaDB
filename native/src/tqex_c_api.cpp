#include "tqex_c_api.h"

#include <ATen/ATen.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

struct tqex_avg_state {
    tqex_avg_state(at::ScalarType scalar_type_p, at::Device device_p)
        : scalar_type(scalar_type_p), device(std::move(device_p)),
          sum(at::zeros({}, at::TensorOptions().dtype(at::kDouble).device(device))), count(0) {
    }

    at::ScalarType scalar_type;
    at::Device device;
    at::Tensor sum;
    int64_t count;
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

void ResetResult(tqex_avg_result *result) {
    result->status = 0;
    result->is_null = 0;
    result->value = 0.0;
    result->error[0] = '\0';
}

at::ScalarType ToAtenScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_SCALAR_INT32:
        return at::kInt;
    case TQEX_SCALAR_INT64:
        return at::kLong;
    case TQEX_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_SCALAR_FLOAT64:
        return at::kDouble;
    default:
        throw std::invalid_argument("unsupported TQEX scalar type");
    }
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

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what()) : std::string("unknown native exception");
}

} // namespace

extern "C" uint32_t tqex_c_api_version(void) {
    return TQEX_C_API_VERSION;
}

extern "C" int32_t tqex_backend_available(int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        const auto device = ResolveDevice(device_index);
        auto probe = at::ones({1}, at::TensorOptions().dtype(at::kDouble).device(device));
        (void)probe.sum().item<double>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native backend error");
        return 0;
    }
}

extern "C" int32_t tqex_avg_state_create(int32_t scalar_type, int32_t device_index,
                                          tqex_avg_state **state, char *error,
                                          size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (!state) {
        return 1;
    }
    *state = nullptr;
    try {
        auto created = std::unique_ptr<tqex_avg_state>(
            new tqex_avg_state(ToAtenScalarType(scalar_type), ResolveDevice(device_index)));
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native average state creation error");
        return 1;
    }
}

extern "C" int32_t tqex_avg_state_update(tqex_avg_state *state, const void *data, int64_t count,
                                          char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument("average state must not be null");
        }
        if (count < 0) {
            throw std::invalid_argument("count must be non-negative");
        }
        if (count == 0) {
            return 0;
        }
        if (!data) {
            throw std::invalid_argument("data must not be null when count is non-zero");
        }
        if (count > std::numeric_limits<int64_t>::max() - state->count) {
            throw std::overflow_error("average row count overflow");
        }
        auto cpu_values = at::from_blob(const_cast<void *>(data), {count},
                                        at::TensorOptions().dtype(state->scalar_type).device(at::kCPU));
        auto values = state->device.is_cpu() ? cpu_values : cpu_values.to(state->device);
        state->sum.add_(values.to(at::kDouble).sum());
        state->count += count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native average update error");
        return 1;
    }
}

extern "C" int32_t tqex_avg_state_finalize(tqex_avg_state *state, tqex_avg_result *result) {
    if (!result) {
        return 1;
    }
    ResetResult(result);
    try {
        if (!state) {
            throw std::invalid_argument("average state must not be null");
        }
        if (state->count == 0) {
            result->is_null = 1;
            return 0;
        }
        result->value = state->sum.div(static_cast<double>(state->count)).item<double>();
        return 0;
    } catch (const std::exception &exception) {
        result->status = 1;
        CopyError(result->error, TQEX_C_API_ERROR_CAPACITY, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        result->status = 1;
        CopyError(result->error, TQEX_C_API_ERROR_CAPACITY, "unknown native average finalize error");
        return 1;
    }
}

extern "C" void tqex_avg_state_destroy(tqex_avg_state *state) {
    delete state;
}

extern "C" int32_t tqex_avg_dense(const void *data, int64_t count, int32_t scalar_type,
                                   int32_t device_index, tqex_avg_result *result) {
    if (!result) {
        return 1;
    }
    tqex_avg_state *state = nullptr;
    std::array<char, TQEX_C_API_ERROR_CAPACITY> error {};
    auto status = tqex_avg_state_create(scalar_type, device_index, &state, error.data(), error.size());
    if (status == 0) {
        status = tqex_avg_state_update(state, data, count, error.data(), error.size());
    }
    if (status == 0) {
        status = tqex_avg_state_finalize(state, result);
    } else {
        ResetResult(result);
        result->status = status;
        CopyError(result->error, TQEX_C_API_ERROR_CAPACITY, error.data());
    }
    tqex_avg_state_destroy(state);
    return status;
}
