#include "tqex_aggregate_c_api.h"
#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>
#ifdef TQEX_ROCM_STRING_KERNELS
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
hipError_t TqexCountBooleanMask(const bool *, unsigned, int *, unsigned, hipStream_t);
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct tqex_wide_integer {
    uint64_t lower = 0;
    int64_t upper = 0;
};

struct AggregateSpecState {
    tqex_aggregate_spec spec {};
    bool has_value = false;
    int64_t int64_value = 0;
    double double_value = 0.0;
    tqex_wide_integer wide_integer_value {};
    int64_t count = 0;
    at::Tensor distinct_values;
};

struct PendingAggregateInput {
    std::vector<at::Tensor> values;
    std::vector<at::Tensor> validity;
    int64_t row_count = 0;
};

struct tqex_aggregate_state {
    explicit tqex_aggregate_state(at::Device device_p, std::vector<AggregateSpecState> specs_p)
        : device(std::move(device_p)), specs(std::move(specs_p)) {
    }

    at::Device device;
    std::vector<AggregateSpecState> specs;
    std::unordered_map<int32_t, PendingAggregateInput> pending_inputs;
};

namespace {

tqex_wide_integer WideFromSigned64(int64_t value) {
    tqex_wide_integer result;
    result.lower = static_cast<uint64_t>(value);
    result.upper = value < 0 ? -1 : 0;
    return result;
}

void AddWide(tqex_wide_integer &target, const tqex_wide_integer &increment) {
    const auto previous_lower = target.lower;
    target.lower += increment.lower;
    const uint64_t carry = target.lower < previous_lower ? 1 : 0;
    const auto target_upper = static_cast<uint64_t>(target.upper);
    const auto increment_upper = static_cast<uint64_t>(increment.upper);
    const auto next_upper = target_upper + increment_upper + carry;
    const bool target_negative = target.upper < 0;
    const bool increment_negative = increment.upper < 0;
    const bool next_negative = static_cast<int64_t>(next_upper) < 0;
    if (target_negative == increment_negative && target_negative != next_negative) {
        throw std::overflow_error("integer SUM exceeds signed 128-bit range");
    }
    target.upper = static_cast<int64_t>(next_upper);
}

tqex_wide_integer WideFromHighLowSums(int64_t high_sum, int64_t low_sum) {
    constexpr int64_t BASE = int64_t(1) << 32;
    tqex_wide_integer result;
    result.lower = static_cast<uint64_t>(high_sum) << 32U;
    result.upper = high_sum >= 0 ? high_sum / BASE : -1 - ((-1 - high_sum) / BASE);
    const auto previous_lower = result.lower;
    result.lower += static_cast<uint64_t>(low_sum);
    if (result.lower < previous_lower) {
        if (result.upper == std::numeric_limits<int64_t>::max()) {
            throw std::overflow_error("integer SUM exceeds signed 128-bit range");
        }
        result.upper++;
    }
    return result;
}

void CopyError(char *destination, size_t capacity, const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

void ResetResult(tqex_aggregate_result *result) {
    result->status = 0;
    result->is_null = 0;
    result->value_kind = 0;
    result->int64_value = 0;
    result->double_value = 0.0;
    result->int128_lower = 0;
    result->int128_upper = 0;
    result->error[0] = '\0';
}

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what()) : std::string("unknown native exception");
}

at::ScalarType ToAtenScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_AGGREGATE_SCALAR_INT32:
    case TQEX_AGGREGATE_SCALAR_DATE:
        return at::kInt;
    case TQEX_AGGREGATE_SCALAR_INT64:
    case TQEX_AGGREGATE_SCALAR_TIMESTAMP:
        return at::kLong;
    case TQEX_AGGREGATE_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_AGGREGATE_SCALAR_FLOAT64:
        return at::kDouble;
    default:
        throw std::invalid_argument("unsupported aggregate scalar type");
    }
}

int32_t ToBatchScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_AGGREGATE_SCALAR_INT32:
    case TQEX_AGGREGATE_SCALAR_FLOAT32:
    case TQEX_AGGREGATE_SCALAR_FLOAT64:
    case TQEX_AGGREGATE_SCALAR_INT64:
        return scalar_type;
    case TQEX_AGGREGATE_SCALAR_DATE:
        return TQEX_BATCH_SCALAR_INT32;
    case TQEX_AGGREGATE_SCALAR_TIMESTAMP:
        return TQEX_BATCH_SCALAR_INT64;
    default:
        throw std::invalid_argument("unsupported aggregate scalar type");
    }
}

bool IsIntegerScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_AGGREGATE_SCALAR_INT32 || scalar_type == TQEX_AGGREGATE_SCALAR_INT64 ||
           scalar_type == TQEX_AGGREGATE_SCALAR_DATE || scalar_type == TQEX_AGGREGATE_SCALAR_TIMESTAMP;
}

bool IsFloatingScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_AGGREGATE_SCALAR_FLOAT32 || scalar_type == TQEX_AGGREGATE_SCALAR_FLOAT64;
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

int32_t ToAggregateKind(int32_t kind) {
    switch (kind) {
    case TQEX_AGGREGATE_KIND_COUNT_STAR:
    case TQEX_AGGREGATE_KIND_COUNT_VALUE:
    case TQEX_AGGREGATE_KIND_SUM:
    case TQEX_AGGREGATE_KIND_MIN:
    case TQEX_AGGREGATE_KIND_MAX:
    case TQEX_AGGREGATE_KIND_AVG:
    case TQEX_AGGREGATE_KIND_COUNT_DISTINCT:
        return kind;
    default:
        throw std::invalid_argument("unsupported aggregate kind");
    }
}

struct BatchStatistics {
    int64_t valid_count = 0;
    bool has_valid_values = false;
    tqex_wide_integer wide_int_sum {};
    int64_t int64_min = 0;
    int64_t int64_max = 0;
    double double_sum = 0.0;
    double double_min = 0.0;
    double double_max = 0.0;
};

struct StatisticsRequirements {
    bool wide_sum = false;
    bool double_sum = false;
    bool minimum = false;
    bool maximum = false;
};

constexpr int64_t WIDE_SUM_BATCH_ROWS = 1LL << 20;

tqex_wide_integer TensorWideIntegerSum(const at::Tensor &integers,
                                       int32_t scalar_type) {
    tqex_wide_integer result;
    for (int64_t offset = 0; offset < integers.numel(); offset += WIDE_SUM_BATCH_ROWS) {
        const auto end = std::min(offset + WIDE_SUM_BATCH_ROWS, integers.numel());
        auto batch = integers.slice(0, offset, end);
        if (scalar_type == TQEX_AGGREGATE_SCALAR_INT32) {
            AddWide(result, WideFromSigned64(batch.sum().item<int64_t>()));
            continue;
        }
        auto high = at::bitwise_right_shift(batch, at::Scalar(int64_t(32)));
        auto low = at::bitwise_and(batch, at::Scalar(int64_t(0xFFFFFFFFULL)));
        const auto high_sum = high.sum().item<int64_t>();
        const auto low_sum = low.sum().item<int64_t>();
        AddWide(result, WideFromHighLowSums(high_sum, low_sum));
    }
    return result;
}

at::Tensor FilteredTensor(const tqex_aggregate_state &state, int32_t scalar_type,
                          const void *data, int64_t count, const uint8_t *validity,
                          BatchStatistics &statistics) {
    auto cpu_tensor = at::from_blob(
        const_cast<void *>(data), {count},
        at::TensorOptions().dtype(ToAtenScalarType(scalar_type)).device(at::kCPU));
    auto tensor = state.device.is_cpu() ? cpu_tensor : cpu_tensor.to(state.device);
    if (!validity) {
        statistics.valid_count = count;
        statistics.has_valid_values = count > 0;
        return tensor;
    }
    auto cpu_validity = at::from_blob(
        const_cast<uint8_t *>(validity), {count},
        at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    auto device_validity = state.device.is_cpu() ? cpu_validity : cpu_validity.to(state.device);
    auto mask = device_validity.to(at::kBool);
    auto filtered = tensor.masked_select(mask);
    statistics.valid_count = filtered.numel();
    statistics.has_valid_values = statistics.valid_count > 0;
    if (!statistics.has_valid_values) {
        return at::empty({0}, tensor.options());
    }
    return filtered;
}

BatchStatistics BuildIntegerStatistics(const tqex_aggregate_state &state, int32_t scalar_type,
                                       const void *data, int64_t count,
                                       const uint8_t *validity,
                                       const StatisticsRequirements &requirements) {
    BatchStatistics statistics {};
    auto filtered = FilteredTensor(state, scalar_type, data, count, validity, statistics);
    if (!statistics.has_valid_values) {
        return statistics;
    }
    auto integers = filtered.to(at::kLong);
    if (requirements.minimum) {
        statistics.int64_min = integers.min().item<int64_t>();
    }
    if (requirements.maximum) {
        statistics.int64_max = integers.max().item<int64_t>();
    }
    if (requirements.double_sum) {
        statistics.double_sum = integers.to(at::kDouble).sum().item<double>();
    }
    if (requirements.wide_sum) {
        statistics.wide_int_sum = TensorWideIntegerSum(integers, scalar_type);
    }
    return statistics;
}

BatchStatistics BuildFloatingStatistics(const tqex_aggregate_state &state, int32_t scalar_type,
                                        const void *data, int64_t count,
                                        const uint8_t *validity,
                                        const StatisticsRequirements &requirements) {
    BatchStatistics statistics {};
    auto filtered = FilteredTensor(state, scalar_type, data, count, validity, statistics);
    if (!statistics.has_valid_values) {
        return statistics;
    }
    auto values = filtered.to(at::kDouble);
    if (requirements.double_sum) {
        statistics.double_sum = values.sum().item<double>();
    }
    if (requirements.minimum || requirements.maximum) {
        auto nan_mask = values.isnan();
        const bool has_nan = nan_mask.any().item<bool>();
        if (requirements.minimum) {
            auto non_nan = values.masked_select(nan_mask.logical_not());
            statistics.double_min = non_nan.numel() == 0
                                        ? std::numeric_limits<double>::quiet_NaN()
                                        : non_nan.min().item<double>();
        }
        if (requirements.maximum) {
            statistics.double_max = has_nan ? std::numeric_limits<double>::quiet_NaN()
                                            : values.max().item<double>();
        }
    }
    return statistics;
}

BatchStatistics BuildStatistics(const tqex_aggregate_state &state, int32_t scalar_type,
                                const void *data, int64_t count,
                                const uint8_t *validity,
                                const StatisticsRequirements &requirements) {
    if (count == 0) {
        return {};
    }
    if (!requirements.wide_sum && !requirements.double_sum && !requirements.minimum &&
        !requirements.maximum) {
        BatchStatistics statistics;
        if (!validity) {
            statistics.valid_count = count;
        } else {
            auto cpu_validity = at::from_blob(
                const_cast<uint8_t *>(validity), {count},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
            auto device_validity = state.device.is_cpu() ? cpu_validity : cpu_validity.to(state.device);
            statistics.valid_count = device_validity.to(at::kLong).sum().item<int64_t>();
        }
        statistics.has_valid_values = statistics.valid_count > 0;
        return statistics;
    }
    if (IsIntegerScalarType(scalar_type)) {
        return BuildIntegerStatistics(state, scalar_type, data, count, validity, requirements);
    } else if (IsFloatingScalarType(scalar_type)) {
        return BuildFloatingStatistics(state, scalar_type, data, count, validity, requirements);
    } else {
        throw std::invalid_argument("unsupported aggregate scalar type");
    }
}

BatchStatistics BuildResidentStatistics(const tqex_aggregate_state &state,
                                        int32_t scalar_type, const at::Tensor &values,
                                        const at::Tensor &validity,
                                        const StatisticsRequirements &requirements) {
    if (values.numel() == 0) {
        return {};
    }
    if (values.device() != state.device || validity.device() != state.device) {
        throw std::invalid_argument("resident batch and aggregate devices differ");
    }
    BatchStatistics statistics;
    if (!requirements.wide_sum && !requirements.double_sum && !requirements.minimum &&
        !requirements.maximum) {
        statistics.valid_count = validity.to(at::kLong).sum().item<int64_t>();
        statistics.has_valid_values = statistics.valid_count > 0;
        return statistics;
    }

    auto filtered = values.masked_select(validity);
    statistics.valid_count = filtered.numel();
    statistics.has_valid_values = statistics.valid_count > 0;
    if (!statistics.has_valid_values) {
        return statistics;
    }
    if (IsIntegerScalarType(scalar_type)) {
        auto integers = filtered.to(at::kLong);
        if (requirements.minimum) {
            statistics.int64_min = integers.min().item<int64_t>();
        }
        if (requirements.maximum) {
            statistics.int64_max = integers.max().item<int64_t>();
        }
        if (requirements.double_sum) {
            statistics.double_sum = integers.to(at::kDouble).sum().item<double>();
        }
        if (requirements.wide_sum) {
            statistics.wide_int_sum = TensorWideIntegerSum(integers, scalar_type);
        }
        return statistics;
    }

    auto doubles = filtered.to(at::kDouble);
    if (requirements.double_sum) {
        statistics.double_sum = doubles.sum().item<double>();
    }
    if (requirements.minimum || requirements.maximum) {
        auto nan_mask = doubles.isnan();
        const bool has_nan = nan_mask.any().item<bool>();
        if (requirements.minimum) {
            auto non_nan = doubles.masked_select(nan_mask.logical_not());
            statistics.double_min = non_nan.numel() == 0
                                        ? std::numeric_limits<double>::quiet_NaN()
                                        : non_nan.min().item<double>();
        }
        if (requirements.maximum) {
            statistics.double_max = has_nan ? std::numeric_limits<double>::quiet_NaN()
                                            : doubles.max().item<double>();
        }
    }
    return statistics;
}

void AddCount(int64_t &count, int64_t increment) {
    if (increment < 0 || count > std::numeric_limits<int64_t>::max() - increment) {
        throw std::overflow_error("aggregate row count overflow");
    }
    count += increment;
}

void ApplyCountStar(AggregateSpecState &spec, int64_t row_count) {
    AddCount(spec.count, row_count);
}

void ApplyCountValue(AggregateSpecState &spec, const BatchStatistics &statistics) {
    AddCount(spec.count, statistics.valid_count);
}

void ApplyCountDistinct(AggregateSpecState &spec, const at::Tensor &values,
                        const at::Tensor &validity) {
    auto valid_values = values.masked_select(validity);
    if (valid_values.numel() == 0) {
        return;
    }
    auto unique_values = std::get<0>(at::_unique2(valid_values, true, false, false));
    if (spec.distinct_values.defined()) {
        unique_values = std::get<0>(
            at::_unique2(at::cat({spec.distinct_values, unique_values}, 0), true, false, false));
    }
    spec.distinct_values = std::move(unique_values);
}

void ApplyIntegerAggregation(AggregateSpecState &spec, int32_t kind, const BatchStatistics &statistics) {
    if (!statistics.has_valid_values) {
        return;
    }
    switch (kind) {
    case TQEX_AGGREGATE_KIND_SUM: {
        AddWide(spec.wide_integer_value, statistics.wide_int_sum);
        spec.has_value = true;
        return;
    }
    case TQEX_AGGREGATE_KIND_MIN:
        if (!spec.has_value) {
            spec.int64_value = statistics.int64_min;
            spec.has_value = true;
        } else {
            spec.int64_value = std::min(spec.int64_value, statistics.int64_min);
        }
        return;
    case TQEX_AGGREGATE_KIND_MAX:
        if (!spec.has_value) {
            spec.int64_value = statistics.int64_max;
            spec.has_value = true;
        } else {
            spec.int64_value = std::max(spec.int64_value, statistics.int64_max);
        }
        return;
    case TQEX_AGGREGATE_KIND_AVG:
        spec.double_value += statistics.double_sum;
        AddCount(spec.count, statistics.valid_count);
        spec.has_value = true;
        return;
    default:
        throw std::invalid_argument("integer aggregation kind is not supported");
    }
}

void ApplyFloatingAggregation(AggregateSpecState &spec, int32_t kind, const BatchStatistics &statistics) {
    if (!statistics.has_valid_values) {
        return;
    }
    switch (kind) {
    case TQEX_AGGREGATE_KIND_SUM:
        spec.double_value += statistics.double_sum;
        spec.has_value = true;
        return;
    case TQEX_AGGREGATE_KIND_MIN:
        if (!spec.has_value) {
            spec.double_value = statistics.double_min;
            spec.has_value = true;
        } else if (std::isnan(spec.double_value)) {
            spec.double_value = statistics.double_min;
        } else if (!std::isnan(statistics.double_min)) {
            spec.double_value = std::min(spec.double_value, statistics.double_min);
        } else {
            // A finite minimum sorts before NaN in DuckDB.
        }
        return;
    case TQEX_AGGREGATE_KIND_MAX:
        if (!spec.has_value) {
            spec.double_value = statistics.double_max;
            spec.has_value = true;
        } else if (std::isnan(spec.double_value) || std::isnan(statistics.double_max)) {
            spec.double_value = std::numeric_limits<double>::quiet_NaN();
        } else {
            spec.double_value = std::max(spec.double_value, statistics.double_max);
        }
        return;
    case TQEX_AGGREGATE_KIND_AVG:
        spec.double_value += statistics.double_sum;
        AddCount(spec.count, statistics.valid_count);
        spec.has_value = true;
        return;
    default:
        throw std::invalid_argument("floating aggregation kind is not supported");
    }
}

void FinalizeResult(const AggregateSpecState &spec, tqex_aggregate_result &result) {
    ResetResult(&result);
    switch (spec.spec.kind) {
    case TQEX_AGGREGATE_KIND_COUNT_STAR:
    case TQEX_AGGREGATE_KIND_COUNT_VALUE:
        result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
        result.int64_value = spec.count;
        return;
    case TQEX_AGGREGATE_KIND_COUNT_DISTINCT:
        result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
        result.int64_value = spec.distinct_values.defined() ? spec.distinct_values.numel() : 0;
        return;
    case TQEX_AGGREGATE_KIND_SUM:
        if (!spec.has_value) {
            result.is_null = 1;
            result.value_kind = IsIntegerScalarType(spec.spec.scalar_type) ? TQEX_AGGREGATE_VALUE_KIND_INT128
                                                                            : TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
            return;
        }
        if (IsIntegerScalarType(spec.spec.scalar_type)) {
            result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
            result.int128_lower = spec.wide_integer_value.lower;
            result.int128_upper = spec.wide_integer_value.upper;
        } else {
            result.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
            result.double_value = spec.double_value;
        }
        return;
    case TQEX_AGGREGATE_KIND_MIN:
    case TQEX_AGGREGATE_KIND_MAX:
        if (!spec.has_value) {
            result.is_null = 1;
            result.value_kind = IsIntegerScalarType(spec.spec.scalar_type) ? TQEX_AGGREGATE_VALUE_KIND_INT64
                                                                            : TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
            return;
        }
        if (IsIntegerScalarType(spec.spec.scalar_type)) {
            result.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
            result.int64_value = spec.int64_value;
        } else {
            result.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
            result.double_value = spec.double_value;
        }
        return;
    case TQEX_AGGREGATE_KIND_AVG:
        if (spec.count == 0) {
            result.is_null = 1;
            result.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
            return;
        }
        result.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
        result.double_value = spec.double_value / static_cast<double>(spec.count);
        return;
    default:
        throw std::invalid_argument("unsupported aggregate kind during finalize");
    }
}

std::vector<AggregateSpecState> PrepareSpecs(const tqex_aggregate_spec *specs, int64_t spec_count) {
    if (!specs) {
        throw std::invalid_argument("aggregate specs must not be null");
    }
    if (spec_count <= 0) {
        throw std::invalid_argument("aggregate spec count must be positive");
    }

    std::vector<AggregateSpecState> result;
    result.reserve(static_cast<size_t>(spec_count));
    for (int64_t index = 0; index < spec_count; index++) {
        AggregateSpecState spec_state {};
        spec_state.spec.kind = ToAggregateKind(specs[index].kind);
        spec_state.spec.scalar_type = specs[index].scalar_type;
        spec_state.spec.input_index = specs[index].input_index;
        if (spec_state.spec.input_index < -1) {
            throw std::invalid_argument("aggregate input index must be -1 or non-negative");
        }
        if (!IsIntegerScalarType(spec_state.spec.scalar_type) &&
            !IsFloatingScalarType(spec_state.spec.scalar_type)) {
            throw std::invalid_argument("aggregate scalar type must be int32, int64, float32, or float64");
        }
        result.push_back(spec_state);
    }

    for (size_t left = 0; left < result.size(); left++) {
        if (result[left].spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            continue;
        }
        for (size_t right = left + 1; right < result.size(); right++) {
            if (result[right].spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
                continue;
            }
            if (result[left].spec.input_index == result[right].spec.input_index &&
                result[left].spec.scalar_type != result[right].spec.scalar_type) {
                throw std::invalid_argument("specs on the same input slot must use the same scalar type");
            }
        }
    }
    return result;
}

std::vector<size_t> MatchingSpecs(const tqex_aggregate_state &state, int32_t input_index) {
    std::vector<size_t> result;
    for (size_t index = 0; index < state.specs.size(); index++) {
        const auto &spec = state.specs[index].spec;
        if (spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            if (input_index == -1) {
                result.push_back(index);
            }
            continue;
        }
        if (spec.input_index == input_index) {
            result.push_back(index);
        }
    }
    return result;
}

StatisticsRequirements RequiredStatistics(const tqex_aggregate_state &state,
                                          const std::vector<size_t> &matching) {
    StatisticsRequirements result;
    for (auto index : matching) {
        const auto &spec = state.specs[index].spec;
        switch (spec.kind) {
        case TQEX_AGGREGATE_KIND_SUM:
            if (IsIntegerScalarType(spec.scalar_type)) {
                result.wide_sum = true;
            } else {
                result.double_sum = true;
            }
            break;
        case TQEX_AGGREGATE_KIND_AVG:
            result.double_sum = true;
            break;
        case TQEX_AGGREGATE_KIND_MIN:
            result.minimum = true;
            break;
        case TQEX_AGGREGATE_KIND_MAX:
            result.maximum = true;
            break;
        default:
            break;
        }
    }
    return result;
}

void ApplyStatistics(tqex_aggregate_state &state, const std::vector<size_t> &matching,
                     const BatchStatistics &statistics) {
    for (auto spec_index : matching) {
        auto &spec = state.specs[spec_index];
        switch (spec.spec.kind) {
        case TQEX_AGGREGATE_KIND_COUNT_VALUE:
            ApplyCountValue(spec, statistics);
            break;
        case TQEX_AGGREGATE_KIND_SUM:
        case TQEX_AGGREGATE_KIND_MIN:
        case TQEX_AGGREGATE_KIND_MAX:
        case TQEX_AGGREGATE_KIND_AVG:
            if (IsIntegerScalarType(spec.spec.scalar_type)) {
                ApplyIntegerAggregation(spec, spec.spec.kind, statistics);
            } else {
                ApplyFloatingAggregation(spec, spec.spec.kind, statistics);
            }
            break;
        case TQEX_AGGREGATE_KIND_COUNT_DISTINCT:
            // Raw resident values are merged separately before scalar statistics.
            break;
        default:
            throw std::invalid_argument("count_star must use a row-count update");
        }
    }
}

struct AdditiveResidentInput {
    int32_t input_index = -1;
    int32_t scalar_type = TQEX_AGGREGATE_SCALAR_INT64;
    const TqexBatchColumn *data_column = nullptr;
    std::vector<size_t> matching_specs;
    StatisticsRequirements requirements;
};

bool IsManyUpdateKind(int32_t kind) {
    return kind == TQEX_AGGREGATE_KIND_COUNT_STAR ||
           kind == TQEX_AGGREGATE_KIND_COUNT_VALUE ||
           kind == TQEX_AGGREGATE_KIND_SUM ||
           kind == TQEX_AGGREGATE_KIND_AVG;
}

void ValidateResidentMask(const at::Tensor &mask, int64_t row_count,
                          const at::Device &device, const char *name) {
    if (!mask.defined() || mask.scalar_type() != at::kBool ||
        mask.device() != device || mask.numel() != row_count) {
        throw std::invalid_argument(std::string("resident batch ") + name +
                                    " layout is invalid");
    }
}

struct ResidentManyStatistics {
    int64_t selected_count = 0;
    std::vector<BatchStatistics> inputs;
};

at::Tensor StackLanes(const std::vector<at::Tensor> &lanes) {
    if (lanes.empty()) {
        throw std::invalid_argument("tensor lane list must not be empty");
    }
    return lanes.size() == 1 ? lanes.front().unsqueeze(0)
                             : at::stack(lanes, 0);
}

ResidentManyStatistics BuildResidentManyStatistics(
    const tqex_aggregate_state &state, const tqex_batch_state &batch,
    bool has_count_star, const std::vector<AdditiveResidentInput> &inputs) {
    ResidentManyStatistics result;
    result.inputs.resize(inputs.size());

    std::vector<at::Tensor> count_masks;
    count_masks.reserve(inputs.size() + (has_count_star && !batch.selection_pristine ? 1 : 0));
    const bool count_star_uses_mask = has_count_star && !batch.selection_pristine;
    if (count_star_uses_mask) {
        count_masks.push_back(batch.selection);
    } else if (has_count_star) {
        result.selected_count = batch.row_count;
    }
    for (const auto &input : inputs) {
        count_masks.push_back(input.data_column->validity);
    }

    at::Tensor data_masks;
    if (!count_masks.empty()) {
        auto masks = StackLanes(count_masks);
        if (!batch.selection_pristine) {
            masks = masks.logical_and(batch.selection.unsqueeze(0));
        }
        auto counts = masks.to(at::kLong).sum(1).to(at::kCPU).contiguous();
        const auto *count_values = counts.data_ptr<int64_t>();
        int64_t count_lane = 0;
        if (count_star_uses_mask) {
            result.selected_count = count_values[count_lane++];
        }
        for (size_t lane = 0; lane < inputs.size(); ++lane) {
            auto &statistics = result.inputs[lane];
            statistics.valid_count = count_values[count_lane++];
            statistics.has_valid_values = statistics.valid_count > 0;
        }
        data_masks = inputs.empty()
                         ? at::Tensor()
                         : masks.narrow(0, count_star_uses_mask ? 1 : 0,
                                        static_cast<int64_t>(inputs.size()));
    }

    std::vector<size_t> wide_lanes;
    std::vector<at::Tensor> wide_values;
    std::vector<at::Tensor> wide_masks;
    std::vector<size_t> double_lanes;
    std::vector<at::Tensor> double_values;
    std::vector<at::Tensor> double_masks;
    for (size_t lane = 0; lane < inputs.size(); ++lane) {
        const auto &input = inputs[lane];
        if (input.requirements.wide_sum) {
            wide_lanes.push_back(lane);
            wide_values.push_back(input.data_column->values.to(at::kLong));
            wide_masks.push_back(data_masks.select(0, static_cast<int64_t>(lane)));
        }
        if (input.requirements.double_sum) {
            double_lanes.push_back(lane);
            double_values.push_back(input.data_column->values.to(at::kDouble));
            double_masks.push_back(data_masks.select(0, static_cast<int64_t>(lane)));
        }
    }

    if (!wide_lanes.empty() && batch.row_count > 0) {
        auto values = StackLanes(wide_values);
        auto masks = StackLanes(wide_masks);
        for (int64_t offset = 0; offset < batch.row_count;
             offset += WIDE_SUM_BATCH_ROWS) {
            const auto end = std::min(offset + WIDE_SUM_BATCH_ROWS,
                                      batch.row_count);
            auto chunk_values = values.slice(1, offset, end);
            auto chunk_masks = masks.slice(1, offset, end);
            auto selected = at::where(chunk_masks, chunk_values,
                                      at::zeros_like(chunk_values));
            auto high = at::bitwise_right_shift(
                            selected, at::Scalar(int64_t(32)))
                            .sum(1);
            auto low = at::bitwise_and(
                           selected,
                           at::Scalar(int64_t(0xFFFFFFFFULL)))
                           .sum(1);
            auto limbs = at::stack({high, low}, 1).to(at::kCPU).contiguous();
            const auto *limb_values = limbs.data_ptr<int64_t>();
            for (size_t row = 0; row < wide_lanes.size(); ++row) {
                AddWide(result.inputs[wide_lanes[row]].wide_int_sum,
                        WideFromHighLowSums(limb_values[row * 2],
                                            limb_values[row * 2 + 1]));
            }
        }
    }

    if (!double_lanes.empty() && batch.row_count > 0) {
        auto values = StackLanes(double_values);
        auto masks = StackLanes(double_masks);
        auto sums = at::where(masks, values, at::zeros_like(values))
                        .sum(1)
                        .to(at::kCPU)
                        .contiguous();
        const auto *sum_values = sums.data_ptr<double>();
        for (size_t row = 0; row < double_lanes.size(); ++row) {
            result.inputs[double_lanes[row]].double_sum = sum_values[row];
        }
    }
    return result;
}

constexpr int64_t RESIDENT_AGGREGATE_MORSEL_ROWS = 1LL << 20;

int64_t CountSelected(const at::Tensor &mask) {
#ifdef TQEX_ROCM_STRING_KERNELS
    if (mask.is_cuda() && mask.scalar_type() == at::kBool && mask.is_contiguous() &&
        mask.numel() > 0 && mask.numel() <= std::numeric_limits<int>::max()) {
        const c10::hip::HIPGuard guard(mask.get_device());
        const unsigned n = static_cast<unsigned>(mask.numel());
        const unsigned blocks = std::min(1024u, (n + 255) / 256);
        auto tmp = at::empty({blocks + 1}, mask.options().dtype(at::kInt));
        auto rc = TqexCountBooleanMask(mask.const_data_ptr<bool>(), n, tmp.data_ptr<int>(),
                                      blocks, c10::hip::getCurrentHIPStream(mask.get_device()).stream());
        if (rc != hipSuccess)
            throw std::runtime_error(hipGetErrorString(rc));
        return tmp.select(0, blocks).item<int>();
    }
#endif
    return mask.to(at::kLong).sum().item<int64_t>();
}

void FlushResidentInput(tqex_aggregate_state &state, int32_t input_index) {
    auto pending_entry = state.pending_inputs.find(input_index);
    if (pending_entry == state.pending_inputs.end() || pending_entry->second.row_count == 0) {
        return;
    }
    auto matching = MatchingSpecs(state, input_index);
    if (matching.empty()) {
        throw std::invalid_argument("resident aggregate input has no matching spec");
    }
    auto &pending = pending_entry->second;
    auto validity = pending.validity.size() == 1 ? pending.validity[0]
                                                 : at::cat(pending.validity, 0);
    if (input_index < 0) {
        const auto selected_count = CountSelected(validity);
        for (auto spec_index : matching) {
            ApplyCountStar(state.specs[spec_index], selected_count);
        }
    } else {
        auto values = pending.values.size() == 1 ? pending.values[0]
                                                 : at::cat(pending.values, 0);
        for (auto spec_index : matching) {
            if (state.specs[spec_index].spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT) {
                ApplyCountDistinct(state.specs[spec_index], values, validity);
            }
        }
        const auto scalar_type = state.specs[matching[0]].spec.scalar_type;
        auto statistics = BuildResidentStatistics(
            state, scalar_type, values, validity, RequiredStatistics(state, matching));
        ApplyStatistics(state, matching, statistics);
    }
    pending.values.clear();
    pending.validity.clear();
    pending.row_count = 0;
}

} // namespace

extern "C" uint32_t tqex_aggregate_c_api_version(void) {
    return TQEX_AGGREGATE_C_API_VERSION;
}

extern "C" int32_t tqex_aggregate_backend_available(int32_t device_index, char *error, size_t error_capacity) {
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

extern "C" int32_t tqex_aggregate_state_create(const tqex_aggregate_spec *specs, int64_t spec_count,
                                                int32_t device_index, tqex_aggregate_state **state,
                                                char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (!state) {
        return 1;
    }
    *state = nullptr;
    try {
        auto created = std::unique_ptr<tqex_aggregate_state>(
            new tqex_aggregate_state(ResolveDevice(device_index), PrepareSpecs(specs, spec_count)));
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native aggregate state creation error");
        return 1;
    }
}

extern "C" int32_t tqex_aggregate_state_update(tqex_aggregate_state *state, int32_t input_index,
                                                const void *data, int64_t count, const uint8_t *validity,
                                                char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state) {
            throw std::invalid_argument("aggregate state must not be null");
        }
        if (count < 0) {
            throw std::invalid_argument("count must be non-negative");
        }
        auto matching = MatchingSpecs(*state, input_index);
        if (matching.empty()) {
            throw std::invalid_argument("no aggregate spec matches the requested input slot");
        }
        if (count == 0) {
            return 0;
        }

        const auto first_kind = state->specs[matching[0]].spec.kind;
        if (first_kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            if (data) {
                throw std::invalid_argument("COUNT_STAR update does not accept an input buffer");
            }
            for (auto spec_index : matching) {
                ApplyCountStar(state->specs[spec_index], count);
            }
            return 0;
        }

        if (!data) {
            throw std::invalid_argument("aggregate update requires a dense input buffer");
        }

        const auto scalar_type = state->specs[matching[0]].spec.scalar_type;
        for (auto spec_index : matching) {
            if (state->specs[spec_index].spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT) {
                auto cpu_values = at::from_blob(
                    const_cast<void *>(data), {count},
                    at::TensorOptions().dtype(ToAtenScalarType(scalar_type)).device(at::kCPU));
                auto values = state->device.is_cpu() ? cpu_values : cpu_values.to(state->device);
                at::Tensor valid_mask;
                if (validity) {
                    auto cpu_validity = at::from_blob(
                        const_cast<uint8_t *>(validity), {count},
                        at::TensorOptions().dtype(at::kByte).device(at::kCPU));
                    valid_mask = state->device.is_cpu() ? cpu_validity.to(at::kBool)
                                                        : cpu_validity.to(state->device).to(at::kBool);
                } else {
                    valid_mask = at::ones({count}, at::TensorOptions().dtype(at::kBool).device(state->device));
                }
                ApplyCountDistinct(state->specs[spec_index], values, valid_mask);
            }
        }
        auto statistics = BuildStatistics(*state, scalar_type, data, count, validity,
                                          RequiredStatistics(*state, matching));
        ApplyStatistics(*state, matching, statistics);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native aggregate update error");
        return 1;
    }
}

extern "C" int32_t tqex_aggregate_state_update_batch(
    tqex_aggregate_state *state, int32_t input_index, const tqex_batch_state *batch,
    int32_t column_slot, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state || !batch) {
            throw std::invalid_argument("aggregate state and resident batch must not be null");
        }
        auto matching = MatchingSpecs(*state, input_index);
        if (matching.empty()) {
            throw std::invalid_argument("no aggregate spec matches the requested input slot");
        }
        if (input_index < 0) {
            if (column_slot != -1) {
                throw std::invalid_argument("COUNT_STAR resident update expects column_slot=-1");
            }
            auto &pending = state->pending_inputs[input_index];
            // Deferred aggregation owns the selection at update time. A later
            // batch reset/truncate or in-place predicate must not rewrite it.
            pending.validity.push_back(batch->selection.clone());
            AddCount(pending.row_count, batch->row_count);
            if (pending.row_count >= RESIDENT_AGGREGATE_MORSEL_ROWS) {
                FlushResidentInput(*state, input_index);
            }
            return 0;
        }
        if (column_slot < 0 || static_cast<size_t>(column_slot) >= batch->columns.size()) {
            throw std::out_of_range("resident batch column slot is out of range");
        }
        const auto &column = batch->columns[static_cast<size_t>(column_slot)];
        const auto scalar_type = state->specs[matching[0]].spec.scalar_type;
        for (auto spec_index : matching) {
            if (state->specs[spec_index].spec.scalar_type != scalar_type) {
                throw std::invalid_argument(
                    "aggregate specs sharing one input use different scalar types");
            }
        }
        if (column.scalar_type != ToBatchScalarType(scalar_type)) {
            throw std::invalid_argument("resident batch column scalar type differs from aggregate spec");
        }
        if (batch->device != state->device) {
            throw std::invalid_argument("resident batch device differs from aggregate state device");
        }
        if (!column.values.defined() ||
            column.values.scalar_type() != ToAtenScalarType(scalar_type) ||
            column.values.device() != state->device ||
            column.values.numel() != batch->row_count) {
            throw std::invalid_argument(
                "resident batch column physical layout differs from aggregate spec");
        }
        if (!column.validity.defined() ||
            column.validity.scalar_type() != at::kBool ||
            column.validity.device() != state->device ||
            column.validity.numel() != batch->row_count ||
            !batch->selection.defined() ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.device() != state->device ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument(
                "resident batch validity or selection layout is invalid");
        }
        auto &pending = state->pending_inputs[input_index];
        pending.values.push_back(column.values);
        pending.validity.push_back(at::logical_and(column.validity, batch->selection));
        AddCount(pending.row_count, batch->row_count);
        if (pending.row_count >= RESIDENT_AGGREGATE_MORSEL_ROWS) {
            FlushResidentInput(*state, input_index);
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown resident aggregate update error");
        return 1;
    }
}

extern "C" int32_t tqex_aggregate_state_update_many_batch(
    tqex_aggregate_state *state, const tqex_batch_state *batch,
    const tqex_aggregate_batch_input *inputs, int64_t input_count,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        if (!state || !batch) {
            throw std::invalid_argument(
                "aggregate state and resident batch must not be null");
        }
        if (batch->device != state->device) {
            throw std::invalid_argument(
                "resident batch device differs from aggregate state device");
        }
        if (batch->row_count < 0) {
            throw std::invalid_argument(
                "resident batch row count must be non-negative");
        }
        if (input_count <= 0) {
            throw std::invalid_argument(
                "multi-input aggregate update requires at least one input");
        }
        if (!inputs) {
            throw std::invalid_argument(
                "multi-input aggregate descriptors must not be null");
        }
        ValidateResidentMask(batch->selection, batch->row_count,
                             state->device, "selection");

        bool has_count_star = false;
        std::vector<size_t> count_star_specs;
        std::vector<AdditiveResidentInput> data_inputs;
        data_inputs.reserve(static_cast<size_t>(input_count));
        std::unordered_set<int32_t> seen_input_indices;
        for (int64_t input_position = 0; input_position < input_count;
             ++input_position) {
            const auto &descriptor = inputs[input_position];
            if (!seen_input_indices.insert(descriptor.input_index).second) {
                throw std::invalid_argument(
                    "multi-input aggregate update contains a duplicate input_index");
            }
            auto matching = MatchingSpecs(*state, descriptor.input_index);
            if (matching.empty()) {
                throw std::invalid_argument(
                    "no aggregate spec matches a requested multi-input slot");
            }
            for (const auto spec_index : matching) {
                if (!IsManyUpdateKind(state->specs[spec_index].spec.kind)) {
                    throw std::invalid_argument(
                        "multi-input aggregate update supports only COUNT/SUM/AVG aggregate kinds");
                }
            }

            if (descriptor.input_index < 0) {
                if (descriptor.data_slot != -1) {
                    throw std::invalid_argument(
                        "COUNT_STAR multi-input update expects data_slot=-1");
                }
                has_count_star = true;
                count_star_specs = std::move(matching);
                continue;
            }
            if (descriptor.data_slot < 0 ||
                static_cast<size_t>(descriptor.data_slot) >=
                    batch->columns.size()) {
                throw std::out_of_range(
                    "resident batch data slot is out of range");
            }

            const auto scalar_type =
                state->specs[matching.front()].spec.scalar_type;
            for (const auto spec_index : matching) {
                if (state->specs[spec_index].spec.scalar_type != scalar_type) {
                    throw std::invalid_argument(
                        "aggregate specs sharing one input use different scalar types");
                }
            }
            const auto &column =
                batch->columns[static_cast<size_t>(descriptor.data_slot)];
            if (column.scalar_type != ToBatchScalarType(scalar_type) ||
                !column.values.defined() ||
                column.values.scalar_type() != ToAtenScalarType(scalar_type) ||
                column.values.device() != state->device ||
                column.values.numel() != batch->row_count) {
                throw std::invalid_argument(
                    "resident batch data slot scalar type or physical layout differs from aggregate spec");
            }
            ValidateResidentMask(column.validity, batch->row_count,
                                 state->device, "column validity");

            AdditiveResidentInput input;
            input.input_index = descriptor.input_index;
            input.scalar_type = scalar_type;
            input.data_column = &column;
            input.matching_specs = std::move(matching);
            input.requirements =
                RequiredStatistics(*state, input.matching_specs);
            data_inputs.push_back(std::move(input));
        }

        auto statistics = BuildResidentManyStatistics(
            *state, *batch, has_count_star, data_inputs);
        if (has_count_star) {
            for (const auto spec_index : count_star_specs) {
                ApplyCountStar(state->specs[spec_index],
                               statistics.selected_count);
            }
        }
        for (size_t lane = 0; lane < data_inputs.size(); ++lane) {
            ApplyStatistics(*state, data_inputs[lane].matching_specs,
                            statistics.inputs[lane]);
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown multi-input resident aggregate update error");
        return 1;
    }
}

extern "C" int32_t tqex_aggregate_state_finalize(tqex_aggregate_state *state, tqex_aggregate_result *results,
                                                  int64_t result_count, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (!results) {
        CopyError(error, error_capacity, "aggregate results must not be null");
        return 1;
    }
    try {
        if (!state) {
            throw std::invalid_argument("aggregate state must not be null");
        }
        if (result_count != static_cast<int64_t>(state->specs.size())) {
            throw std::invalid_argument("aggregate result count does not match spec count");
        }
        for (auto &entry : state->pending_inputs) {
            FlushResidentInput(*state, entry.first);
        }
        for (size_t index = 0; index < state->specs.size(); index++) {
            FinalizeResult(state->specs[index], results[index]);
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        for (int64_t index = 0; index < result_count; index++) {
            ResetResult(&results[index]);
            results[index].status = 1;
            CopyError(results[index].error, TQEX_AGGREGATE_C_API_ERROR_CAPACITY, ExceptionMessage(exception));
        }
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native aggregate finalize error");
        for (int64_t index = 0; index < result_count; index++) {
            ResetResult(&results[index]);
            results[index].status = 1;
            CopyError(results[index].error, TQEX_AGGREGATE_C_API_ERROR_CAPACITY,
                      "unknown native aggregate finalize error");
        }
        return 1;
    }
}

extern "C" void tqex_aggregate_state_destroy(tqex_aggregate_state *state) {
    delete state;
}
