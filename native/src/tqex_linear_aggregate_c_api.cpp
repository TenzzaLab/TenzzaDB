#include "tqex_linear_aggregate_c_api.h"
#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct tqex_linear_aggregate_state {
    tqex_linear_aggregate_state(at::Device device_p, int32_t scalar_type_p,
                                std::vector<tqex_linear_aggregate_spec> specs_p)
        : device(std::move(device_p)), scalar_type(scalar_type_p), specs(std::move(specs_p)) {
    }

    at::Device device;
    int32_t scalar_type;
    std::vector<tqex_linear_aggregate_spec> specs;
    struct Wide128 {
        uint64_t lower = 0;
        int64_t upper = 0;
    } integer_sum {};
    double floating_sum = 0.0;
    int64_t valid_count = 0;
    bool filtered = false;
    int32_t filter_compare_kind = 0;
    int64_t filter_int64_value = 0;
    double filter_double_value = 0.0;
};

namespace {

constexpr int64_t kSumBatchRows = 1LL << 20;
constexpr uint64_t kUInt32Mask = 0xFFFFFFFFULL;
constexpr uint64_t kInt128SignBit = 0x8000000000000000ULL;

struct UInt128 {
    uint64_t lower = 0;
    uint64_t upper = 0;
};

struct UInt192 {
    uint64_t limb0 = 0;
    uint64_t limb1 = 0;
    uint64_t limb2 = 0;
};

using Wide128 = tqex_linear_aggregate_state::Wide128;

void CopyError(char *destination, size_t capacity, const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

void ResetResult(tqex_linear_aggregate_result *result) {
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
    case TQEX_LINEAR_AGGREGATE_SCALAR_INT32:
    case TQEX_LINEAR_AGGREGATE_SCALAR_DATE:
        return at::kInt;
    case TQEX_LINEAR_AGGREGATE_SCALAR_INT64:
    case TQEX_LINEAR_AGGREGATE_SCALAR_TIMESTAMP:
        return at::kLong;
    case TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT64:
        return at::kDouble;
    default:
        throw std::invalid_argument("unsupported linear aggregate scalar type");
    }
}

bool IsIntegerScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_INT32 ||
           scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_INT64 ||
           scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_DATE ||
           scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_TIMESTAMP;
}

bool IsFloatingScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT32 ||
           scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT64;
}

bool BatchScalarMatchesLinearType(int32_t batch_type, int32_t linear_type) {
    return batch_type == linear_type ||
           (linear_type == TQEX_LINEAR_AGGREGATE_SCALAR_DATE &&
            batch_type == TQEX_BATCH_SCALAR_INT32) ||
           (linear_type == TQEX_LINEAR_AGGREGATE_SCALAR_TIMESTAMP &&
            batch_type == TQEX_BATCH_SCALAR_INT64);
}

template <class T>
bool CompareFilteredValue(T value, T threshold, int32_t compare_kind) {
    switch (compare_kind) {
    case TQEX_FILTER_COMPARE_EQ:
        return value == threshold;
    case TQEX_FILTER_COMPARE_NE:
        return value != threshold;
    case TQEX_FILTER_COMPARE_LT:
        return value < threshold;
    case TQEX_FILTER_COMPARE_LE:
        return value <= threshold;
    case TQEX_FILTER_COMPARE_GT:
        return value > threshold;
    case TQEX_FILTER_COMPARE_GE:
        return value >= threshold;
    default:
        throw std::invalid_argument("unsupported fused linear filter comparison");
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

int64_t SafeAddCount(int64_t lhs, int64_t rhs) {
    if ((rhs > 0 && lhs > std::numeric_limits<int64_t>::max() - rhs) ||
        (rhs < 0 && lhs < std::numeric_limits<int64_t>::min() - rhs)) {
        throw std::overflow_error("linear aggregate COUNT exceeds signed 64-bit range");
    }
    return lhs + rhs;
}

Wide128 WideFromInt64(int64_t value) {
    Wide128 result;
    result.lower = static_cast<uint64_t>(value);
    result.upper = value < 0 ? -1 : 0;
    return result;
}

bool WideIsNegative(const Wide128 &value) {
    return value.upper < 0;
}

Wide128 WideFromUnsigned128(const UInt128 &value) {
    Wide128 result;
    result.lower = value.lower;
    result.upper = static_cast<int64_t>(value.upper);
    return result;
}

UInt128 Unsigned128FromWideAbs(const Wide128 &value) {
    if (!WideIsNegative(value)) {
        return UInt128 {value.lower, static_cast<uint64_t>(value.upper)};
    }
    UInt128 result;
    result.lower = ~value.lower + 1;
    result.upper = ~static_cast<uint64_t>(value.upper) + (result.lower == 0 ? 1 : 0);
    return result;
}

bool WideAddInPlace(Wide128 &lhs, const Wide128 &rhs) {
    const auto previous_lower = lhs.lower;
    lhs.lower += rhs.lower;
    const uint64_t carry = lhs.lower < previous_lower ? 1 : 0;
    const auto lhs_upper = static_cast<uint64_t>(lhs.upper);
    const auto rhs_upper = static_cast<uint64_t>(rhs.upper);
    const auto next_upper = lhs_upper + rhs_upper + carry;
    const bool lhs_negative = lhs.upper < 0;
    const bool rhs_negative = rhs.upper < 0;
    const bool result_negative = static_cast<int64_t>(next_upper) < 0;
    if (lhs_negative == rhs_negative && lhs_negative != result_negative) {
        return false;
    }
    lhs.upper = static_cast<int64_t>(next_upper);
    return true;
}

Wide128 WideShiftLeftUnchecked(Wide128 value, unsigned bits) {
    if (bits == 0) {
        return value;
    }
    if (bits >= 128) {
        return Wide128 {};
    }
    Wide128 result {};
    const uint64_t lower = value.lower;
    const uint64_t upper = static_cast<uint64_t>(value.upper);
    if (bits < 64) {
        result.lower = lower << bits;
        result.upper = static_cast<int64_t>((upper << bits) | (lower >> (64 - bits)));
        return result;
    }
    result.lower = 0;
    result.upper = static_cast<int64_t>(lower << (bits - 64));
    return result;
}

std::pair<uint64_t, uint64_t> Mul64x64To128(uint64_t lhs, uint64_t rhs) {
    const uint64_t lhs_lo = lhs & kUInt32Mask;
    const uint64_t lhs_hi = lhs >> 32;
    const uint64_t rhs_lo = rhs & kUInt32Mask;
    const uint64_t rhs_hi = rhs >> 32;

    const uint64_t p0 = lhs_lo * rhs_lo;
    const uint64_t p1 = lhs_lo * rhs_hi;
    const uint64_t p2 = lhs_hi * rhs_lo;
    const uint64_t p3 = lhs_hi * rhs_hi;

    const uint64_t middle = (p0 >> 32) + (p1 & kUInt32Mask) + (p2 & kUInt32Mask);
    const uint64_t lower = (p0 & kUInt32Mask) | (middle << 32);
    const uint64_t upper = p3 + (p1 >> 32) + (p2 >> 32) + (middle >> 32);
    return {lower, upper};
}

UInt192 AddUnsigned192(const UInt192 &lhs, const UInt192 &rhs) {
    UInt192 result;
    result.limb0 = lhs.limb0 + rhs.limb0;
    const uint64_t carry0 = result.limb0 < lhs.limb0 ? 1 : 0;

    const uint64_t limb1_sum = lhs.limb1 + rhs.limb1;
    const uint64_t carry1 = limb1_sum < lhs.limb1 ? 1 : 0;
    result.limb1 = limb1_sum + carry0;
    const uint64_t carry2 = result.limb1 < limb1_sum ? 1 : 0;

    result.limb2 = lhs.limb2 + rhs.limb2 + carry1 + carry2;
    return result;
}

int CompareUnsigned192(const UInt192 &lhs, const UInt192 &rhs) {
    if (lhs.limb2 != rhs.limb2) {
        return lhs.limb2 < rhs.limb2 ? -1 : 1;
    }
    if (lhs.limb1 != rhs.limb1) {
        return lhs.limb1 < rhs.limb1 ? -1 : 1;
    }
    if (lhs.limb0 != rhs.limb0) {
        return lhs.limb0 < rhs.limb0 ? -1 : 1;
    }
    return 0;
}

UInt192 SubtractUnsigned192(const UInt192 &lhs, const UInt192 &rhs) {
    UInt192 result;
    auto subtract_with_borrow = [](uint64_t lhs_limb, uint64_t rhs_limb, uint64_t borrow_in,
                                   uint64_t &borrow_out) {
        const bool wrapped_rhs = borrow_in == 1 && rhs_limb == std::numeric_limits<uint64_t>::max();
        const uint64_t subtrahend = rhs_limb + borrow_in;
        borrow_out = (wrapped_rhs || lhs_limb < subtrahend) ? 1 : 0;
        return lhs_limb - subtrahend;
    };

    uint64_t borrow = 0;
    result.limb0 = subtract_with_borrow(lhs.limb0, rhs.limb0, 0, borrow);
    result.limb1 = subtract_with_borrow(lhs.limb1, rhs.limb1, borrow, borrow);
    result.limb2 = subtract_with_borrow(lhs.limb2, rhs.limb2, borrow, borrow);
    return result;
}

UInt192 MultiplyUnsigned128ByUnsigned64(const UInt128 &lhs, uint64_t rhs) {
    const auto [lo_lower, lo_upper] = Mul64x64To128(lhs.lower, rhs);
    const auto [hi_lower, hi_upper] = Mul64x64To128(lhs.upper, rhs);

    UInt192 result;
    result.limb0 = lo_lower;

    const uint64_t middle = lo_upper + hi_lower;
    const uint64_t carry = middle < lo_upper ? 1 : 0;
    result.limb1 = middle;
    result.limb2 = hi_upper + carry;
    return result;
}

UInt192 MultiplySigned128BySigned64(const Wide128 &lhs, int64_t rhs) {
    if (rhs == 0) {
        return UInt192 {};
    }
    const bool negative = WideIsNegative(lhs) ^ (rhs < 0);
    const UInt128 lhs_mag = Unsigned128FromWideAbs(lhs);
    const uint64_t rhs_mag = rhs < 0 ? static_cast<uint64_t>(-(rhs + 1)) + 1 : static_cast<uint64_t>(rhs);
    UInt192 product = MultiplyUnsigned128ByUnsigned64(lhs_mag, rhs_mag);
    if (!negative) {
        return product;
    }
    UInt192 negated {};
    negated.limb0 = ~product.limb0 + 1;
    const uint64_t carry0 = negated.limb0 == 0 ? 1 : 0;
    negated.limb1 = ~product.limb1 + carry0;
    const uint64_t carry1 = negated.limb1 == 0 && carry0 == 1 ? 1 : 0;
    negated.limb2 = ~product.limb2 + carry1;
    return negated;
}

UInt192 MultiplySigned64BySigned64(int64_t lhs, int64_t rhs) {
    if (lhs == 0 || rhs == 0) {
        return UInt192 {};
    }
    const bool negative = (lhs < 0) ^ (rhs < 0);
    const uint64_t lhs_mag = lhs < 0 ? static_cast<uint64_t>(-(lhs + 1)) + 1 : static_cast<uint64_t>(lhs);
    const uint64_t rhs_mag = rhs < 0 ? static_cast<uint64_t>(-(rhs + 1)) + 1 : static_cast<uint64_t>(rhs);
    const auto [lower, upper] = Mul64x64To128(lhs_mag, rhs_mag);
    UInt192 product {};
    product.limb0 = lower;
    product.limb1 = upper;
    if (!negative) {
        return product;
    }
    UInt192 negated {};
    negated.limb0 = ~product.limb0 + 1;
    const uint64_t carry0 = negated.limb0 == 0 ? 1 : 0;
    negated.limb1 = ~product.limb1 + carry0;
    const uint64_t carry1 = negated.limb1 == 0 && carry0 == 1 ? 1 : 0;
    negated.limb2 = ~product.limb2 + carry1;
    return negated;
}

bool FitsSigned128(const UInt192 &magnitude, bool negative) {
    if (magnitude.limb2 != 0) {
        return false;
    }
    if (!negative) {
        return (magnitude.limb1 & kInt128SignBit) == 0;
    }
    if (magnitude.limb1 > kInt128SignBit) {
        return false;
    }
    if (magnitude.limb1 == kInt128SignBit && magnitude.limb0 != 0) {
        return false;
    }
    return true;
}

Wide128 Signed192ToWide128(const UInt192 &magnitude, bool negative) {
    if (!FitsSigned128(magnitude, negative)) {
        throw std::overflow_error("linear aggregate result exceeds signed 128-bit range");
    }
    if (!negative) {
        return Wide128 {magnitude.limb0, static_cast<int64_t>(magnitude.limb1)};
    }
    Wide128 result;
    result.lower = ~magnitude.limb0 + 1;
    const uint64_t carry = result.lower == 0 ? 1 : 0;
    result.upper = static_cast<int64_t>(~magnitude.limb1 + carry);
    return result;
}

struct Signed192 {
    UInt192 magnitude {};
    bool negative = false;
};

Signed192 AddSigned192(const Signed192 &lhs, const Signed192 &rhs) {
    if (lhs.negative == rhs.negative) {
        return Signed192 {AddUnsigned192(lhs.magnitude, rhs.magnitude), lhs.negative};
    }
    const int comparison = CompareUnsigned192(lhs.magnitude, rhs.magnitude);
    if (comparison == 0) {
        return Signed192 {};
    }
    if (comparison > 0) {
        return Signed192 {SubtractUnsigned192(lhs.magnitude, rhs.magnitude), lhs.negative};
    }
    return Signed192 {SubtractUnsigned192(rhs.magnitude, lhs.magnitude), rhs.negative};
}

Signed192 Multiply128By64ToSigned192(const Wide128 &value, int64_t factor) {
    if (factor == 0) {
        return Signed192 {};
    }
    const bool negative = WideIsNegative(value) ^ (factor < 0);
    const UInt128 magnitude = Unsigned128FromWideAbs(value);
    const uint64_t factor_mag = factor < 0 ? static_cast<uint64_t>(-(factor + 1)) + 1 : static_cast<uint64_t>(factor);
    UInt192 product = MultiplyUnsigned128ByUnsigned64(magnitude, factor_mag);
    return Signed192 {product, negative};
}

Signed192 Multiply64By64ToSigned192(int64_t lhs, int64_t rhs) {
    if (lhs == 0 || rhs == 0) {
        return Signed192 {};
    }
    const bool negative = (lhs < 0) ^ (rhs < 0);
    const uint64_t lhs_mag = lhs < 0 ? static_cast<uint64_t>(-(lhs + 1)) + 1 : static_cast<uint64_t>(lhs);
    const uint64_t rhs_mag = rhs < 0 ? static_cast<uint64_t>(-(rhs + 1)) + 1 : static_cast<uint64_t>(rhs);
    const auto [lower, upper] = Mul64x64To128(lhs_mag, rhs_mag);
    UInt192 product;
    product.limb0 = lower;
    product.limb1 = upper;
    return Signed192 {product, negative};
}

template <typename T>
at::Tensor LoadTensorFromBlob(const T *data, int64_t count, at::ScalarType scalar_type,
                              const at::Device &device) {
    auto cpu_tensor = at::from_blob(
        const_cast<T *>(data), {count},
        at::TensorOptions().dtype(scalar_type).device(at::kCPU));
    return device.is_cpu() ? cpu_tensor : cpu_tensor.to(device);
}

at::Tensor LoadMaskFromBlob(const uint8_t *validity, int64_t count, const at::Device &device) {
    auto cpu_mask = at::from_blob(
        const_cast<uint8_t *>(validity), {count},
        at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    auto device_mask = device.is_cpu() ? cpu_mask : cpu_mask.to(device);
    return device_mask.to(at::kBool);
}

at::Tensor LoadResidentMask(const tqex_batch_state *batch, const TqexBatchColumn &column) {
    if (!batch->selection.defined()) {
        throw std::invalid_argument("resident batch selection mask is not defined");
    }
    if (batch->selection.scalar_type() != at::kBool) {
        throw std::invalid_argument("resident batch selection mask must be boolean");
    }
    if (batch->selection.device() != batch->device) {
        throw std::invalid_argument("resident batch selection mask device differs from resident batch device");
    }
    if (batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument("resident batch selection mask length differs from row count");
    }

    auto mask = batch->selection;
    if (column.validity.defined()) {
        if (column.validity.scalar_type() != at::kBool) {
            throw std::invalid_argument("resident batch validity mask must be boolean");
        }
        if (column.validity.device() != batch->device) {
            throw std::invalid_argument("resident batch validity device differs from resident batch device");
        }
        if (column.validity.numel() != batch->row_count) {
            throw std::invalid_argument("resident batch validity mask length differs from row count");
        }
        mask = mask.logical_and(column.validity);
    }
    return mask;
}

Wide128 SumInt32Tensor(const at::Tensor &values) {
    Wide128 total {};
    for (int64_t offset = 0; offset < values.numel(); offset += kSumBatchRows) {
        const auto end = std::min(offset + kSumBatchRows, values.numel());
        auto chunk = values.slice(0, offset, end);
        const auto chunk_sum = chunk.sum().item<int64_t>();
        if (!WideAddInPlace(total, WideFromInt64(chunk_sum))) {
            throw std::overflow_error("linear aggregate SUM exceeds signed 128-bit range");
        }
    }
    return total;
}

Wide128 SumInt64Tensor(const at::Tensor &values) {
    Wide128 total {};
    for (int64_t offset = 0; offset < values.numel(); offset += kSumBatchRows) {
        const auto end = std::min(offset + kSumBatchRows, values.numel());
        auto chunk = values.slice(0, offset, end);
        auto high = at::bitwise_right_shift(chunk, at::Scalar(int64_t(32)));
        auto low = at::bitwise_and(chunk, at::Scalar(int64_t(kUInt32Mask)));
        const auto high_sum = high.sum().item<int64_t>();
        const auto low_sum = low.sum().item<int64_t>();
        auto chunk_sum = WideFromInt64(high_sum);
        chunk_sum = WideShiftLeftUnchecked(chunk_sum, 32);
        if (!WideAddInPlace(chunk_sum, WideFromInt64(low_sum))) {
            throw std::overflow_error("linear aggregate SUM exceeds signed 128-bit range");
        }
        if (!WideAddInPlace(total, chunk_sum)) {
            throw std::overflow_error("linear aggregate SUM exceeds signed 128-bit range");
        }
    }
    return total;
}

double SumFloatingTensor(const at::Tensor &values) {
    double total = 0.0;
    for (int64_t offset = 0; offset < values.numel(); offset += kSumBatchRows) {
        const auto end = std::min(offset + kSumBatchRows, values.numel());
        auto chunk = values.slice(0, offset, end).to(at::kDouble);
        total += chunk.sum().item<double>();
    }
    return total;
}

void AccumulateHostUpdate(tqex_linear_aggregate_state &state, const at::Tensor &filtered_values) {
    if (filtered_values.numel() == 0) {
        return;
    }

    state.valid_count = SafeAddCount(state.valid_count, filtered_values.numel());
    if (IsIntegerScalarType(state.scalar_type)) {
        const auto integers = state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_INT32 ||
                                      state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_DATE
                                  ? filtered_values.to(at::kLong)
                                  : filtered_values;
        if (state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_INT64 ||
            state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_TIMESTAMP) {
            if (!WideAddInPlace(state.integer_sum, SumInt64Tensor(integers))) {
                throw std::overflow_error("linear aggregate SUM exceeds signed 128-bit range");
            }
        } else {
            if (!WideAddInPlace(state.integer_sum, SumInt32Tensor(integers))) {
                throw std::overflow_error("linear aggregate SUM exceeds signed 128-bit range");
            }
        }
    } else if (IsFloatingScalarType(state.scalar_type)) {
        state.floating_sum += SumFloatingTensor(filtered_values);
    } else {
        throw std::invalid_argument("unsupported linear aggregate scalar type");
    }
}

at::Tensor FilterTensorByMask(const at::Tensor &values, const at::Tensor &mask) {
    if (!mask.defined()) {
        return values;
    }
    if (mask.numel() != values.numel()) {
        throw std::invalid_argument("selection mask length differs from input length");
    }
    if (mask.scalar_type() != at::kBool) {
        throw std::invalid_argument("selection mask must be boolean");
    }
    if (mask.device() != values.device()) {
        throw std::invalid_argument("selection mask device differs from input device");
    }
    return values.masked_select(mask);
}

at::Tensor LoadHostInput(const tqex_linear_aggregate_state &state, const void *data, int64_t count) {
    if (count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(ToAtenScalarType(state.scalar_type)).device(state.device));
    }
    if (!data) {
        throw std::invalid_argument("input data must not be null when count is positive");
    }
    switch (state.scalar_type) {
    case TQEX_LINEAR_AGGREGATE_SCALAR_INT32:
    case TQEX_LINEAR_AGGREGATE_SCALAR_DATE:
        return LoadTensorFromBlob(static_cast<const int32_t *>(data), count, at::kInt, state.device);
    case TQEX_LINEAR_AGGREGATE_SCALAR_INT64:
    case TQEX_LINEAR_AGGREGATE_SCALAR_TIMESTAMP:
        return LoadTensorFromBlob(static_cast<const int64_t *>(data), count, at::kLong, state.device);
    case TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT32:
        return LoadTensorFromBlob(static_cast<const float *>(data), count, at::kFloat, state.device);
    case TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT64:
        return LoadTensorFromBlob(static_cast<const double *>(data), count, at::kDouble, state.device);
    default:
        throw std::invalid_argument("unsupported linear aggregate scalar type");
    }
}

void FinalizeIntegerResult(const tqex_linear_aggregate_state &state, const tqex_linear_aggregate_spec &spec,
                           tqex_linear_aggregate_result *result) {
    const Signed192 sum_term = Multiply128By64ToSigned192(state.integer_sum, spec.scale);
    const Signed192 count_term = Multiply64By64ToSigned192(state.valid_count, spec.offset);
    const Signed192 combined = AddSigned192(sum_term, count_term);
    const Wide128 final_value = Signed192ToWide128(combined.magnitude, combined.negative);
    result->value_kind = TQEX_LINEAR_AGGREGATE_VALUE_KIND_INT128;
    result->int128_lower = final_value.lower;
    result->int128_upper = final_value.upper;
}

void FinalizeFloatResult(const tqex_linear_aggregate_state &state, const tqex_linear_aggregate_spec &spec,
                         tqex_linear_aggregate_result *result) {
    result->value_kind = TQEX_LINEAR_AGGREGATE_VALUE_KIND_FLOAT64;
    result->double_value = static_cast<double>(spec.scale) * state.floating_sum +
                           static_cast<double>(spec.offset) * static_cast<double>(state.valid_count);
}

std::vector<tqex_linear_aggregate_spec> PrepareSpecs(const tqex_linear_aggregate_spec *specs,
                                                     int64_t spec_count) {
    if (!specs) {
        throw std::invalid_argument("linear aggregate specs must not be null");
    }
    if (spec_count <= 0) {
        throw std::invalid_argument("linear aggregate spec count must be positive");
    }
    std::vector<tqex_linear_aggregate_spec> result;
    result.reserve(static_cast<size_t>(spec_count));
    for (int64_t index = 0; index < spec_count; ++index) {
        result.push_back(specs[index]);
    }
    return result;
}

void ApplyUpdateFromTensor(tqex_linear_aggregate_state &state, const at::Tensor &values, const at::Tensor &mask) {
    auto filtered = FilterTensorByMask(values, mask);
    AccumulateHostUpdate(state, filtered);
}

const TqexBatchColumn &RequireResidentColumn(const tqex_batch_state *batch, int32_t column_slot) {
    if (column_slot < 0 || static_cast<size_t>(column_slot) >= batch->columns.size()) {
        throw std::out_of_range("resident batch column slot is out of range");
    }
    return batch->columns[static_cast<size_t>(column_slot)];
}

constexpr int64_t kFilteredChunkRows = 1LL << 16;

struct FilteredInt32Partial {
    int64_t sum = 0;
    int64_t count = 0;
};

struct FilteredInt64Partial {
    Wide128 sum {};
    int64_t count = 0;
};

struct FilteredFloatPartial {
    double sum = 0.0;
    int64_t count = 0;
};

template <class T, class Partial, class Accumulate>
std::vector<Partial> ComputeFilteredPartials(const T *values, const bool *selection,
                                             const bool *validity, int64_t row_count,
                                             T threshold, int32_t compare_kind,
                                             Accumulate accumulate) {
    const auto chunk_count = (row_count + kFilteredChunkRows - 1) / kFilteredChunkRows;
    std::vector<Partial> partials(static_cast<size_t>(chunk_count));
    at::parallel_for(0, chunk_count, 1, [&](int64_t begin, int64_t end) {
        for (int64_t chunk_index = begin; chunk_index < end; ++chunk_index) {
            const auto row_begin = chunk_index * kFilteredChunkRows;
            const auto row_end = std::min(row_begin + kFilteredChunkRows, row_count);
            auto &partial = partials[static_cast<size_t>(chunk_index)];
            for (int64_t row = row_begin; row < row_end; ++row) {
                if (!selection[row] || (validity && !validity[row])) {
                    continue;
                }
                const auto value = values[row];
                if (!CompareFilteredValue(value, threshold, compare_kind)) {
                    continue;
                }
                accumulate(partial, value);
                partial.count++;
            }
        }
    });
    return partials;
}

void ApplyFilteredResidentUpdate(tqex_linear_aggregate_state &state,
                                 const tqex_batch_state &batch,
                                 const TqexBatchColumn &column) {
    if (!batch.device.is_cpu()) {
        throw std::invalid_argument(
            "the fused filtered linear aggregate provider currently supports CPU only");
    }
    const auto *selection = batch.selection.data_ptr<bool>();
    const auto *validity =
        column.validity.defined() ? column.validity.data_ptr<bool>() : nullptr;
    if (state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_INT32 ||
        state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_DATE) {
        auto partials = ComputeFilteredPartials<int32_t, FilteredInt32Partial>(
            column.values.data_ptr<int32_t>(), selection, validity, batch.row_count,
            static_cast<int32_t>(state.filter_int64_value), state.filter_compare_kind,
            [](FilteredInt32Partial &partial, int32_t value) { partial.sum += value; });
        for (const auto &partial : partials) {
            if (!WideAddInPlace(state.integer_sum, WideFromInt64(partial.sum))) {
                throw std::overflow_error(
                    "fused filtered linear SUM exceeds signed 128-bit range");
            }
            state.valid_count = SafeAddCount(state.valid_count, partial.count);
        }
        return;
    }
    if (state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_INT64 ||
        state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_TIMESTAMP) {
        auto partials = ComputeFilteredPartials<int64_t, FilteredInt64Partial>(
            column.values.data_ptr<int64_t>(), selection, validity, batch.row_count,
            state.filter_int64_value, state.filter_compare_kind,
            [](FilteredInt64Partial &partial, int64_t value) {
                if (!WideAddInPlace(partial.sum, WideFromInt64(value))) {
                    throw std::overflow_error(
                        "fused filtered linear SUM exceeds signed 128-bit range");
                }
            });
        for (const auto &partial : partials) {
            if (!WideAddInPlace(state.integer_sum, partial.sum)) {
                throw std::overflow_error(
                    "fused filtered linear SUM exceeds signed 128-bit range");
            }
            state.valid_count = SafeAddCount(state.valid_count, partial.count);
        }
        return;
    }
    if (state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT32) {
        auto partials = ComputeFilteredPartials<float, FilteredFloatPartial>(
            column.values.data_ptr<float>(), selection, validity, batch.row_count,
            static_cast<float>(state.filter_double_value), state.filter_compare_kind,
            [](FilteredFloatPartial &partial, float value) { partial.sum += value; });
        for (const auto &partial : partials) {
            state.floating_sum += partial.sum;
            state.valid_count = SafeAddCount(state.valid_count, partial.count);
        }
        return;
    }
    if (state.scalar_type == TQEX_LINEAR_AGGREGATE_SCALAR_FLOAT64) {
        auto partials = ComputeFilteredPartials<double, FilteredFloatPartial>(
            column.values.data_ptr<double>(), selection, validity, batch.row_count,
            state.filter_double_value, state.filter_compare_kind,
            [](FilteredFloatPartial &partial, double value) { partial.sum += value; });
        for (const auto &partial : partials) {
            state.floating_sum += partial.sum;
            state.valid_count = SafeAddCount(state.valid_count, partial.count);
        }
        return;
    }
    throw std::invalid_argument("unsupported fused filtered linear aggregate scalar type");
}

} // namespace

extern "C" uint32_t tqex_linear_aggregate_c_api_version(void) {
    return TQEX_LINEAR_AGGREGATE_C_API_VERSION;
}

extern "C" int32_t tqex_linear_aggregate_backend_available(int32_t device_index, char *error,
                                                           size_t error_capacity) {
    try {
        const auto device = ResolveDevice(device_index);
        auto probe = at::empty({0}, at::TensorOptions().dtype(at::kByte).device(device));
        (void)probe;
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    }
}

extern "C" int32_t tqex_linear_aggregate_state_create(
    const tqex_linear_aggregate_spec *specs, int64_t spec_count, int32_t scalar_type,
    int32_t device_index, tqex_linear_aggregate_state **state, char *error,
    size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state output must not be null");
        }
        if (spec_count <= 0) {
            throw std::invalid_argument("linear aggregate spec count must be positive");
        }
        if (!IsIntegerScalarType(scalar_type) && !IsFloatingScalarType(scalar_type)) {
            throw std::invalid_argument("unsupported linear aggregate scalar type");
        }
        auto prepared_specs = PrepareSpecs(specs, spec_count);
        auto device = ResolveDevice(device_index);
        auto created = std::unique_ptr<tqex_linear_aggregate_state>(
            new tqex_linear_aggregate_state(std::move(device), scalar_type, std::move(prepared_specs)));
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_linear_aggregate_state_create_filtered(
    const tqex_linear_aggregate_spec *specs, int64_t spec_count, int32_t scalar_type,
    int32_t device_index, int32_t filter_compare_kind, int64_t filter_int64_value,
    double filter_double_value, tqex_linear_aggregate_state **state, char *error,
    size_t error_capacity) {
    try {
        if (device_index != -1) {
            throw std::invalid_argument(
                "the fused filtered linear aggregate provider currently supports CPU only");
        }
        if (filter_compare_kind < TQEX_FILTER_COMPARE_EQ ||
            filter_compare_kind > TQEX_FILTER_COMPARE_GE) {
            throw std::invalid_argument("unsupported fused linear filter comparison");
        }
        const auto status = tqex_linear_aggregate_state_create(
            specs, spec_count, scalar_type, device_index, state, error, error_capacity);
        if (status != 0) {
            return status;
        }
        (*state)->filtered = true;
        (*state)->filter_compare_kind = filter_compare_kind;
        (*state)->filter_int64_value = filter_int64_value;
        (*state)->filter_double_value = filter_double_value;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_linear_aggregate_state_update(tqex_linear_aggregate_state *state,
                                                       const void *data, int64_t count,
                                                       const uint8_t *validity, char *error,
                                                       size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state must not be null");
        }
        if (count < 0) {
            throw std::invalid_argument("count must be non-negative");
        }
        if (count == 0) {
            return 0;
        }
        auto input = LoadHostInput(*state, data, count);
        auto mask = validity ? LoadMaskFromBlob(validity, count, state->device) : at::Tensor {};
        ApplyUpdateFromTensor(*state, input, mask);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_linear_aggregate_state_update_batch(
    tqex_linear_aggregate_state *state, const tqex_batch_state *batch, int32_t column_slot,
    char *error, size_t error_capacity) {
    try {
        if (!state || !batch) {
            throw std::invalid_argument("state and resident batch must not be null");
        }
        if (batch->device != state->device) {
            throw std::invalid_argument("resident batch device differs from aggregate state device");
        }
        if (batch->row_count < 0) {
            throw std::invalid_argument("resident batch row count must be non-negative");
        }
        const auto &column = RequireResidentColumn(batch, column_slot);
        if (!BatchScalarMatchesLinearType(column.scalar_type, state->scalar_type)) {
            throw std::invalid_argument("resident batch column scalar type differs from aggregate state scalar type");
        }
        if (!column.values.defined() ||
            column.values.scalar_type() != ToAtenScalarType(state->scalar_type)) {
            throw std::invalid_argument(
                "resident batch column physical carrier differs from aggregate state scalar type");
        }
        if (column.values.device() != state->device) {
            throw std::invalid_argument("resident batch column device differs from aggregate state device");
        }
        if (column.values.numel() != batch->row_count) {
            throw std::invalid_argument("resident batch column length differs from row count");
        }
        if (column.validity.defined() && column.validity.device() != state->device) {
            throw std::invalid_argument("resident batch validity device differs from aggregate state device");
        }

        auto mask = LoadResidentMask(batch, column);
        ApplyUpdateFromTensor(*state, column.values, mask);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_linear_aggregate_state_update_batch_filtered(
    tqex_linear_aggregate_state *state, const tqex_batch_state *batch,
    int32_t column_slot, char *error, size_t error_capacity) {
    try {
        if (!state || !batch) {
            throw std::invalid_argument("state and resident batch must not be null");
        }
        if (!state->filtered) {
            throw std::invalid_argument(
                "filtered update requires a state created by create_filtered");
        }
        if (batch->device != state->device) {
            throw std::invalid_argument(
                "resident batch device differs from aggregate state device");
        }
        if (batch->row_count < 0) {
            throw std::invalid_argument("resident batch row count must be non-negative");
        }
        const auto &column = RequireResidentColumn(batch, column_slot);
        if (!BatchScalarMatchesLinearType(column.scalar_type, state->scalar_type)) {
            throw std::invalid_argument(
                "resident batch column scalar type differs from aggregate state scalar type");
        }
        if (!column.values.defined() ||
            column.values.scalar_type() != ToAtenScalarType(state->scalar_type)) {
            throw std::invalid_argument(
                "resident batch column physical carrier differs from aggregate state scalar type");
        }
        if (column.values.device() != state->device ||
            column.values.numel() != batch->row_count) {
            throw std::invalid_argument(
                "resident batch column device or length differs from aggregate state");
        }
        if (column.validity.defined() &&
            (column.validity.device() != state->device ||
             column.validity.numel() != batch->row_count)) {
            throw std::invalid_argument(
                "resident batch validity device or length differs from aggregate state");
        }
        ApplyFilteredResidentUpdate(*state, *batch, column);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_linear_aggregate_state_finalize(tqex_linear_aggregate_state *state,
                                                         tqex_linear_aggregate_result *results,
                                                         int64_t result_count, char *error,
                                                         size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state must not be null");
        }
        if (!results && result_count > 0) {
            throw std::invalid_argument("results must not be null when result_count is positive");
        }
        if (result_count < 0) {
            throw std::invalid_argument("result_count must be non-negative");
        }
        if (result_count != static_cast<int64_t>(state->specs.size())) {
            throw std::invalid_argument("result_count must equal spec_count");
        }

        for (int64_t index = 0; index < result_count; ++index) {
            auto &result = results[static_cast<size_t>(index)];
            ResetResult(&result);
            const auto &spec = state->specs[static_cast<size_t>(index)];
            if (state->valid_count == 0) {
                result.is_null = 1;
                result.value_kind = IsIntegerScalarType(state->scalar_type)
                                        ? TQEX_LINEAR_AGGREGATE_VALUE_KIND_INT128
                                        : TQEX_LINEAR_AGGREGATE_VALUE_KIND_FLOAT64;
                continue;
            }
            if (IsIntegerScalarType(state->scalar_type)) {
                FinalizeIntegerResult(*state, spec, &result);
            } else if (IsFloatingScalarType(state->scalar_type)) {
                FinalizeFloatResult(*state, spec, &result);
            } else {
                throw std::invalid_argument("unsupported linear aggregate scalar type");
            }
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" void tqex_linear_aggregate_state_destroy(tqex_linear_aggregate_state *state) {
    delete state;
}
