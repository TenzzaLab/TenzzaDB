#include "tqex_decimal_c_api.h"

#include "tqex_batch_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr int64_t kProductRowBatch = 1LL << 16;

struct Wide128 {
    uint64_t lower = 0;
    int64_t upper = 0;
};

struct UInt128 {
    uint64_t lower = 0;
    uint64_t upper = 0;
};

Wide128 WideFromInt64(int64_t value);
bool WideIsNegative(const Wide128 &value);
UInt128 Unsigned128FromWideAbs(const Wide128 &value);
bool WideAddInPlace(Wide128 &lhs, const Wide128 &rhs);
Wide128 WideShiftLeftUnchecked(Wide128 value, unsigned bits);

void CopyError(char *destination, size_t capacity, const std::string &message) {
    if (!destination || capacity == 0) {
        return;
    }
    const auto copy_size = std::min(capacity - 1, message.size());
    std::memcpy(destination, message.data(), copy_size);
    destination[copy_size] = '\0';
}

void ResetResult(tqex_decimal_product_sum_result *result) {
    result->status = 0;
    result->is_null = 0;
    result->width = 0;
    result->scale = 0;
    result->int128_lower = 0;
    result->int128_upper = 0;
    result->error[0] = '\0';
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

unsigned __int128 Pow10Unsigned128(int32_t exponent) {
    if (exponent < 0) {
        throw std::invalid_argument("decimal exponent must be non-negative");
    }
    unsigned __int128 result = 1;
    for (int32_t index = 0; index < exponent; ++index) {
        result *= 10;
    }
    return result;
}

uint64_t Pow10Uint64(int32_t exponent) {
    const auto wide = Pow10Unsigned128(exponent);
    if (wide > static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max())) {
        throw std::overflow_error("decimal width limit exceeds uint64 range");
    }
    return static_cast<uint64_t>(wide);
}

bool WideFitsWidth(const Wide128 &value, int32_t width) {
    const auto limit = Pow10Unsigned128(width);
    const auto magnitude = Unsigned128FromWideAbs(value);
    const unsigned __int128 actual = (static_cast<unsigned __int128>(magnitude.upper) << 64) |
                                     static_cast<unsigned __int128>(magnitude.lower);
    return actual < limit;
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

void ValidateMask(const at::Tensor &mask, int64_t expected_count, const at::Device &device,
                  const char *name) {
    if (!mask.defined()) {
        throw std::invalid_argument(std::string(name) + " mask is not defined");
    }
    if (mask.scalar_type() != at::kBool) {
        throw std::invalid_argument(std::string(name) + " mask must be boolean");
    }
    if (mask.device() != device) {
        throw std::invalid_argument(std::string(name) + " mask device differs from resident batch device");
    }
    if (mask.numel() != expected_count) {
        throw std::invalid_argument(std::string(name) + " mask length differs from row count");
    }
}

const TqexBatchColumn &RequireResidentColumn(const tqex_batch_state *batch, int32_t column_slot) {
    if (column_slot < 0 || static_cast<size_t>(column_slot) >= batch->columns.size()) {
        throw std::out_of_range("resident batch column slot is out of range");
    }
    return batch->columns[static_cast<size_t>(column_slot)];
}

at::Tensor LoadResidentMask(const tqex_batch_state *batch, const TqexBatchColumn &lhs,
                            const TqexBatchColumn &rhs, const TqexBatchColumn *predicate) {
    ValidateMask(batch->selection, batch->row_count, batch->device, "resident batch selection");
    ValidateMask(lhs.validity, batch->row_count, batch->device, "resident batch lhs validity");
    ValidateMask(rhs.validity, batch->row_count, batch->device, "resident batch rhs validity");
    auto mask = batch->selection.logical_and(lhs.validity).logical_and(rhs.validity);
    if (predicate) {
        ValidateMask(predicate->validity, batch->row_count, batch->device,
                     "resident batch predicate validity");
        if (!predicate->values.defined()) {
            throw std::invalid_argument("resident batch predicate values are not defined");
        }
        if (predicate->values.scalar_type() != at::kBool) {
            throw std::invalid_argument("resident batch predicate values must be boolean");
        }
        if (predicate->values.device() != batch->device) {
            throw std::invalid_argument(
                "resident batch predicate device differs from resident batch device");
        }
        if (predicate->values.numel() != batch->row_count) {
            throw std::invalid_argument("resident batch predicate length differs from row count");
        }
        mask = mask.logical_and(predicate->validity).logical_and(predicate->values);
    }
    return mask;
}

at::Tensor SafeAbsInt64(const at::Tensor &values) {
    const auto min_value = std::numeric_limits<int64_t>::min();
    const auto min_mask = values.eq(min_value);
    const auto safe_values = at::where(min_mask, at::zeros_like(values), values);
    const auto negative_mask = safe_values.lt(0);
    const auto negated = -safe_values;
    const auto absolute = at::where(negative_mask, negated, safe_values);
    return at::where(min_mask, at::zeros_like(values), absolute);
}

void ValidateAffineSpec(const tqex_decimal_affine_product_sum_spec &spec) {
    if (spec.lhs_width < 1 || spec.lhs_width > 18 || spec.rhs_width < 1 || spec.rhs_width > 18) {
        throw std::invalid_argument("lhs/rhs width must be between 1 and 18 for decimal64 carriers");
    }
    if (spec.lhs_scale < 0 || spec.lhs_scale > spec.lhs_width || spec.rhs_scale < 0 ||
        spec.rhs_scale > spec.rhs_width) {
        throw std::invalid_argument("lhs/rhs scale must be non-negative and no larger than width");
    }
    if (spec.product_width < 1 || spec.product_width > 18) {
        throw std::invalid_argument("product_width must be between 1 and 18");
    }
    if (spec.product_scale != spec.lhs_scale + spec.rhs_scale) {
        throw std::invalid_argument("product_scale must equal lhs_scale + rhs_scale");
    }
    if (spec.aggregate_width < 1 || spec.aggregate_width > 38) {
        throw std::invalid_argument("aggregate_width must be between 1 and 38");
    }
    if (spec.aggregate_scale != spec.product_scale) {
        throw std::invalid_argument("aggregate_scale must equal product_scale");
    }
    if (spec.product_width < std::max(spec.lhs_width, spec.rhs_width)) {
        throw std::invalid_argument("product_width must cover both input decimal carriers");
    }
    if (spec.aggregate_width < spec.product_width) {
        throw std::invalid_argument("aggregate_width must not be smaller than product_width");
    }
    if (spec.predicate_bool_slot < -1) {
        throw std::invalid_argument("predicate_bool_slot must be -1 or non-negative");
    }
}

tqex_decimal_affine_product_sum_spec NormalizeLegacySpec(const tqex_decimal_product_sum_spec &spec) {
    tqex_decimal_affine_product_sum_spec result {};
    result.lhs_width = spec.lhs_width;
    result.lhs_scale = spec.lhs_scale;
    result.rhs_width = spec.rhs_width;
    result.rhs_scale = spec.rhs_scale;
    result.rhs_multiplier = 1;
    result.rhs_offset = 0;
    result.product_width = spec.product_width;
    result.product_scale = spec.product_scale;
    result.aggregate_width = spec.aggregate_width;
    result.aggregate_scale = spec.aggregate_scale;
    result.predicate_bool_slot = -1;
    return result;
}

unsigned __int128 ValidateSelectedOperands(
    const at::Tensor &lhs, const at::Tensor &rhs,
    const tqex_decimal_affine_product_sum_spec &spec) {
    const auto min_value = std::numeric_limits<int64_t>::min();
    const auto invalid = lhs.eq(min_value).logical_or(rhs.eq(min_value));
    if (invalid.any().item<bool>()) {
        throw std::overflow_error("decimal carrier or product exceeds declared DECIMAL width");
    }

    const auto extrema = at::amax(
                             at::stack({SafeAbsInt64(lhs), SafeAbsInt64(rhs)}, 0),
                             1)
                             .to(at::kCPU)
                             .contiguous();
    const auto *extrema_ptr = extrema.data_ptr<int64_t>();
    const auto lhs_max_abs =
        static_cast<unsigned __int128>(extrema_ptr[0]);
    const auto rhs_max_abs =
        static_cast<unsigned __int128>(extrema_ptr[1]);
    const auto lhs_limit = Pow10Unsigned128(spec.lhs_width);
    const auto rhs_limit = Pow10Unsigned128(spec.rhs_width);
    if (lhs_max_abs >= lhs_limit || rhs_max_abs >= rhs_limit) {
        throw std::overflow_error("decimal carrier or product exceeds declared DECIMAL width");
    }

    const auto multiplier_abs = spec.rhs_multiplier < 0
                                    ? static_cast<unsigned __int128>(-(spec.rhs_multiplier + 1)) + 1
                                    : static_cast<unsigned __int128>(spec.rhs_multiplier);
    const auto offset_abs = spec.rhs_offset < 0
                                ? static_cast<unsigned __int128>(-(spec.rhs_offset + 1)) + 1
                                : static_cast<unsigned __int128>(spec.rhs_offset);
    const auto rhs_bound = rhs_max_abs * multiplier_abs + offset_abs;
    if (rhs_bound >= rhs_limit) {
        throw std::overflow_error("decimal affine rhs exceeds declared DECIMAL width");
    }

    const auto product_limit = Pow10Unsigned128(spec.product_width);
    if (rhs_bound != 0 && lhs_max_abs > (product_limit - 1) / rhs_bound) {
        throw std::overflow_error("decimal carrier or product exceeds declared DECIMAL width");
    }
    return lhs_max_abs * rhs_bound;
}

Wide128 SumInt64Tensor(const at::Tensor &values,
                       unsigned __int128 max_abs_per_value) {
    if (values.numel() == 0) {
        return Wide128 {};
    }
    const auto count = static_cast<unsigned __int128>(values.numel());
    if (max_abs_per_value == 0 ||
        max_abs_per_value <=
            static_cast<unsigned __int128>(std::numeric_limits<int64_t>::max()) /
                count) {
        return WideFromInt64(values.sum().item<int64_t>());
    }
    Wide128 total {};
    for (int64_t offset = 0; offset < values.numel(); offset += kProductRowBatch) {
        const auto end = std::min(offset + kProductRowBatch, values.numel());
        auto chunk = values.slice(0, offset, end);
        auto high = at::bitwise_right_shift(chunk, at::Scalar(int64_t(32)));
        auto low = at::bitwise_and(chunk, at::Scalar(int64_t(0xFFFFFFFFULL)));
        const auto high_sum = high.sum().item<int64_t>();
        const auto low_sum = low.sum().item<int64_t>();
        auto chunk_sum = WideFromInt64(high_sum);
        chunk_sum = WideShiftLeftUnchecked(chunk_sum, 32);
        if (!WideAddInPlace(chunk_sum, WideFromInt64(low_sum))) {
            throw std::overflow_error("decimal SUM exceeds signed 128-bit range");
        }
        if (!WideAddInPlace(total, chunk_sum)) {
            throw std::overflow_error("decimal SUM exceeds signed 128-bit range");
        }
    }
    return total;
}

void ValidateSpec(const tqex_decimal_affine_product_sum_spec &spec) {
    ValidateAffineSpec(spec);
}

} // namespace

struct tqex_decimal_affine_product_sum_state {
    tqex_decimal_affine_product_sum_state(at::Device device_p,
                                          tqex_decimal_affine_product_sum_spec spec_p)
        : device(std::move(device_p)), spec(spec_p) {
    }

    at::Device device;
    tqex_decimal_affine_product_sum_spec spec;
    Wide128 total {};
    int64_t valid_row_count = 0;
};

extern "C" uint32_t tqex_decimal_c_api_version(void) {
    return TQEX_DECIMAL_C_API_VERSION;
}

extern "C" int32_t tqex_decimal_backend_available(int32_t device_index, char *error,
                                                   size_t error_capacity) {
    try {
        const auto device = ResolveDevice(device_index);
        auto probe = at::empty({0}, at::TensorOptions().dtype(at::kLong).device(device));
        (void)probe;
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    }
}

extern "C" int32_t tqex_decimal_affine_product_sum_state_create(
    const tqex_decimal_affine_product_sum_spec *spec, int32_t device_index,
    tqex_decimal_affine_product_sum_state **state, char *error, size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state output must not be null");
        }
        if (!spec) {
            throw std::invalid_argument("decimal affine product-sum spec must not be null");
        }
        ValidateSpec(*spec);
        auto device = ResolveDevice(device_index);
        auto created = std::unique_ptr<tqex_decimal_affine_product_sum_state>(
            new tqex_decimal_affine_product_sum_state(std::move(device), *spec));
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_decimal_product_sum_state_create(
    const tqex_decimal_product_sum_spec *spec, int32_t device_index,
    tqex_decimal_product_sum_state **state, char *error, size_t error_capacity) {
    try {
        if (!spec) {
            throw std::invalid_argument("decimal product-sum spec must not be null");
        }
        const auto affine_spec = NormalizeLegacySpec(*spec);
        return tqex_decimal_affine_product_sum_state_create(&affine_spec, device_index, state, error,
                                                            error_capacity);
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_decimal_affine_product_sum_state_update_batch(
    tqex_decimal_affine_product_sum_state *state, const tqex_batch_state *batch, int32_t lhs_slot,
    int32_t rhs_slot, int32_t predicate_bool_slot, char *error, size_t error_capacity) {
    try {
        if (!state || !batch) {
            throw std::invalid_argument("state and resident batch must not be null");
        }
        if (batch->device != state->device) {
            throw std::invalid_argument("resident batch device differs from decimal state device");
        }
        if (batch->row_count < 0) {
            throw std::invalid_argument("resident batch row count must be non-negative");
        }
        const auto &lhs = RequireResidentColumn(batch, lhs_slot);
        const auto &rhs = RequireResidentColumn(batch, rhs_slot);
        if (lhs.scalar_type != TQEX_BATCH_SCALAR_INT64 || rhs.scalar_type != TQEX_BATCH_SCALAR_INT64) {
            throw std::invalid_argument("decimal product-sum columns must be int64 decimal carriers");
        }
        if (lhs.values.device() != state->device || rhs.values.device() != state->device) {
            throw std::invalid_argument("resident decimal columns differ from state device");
        }
        if (lhs.values.numel() != batch->row_count || rhs.values.numel() != batch->row_count) {
            throw std::invalid_argument("resident decimal column length differs from row count");
        }
        if (lhs.validity.defined() && lhs.validity.device() != state->device) {
            throw std::invalid_argument("resident lhs validity device differs from state device");
        }
        if (rhs.validity.defined() && rhs.validity.device() != state->device) {
            throw std::invalid_argument("resident rhs validity device differs from state device");
        }

        const auto effective_predicate_slot =
            predicate_bool_slot >= 0 ? predicate_bool_slot : state->spec.predicate_bool_slot;
        const TqexBatchColumn *predicate = nullptr;
        if (effective_predicate_slot >= 0) {
            predicate = &RequireResidentColumn(batch, effective_predicate_slot);
            if (predicate->scalar_type != TQEX_BATCH_SCALAR_BOOL) {
                throw std::invalid_argument("decimal predicate column must be boolean");
            }
            if (predicate->values.device() != state->device) {
                throw std::invalid_argument("resident predicate device differs from state device");
            }
            if (predicate->values.numel() != batch->row_count) {
                throw std::invalid_argument("resident predicate length differs from row count");
            }
        }

        auto mask = LoadResidentMask(batch, lhs, rhs, predicate);
        auto selected_lhs = lhs.values.masked_select(mask);
        auto selected_rhs = rhs.values.masked_select(mask);
        if (selected_lhs.numel() == 0) {
            return 0;
        }

        const auto product_abs_bound =
            ValidateSelectedOperands(selected_lhs, selected_rhs, state->spec);
        auto affine_rhs = selected_rhs;
        if (state->spec.rhs_multiplier != 1) {
            affine_rhs = affine_rhs.mul(at::Scalar(state->spec.rhs_multiplier));
        }
        if (state->spec.rhs_offset != 0) {
            affine_rhs = affine_rhs.add(at::Scalar(state->spec.rhs_offset));
        }
        auto product = selected_lhs * affine_rhs;
        if (!WideAddInPlace(state->total,
                            SumInt64Tensor(product, product_abs_bound))) {
            throw std::overflow_error("decimal SUM exceeds signed 128-bit range");
        }
        state->valid_row_count = state->valid_row_count + product.numel();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_decimal_product_sum_state_update_batch(
    tqex_decimal_product_sum_state *state, const tqex_batch_state *batch, int32_t lhs_slot,
    int32_t rhs_slot, char *error, size_t error_capacity) {
    return tqex_decimal_affine_product_sum_state_update_batch(state, batch, lhs_slot, rhs_slot,
                                                              -1, error, error_capacity);
}

extern "C" int32_t tqex_decimal_affine_product_sum_state_finalize(
    tqex_decimal_affine_product_sum_state *state, tqex_decimal_affine_product_sum_result *result,
    char *error, size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state must not be null");
        }
        if (!result) {
            throw std::invalid_argument("result must not be null");
        }
        ResetResult(result);
        result->width = state->spec.aggregate_width;
        result->scale = state->spec.aggregate_scale;
        if (state->valid_row_count == 0) {
            result->is_null = 1;
            return 0;
        }
        if (!WideFitsWidth(state->total, state->spec.aggregate_width)) {
            throw std::overflow_error("decimal SUM exceeds declared aggregate width");
        }
        result->int128_lower = state->total.lower;
        result->int128_upper = state->total.upper;
        return 0;
    } catch (const std::exception &exception) {
        result->status = 1;
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_decimal_product_sum_state_finalize(
    tqex_decimal_product_sum_state *state, tqex_decimal_product_sum_result *result,
    char *error, size_t error_capacity) {
    return tqex_decimal_affine_product_sum_state_finalize(state, result, error, error_capacity);
}

extern "C" void tqex_decimal_affine_product_sum_state_destroy(
    tqex_decimal_affine_product_sum_state *state) {
    delete state;
}

extern "C" void tqex_decimal_product_sum_state_destroy(tqex_decimal_product_sum_state *state) {
    tqex_decimal_affine_product_sum_state_destroy(state);
}
