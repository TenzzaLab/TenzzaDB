#include "tqex_grouped_aggregate_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_selected_ids_internal.hpp"
#include "tqex_thread_config_internal.hpp"
#if defined(TQEX_ROCM_STRING_KERNELS)
#include "tqex_rocm_count_topn.hpp"
#include "tqex_rocm_distinct_merge.hpp"
#include "tqex_rocm_grouped_int128.hpp"
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#endif

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct DistinctPairRun {
    at::Tensor groups;
    at::Tensor values;
};

struct GroupedAggregateSpecState {
    tqex_grouped_aggregate_spec spec {};
    at::Tensor count;
    at::Tensor has_value;
    at::Tensor int64_value;
    at::Tensor double_value;
    // Binary-carry LSM levels.  Each occupied level owns one device-resident,
    // lexicographically sorted, duplicate-free (group, value) run.  A pair may
    // occur in different levels until the lazy exact-count cache is rebuilt,
    // but never more than once per level.
    std::vector<DistinctPairRun> distinct_levels;
    at::Tensor distinct_counts;
    std::array<at::Tensor, 4> int128_limbs {};
    bool saw_negative_value = false;
};

struct tqex_grouped_aggregate_state {
    tqex_grouped_aggregate_state(at::Device device_p, int64_t group_count_p,
                                 int64_t active_group_count_p,
                                 int64_t max_group_count_p,
                                 int32_t group_id_scalar_type_p,
                                 std::vector<GroupedAggregateSpecState> specs_p,
                                 std::unordered_map<int32_t, std::vector<size_t>> specs_by_input_index_p)
        : device(std::move(device_p)),
          group_count(group_count_p),
          active_group_count(active_group_count_p),
          max_group_count(max_group_count_p),
          group_id_scalar_type(group_id_scalar_type_p),
          specs(std::move(specs_p)),
          specs_by_input_index(std::move(specs_by_input_index_p)) {
    }

    at::Device device;
    // group_count is physical allocated capacity. Logical active ids occupy the
    // prefix [0, active_group_count), bounded by max_group_count.
    int64_t group_count;
    int64_t active_group_count;
    int64_t max_group_count;
    int32_t group_id_scalar_type;
    std::vector<GroupedAggregateSpecState> specs;
    std::unordered_map<int32_t, std::vector<size_t>> specs_by_input_index;
};

struct tqex_grouped_distinct_once_result {
    tqex_grouped_distinct_once_result(
        at::Tensor sorted_group_keys_p, at::Tensor distinct_counts_p,
        at::Tensor has_null_group_p, at::Tensor null_distinct_count_p)
        : sorted_group_keys(std::move(sorted_group_keys_p)),
          distinct_counts(std::move(distinct_counts_p)),
          has_null_group(std::move(has_null_group_p)),
          null_distinct_count(std::move(null_distinct_count_p)) {
    }

    // Valid group keys are persistently ascending. The NULL group is kept as
    // separate resident metadata so numeric zero never aliases SQL NULL.
    at::Tensor sorted_group_keys;
    at::Tensor distinct_counts;
    at::Tensor has_null_group;
    at::Tensor null_distinct_count;
};

struct tqex_grouped_dictionary_distinct_once_result {
    tqex_grouped_dictionary_distinct_once_result(
        at::Tensor group_codes_p, at::Tensor group_key_validity_p,
        at::Tensor distinct_counts_p)
        : group_codes(std::move(group_codes_p)),
          group_key_validity(std::move(group_key_validity_p)),
          distinct_counts(std::move(distinct_counts_p)) {
    }

    // These tensors are already ordered and LIMIT/OFFSET sliced on the batch
    // device. Host export therefore transfers only the final bounded result.
    at::Tensor group_codes;
    at::Tensor group_key_validity;
    at::Tensor distinct_counts;
};

namespace {

constexpr int64_t kChunkRows = 1LL << 20;
constexpr int64_t kVirtualGroupMinRowsPerGroup = 128;
constexpr int64_t kVirtualGroupTargetRows = 20;
constexpr int64_t kVirtualGroupMaxFactor = 256;
constexpr int64_t kVirtualGroupMaxSlots = 4LL << 20;
constexpr int64_t kDictionaryDistinctMaxOutputRows = 10000;
constexpr int32_t kGroupedAggregateMaxCpuThreads = 8;
constexpr int64_t kInt128Base = 1LL << 32;
constexpr uint64_t kInt128Mask32 = 0xFFFFFFFFULL;
constexpr int64_t kInt128SignedTopMin = -(1LL << 31);
constexpr int64_t kInt128SignedTopMax = (1LL << 31) - 1;
constexpr long double kInt128BaseAsLongDouble = 18446744073709551616.0L;

int32_t GroupedAggregateConfiguredCpuThreadCap() {
    const auto configured = std::getenv("TQEX_MAX_CPU_THREADS");
    if (!configured || !configured[0]) {
        return kGroupedAggregateMaxCpuThreads;
    }
    char *end = nullptr;
    const auto parsed = std::strtol(configured, &end, 10);
    if (!end || *end != '\0' || parsed < 1) {
        return kGroupedAggregateMaxCpuThreads;
    }
    return static_cast<int32_t>(
        std::min<long>(parsed, kGroupedAggregateMaxCpuThreads));
}

void EnsureGroupedAggregateCpuThreadCap() {
    const auto configured = GroupedAggregateConfiguredCpuThreadCap();
    const auto current = at::get_num_threads();
    const auto target = std::min(current, configured);
    if (current > target) {
        at::set_num_threads(target);
    }
    TqexInitializeInteropThreadCapOnce();
    if (at::get_num_interop_threads() > kGroupedAggregateMaxCpuThreads) {
        throw std::runtime_error(
            "ATen inter-op thread pool exceeds the 8-thread TQEX grouped aggregate cap");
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

void ResetResult(tqex_grouped_aggregate_result *result) {
    result->status = 0;
    result->is_null = 0;
    result->value_kind = 0;
    result->spec_index = 0;
    result->group_index = 0;
    result->int64_value = 0;
    result->double_value = 0.0;
    result->int128_lower = 0;
    result->int128_upper = 0;
    result->error[0] = '\0';
}

std::string ExceptionMessage(const std::exception &exception) {
    return exception.what() ? std::string(exception.what()) : std::string("unknown native exception");
}

bool IsSupportedScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT32 ||
           scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT64 ||
           scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT32 ||
           scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT64;
}

bool IsIntegerScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT32 ||
           scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
}

bool IsFloatingScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT32 ||
           scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT64;
}

bool SpecUsesData(int32_t kind) {
    return kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR;
}

bool IsDistinctScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT32 ||
           scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
}

at::ScalarType ToAtenScalarType(int32_t scalar_type) {
    switch (scalar_type) {
    case TQEX_GROUPED_AGGREGATE_SCALAR_INT32:
        return at::kInt;
    case TQEX_GROUPED_AGGREGATE_SCALAR_INT64:
        return at::kLong;
    case TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT32:
        return at::kFloat;
    case TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT64:
        return at::kDouble;
    default:
        throw std::invalid_argument("unsupported grouped aggregate scalar type");
    }
}

at::ScalarType ToGroupIdScalarType(int32_t scalar_type) {
    if (scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT32) {
        return at::kInt;
    }
    if (scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
        return at::kLong;
    }
    throw std::invalid_argument("group ids must be int32 or int64");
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

at::Tensor LoadTensorFromBlob(const void *data, int64_t count, at::ScalarType scalar_type,
                              const at::Device &device) {
    if (count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(scalar_type).device(device));
    }
    TORCH_CHECK(data != nullptr, "input buffer must not be null when count is positive");
    auto cpu_tensor = at::from_blob(const_cast<void *>(data), {count},
                                    at::TensorOptions().dtype(scalar_type).device(at::kCPU));
    return cpu_tensor.device() == device ? cpu_tensor : cpu_tensor.to(device);
}

at::Tensor LoadBooleanMask(const uint8_t *validity, int64_t count, const at::Device &device) {
    if (!validity) {
        return at::Tensor();
    }
    auto byte_tensor = LoadTensorFromBlob(validity, count, at::kByte, device);
    return byte_tensor.to(at::kBool);
}

at::Tensor ScatterCount(const at::Tensor &groups, int64_t group_count) {
    auto result = at::zeros({group_count}, groups.options().dtype(at::kLong));
    if (groups.numel() == 0) {
        return result;
    }
    result.scatter_add_(0, groups, at::ones_like(groups, groups.options().dtype(at::kLong)));
    return result;
}

std::array<at::Tensor, 4> Int128LimbsFromInt64(const at::Tensor &values) {
    auto negative = values.lt(0);
    auto zero = at::zeros_like(values);
    return {
        at::bitwise_and(values, at::Scalar(static_cast<int64_t>(kInt128Mask32))),
        at::bitwise_and(at::bitwise_right_shift(values, at::Scalar(32)),
                        at::Scalar(static_cast<int64_t>(kInt128Mask32))),
        at::where(negative, at::full_like(values, static_cast<int64_t>(kInt128Mask32)), zero),
        at::where(negative, at::full_like(values, -1), zero),
    };
}

std::array<at::Tensor, 4> ScatterInt128Batch(const at::Tensor &values, int32_t scalar_type,
                                             const at::Tensor &groups, int64_t group_count) {
    std::array<at::Tensor, 4> batch {
        at::zeros({group_count}, values.options().dtype(at::kLong)),
        at::zeros({group_count}, values.options().dtype(at::kLong)),
        at::zeros({group_count}, values.options().dtype(at::kLong)),
        at::zeros({group_count}, values.options().dtype(at::kLong)),
    };

    if (values.numel() == 0) {
        return batch;
    }

    auto int64_values = values.to(at::kLong);
    auto low = at::bitwise_and(int64_values, at::Scalar(static_cast<int64_t>(kInt128Mask32)));
    batch[0].scatter_add_(0, groups, low);

    auto negative_fill = at::full(int64_values.sizes(), static_cast<int64_t>(kInt128Mask32),
                                  int64_values.options());
    auto zero_fill = at::zeros_like(int64_values, int64_values.options());
    auto signed_top = at::where(int64_values.lt(0),
                                at::full_like(int64_values, -1), zero_fill);
    if (scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT32) {
        auto sign_fill = at::where(int64_values.lt(0), negative_fill, zero_fill);
        batch[1].scatter_add_(0, groups, sign_fill);
        batch[2].scatter_add_(0, groups, sign_fill);
        batch[3].scatter_add_(0, groups, signed_top);
        return batch;
    }

    auto high = at::bitwise_and(at::bitwise_right_shift(int64_values, at::Scalar(32)),
                                at::Scalar(static_cast<int64_t>(kInt128Mask32)));
    batch[1].scatter_add_(0, groups, high);
    auto sign_fill = at::where(int64_values.lt(0), negative_fill, zero_fill);
    batch[2].scatter_add_(0, groups, sign_fill);
    batch[3].scatter_add_(0, groups, signed_top);
    return batch;
}

void NormalizeInt128Limbs(std::array<at::Tensor, 4> &limbs) {
    // The lower three base-2^32 limbs are canonical unsigned digits.  The top
    // limb is deliberately a signed coefficient, so the represented range is
    // exactly [-2^127, 2^127 - 1].  Keeping the sign in that coefficient avoids
    // confusing the ordinary modular carry produced by two or more negative
    // addends with signed-128 overflow.
#ifdef TQEX_ROCM_STRING_KERNELS
    if (limbs[0].is_cuda() && limbs[0].numel() > 0 &&
        std::all_of(limbs.begin(), limbs.end(),
                    [](const auto &limb) { return limb.is_contiguous(); })) {
        const c10::hip::HIPGuard guard(limbs[0].get_device());
        const auto stream = c10::hip::getCurrentHIPStream(limbs[0].get_device()).stream();
        auto overflow = at::zeros({}, limbs[0].options().dtype(at::kInt));
        TqexRocmInt128Output output{{
            limbs[0].data_ptr<int64_t>(), limbs[1].data_ptr<int64_t>(),
            limbs[2].data_ptr<int64_t>(), limbs[3].data_ptr<int64_t>()}};
        const TqexRocmInt128Input current{{
            output.limbs[0], output.limbs[1], output.limbs[2], output.limbs[3]}};
        const auto status = TqexRocmAddInt128Limbs(
            current, {}, output, limbs[0].numel(),
            kInt128SignedTopMin, kInt128SignedTopMax, overflow.data_ptr<int32_t>(), stream);
        if (status != hipSuccess) {
            throw std::runtime_error(hipGetErrorString(status));
        }
        if (overflow.item<int32_t>() != 0) {
            throw std::overflow_error("grouped integer SUM overflowed signed 128-bit range");
        }
        return;
    }
#endif
    auto carry = at::floor_divide(limbs[0], at::Scalar(kInt128Base));
    limbs[0] = at::remainder(limbs[0], at::Scalar(kInt128Base));
    limbs[1] = limbs[1] + carry;

    carry = at::floor_divide(limbs[1], at::Scalar(kInt128Base));
    limbs[1] = at::remainder(limbs[1], at::Scalar(kInt128Base));
    limbs[2] = limbs[2] + carry;

    carry = at::floor_divide(limbs[2], at::Scalar(kInt128Base));
    limbs[2] = at::remainder(limbs[2], at::Scalar(kInt128Base));
    limbs[3] = limbs[3] + carry;

    auto overflow = limbs[3].lt(kInt128SignedTopMin).logical_or(
        limbs[3].gt(kInt128SignedTopMax));
    if (overflow.any().item<bool>()) {
        throw std::overflow_error("grouped integer SUM overflowed signed 128-bit range");
    }
}

#ifdef TQEX_ROCM_STRING_KERNELS
bool HasExclusiveTensorStorage(const at::Tensor &tensor) {
    return tensor.use_count() == 1 && tensor.storage().unique();
}

bool PreferSparseRocmGroups(const at::Tensor &groups, int64_t group_count) {
    constexpr int64_t min_groups_per_row = 16;
    return groups.is_cuda() && groups.numel() > 0 &&
           group_count / groups.numel() >= min_groups_per_row;
}

bool CanFuseRocmInt128Add(const std::array<at::Tensor, 4> &limbs) {
    return limbs[0].is_cuda() && limbs[0].numel() > 0 &&
           std::all_of(limbs.begin(), limbs.end(),
                       [](const auto &limb) { return limb.is_contiguous(); });
}

std::array<at::Tensor, 4> RocmInt128Sum(
    const std::array<at::Tensor, 4> &current, TqexRocmInt128Input batch,
    const int64_t *signed_batch = nullptr, const at::Tensor &group_ids = {}) {
    const c10::hip::HIPGuard guard(current[0].get_device());
    const auto stream = c10::hip::getCurrentHIPStream(current[0].get_device()).stream();
    const auto rows = group_ids.defined() ? group_ids.numel() : current[0].numel();
    std::array<at::Tensor, 4> candidate;
    TqexRocmInt128Input current_input{};
    TqexRocmInt128Output output{};
    for (size_t limb = 0; limb < candidate.size(); ++limb) {
        candidate[limb] = group_ids.defined() ? at::empty({rows}, current[limb].options())
                                             : at::empty_like(current[limb]);
        current_input.limbs[limb] = current[limb].const_data_ptr<int64_t>();
        output.limbs[limb] = candidate[limb].data_ptr<int64_t>();
    }
    auto overflow = at::zeros({}, current[0].options().dtype(at::kInt));
    const auto status = TqexRocmAddInt128Limbs(
        current_input, batch, output, rows,
        kInt128SignedTopMin, kInt128SignedTopMax, overflow.data_ptr<int32_t>(),
        stream, signed_batch, group_ids.defined() ? group_ids.const_data_ptr<int64_t>() : nullptr);
    if (status != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(status));
    }
    if (overflow.item<int32_t>() != 0) {
        throw std::overflow_error("grouped integer SUM overflowed signed 128-bit range");
    }
    return candidate;
}

bool TryUpdateSparseRocmIntegerSum(std::array<at::Tensor, 4> &current,
                                   const at::Tensor &groups, const at::Tensor &values,
                                   int64_t group_count) {
    // Avoid touching the dense state when a chunk can update at most a small
    // fraction. Shared storage can occur after a multi-input aggregate update.
    if (!CanFuseRocmInt128Add(current) ||
        !PreferSparseRocmGroups(groups, group_count) ||
        !std::all_of(current.begin(), current.end(), HasExclusiveTensorStorage)) {
        return false;
    }

    auto [touched, inverse, unused] = at::_unique2(groups, true, true, false);
    auto sums = at::zeros({touched.numel()}, groups.options().dtype(at::kLong));
    sums.scatter_add_(0, inverse, values.to(at::kLong));
    auto updated = RocmInt128Sum(current, {}, sums.const_data_ptr<int64_t>(), touched);

    const c10::hip::HIPGuard guard(current[0].get_device());
    const auto stream = c10::hip::getCurrentHIPStream(current[0].get_device()).stream();
    TqexRocmInt128Input input{};
    TqexRocmInt128Output output{};
    for (size_t limb = 0; limb < current.size(); ++limb) {
        input.limbs[limb] = updated[limb].const_data_ptr<int64_t>();
        output.limbs[limb] = current[limb].data_ptr<int64_t>();
    }
    // Publish only after the checked accumulation has finished successfully.
    const auto status = TqexRocmWriteInt128Groups(
        input, output, touched.const_data_ptr<int64_t>(), touched.numel(), stream);
    if (status != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(status));
    }
    return true;
}
#endif

void AddInt128Batch(std::array<at::Tensor, 4> &current,
                    const std::array<at::Tensor, 4> &batch) {
#ifdef TQEX_ROCM_STRING_KERNELS
    if (CanFuseRocmInt128Add(current) &&
        std::all_of(batch.begin(), batch.end(),
                    [](const auto &limb) { return limb.is_contiguous(); })) {
        const TqexRocmInt128Input input{{
            batch[0].const_data_ptr<int64_t>(), batch[1].const_data_ptr<int64_t>(),
            batch[2].const_data_ptr<int64_t>(), batch[3].const_data_ptr<int64_t>()}};
        current = RocmInt128Sum(current, input);
        return;
    }
#endif
    std::array<at::Tensor, 4> candidate;
    for (size_t limb = 0; limb < candidate.size(); ++limb) {
        candidate[limb] = current[limb] + batch[limb];
    }
    NormalizeInt128Limbs(candidate);
    current = std::move(candidate);
}

void UpdateGroupedIntegerSum(std::array<at::Tensor, 4> &current,
                             const at::Tensor &values, int32_t scalar_type,
                             const at::Tensor &groups, int64_t group_count) {
    if (scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT32 &&
        values.numel() <= kChunkRows) {
        // At most 2^20 signed INT32 inputs can reach a group in one chunk,
        // so the magnitude of its partial sum is at most 2^51.
#ifdef TQEX_ROCM_STRING_KERNELS
        if (TryUpdateSparseRocmIntegerSum(current, groups, values, group_count)) {
            return;
        }
#endif
        auto sums = at::zeros({group_count}, values.options().dtype(at::kLong));
        if (values.numel() > 0) {
            sums.scatter_add_(0, groups, values.to(at::kLong));
        }
#ifdef TQEX_ROCM_STRING_KERNELS
        if (CanFuseRocmInt128Add(current)) {
            current = RocmInt128Sum(current, {}, sums.const_data_ptr<int64_t>());
            return;
        }
#endif
        AddInt128Batch(current, Int128LimbsFromInt64(sums));
        return;
    }
    AddInt128Batch(current, ScatterInt128Batch(values, scalar_type, groups, group_count));
}

void MergeNullableInt64(at::Tensor &state_value, at::Tensor &state_has_value, const at::Tensor &batch_value,
                        const at::Tensor &batch_has_value, bool is_min) {
    const auto both = state_has_value.logical_and(batch_has_value);
    const auto only_batch = batch_has_value.logical_and(state_has_value.logical_not());
    const auto merged = is_min ? at::minimum(state_value, batch_value) : at::maximum(state_value, batch_value);
    state_value = at::where(both, merged, state_value);
    state_value = at::where(only_batch, batch_value, state_value);
    state_has_value = state_has_value.logical_or(batch_has_value);
}

void MergeNullableDouble(at::Tensor &state_value, at::Tensor &state_has_value, const at::Tensor &batch_value,
                         const at::Tensor &batch_has_value, bool is_min) {
    const auto both = state_has_value.logical_and(batch_has_value);
    const auto only_batch = batch_has_value.logical_and(state_has_value.logical_not());
    const auto merged = is_min ? at::minimum(state_value, batch_value) : at::maximum(state_value, batch_value);
    state_value = at::where(both, merged, state_value);
    state_value = at::where(only_batch, batch_value, state_value);
    state_has_value = state_has_value.logical_or(batch_has_value);
}

DistinctPairRun SortUniqueDistinctPairs(const at::Tensor &groups,
                                        const at::Tensor &values) {
    if (groups.numel() == 0) {
        return {groups.contiguous(), values.contiguous()};
    }

    // Stable secondary-key sort followed by a stable primary-key sort gives a
    // true lexicographic (group, value) ordering without packing signed INT64
    // values into an overflow-prone scalar key.
    auto value_order = at::argsort(values, true, -1, false);
    auto value_sorted_groups = at::index_select(groups, 0, value_order);
    auto value_sorted_values = at::index_select(values, 0, value_order);
    auto group_order = at::argsort(value_sorted_groups, true, -1, false);
    auto sorted_groups = at::index_select(value_sorted_groups, 0, group_order);
    auto sorted_values = at::index_select(value_sorted_values, 0, group_order);

    auto keep = at::ones({sorted_groups.numel()}, sorted_groups.options().dtype(at::kBool));
    if (sorted_groups.numel() > 1) {
        const auto previous = sorted_groups.numel() - 1;
        auto same_group = sorted_groups.slice(0, 1).eq(sorted_groups.slice(0, 0, previous));
        auto same_value = sorted_values.slice(0, 1).eq(sorted_values.slice(0, 0, previous));
        keep.slice(0, 1).copy_(same_group.logical_and(same_value).logical_not());
    }

    return {sorted_groups.masked_select(keep).contiguous(),
            sorted_values.masked_select(keep).contiguous()};
}

bool HasDistinctRun(const DistinctPairRun &run) {
    return run.groups.defined() && run.groups.numel() > 0;
}

DistinctPairRun MergeDistinctPairRuns(const DistinctPairRun &left,
                                      const DistinctPairRun &right) {
#ifdef TQEX_ROCM_STRING_KERNELS
    const auto rows = left.groups.numel() + right.groups.numel();
    if (left.groups.is_cuda() && rows >= 4096 &&
        rows <= std::numeric_limits<int32_t>::max()) {
        const c10::hip::HIPGuard guard(left.groups.get_device());
        const auto stream = c10::hip::getCurrentHIPStream(left.groups.get_device()).stream();
        hipStreamCaptureStatus capture;
        const auto capture_status = hipStreamIsCapturing(stream, &capture);
        if (capture_status != hipSuccess) {
            throw std::runtime_error(hipGetErrorString(capture_status));
        }
        if (capture == hipStreamCaptureStatusNone) {
            const auto options = left.groups.options();
            auto merged = at::empty({2, rows}, options);
            auto unique = at::empty_like(merged);
            auto count = at::empty({}, options);
            const TqexRocmDistinctPairs left_pairs{
                left.groups.const_data_ptr<int64_t>(), left.values.const_data_ptr<int64_t>(),
                static_cast<size_t>(left.groups.numel())};
            const TqexRocmDistinctPairs right_pairs{
                right.groups.const_data_ptr<int64_t>(), right.values.const_data_ptr<int64_t>(),
                static_cast<size_t>(right.groups.numel())};
            size_t scratch_bytes = 0;
            auto merge = [&](void *scratch) {
                auto status = TqexRocmMergeSortedPairs(
                    scratch, scratch_bytes, left_pairs, right_pairs, merged.data_ptr<int64_t>(),
                    unique.data_ptr<int64_t>(), count.data_ptr<int64_t>(), stream);
                if (status != hipSuccess) {
                    throw std::runtime_error(hipGetErrorString(status));
                }
            };
            merge(nullptr);
            auto scratch = at::empty({static_cast<int64_t>(scratch_bytes)}, options.dtype(at::kByte));
            merge(scratch.data_ptr());
            const auto selected = count.item<int64_t>();
            auto pairs = unique.narrow(1, 0, selected);
            // Release excess capacity when many pairs occurred in both runs.
            if (selected <= rows / 2) {
                pairs = pairs.contiguous();
            }
            return {pairs.select(0, 0), pairs.select(0, 1)};
        }
    }
#endif
    auto combined_groups = at::cat({left.groups, right.groups}, 0);
    auto combined_values = at::cat({left.values, right.values}, 0);
    return SortUniqueDistinctPairs(combined_groups, combined_values);
}

DistinctPairRun SortDistinctUpdate(const at::Tensor &groups, const at::Tensor &values, int64_t group_count) {
#ifdef TQEX_ROCM_STRING_KERNELS
    const auto n = groups.numel();
    if (groups.is_cuda() && n >= 4096 && n <= INT32_MAX && groups.is_contiguous() && values.is_contiguous()) {
        const c10::hip::HIPGuard guard(groups.get_device());
        auto stream = c10::hip::getCurrentHIPStream(groups.get_device()).stream();
        hipStreamCaptureStatus capture;
        auto check = [](hipError_t rc) { if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc)); };
        check(hipStreamIsCapturing(stream, &capture));
        if (capture == hipStreamCaptureStatusNone) {
            auto tmp = at::empty({2,n}, groups.options()), sorted = at::empty_like(tmp), out = at::empty_like(tmp);
            auto count = at::empty({}, groups.options());
            const unsigned bits = 64 - __builtin_clzll(static_cast<unsigned long long>(std::max<int64_t>(1, group_count-1)));
            size_t bytes = 0;
            auto sort = [&](void *buf) {
                check(TqexRocmSortUniquePairs(buf, bytes, {groups.const_data_ptr<int64_t>(), values.const_data_ptr<int64_t>(),
                    static_cast<size_t>(n)}, bits, tmp.data_ptr<int64_t>(), sorted.data_ptr<int64_t>(),
                    out.data_ptr<int64_t>(), count.data_ptr<int64_t>(), stream));
            };
            sort(nullptr);
            auto scratch = at::empty({static_cast<int64_t>(bytes)}, groups.options().dtype(at::kByte));
            sort(scratch.data_ptr());
            auto pairs = out.narrow(1, 0, count.item<int64_t>()).contiguous();
            return {pairs.select(0,0), pairs.select(0,1)};
        }
    }
#endif
    return SortUniqueDistinctPairs(groups, values);
}

void AddDistinctPairRun(GroupedAggregateSpecState &spec_state,
                        const at::Tensor &groups, const at::Tensor &values, int64_t group_count) {
    if (groups.numel() == 0) return;
    auto carry = SortDistinctUpdate(groups, values, group_count);
    auto next_levels = spec_state.distinct_levels;
    size_t level = 0;
    while (level < next_levels.size() && HasDistinctRun(next_levels[level])) {
        carry = MergeDistinctPairRuns(next_levels[level], carry);
        next_levels[level] = {};
        ++level;
    }
    if (level == next_levels.size()) {
        next_levels.emplace_back();
    }
    next_levels[level] = std::move(carry);
    spec_state.distinct_levels = std::move(next_levels);
    spec_state.distinct_counts = at::Tensor();
}

at::Tensor CountDistinctByGroup(const GroupedAggregateSpecState &spec_state,
                                int64_t group_count,
                                const at::Device &device) {
    auto counts = at::zeros(
        {group_count}, at::TensorOptions().dtype(at::kLong).device(device));
    std::vector<at::Tensor> groups_by_level;
    std::vector<at::Tensor> values_by_level;
    groups_by_level.reserve(spec_state.distinct_levels.size());
    values_by_level.reserve(spec_state.distinct_levels.size());
    for (const auto &run : spec_state.distinct_levels) {
        if (!HasDistinctRun(run)) {
            continue;
        }
        groups_by_level.push_back(run.groups);
        values_by_level.push_back(run.values);
    }
    if (groups_by_level.empty()) {
        return counts;
    }

    DistinctPairRun exact_pairs;
    if (groups_by_level.size() == 1) {
        exact_pairs = {groups_by_level.front(), values_by_level.front()};
    } else {
        // Updates intentionally leave duplicates in different LSM levels.
        // Materialization pays for one all-level exact merge, then caches only
        // the compact per-group counts for subsequent Top-N/finalize calls.
        exact_pairs = SortUniqueDistinctPairs(at::cat(groups_by_level, 0),
                                              at::cat(values_by_level, 0));
    }
    counts.scatter_add_(
        0, exact_pairs.groups,
        at::ones_like(exact_pairs.groups, counts.options().dtype(at::kLong)));
    return counts;
}

const at::Tensor &ResidentDistinctCounts(GroupedAggregateSpecState &spec_state,
                                         int64_t group_count,
                                         const at::Device &device) {
    if (!spec_state.distinct_counts.defined() ||
        spec_state.distinct_counts.numel() != group_count) {
        spec_state.distinct_counts =
            CountDistinctByGroup(spec_state, group_count, device);
    }
    return spec_state.distinct_counts;
}

void ValidateSpec(const tqex_grouped_aggregate_spec &spec) {
    if (spec.kind < TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        spec.kind > TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT) {
        throw std::invalid_argument("unsupported grouped aggregate kind");
    }
    if (!IsSupportedScalarType(spec.scalar_type)) {
        throw std::invalid_argument("unsupported grouped aggregate scalar type");
    }
    if (spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
        if (spec.input_index != -1) {
            throw std::invalid_argument("COUNT_STAR specs must use input_index=-1");
        }
        return;
    }
    if (spec.input_index < 0) {
        throw std::invalid_argument("non-COUNT_STAR specs must use a non-negative input_index");
    }
    if (spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT &&
        !IsDistinctScalarType(spec.scalar_type)) {
        throw std::invalid_argument("COUNT_DISTINCT requires an int32 or int64 scalar type");
    }
    if (spec.kind == TQEX_GROUPED_AGGREGATE_KIND_SUM || spec.kind == TQEX_GROUPED_AGGREGATE_KIND_AVG) {
        if (!IsIntegerScalarType(spec.scalar_type) && !IsFloatingScalarType(spec.scalar_type)) {
            throw std::invalid_argument("SUM/AVG require a numeric scalar type");
        }
    }
}

GroupedAggregateSpecState MakeSpecState(const tqex_grouped_aggregate_spec &spec, int64_t group_count,
                                        const at::Device &device) {
    GroupedAggregateSpecState state;
    state.spec = spec;

    const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
    const auto bool_options = at::TensorOptions().dtype(at::kBool).device(device);

    switch (spec.kind) {
    case TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR:
    case TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE:
        state.count = at::zeros({group_count}, long_options);
        break;
    case TQEX_GROUPED_AGGREGATE_KIND_SUM:
        state.count = at::zeros({group_count}, long_options);
        if (IsIntegerScalarType(spec.scalar_type)) {
            for (auto &limb : state.int128_limbs) {
                limb = at::zeros({group_count}, long_options);
            }
        } else {
            state.double_value = at::zeros({group_count},
                                           at::TensorOptions().dtype(at::kDouble).device(device));
        }
        break;
    case TQEX_GROUPED_AGGREGATE_KIND_MIN:
    case TQEX_GROUPED_AGGREGATE_KIND_MAX:
        state.has_value = at::zeros({group_count}, bool_options);
        if (IsIntegerScalarType(spec.scalar_type)) {
            state.int64_value = at::zeros({group_count}, long_options);
        } else {
            state.double_value = at::zeros({group_count},
                                           at::TensorOptions().dtype(at::kDouble).device(device));
        }
        break;
    case TQEX_GROUPED_AGGREGATE_KIND_AVG:
        state.count = at::zeros({group_count}, long_options);
        if (IsIntegerScalarType(spec.scalar_type)) {
            for (auto &limb : state.int128_limbs) {
                limb = at::zeros({group_count}, long_options);
            }
        } else {
            state.double_value = at::zeros({group_count},
                                           at::TensorOptions().dtype(at::kDouble).device(device));
        }
        break;
    case TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT:
        state.distinct_levels.clear();
        break;
    default:
        throw std::invalid_argument("unsupported grouped aggregate kind");
    }
    return state;
}

void GrowZeroPaddedTensor(at::Tensor &tensor, int64_t old_capacity,
                          int64_t new_capacity) {
    if (!tensor.defined()) {
        return;
    }
    if (tensor.dim() != 1 || tensor.numel() != old_capacity) {
        throw std::runtime_error(
            "grouped aggregate state tensor has inconsistent capacity");
    }
    auto grown = at::zeros({new_capacity}, tensor.options());
    if (old_capacity > 0) {
        grown.narrow(0, 0, old_capacity).copy_(tensor);
    }
    tensor = std::move(grown);
}

void GrowSpecState(GroupedAggregateSpecState &state, int64_t old_capacity,
                   int64_t new_capacity) {
    GrowZeroPaddedTensor(state.count, old_capacity, new_capacity);
    GrowZeroPaddedTensor(state.has_value, old_capacity, new_capacity);
    GrowZeroPaddedTensor(state.int64_value, old_capacity, new_capacity);
    GrowZeroPaddedTensor(state.double_value, old_capacity, new_capacity);
    for (auto &limb : state.int128_limbs) {
        GrowZeroPaddedTensor(limb, old_capacity, new_capacity);
    }
    // This is a derived cache and must be rebuilt against the new capacity.
    state.distinct_counts = at::Tensor();
}

void EnsureGroupCapacity(tqex_grouped_aggregate_state *state,
                         int64_t required_group_count) {
    if (required_group_count < 0 ||
        required_group_count > state->max_group_count) {
        throw std::out_of_range(
            "required active groups exceed the configured maximum");
    }
    if (required_group_count <= state->group_count) {
        return;
    }
    int64_t new_capacity = std::max<int64_t>(state->group_count, 1);
    while (new_capacity < required_group_count) {
        if (new_capacity > state->max_group_count / 2) {
            new_capacity = state->max_group_count;
            break;
        }
        new_capacity *= 2;
    }
    if (new_capacity < required_group_count ||
        new_capacity > state->max_group_count) {
        throw std::out_of_range(
            "required active groups exceed the configured maximum");
    }
    const auto old_capacity = state->group_count;
    for (auto &spec_state : state->specs) {
        GrowSpecState(spec_state, old_capacity, new_capacity);
    }
    state->group_count = new_capacity;
}

void ReserveActiveGroups(tqex_grouped_aggregate_state *state,
                         int64_t active_group_count) {
    if (active_group_count < state->active_group_count) {
        throw std::invalid_argument(
            "active group reserve cannot shrink the logical prefix");
    }
    EnsureGroupCapacity(state, active_group_count);
    state->active_group_count = active_group_count;
}

std::vector<size_t> MatchSpecs(const tqex_grouped_aggregate_state &state, int32_t input_index) {
    const auto it = state.specs_by_input_index.find(input_index);
    if (it == state.specs_by_input_index.end()) {
        return {};
    }
    return it->second;
}

void ApplyResidentUpdate(tqex_grouped_aggregate_state *state, const std::vector<size_t> &matching_specs,
                         const at::Tensor &groups, const at::Tensor *data, const at::Tensor *count_mask,
                         const at::Tensor *value_mask) {
    bool needs_count_star = false;
    bool needs_values = false;
    bool needs_valid_counts = false;
    bool needs_has_valid = false;
    for (auto spec_index : matching_specs) {
        const auto kind = state->specs[spec_index].spec.kind;
        needs_count_star |= kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR;
        needs_values |= kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR;
        needs_valid_counts |= kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR &&
                              kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT;
        needs_has_valid |= kind == TQEX_GROUPED_AGGREGATE_KIND_MIN ||
                           kind == TQEX_GROUPED_AGGREGATE_KIND_MAX;
    }
    const auto row_count = groups.numel();
    for (int64_t offset = 0; offset < row_count; offset += kChunkRows) {
        const auto end = std::min(offset + kChunkRows, row_count);
        auto chunk_groups = groups.slice(0, offset, end);
        auto chunk_count_mask = count_mask && count_mask->defined() ? count_mask->slice(0, offset, end) : at::Tensor();
        auto chunk_value_mask = value_mask && value_mask->defined() ? value_mask->slice(0, offset, end) : at::Tensor();
        auto chunk_data = data && data->defined() ? data->slice(0, offset, end) : at::Tensor();

        const bool has_count_mask = chunk_count_mask.defined();
        const bool has_value_mask = chunk_value_mask.defined();
        // COUNT(*) consumes selection/group validity only. COUNT(DISTINCT)
        // needs valid rows but no per-group value count. Do not launch their
        // unused masks/reductions, and share duplicate COUNT(*) specifications.
        const auto count_groups = needs_count_star
            ? (has_count_mask ? chunk_groups.masked_select(chunk_count_mask) : chunk_groups)
            : at::Tensor();
        const auto valid_groups = needs_values
            ? (has_value_mask ? chunk_groups.masked_select(chunk_value_mask) : chunk_groups)
            : at::Tensor();
#ifdef TQEX_ROCM_STRING_KERNELS
        // Fused updates may share count storage across aggregate specs.
        // Preserve copy-on-update semantics whenever any count is shared.
        const bool sparse_counts = !needs_has_valid &&
            PreferSparseRocmGroups(chunk_groups, state->group_count) &&
            std::all_of(matching_specs.begin(), matching_specs.end(), [&](size_t index) {
                const auto &count = state->specs[index].count;
                return !count.defined() || HasExclusiveTensorStorage(count);
            });
#else
        constexpr bool sparse_counts = false;
#endif
        const auto count_delta = [&](const at::Tensor &rows) {
            return sparse_counts ? at::ones_like(rows)
                                 : ScatterCount(rows, state->group_count);
        };
        const auto add_count = [&](at::Tensor &count, const at::Tensor &rows,
                                   const at::Tensor &delta) {
            if (sparse_counts) {
                count.scatter_add_(0, rows, delta);
            } else {
                count = count + delta;
            }
        };
        const auto star_counts = needs_count_star ? count_delta(count_groups) : at::Tensor();
        const auto valid_counts = needs_valid_counts ? count_delta(valid_groups) : at::Tensor();
        const auto has_valid = needs_has_valid ? valid_counts.gt(0) : at::Tensor();
        const auto valid_data = data && data->defined()
                                    ? (has_value_mask ? chunk_data.masked_select(chunk_value_mask) : chunk_data)
                                    : at::Tensor();

        for (auto spec_index : matching_specs) {
            auto &spec_state = state->specs[spec_index];
            const auto &spec = spec_state.spec;

            switch (spec.kind) {
            case TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR:
                add_count(spec_state.count, count_groups, star_counts);
                break;
            case TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE:
                add_count(spec_state.count, valid_groups, valid_counts);
                break;
            case TQEX_GROUPED_AGGREGATE_KIND_SUM:
                if (IsIntegerScalarType(spec.scalar_type)) {
                    UpdateGroupedIntegerSum(spec_state.int128_limbs, valid_data,
                                            spec.scalar_type, valid_groups,
                                            state->group_count);
                    add_count(spec_state.count, valid_groups, valid_counts);
                } else {
                    auto values = valid_data.to(at::kDouble);
                    auto batch = at::zeros({state->group_count},
                                           at::TensorOptions().dtype(at::kDouble).device(state->device));
                    if (values.numel() > 0) {
                        batch.scatter_add_(0, valid_groups, values);
                    }
                    spec_state.double_value = spec_state.double_value + batch;
                    add_count(spec_state.count, valid_groups, valid_counts);
                }
                break;
            case TQEX_GROUPED_AGGREGATE_KIND_MIN:
            case TQEX_GROUPED_AGGREGATE_KIND_MAX: {
                const bool is_min = spec.kind == TQEX_GROUPED_AGGREGATE_KIND_MIN;
                if (!has_valid.any().item<bool>()) {
                    break;
                }
                if (IsIntegerScalarType(spec.scalar_type)) {
                    auto values = valid_data.to(at::kLong);
                    auto batch_value = at::full({state->group_count},
                                                is_min ? std::numeric_limits<int64_t>::max()
                                                       : std::numeric_limits<int64_t>::min(),
                                                at::TensorOptions().dtype(at::kLong).device(state->device));
                    batch_value.scatter_reduce_(0, valid_groups, values, is_min ? "amin" : "amax", false);
                    MergeNullableInt64(spec_state.int64_value, spec_state.has_value, batch_value, has_valid, is_min);
                } else {
                    auto values = valid_data.to(at::kDouble);
                    auto batch_value = at::full({state->group_count},
                                                is_min ? std::numeric_limits<double>::infinity()
                                                       : -std::numeric_limits<double>::infinity(),
                                                at::TensorOptions().dtype(at::kDouble).device(state->device));
                    batch_value.scatter_reduce_(0, valid_groups, values, is_min ? "amin" : "amax", false);
                    MergeNullableDouble(spec_state.double_value, spec_state.has_value, batch_value, has_valid,
                                        is_min);
                }
                break;
            }
            case TQEX_GROUPED_AGGREGATE_KIND_AVG:
                if (IsIntegerScalarType(spec.scalar_type)) {
                    if (spec.scalar_type == TQEX_GROUPED_AGGREGATE_SCALAR_INT64 &&
                        valid_data.numel() > 0 &&
                        valid_data.lt(0).any().item<bool>()) {
                        spec_state.saw_negative_value = true;
                    }
                    UpdateGroupedIntegerSum(spec_state.int128_limbs, valid_data,
                                            spec.scalar_type, valid_groups,
                                            state->group_count);
                    add_count(spec_state.count, valid_groups, valid_counts);
                } else {
                    auto values = valid_data.to(at::kDouble);
                    auto batch = at::zeros({state->group_count},
                                           at::TensorOptions().dtype(at::kDouble).device(state->device));
                    if (values.numel() > 0) {
                        batch.scatter_add_(0, valid_groups, values);
                    }
                    spec_state.double_value = spec_state.double_value + batch;
                    add_count(spec_state.count, valid_groups, valid_counts);
                }
                break;
            case TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT:
                if (valid_groups.numel() == 0) {
                    break;
                }
                AddDistinctPairRun(spec_state, valid_groups,
                                   valid_data.to(at::kLong), state->group_count);
                break;
            default:
                throw std::invalid_argument("unsupported grouped aggregate kind");
            }
        }
    }
}

struct AdditiveResidentInput {
    int32_t input_index = -1;
    int32_t scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
    const TqexBatchColumn *data_column = nullptr;
    std::vector<size_t> matching_specs;
};

bool IsManyUpdateKind(int32_t kind) {
    return kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
           kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE ||
           kind == TQEX_GROUPED_AGGREGATE_KIND_SUM ||
           kind == TQEX_GROUPED_AGGREGATE_KIND_AVG;
}

bool LaneHasSum(const tqex_grouped_aggregate_state &state,
                const AdditiveResidentInput &input) {
    for (const auto spec_index : input.matching_specs) {
        const auto kind = state.specs[spec_index].spec.kind;
        if (kind == TQEX_GROUPED_AGGREGATE_KIND_SUM ||
            kind == TQEX_GROUPED_AGGREGATE_KIND_AVG) {
            return true;
        }
    }
    return false;
}

GroupedAggregateSpecState &FirstCountState(
    tqex_grouped_aggregate_state *state,
    const AdditiveResidentInput &input) {
    for (const auto spec_index : input.matching_specs) {
        auto &spec_state = state->specs[spec_index];
        if (spec_state.count.defined()) {
            return spec_state;
        }
    }
    throw std::runtime_error(
        "multi-input grouped aggregate lane has no count state");
}

GroupedAggregateSpecState &FirstSumState(
    tqex_grouped_aggregate_state *state,
    const AdditiveResidentInput &input) {
    for (const auto spec_index : input.matching_specs) {
        auto &spec_state = state->specs[spec_index];
        if (spec_state.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_SUM ||
            spec_state.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_AVG) {
            return spec_state;
        }
    }
    throw std::runtime_error(
        "multi-input grouped aggregate lane has no SUM/AVG state");
}

at::Tensor ScatterLaneCounts(const at::Tensor &masks,
                             const at::Tensor &safe_groups,
                             int64_t group_count) {
    auto counts = at::zeros(
        {masks.size(0), group_count},
        safe_groups.options().dtype(at::kLong));
    if (masks.size(0) == 0 || masks.size(1) == 0) {
        return counts;
    }
    auto indices = safe_groups.unsqueeze(0).expand(masks.sizes());
    counts.scatter_add_(1, indices, masks.to(at::kLong));
    return counts;
}

std::array<at::Tensor, 4> ScatterInt128Lanes(
    const at::Tensor &values, const at::Tensor &masks,
    const at::Tensor &safe_groups, int64_t group_count) {
    std::array<at::Tensor, 4> batch {
        at::zeros({values.size(0), group_count},
                  values.options().dtype(at::kLong)),
        at::zeros({values.size(0), group_count},
                  values.options().dtype(at::kLong)),
        at::zeros({values.size(0), group_count},
                  values.options().dtype(at::kLong)),
        at::zeros({values.size(0), group_count},
                  values.options().dtype(at::kLong)),
    };
    if (values.size(0) == 0 || values.size(1) == 0) {
        return batch;
    }

    auto int64_values = at::where(masks, values, at::zeros_like(values));
    auto indices = safe_groups.unsqueeze(0).expand(values.sizes());
    auto low = at::bitwise_and(
        int64_values,
        at::Scalar(static_cast<int64_t>(kInt128Mask32)));
    batch[0].scatter_add_(1, indices, low);

    auto negative = int64_values.lt(0);
    auto negative_fill = at::full(
        int64_values.sizes(), static_cast<int64_t>(kInt128Mask32),
        int64_values.options());
    auto zero_fill = at::zeros_like(int64_values);
    auto high = at::bitwise_and(
        at::bitwise_right_shift(int64_values, at::Scalar(32)),
        at::Scalar(static_cast<int64_t>(kInt128Mask32)));
    auto sign_fill = at::where(negative, negative_fill, zero_fill);
    auto signed_top = at::where(
        negative, at::full_like(int64_values, -1), zero_fill);
    batch[1].scatter_add_(1, indices, high);
    batch[2].scatter_add_(1, indices, sign_fill);
    batch[3].scatter_add_(1, indices, signed_top);
    return batch;
}

at::Tensor ScatterDoubleLanes(const at::Tensor &values,
                              const at::Tensor &masks,
                              const at::Tensor &safe_groups,
                              int64_t group_count) {
    auto batch = at::zeros(
        {values.size(0), group_count},
        values.options().dtype(at::kDouble));
    if (values.size(0) == 0 || values.size(1) == 0) {
        return batch;
    }
    auto indices = safe_groups.unsqueeze(0).expand(values.sizes());
    auto selected = at::where(masks, values, at::zeros_like(values));
    batch.scatter_add_(1, indices, selected);
    return batch;
}

int64_t VirtualGroupFactor(const tqex_grouped_aggregate_state &state,
                           int64_t row_count) {
    if (!state.device.is_cuda() || state.active_group_count <= 0 ||
        row_count < state.active_group_count * kVirtualGroupMinRowsPerGroup) {
        return 1;
    }
    const auto rows_per_group = row_count / state.active_group_count;
    const auto factor = std::min<int64_t>(
        kVirtualGroupMaxFactor,
        std::max<int64_t>(2, rows_per_group / kVirtualGroupTargetRows));
    if (state.active_group_count > kVirtualGroupMaxSlots / factor) {
        return 1;
    }
    return factor;
}

at::Tensor ReduceVirtualLanes(const at::Tensor &values,
                              int64_t active_group_count,
                              int64_t physical_group_count,
                              int64_t factor) {
    if (factor == 1) {
        return values;
    }
    auto reduced = values.view(
        {values.size(0), active_group_count, factor}).sum(2);
    if (active_group_count == physical_group_count) {
        return reduced;
    }
    auto physical = at::zeros(
        {values.size(0), physical_group_count}, values.options());
    physical.narrow(1, 0, active_group_count).copy_(reduced);
    return physical;
}

void ApplyResidentManyUpdate(
    tqex_grouped_aggregate_state *state,
    const AdditiveResidentInput *count_star_input,
    const std::vector<AdditiveResidentInput> &data_inputs,
    const at::Tensor &groups, const at::Tensor &group_mask) {
    const auto row_count = groups.numel();
    for (int64_t offset = 0; offset < row_count; offset += kChunkRows) {
        const auto end = std::min(offset + kChunkRows, row_count);
        auto chunk_groups = groups.slice(0, offset, end);
        auto chunk_group_mask = group_mask.slice(0, offset, end);
        auto safe_groups = at::where(
            chunk_group_mask, chunk_groups, at::zeros_like(chunk_groups));
        const auto virtual_factor =
            VirtualGroupFactor(*state, end - offset);
        auto scatter_groups = safe_groups;
        auto scatter_group_count = state->group_count;
        if (virtual_factor > 1) {
            auto virtual_lanes = at::remainder(
                at::arange(end - offset, safe_groups.options()),
                virtual_factor);
            scatter_groups = safe_groups * virtual_factor + virtual_lanes;
            scatter_group_count =
                state->active_group_count * virtual_factor;
        }

        std::vector<at::Tensor> count_masks;
        count_masks.reserve(data_inputs.size() + (count_star_input ? 1 : 0));
        if (count_star_input) {
            count_masks.push_back(chunk_group_mask);
        }

        std::vector<size_t> integer_lanes;
        std::vector<at::Tensor> integer_values;
        std::vector<at::Tensor> integer_masks;
        std::vector<size_t> floating_lanes;
        std::vector<at::Tensor> floating_values;
        std::vector<at::Tensor> floating_masks;
        for (size_t lane = 0; lane < data_inputs.size(); ++lane) {
            const auto &input = data_inputs[lane];
            auto data_mask = chunk_group_mask.logical_and(
                input.data_column->validity.slice(0, offset, end));
            count_masks.push_back(data_mask);
            if (!LaneHasSum(*state, input)) {
                continue;
            }
            auto values = input.data_column->values.slice(0, offset, end);
            if (IsIntegerScalarType(input.scalar_type)) {
                integer_lanes.push_back(lane);
                integer_values.push_back(values.to(at::kLong));
                integer_masks.push_back(data_mask);
            } else {
                floating_lanes.push_back(lane);
                floating_values.push_back(values.to(at::kDouble));
                floating_masks.push_back(data_mask);
            }
        }

        auto count_matrix = ScatterLaneCounts(
            at::stack(count_masks, 0), scatter_groups,
            scatter_group_count);
        count_matrix = ReduceVirtualLanes(
            count_matrix, state->active_group_count, state->group_count,
            virtual_factor);
        int64_t count_row = 0;
        if (count_star_input) {
            auto &first = FirstCountState(state, *count_star_input);
            auto candidate = first.count + count_matrix.select(0, count_row++);
            for (const auto spec_index : count_star_input->matching_specs) {
                state->specs[spec_index].count = candidate;
            }
        }

        if (!data_inputs.empty()) {
            std::vector<at::Tensor> current_counts;
            current_counts.reserve(data_inputs.size());
            for (const auto &input : data_inputs) {
                current_counts.push_back(FirstCountState(state, input).count);
            }
            auto candidate_counts =
                at::stack(current_counts, 0) +
                count_matrix.narrow(
                    0, count_row,
                    static_cast<int64_t>(data_inputs.size()));
            for (size_t lane = 0; lane < data_inputs.size(); ++lane) {
                auto candidate = candidate_counts.select(0, lane);
                for (const auto spec_index :
                     data_inputs[lane].matching_specs) {
                    state->specs[spec_index].count = candidate;
                }
            }
        }

        if (!integer_lanes.empty()) {
            auto values = at::stack(integer_values, 0);
            auto masks = at::stack(integer_masks, 0);
            const bool all_int32 = std::all_of(
                integer_lanes.begin(), integer_lanes.end(),
                [&](size_t lane) {
                    return data_inputs[lane].scalar_type ==
                           TQEX_GROUPED_AGGREGATE_SCALAR_INT32;
                });
            std::array<at::Tensor, 4> batch_limbs;
            if (all_int32) {
                // The same 2^51 chunk bound holds across virtual partitions.
                // Reduce these exact INT64 partials before expanding limbs,
                // avoiding four input-sized scatter operations and temporary
                // sign-extension tensors for narrow integer SUM/AVG lanes.
                auto sums = at::zeros(
                    {values.size(0), scatter_group_count}, values.options());
                sums.scatter_add_(
                    1, scatter_groups.unsqueeze(0).expand(values.sizes()),
                    at::where(masks, values, at::zeros_like(values)));
                sums = ReduceVirtualLanes(
                    sums, state->active_group_count, state->group_count,
                    virtual_factor);
                batch_limbs = Int128LimbsFromInt64(sums);
            } else {
                batch_limbs = ScatterInt128Lanes(
                    values, masks, scatter_groups, scatter_group_count);
                for (auto &limb : batch_limbs) {
                    limb = ReduceVirtualLanes(
                        limb, state->active_group_count, state->group_count,
                        virtual_factor);
                }
            }
            std::array<at::Tensor, 4> candidate_limbs;
            for (size_t limb = 0; limb < candidate_limbs.size(); ++limb) {
                std::vector<at::Tensor> current;
                current.reserve(integer_lanes.size());
                for (const auto lane : integer_lanes) {
                    current.push_back(
                        FirstSumState(state, data_inputs[lane])
                            .int128_limbs[limb]);
                }
                candidate_limbs[limb] =
                    at::stack(current, 0) + batch_limbs[limb];
            }
            NormalizeInt128Limbs(candidate_limbs);

            at::Tensor negative_by_lane;
            bool needs_negative_flags = false;
            for (const auto lane : integer_lanes) {
                if (data_inputs[lane].scalar_type ==
                    TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
                    needs_negative_flags = true;
                    break;
                }
            }
            if (needs_negative_flags) {
                negative_by_lane = values.lt(0)
                                       .logical_and(masks)
                                       .any(1)
                                       .to(at::kCPU)
                                       .contiguous();
            }

            for (size_t row = 0; row < integer_lanes.size(); ++row) {
                const auto lane = integer_lanes[row];
                const bool saw_negative =
                    needs_negative_flags &&
                    data_inputs[lane].scalar_type ==
                        TQEX_GROUPED_AGGREGATE_SCALAR_INT64 &&
                    negative_by_lane.data_ptr<bool>()[row];
                for (const auto spec_index :
                     data_inputs[lane].matching_specs) {
                    auto &spec_state = state->specs[spec_index];
                    if (spec_state.spec.kind !=
                            TQEX_GROUPED_AGGREGATE_KIND_SUM &&
                        spec_state.spec.kind !=
                            TQEX_GROUPED_AGGREGATE_KIND_AVG) {
                        continue;
                    }
                    for (size_t limb = 0;
                         limb < spec_state.int128_limbs.size(); ++limb) {
                        spec_state.int128_limbs[limb] =
                            candidate_limbs[limb].select(0, row);
                    }
                    if (spec_state.spec.kind ==
                            TQEX_GROUPED_AGGREGATE_KIND_AVG &&
                        saw_negative) {
                        spec_state.saw_negative_value = true;
                    }
                }
            }
        }

        if (!floating_lanes.empty()) {
            auto values = at::stack(floating_values, 0);
            auto masks = at::stack(floating_masks, 0);
            auto batch_values = ScatterDoubleLanes(
                values, masks, scatter_groups, scatter_group_count);
            batch_values = ReduceVirtualLanes(
                batch_values, state->active_group_count,
                state->group_count, virtual_factor);
            std::vector<at::Tensor> current;
            current.reserve(floating_lanes.size());
            for (const auto lane : floating_lanes) {
                current.push_back(
                    FirstSumState(state, data_inputs[lane]).double_value);
            }
            auto candidates = at::stack(current, 0) + batch_values;
            for (size_t row = 0; row < floating_lanes.size(); ++row) {
                const auto lane = floating_lanes[row];
                for (const auto spec_index :
                     data_inputs[lane].matching_specs) {
                    auto &spec_state = state->specs[spec_index];
                    if (spec_state.spec.kind ==
                            TQEX_GROUPED_AGGREGATE_KIND_SUM ||
                        spec_state.spec.kind ==
                            TQEX_GROUPED_AGGREGATE_KIND_AVG) {
                        spec_state.double_value = candidates.select(0, row);
                    }
                }
            }
        }
    }
}

struct Int128PackedValue {
    uint64_t lower = 0;
    int64_t upper = 0;
};

Int128PackedValue PackInt128Values(int64_t limb0, int64_t limb1, int64_t limb2,
                                   int64_t limb3) {
    for (const auto limb : {limb0, limb1, limb2}) {
        if (limb < 0 || limb > static_cast<int64_t>(kInt128Mask32)) {
            throw std::overflow_error("grouped integer SUM produced a non-canonical limb");
        }
    }
    if (limb3 < kInt128SignedTopMin || limb3 > kInt128SignedTopMax) {
        throw std::overflow_error("grouped integer SUM produced a non-canonical signed top limb");
    }

    const auto part0 = static_cast<uint64_t>(limb0);
    const auto part1 = static_cast<uint64_t>(limb1);
    const auto part2 = static_cast<uint64_t>(limb2);
    const auto part3 = static_cast<uint64_t>(limb3) & kInt128Mask32;
    const auto upper_bits = part2 | (part3 << 32U);
    int64_t upper = 0;
    static_assert(sizeof(upper) == sizeof(upper_bits), "signed packing requires 64-bit limbs");
    std::memcpy(&upper, &upper_bits, sizeof(upper));
    return {part0 | (part1 << 32U), upper};
}

long double Int128ToLongDouble(const Int128PackedValue &value) {
    return static_cast<long double>(value.upper) * kInt128BaseAsLongDouble +
           static_cast<long double>(value.lower);
}

void FillResultsFromSpecSelection(
    const GroupedAggregateSpecState &spec_state, int64_t spec_index,
    const at::Tensor &group_ids, const int64_t *host_group_ids,
    const at::Tensor *distinct_counts,
    tqex_grouped_aggregate_result *results) {
    const auto group_count = group_ids.numel();
    if (group_count == 0) {
        return;
    }
    auto result_at = [&](int64_t output_index) -> tqex_grouped_aggregate_result & {
        auto &result = results[static_cast<size_t>(spec_index * group_count + output_index)];
        ResetResult(&result);
        result.spec_index = static_cast<int32_t>(spec_index);
        result.group_index = host_group_ids ? host_group_ids[output_index] : output_index;
        return result;
    };
    auto cpu_selected = [&](const at::Tensor &tensor) {
        return tensor.index_select(0, group_ids).to(at::kCPU).contiguous();
    };

    const auto &spec = spec_state.spec;
    switch (spec.kind) {
    case TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR:
    case TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE: {
        auto counts = cpu_selected(spec_state.count);
        const auto *count_ptr = counts.data_ptr<int64_t>();
        for (int64_t group_index = 0; group_index < group_count; ++group_index) {
            auto &result = result_at(group_index);
            result.value_kind = TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64;
            result.int64_value = count_ptr[group_index];
        }
        break;
    }
    case TQEX_GROUPED_AGGREGATE_KIND_SUM:
    case TQEX_GROUPED_AGGREGATE_KIND_AVG: {
        auto counts = cpu_selected(spec_state.count);
        const auto *count_ptr = counts.data_ptr<int64_t>();
        if (IsIntegerScalarType(spec.scalar_type)) {
            std::array<at::Tensor, 4> limbs;
            std::array<const int64_t *, 4> limb_ptrs;
            for (size_t limb = 0; limb < limbs.size(); ++limb) {
                limbs[limb] = cpu_selected(spec_state.int128_limbs[limb]);
                limb_ptrs[limb] = limbs[limb].data_ptr<int64_t>();
            }
            for (int64_t group_index = 0; group_index < group_count; ++group_index) {
                auto &result = result_at(group_index);
                const auto count = count_ptr[group_index];
                result.value_kind = spec.kind == TQEX_GROUPED_AGGREGATE_KIND_SUM
                                        ? TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT128
                                        : TQEX_GROUPED_AGGREGATE_VALUE_KIND_FLOAT64;
                if (count == 0) {
                    result.is_null = 1;
                    continue;
                }
                const auto packed = PackInt128Values(
                    limb_ptrs[0][group_index], limb_ptrs[1][group_index],
                    limb_ptrs[2][group_index], limb_ptrs[3][group_index]);
                if (spec.kind == TQEX_GROUPED_AGGREGATE_KIND_SUM) {
                    result.int128_lower = packed.lower;
                    result.int128_upper = packed.upper;
                } else {
                    result.double_value = static_cast<double>(
                        Int128ToLongDouble(packed) / static_cast<long double>(count));
                }
            }
        } else {
            auto values = cpu_selected(spec_state.double_value);
            const auto *value_ptr = values.data_ptr<double>();
            for (int64_t group_index = 0; group_index < group_count; ++group_index) {
                auto &result = result_at(group_index);
                const auto count = count_ptr[group_index];
                result.value_kind = TQEX_GROUPED_AGGREGATE_VALUE_KIND_FLOAT64;
                if (count == 0) {
                    result.is_null = 1;
                    continue;
                }
                result.double_value = spec.kind == TQEX_GROUPED_AGGREGATE_KIND_AVG
                                          ? value_ptr[group_index] / static_cast<double>(count)
                                          : value_ptr[group_index];
            }
        }
        break;
    }
    case TQEX_GROUPED_AGGREGATE_KIND_MIN:
    case TQEX_GROUPED_AGGREGATE_KIND_MAX: {
        auto has_values = cpu_selected(spec_state.has_value).to(at::kByte).contiguous();
        const auto *has_value_ptr = has_values.data_ptr<uint8_t>();
        if (IsIntegerScalarType(spec.scalar_type)) {
            auto values = cpu_selected(spec_state.int64_value);
            const auto *value_ptr = values.data_ptr<int64_t>();
            for (int64_t group_index = 0; group_index < group_count; ++group_index) {
                auto &result = result_at(group_index);
                result.value_kind = TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64;
                result.is_null = has_value_ptr[group_index] ? 0 : 1;
                if (!result.is_null) {
                    result.int64_value = value_ptr[group_index];
                }
            }
        } else {
            auto values = cpu_selected(spec_state.double_value);
            const auto *value_ptr = values.data_ptr<double>();
            for (int64_t group_index = 0; group_index < group_count; ++group_index) {
                auto &result = result_at(group_index);
                result.value_kind = TQEX_GROUPED_AGGREGATE_VALUE_KIND_FLOAT64;
                result.is_null = has_value_ptr[group_index] ? 0 : 1;
                if (!result.is_null) {
                    result.double_value = value_ptr[group_index];
                }
            }
        }
        break;
    }
    case TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT: {
        if (!distinct_counts) {
            throw std::invalid_argument(
                "distinct counts must be precomputed for COUNT_DISTINCT");
        }
        auto counts = cpu_selected(*distinct_counts);
        const auto *count_ptr = counts.data_ptr<int64_t>();
        for (int64_t group_index = 0; group_index < group_count; ++group_index) {
            auto &result = result_at(group_index);
            result.value_kind = TQEX_GROUPED_AGGREGATE_VALUE_KIND_INT64;
            result.int64_value = count_ptr[group_index];
        }
        break;
    }
    default:
        throw std::invalid_argument("unsupported grouped aggregate kind");
    }
}

bool IsTopNCountKind(int32_t kind) {
    return kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
           kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE ||
           kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT;
}

at::Tensor SelectResidentTopNGroupIds(tqex_grouped_aggregate_state *state,
                                      const tqex_grouped_topn_spec &topn) {
    if (topn.aggregate_index < 0 ||
        static_cast<size_t>(topn.aggregate_index) >= state->specs.size()) {
        throw std::out_of_range("Top-N aggregate_index is out of range");
    }
    if ((topn.descending != 0 && topn.descending != 1) ||
        (topn.nulls_first != 0 && topn.nulls_first != 1)) {
        throw std::invalid_argument("Top-N direction and null ordering must be boolean flags");
    }
    if (topn.active_group_count < 0 ||
        topn.active_group_count > state->active_group_count) {
        throw std::out_of_range("Top-N active_group_count is outside the logical active group range");
    }
    if (topn.limit < 0 || topn.offset < 0) {
        throw std::invalid_argument("Top-N limit and offset must be non-negative");
    }
    if (topn.offset > topn.active_group_count) {
        throw std::out_of_range("Top-N offset is past the active group prefix");
    }
    if (topn.limit > std::numeric_limits<int64_t>::max() - topn.offset) {
        throw std::overflow_error("Top-N limit plus offset exceeds signed 64-bit range");
    }

    auto &spec_state = state->specs[static_cast<size_t>(topn.aggregate_index)];
    if (!IsTopNCountKind(spec_state.spec.kind)) {
        throw std::invalid_argument(
            "resident Top-N currently supports COUNT_STAR, COUNT_VALUE, and COUNT_DISTINCT");
    }
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (topn.active_group_count == 0 || topn.limit == 0) {
        return at::empty({0}, long_options);
    }
    at::Tensor values;
    if (spec_state.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT) {
        values = ResidentDistinctCounts(spec_state, state->group_count,
                                        state->device)
                     .narrow(0, 0, topn.active_group_count);
    } else {
        values = spec_state.count.narrow(0, 0, topn.active_group_count);
    }
    const auto selected_count = std::min(topn.limit, topn.active_group_count - topn.offset);
#if defined(TQEX_ROCM_STRING_KERNELS)
    const auto keep = topn.offset + selected_count;
    if (values.is_cuda() && values.is_contiguous() && topn.active_group_count >= kCountTopNBlock &&
        topn.active_group_count <= std::numeric_limits<int32_t>::max() && keep <= kCountTopNMaxWindow) {
        const c10::hip::HIPGuard guard(values.get_device());
        const auto stream = c10::hip::getCurrentHIPStream(values.get_device()).stream();
        at::Tensor ids;
        auto length = topn.active_group_count;
        while (true) {
            const auto blocks = (length + kCountTopNBlock - 1) / kCountTopNBlock;
            auto next = at::empty({blocks * keep}, long_options);
            if (const auto *error = TqexRocmCountTopNPass(values.const_data_ptr<int64_t>(),
                    ids.defined() ? ids.const_data_ptr<int64_t>() : nullptr, length, static_cast<int>(blocks),
                    static_cast<int>(keep), topn.descending != 0, next.data_ptr<int64_t>(), stream)) {
                throw std::runtime_error(std::string("ROCm count Top-N: ") + error);
            }
            if (blocks == 1) {
                return next.narrow(0, topn.offset, selected_count);
            }
            ids = std::move(next);
            length = ids.numel();
        }
    }
#endif
    // argsort already returns the original dense group ids.  Keeping a second
    // arange(G) plus index_select(G) needlessly triples the resident INT64
    // index footprint for high-cardinality groupings.
    auto ordered_group_ids =
        at::argsort(values, true, -1, topn.descending != 0);
    return ordered_group_ids.narrow(0, topn.offset, selected_count).contiguous();
}

at::Tensor SelectResidentFilteredTopNGroupIds(
    tqex_grouped_aggregate_state *state,
    const tqex_grouped_filtered_topn_spec &topn) {
    if (topn.having_count_aggregate_index < 0 ||
        static_cast<size_t>(topn.having_count_aggregate_index) >=
            state->specs.size() ||
        topn.order_avg_aggregate_index < 0 ||
        static_cast<size_t>(topn.order_avg_aggregate_index) >=
            state->specs.size()) {
        throw std::out_of_range(
            "filtered Top-N aggregate index is out of range");
    }
    if ((topn.descending != 0 && topn.descending != 1) ||
        (topn.nulls_first != 0 && topn.nulls_first != 1)) {
        throw std::invalid_argument(
            "filtered Top-N direction and null ordering must be boolean flags");
    }
    if (topn.active_group_count < 0 ||
        topn.active_group_count > state->active_group_count) {
        throw std::out_of_range(
            "filtered Top-N active_group_count is outside the logical active group range");
    }
    if (topn.limit < 0 || topn.offset < 0) {
        throw std::invalid_argument(
            "filtered Top-N limit and offset must be non-negative");
    }
    if (topn.limit > std::numeric_limits<int64_t>::max() - topn.offset) {
        throw std::overflow_error(
            "filtered Top-N limit plus offset exceeds signed 64-bit range");
    }

    auto &having_state =
        state->specs[static_cast<size_t>(topn.having_count_aggregate_index)];
    auto &order_state =
        state->specs[static_cast<size_t>(topn.order_avg_aggregate_index)];
    if (having_state.spec.kind != TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR) {
        throw std::invalid_argument(
            "filtered Top-N HAVING aggregate must be COUNT_STAR");
    }
    if (order_state.spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG ||
        order_state.spec.scalar_type != TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
        throw std::invalid_argument(
            "filtered Top-N ORDER BY aggregate must be AVG(INT64)");
    }
    if (order_state.saw_negative_value) {
        throw std::invalid_argument(
            "filtered Top-N AVG ordering requires nonnegative INT64 inputs");
    }
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (topn.active_group_count == 0 || topn.limit == 0) {
        return at::empty({0}, long_options);
    }

    auto having_counts = having_state.count.narrow(
        0, 0, topn.active_group_count);
    auto qualifying_ids = having_counts
                              .gt(topn.having_count_greater_than)
                              .nonzero()
                              .reshape({-1})
                              .to(at::kLong);
    if (qualifying_ids.numel() == 0 || topn.offset >= qualifying_ids.numel()) {
        return at::empty({0}, long_options);
    }

    auto avg_counts = order_state.count.index_select(0, qualifying_ids);
    auto avg_valid = avg_counts.gt(0);
    auto limb0 = order_state.int128_limbs[0].index_select(0, qualifying_ids);
    auto limb1 = order_state.int128_limbs[1].index_select(0, qualifying_ids);
    auto limb2 = order_state.int128_limbs[2].index_select(0, qualifying_ids);
    auto limb3 = order_state.int128_limbs[3].index_select(0, qualifying_ids);
    constexpr int64_t kMaxExactDoubleHighLimb = 1LL << 21;
    auto exceeds_exact_double = limb2.ne(0).logical_or(limb3.ne(0))
                                    .logical_or(limb1.gt(kMaxExactDoubleHighLimb))
                                    .logical_or(
                                        limb1.eq(kMaxExactDoubleHighLimb)
                                            .logical_and(limb0.ne(0)));
    if (exceeds_exact_double.logical_and(avg_valid).any().item<bool>()) {
        throw std::overflow_error(
            "filtered Top-N AVG sum exceeds the exact 2^53 ordering guard");
    }

    auto valid_positions = avg_valid.nonzero().reshape({-1}).to(at::kLong);
    auto null_positions = avg_valid.logical_not().nonzero().reshape({-1}).to(at::kLong);
    at::Tensor ordered_valid_ids;
    if (valid_positions.numel() > 0) {
        auto valid_ids = qualifying_ids.index_select(0, valid_positions);
        auto valid_limb0 = limb0.index_select(0, valid_positions).to(at::kDouble);
        auto valid_limb1 = limb1.index_select(0, valid_positions).to(at::kDouble);
        auto valid_counts = avg_counts.index_select(0, valid_positions).to(at::kDouble);
        auto averages =
            (valid_limb0 + valid_limb1 * static_cast<double>(kInt128Base)) /
            valid_counts;
        auto order = at::argsort(averages, true, -1, topn.descending != 0);
        ordered_valid_ids = valid_ids.index_select(0, order);
    } else {
        ordered_valid_ids = at::empty({0}, long_options);
    }
    auto null_ids = null_positions.numel() == 0
                        ? at::empty({0}, long_options)
                        : qualifying_ids.index_select(0, null_positions);
    auto ordered = topn.nulls_first != 0
                       ? at::cat({null_ids, ordered_valid_ids}, 0)
                       : at::cat({ordered_valid_ids, null_ids}, 0);
    if (topn.offset >= ordered.numel()) {
        return at::empty({0}, long_options);
    }
    const auto selected_count =
        std::min(topn.limit, ordered.numel() - topn.offset);
    return ordered.narrow(0, topn.offset, selected_count).contiguous();
}

// INT128 radix passes retain the caller's original valid-id tensor while a
// later pass owns the current sorted ids, selected limb values, argsort ids,
// and the next sorted ids. Together with the full ordering and NULL partition,
// the logical peak is 56 bytes/group; reserve 64 for a checked safety margin.
constexpr int64_t kOrderedTopNWorkspaceBytesPerActiveGroup = 64;

bool IsOrderedTopNCountKind(int32_t kind) {
    return kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
           kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE;
}

void ValidateOrderedTopNKey(const tqex_grouped_aggregate_state *state,
                            const tqex_grouped_order_key_spec &key) {
    if (key.aggregate_index < 0 ||
        static_cast<size_t>(key.aggregate_index) >= state->specs.size()) {
        throw std::out_of_range(
            "ordered Top-N aggregate_index is out of range");
    }
    if ((key.descending != 0 && key.descending != 1) ||
        (key.nulls_first != 0 && key.nulls_first != 1)) {
        throw std::invalid_argument(
            "ordered Top-N direction and null ordering must be boolean flags");
    }

    const auto &aggregate =
        state->specs[static_cast<size_t>(key.aggregate_index)].spec;
    if (IsOrderedTopNCountKind(aggregate.kind)) {
        return;
    }
    if (aggregate.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT) {
        throw std::invalid_argument(
            "ordered Top-N does not support COUNT_DISTINCT because generic ordering must not materialize its lazy cache");
    }
    if (aggregate.kind == TQEX_GROUPED_AGGREGATE_KIND_AVG) {
        throw std::invalid_argument(
            "ordered Top-N does not support AVG until exact rational ordering is available");
    }
    if ((aggregate.kind == TQEX_GROUPED_AGGREGATE_KIND_SUM ||
         aggregate.kind == TQEX_GROUPED_AGGREGATE_KIND_MIN ||
         aggregate.kind == TQEX_GROUPED_AGGREGATE_KIND_MAX) &&
        IsIntegerScalarType(aggregate.scalar_type)) {
        return;
    }
    throw std::invalid_argument(
        "ordered Top-N supports COUNT_STAR, COUNT_VALUE, integer SUM, and integer MIN/MAX");
}

int64_t ValidateAndEstimateOrderedTopNWorkspace(
    const tqex_grouped_aggregate_state *state,
    const tqex_grouped_order_key_spec *keys, int64_t key_count,
    int64_t active_group_count, int64_t limit, int64_t offset) {
    if (!state) {
        throw std::invalid_argument("ordered Top-N state must not be null");
    }
    if (key_count <= 0) {
        throw std::invalid_argument(
            "ordered Top-N requires at least one order key");
    }
    if (!keys) {
        throw std::invalid_argument(
            "ordered Top-N keys must not be null when key_count is positive");
    }
    if (active_group_count < 0 ||
        active_group_count > state->active_group_count) {
        throw std::out_of_range(
            "ordered Top-N active_group_count is outside the logical active group range");
    }
    if (limit < 0 || offset < 0) {
        throw std::invalid_argument(
            "ordered Top-N limit and offset must be non-negative");
    }
    if (offset > active_group_count) {
        throw std::out_of_range(
            "ordered Top-N offset is past the active group prefix");
    }
    if (limit > std::numeric_limits<int64_t>::max() - offset) {
        throw std::overflow_error(
            "ordered Top-N limit plus offset exceeds signed 64-bit range");
    }
    for (int64_t index = 0; index < key_count; ++index) {
        ValidateOrderedTopNKey(state, keys[index]);
    }
    if (active_group_count == 0 || limit == 0 ||
        offset == active_group_count) {
        return 0;
    }
    if (active_group_count >
        std::numeric_limits<int64_t>::max() /
            kOrderedTopNWorkspaceBytesPerActiveGroup) {
        throw std::overflow_error(
            "ordered Top-N workspace estimate exceeds signed 64-bit range");
    }
    // This is the peak conservative live logical payload of the resident ids,
    // selected key/validity tensors, stable-sort outputs, and the sort value
    // payload. Aggregate state and allocator/cache metadata are owned/budgeted
    // separately by the caller.
    return active_group_count * kOrderedTopNWorkspaceBytesPerActiveGroup;
}

at::Tensor StableSortOrderedIdsByScalar(const at::Tensor &ordered_ids,
                                        const at::Tensor &resident_values,
                                        bool descending) {
    auto values = resident_values.index_select(0, ordered_ids);
    auto order = at::argsort(values, true, -1, descending);
    return ordered_ids.index_select(0, order);
}

at::Tensor StableSortOrderedIdsByInt128(
    const at::Tensor &ordered_ids,
    const std::array<at::Tensor, 4> &resident_limbs,
    bool descending) {
    auto sorted_ids = ordered_ids;
    // Stable least-significant-to-most-significant radix passes produce an
    // exact signed INT128 lexicographic order. Limbs 0..2 are unsigned base-2^32
    // digits stored exactly in INT64; limb 3 is the signed top coefficient.
    for (size_t limb = 0; limb < resident_limbs.size(); ++limb) {
        auto values = resident_limbs[limb].index_select(0, sorted_ids);
        auto order = at::argsort(values, true, -1, descending);
        sorted_ids = sorted_ids.index_select(0, order);
    }
    return sorted_ids;
}

at::Tensor StableSortValidOrderedIds(
    tqex_grouped_aggregate_state *state,
    const tqex_grouped_order_key_spec &key,
    const at::Tensor &valid_ids) {
    auto &aggregate = state->specs[static_cast<size_t>(key.aggregate_index)];
    const bool descending = key.descending != 0;
    if (aggregate.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR ||
        aggregate.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_VALUE) {
        return StableSortOrderedIdsByScalar(
            valid_ids, aggregate.count, descending);
    }
    if (aggregate.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_SUM) {
        return StableSortOrderedIdsByInt128(
            valid_ids, aggregate.int128_limbs, descending);
    }
    return StableSortOrderedIdsByScalar(
        valid_ids, aggregate.int64_value, descending);
}

at::Tensor OrderedTopNValidity(
    const GroupedAggregateSpecState &aggregate,
    const at::Tensor &ordered_ids) {
    if (aggregate.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_SUM) {
        return aggregate.count.index_select(0, ordered_ids).gt(0);
    }
    return aggregate.has_value.index_select(0, ordered_ids).to(at::kBool);
}

at::Tensor SelectResidentOrderedTopNGroupIds(
    tqex_grouped_aggregate_state *state,
    const tqex_grouped_order_key_spec *keys, int64_t key_count,
    int64_t active_group_count, int64_t limit, int64_t offset) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (active_group_count == 0 || limit == 0 ||
        offset == active_group_count) {
        return at::empty({0}, long_options);
    }
    auto ordered_ids = at::arange(active_group_count, long_options);
    for (int64_t key_index = key_count; key_index-- > 0;) {
        const auto &key = keys[key_index];
        auto &aggregate =
            state->specs[static_cast<size_t>(key.aggregate_index)];
        if (IsOrderedTopNCountKind(aggregate.spec.kind)) {
            ordered_ids = StableSortValidOrderedIds(
                state, key, ordered_ids);
            continue;
        }

        auto valid_mask = OrderedTopNValidity(aggregate, ordered_ids);
        auto valid_ids = ordered_ids.masked_select(valid_mask);
        auto null_ids = ordered_ids.masked_select(valid_mask.logical_not());
        valid_mask = at::Tensor();
        valid_ids = StableSortValidOrderedIds(state, key, valid_ids);
        ordered_ids = key.nulls_first != 0
                          ? at::cat({null_ids, valid_ids}, 0)
                          : at::cat({valid_ids, null_ids}, 0);
    }
    const auto selected_count =
        std::min(limit, active_group_count - offset);
    return ordered_ids.narrow(0, offset, selected_count).contiguous();
}

at::Tensor ValidateSelectedGroupIds(tqex_grouped_aggregate_state *state,
                                    const int64_t *group_ids,
                                    int64_t group_id_count) {
    if (group_id_count < 0) {
        throw std::invalid_argument("selected group_id_count must be non-negative");
    }
    if (group_id_count > 0 && !group_ids) {
        throw std::invalid_argument(
            "selected group_ids must not be null when group_id_count is positive");
    }
    if (ValidateShortHostGroupIds(group_ids, group_id_count, state->active_group_count,
            "selected group id is outside the logical active group range")) {
        return LoadTensorFromBlob(group_ids, group_id_count, at::kLong, state->device);
    }
    auto selected = LoadTensorFromBlob(
        group_ids, group_id_count, at::kLong, state->device).to(at::kLong);
    const auto min_group = selected.min().item<int64_t>();
    const auto max_group = selected.max().item<int64_t>();
    if (min_group < 0 || max_group >= state->active_group_count) {
        throw std::out_of_range("selected group id is outside the logical active group range");
    }
    if (std::get<0>(at::_unique2(selected, true, false, false)).numel() !=
        group_id_count) {
        throw std::invalid_argument("selected group ids must not contain duplicates");
    }
    return selected;
}

void AppendGroupedGatherColumn(tqex_batch_state *batch, int32_t scalar_type,
                               at::Tensor values, at::Tensor validity,
                               int32_t *output_slot,
                               const at::Device &device) {
    if (!output_slot) {
        throw std::invalid_argument(
            "grouped gather output slot must not be null");
    }
    if (batch->columns.size() >=
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error(
            "grouped gather batch column count exceeds int32 range");
    }
    const auto expected = scalar_type == TQEX_BATCH_SCALAR_BOOL
                              ? at::kBool
                              : ToAtenScalarType(scalar_type);
    if (!values.defined() || values.device() != device ||
        values.scalar_type() != expected ||
        values.numel() != batch->row_count || !validity.defined() ||
        validity.device() != device || validity.scalar_type() != at::kBool ||
        validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "grouped gather result has an invalid resident layout");
    }
    TqexBatchColumn output;
    output.scalar_type = scalar_type;
    output.values = std::move(values);
    output.validity = std::move(validity);
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(output));
}

std::pair<at::Tensor, at::Tensor> GatherInt64Aggregate(
    const tqex_grouped_aggregate_state *state,
    const GroupedAggregateSpecState &aggregate,
    const TqexBatchColumn &group_column, const at::Tensor &selection,
    int64_t row_count) {
    auto group_ids = group_column.values.to(at::kLong);
    auto group_validity = group_column.validity.defined()
                              ? group_column.validity.to(at::kBool)
                              : at::ones({row_count}, selection.options());
    auto valid_group = selection.logical_and(group_validity)
                           .logical_and(group_ids.ge(0))
                           .logical_and(group_ids.lt(state->active_group_count));
    const bool integer_extrema =
        aggregate.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_MIN ||
        aggregate.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_MAX;
    const auto output_type = integer_extrema ? at::kLong : at::kDouble;
    auto output = at::zeros(
        {row_count},
        at::TensorOptions().dtype(output_type).device(state->device));
    if (state->active_group_count == 0) {
        return {std::move(output), std::move(valid_group)};
    }

    auto safe_ids = group_ids.clamp(0, state->active_group_count - 1);
    if (integer_extrema) {
        auto has_value = aggregate.has_value.index_select(0, safe_ids);
        auto validity = valid_group.logical_and(has_value);
        auto values = aggregate.int64_value.index_select(0, safe_ids);
        output = at::where(validity, values, output);
        return {std::move(output), std::move(validity)};
    }

    auto counts = aggregate.count.index_select(0, safe_ids);
    auto validity = valid_group.logical_and(counts.gt(0));
    auto limb0 = aggregate.int128_limbs[0].index_select(0, safe_ids);
    auto limb1 = aggregate.int128_limbs[1].index_select(0, safe_ids);
    auto limb2 = aggregate.int128_limbs[2].index_select(0, safe_ids);
    auto limb3 = aggregate.int128_limbs[3].index_select(0, safe_ids);
    constexpr int64_t kUnsignedLimbMax = (1LL << 32) - 1;
    constexpr int64_t kSignedHighLimit = 1LL << 21;
    auto signed_high = at::where(limb1.ge(1LL << 31),
                                 limb1 - (1LL << 32), limb1);
    auto negative = signed_high.lt(0);
    auto canonical =
        negative.logical_and(limb2.eq(kUnsignedLimbMax))
            .logical_and(limb3.eq(-1))
            .logical_or(negative.logical_not().logical_and(limb2.eq(0))
                            .logical_and(limb3.eq(0)));
    auto within_exact =
        negative.logical_and(signed_high.ge(-kSignedHighLimit))
            .logical_or(negative.logical_not()
                            .logical_and(signed_high.lt(kSignedHighLimit)
                                            .logical_or(
                                                signed_high.eq(kSignedHighLimit)
                                                    .logical_and(limb0.eq(0)))));
    auto exact = canonical.logical_and(within_exact)
                     .logical_and(counts.le(1LL << 53));
    if (validity.logical_and(exact.logical_not()).any().item<bool>()) {
        throw std::overflow_error(
            "grouped AVG resident gather exceeds the exact signed 2^53 guard");
    }
    auto sums = signed_high.to(at::kDouble) *
                    static_cast<double>(kInt128Base) +
                limb0.to(at::kDouble);
    auto averages = sums / counts.clamp_min(1).to(at::kDouble);
    output = at::where(validity, averages, output);
    return {std::move(output), std::move(validity)};
}

std::pair<at::Tensor, at::Tensor> GatherIntegerSumGreaterThan(
    const tqex_grouped_aggregate_state *state,
    const GroupedAggregateSpecState &aggregate,
    const TqexBatchColumn &group_column, const at::Tensor &selection,
    int64_t row_count, uint64_t constant_lower, int64_t constant_upper) {
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    auto group_ids = group_column.values.to(at::kLong);
    auto group_validity = group_column.validity.defined()
                              ? group_column.validity.to(at::kBool)
                              : at::ones({row_count}, bool_options);
    auto valid_group = selection.logical_and(group_validity)
                           .logical_and(group_ids.ge(0))
                           .logical_and(group_ids.lt(state->active_group_count));
    auto output = at::zeros({row_count}, bool_options);
    if (state->active_group_count == 0) {
        return {std::move(output), std::move(valid_group)};
    }

    auto safe_ids = group_ids.clamp(0, state->active_group_count - 1);
    auto counts = aggregate.count.index_select(0, safe_ids);
    auto validity = valid_group.logical_and(counts.gt(0));
    auto limb0 = aggregate.int128_limbs[0].index_select(0, safe_ids);
    auto limb1 = aggregate.int128_limbs[1].index_select(0, safe_ids);
    auto limb2 = aggregate.int128_limbs[2].index_select(0, safe_ids);
    auto limb3 = aggregate.int128_limbs[3].index_select(0, safe_ids);

    const auto constant_limb0 =
        static_cast<int64_t>(constant_lower & kInt128Mask32);
    const auto constant_limb1 =
        static_cast<int64_t>((constant_lower >> 32U) & kInt128Mask32);
    uint64_t constant_upper_bits = 0;
    static_assert(sizeof(constant_upper_bits) == sizeof(constant_upper),
                  "INT128 comparison requires 64-bit words");
    std::memcpy(&constant_upper_bits, &constant_upper,
                sizeof(constant_upper_bits));
    const auto constant_limb2 =
        static_cast<int64_t>(constant_upper_bits & kInt128Mask32);
    const auto constant_limb3_bits =
        static_cast<uint32_t>(constant_upper_bits >> 32U);
    int32_t constant_limb3_signed = 0;
    std::memcpy(&constant_limb3_signed, &constant_limb3_bits,
                sizeof(constant_limb3_signed));
    const auto constant_limb3 =
        static_cast<int64_t>(constant_limb3_signed);

    auto equal = limb3.eq(constant_limb3);
    auto greater = limb3.gt(constant_limb3);
    greater = greater.logical_or(
        equal.logical_and(limb2.gt(constant_limb2)));
    equal = equal.logical_and(limb2.eq(constant_limb2));
    greater = greater.logical_or(
        equal.logical_and(limb1.gt(constant_limb1)));
    equal = equal.logical_and(limb1.eq(constant_limb1));
    greater = greater.logical_or(
        equal.logical_and(limb0.gt(constant_limb0)));
    output = validity.logical_and(greater);
    return {std::move(output), std::move(validity)};
}

std::vector<at::Tensor> MagnitudeBase16FromSignedLimbs32(
    const std::vector<at::Tensor> &signed_limbs,
    const at::Tensor &negative) {
    constexpr int64_t kBase16 = 1LL << 16;
    constexpr int64_t kMask32 = (1LL << 32) - 1;
    std::vector<at::Tensor> raw;
    raw.reserve(signed_limbs.size());
    for (const auto &limb : signed_limbs) {
        raw.push_back(at::remainder(limb, at::Scalar(kInt128Base)));
    }
    auto carry = at::ones_like(raw[0]);
    std::vector<at::Tensor> magnitude32;
    magnitude32.reserve(raw.size());
    for (const auto &limb : raw) {
        auto negated = (kMask32 - limb) + carry;
        carry = at::floor_divide(negated, at::Scalar(kInt128Base));
        negated = at::remainder(negated, at::Scalar(kInt128Base));
        magnitude32.push_back(at::where(negative, negated, limb));
    }
    std::vector<at::Tensor> digits;
    digits.reserve(magnitude32.size() * 2);
    for (const auto &limb : magnitude32) {
        digits.push_back(at::remainder(limb, at::Scalar(kBase16)));
        digits.push_back(at::floor_divide(limb, at::Scalar(kBase16)));
    }
    return digits;
}

std::vector<at::Tensor> MultiplyMagnitudeBase16(
    const std::vector<at::Tensor> &digits, uint64_t multiplier,
    int64_t output_digit_count) {
    constexpr int64_t kBase16 = 1LL << 16;
    std::array<int64_t, 4> multiplier_digits {};
    for (size_t index = 0; index < multiplier_digits.size(); ++index) {
        multiplier_digits[index] =
            static_cast<int64_t>((multiplier >> (index * 16U)) & 0xFFFFU);
    }
    std::vector<at::Tensor> result;
    result.reserve(static_cast<size_t>(output_digit_count));
    for (int64_t index = 0; index < output_digit_count; ++index) {
        result.push_back(at::zeros_like(digits[0]));
    }
    for (size_t left = 0; left < digits.size(); ++left) {
        for (size_t right = 0; right < multiplier_digits.size(); ++right) {
            const auto target = left + right;
            if (target >= result.size() || multiplier_digits[right] == 0) {
                continue;
            }
            result[target] = result[target] +
                             digits[left] * multiplier_digits[right];
        }
    }
    for (size_t index = 0; index + 1 < result.size(); ++index) {
        auto carry = at::floor_divide(result[index], at::Scalar(kBase16));
        result[index] = at::remainder(result[index], at::Scalar(kBase16));
        result[index + 1] = result[index + 1] + carry;
    }
    return result;
}

at::Tensor MagnitudeGreaterBase16(
    const std::vector<at::Tensor> &left,
    const std::vector<at::Tensor> &right) {
    if (left.size() != right.size() || left.empty()) {
        throw std::invalid_argument(
            "scaled SUM comparison digit widths differ");
    }
    auto equal = at::ones_like(left[0], left[0].options().dtype(at::kBool));
    auto greater = at::zeros_like(equal);
    for (size_t reverse = left.size(); reverse > 0; --reverse) {
        const auto index = reverse - 1;
        greater = greater.logical_or(
            equal.logical_and(left[index].gt(right[index])));
        equal = equal.logical_and(left[index].eq(right[index]));
    }
    return greater;
}

std::pair<at::Tensor, at::Tensor> GatherProbeScaledGreaterThanSum(
    const tqex_grouped_aggregate_state *state,
    const GroupedAggregateSpecState &aggregate,
    const TqexBatchColumn &group_column,
    const TqexBatchColumn &probe_column, const at::Tensor &selection,
    int64_t row_count, uint64_t probe_multiplier,
    uint64_t sum_multiplier) {
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    auto group_ids = group_column.values.to(at::kLong);
    auto group_validity = group_column.validity.defined()
                              ? group_column.validity.to(at::kBool)
                              : at::ones({row_count}, bool_options);
    auto probe_validity = probe_column.validity.defined()
                              ? probe_column.validity.to(at::kBool)
                              : at::ones({row_count}, bool_options);
    auto valid_group = selection.logical_and(group_validity)
                           .logical_and(probe_validity)
                           .logical_and(group_ids.ge(0))
                           .logical_and(group_ids.lt(state->active_group_count));
    auto output = at::zeros({row_count}, bool_options);
    if (state->active_group_count == 0) {
        return {std::move(output), std::move(valid_group)};
    }
    auto safe_ids = group_ids.clamp(0, state->active_group_count - 1);
    auto counts = aggregate.count.index_select(0, safe_ids);
    auto validity = valid_group.logical_and(counts.gt(0));

    std::vector<at::Tensor> sum_limbs;
    sum_limbs.reserve(4);
    for (const auto &limb : aggregate.int128_limbs) {
        sum_limbs.push_back(limb.index_select(0, safe_ids));
    }
    auto sum_negative = sum_limbs[3].lt(0);
    auto sum_magnitude = MagnitudeBase16FromSignedLimbs32(
        sum_limbs, sum_negative);

    auto probe_values = probe_column.values.to(at::kLong);
    auto probe_negative = probe_values.lt(0);
    auto probe_low = at::remainder(probe_values, at::Scalar(kInt128Base));
    auto probe_high = at::floor_divide(probe_values,
                                       at::Scalar(kInt128Base));
    auto probe_magnitude = MagnitudeBase16FromSignedLimbs32(
        {probe_low, probe_high}, probe_negative);

    constexpr int64_t kProductDigits = 13;
    auto probe_product = MultiplyMagnitudeBase16(
        probe_magnitude, probe_multiplier, kProductDigits);
    auto sum_product = MultiplyMagnitudeBase16(
        sum_magnitude, sum_multiplier, kProductDigits);
    auto probe_greater = MagnitudeGreaterBase16(probe_product, sum_product);
    auto sum_greater = MagnitudeGreaterBase16(sum_product, probe_product);
    auto different_sign = probe_negative.logical_xor(sum_negative);
    auto positive_over_negative = probe_negative.logical_not()
                                      .logical_and(sum_negative);
    auto same_positive = different_sign.logical_not()
                             .logical_and(probe_negative.logical_not())
                             .logical_and(probe_greater);
    auto same_negative = different_sign.logical_not()
                             .logical_and(probe_negative)
                             .logical_and(sum_greater);
    auto comparison = positive_over_negative.logical_or(same_positive)
                          .logical_or(same_negative);
    output = validity.logical_and(comparison);
    return {std::move(output), std::move(validity)};
}

std::unique_ptr<tqex_grouped_aggregate_state> MakeGroupedAggregateState(
    const tqex_grouped_aggregate_spec *specs, int64_t spec_count,
    int64_t initial_group_capacity, int64_t active_group_count,
    int64_t max_group_count, int32_t group_id_scalar_type,
    int32_t device_index) {
    if (spec_count < 0) {
        throw std::invalid_argument("spec_count must be non-negative");
    }
    if (initial_group_capacity < 0 || active_group_count < 0 ||
        max_group_count < 0) {
        throw std::invalid_argument(
            "group capacities and active count must be non-negative");
    }
    if (initial_group_capacity > max_group_count ||
        active_group_count > initial_group_capacity) {
        throw std::invalid_argument(
            "initial/active group counts must not exceed the configured maximum");
    }
    if (spec_count > 0 && !specs) {
        throw std::invalid_argument(
            "specs must not be null when spec_count is positive");
    }

    auto device = ResolveDevice(device_index);
    if (!device.is_cpu()) {
        auto probe = at::empty(
            {0}, at::TensorOptions().dtype(at::kByte).device(device));
        (void)probe;
    }
    (void)ToGroupIdScalarType(group_id_scalar_type);

    std::vector<GroupedAggregateSpecState> spec_states;
    spec_states.reserve(static_cast<size_t>(spec_count));
    std::unordered_map<int32_t, std::vector<size_t>> specs_by_input_index;
    std::unordered_map<int32_t, int32_t> input_scalar_types;
    for (int64_t index = 0; index < spec_count; ++index) {
        ValidateSpec(specs[index]);
        spec_states.push_back(
            MakeSpecState(specs[index], initial_group_capacity, device));
        specs_by_input_index[specs[index].input_index].push_back(
            static_cast<size_t>(index));
        if (SpecUsesData(specs[index].kind)) {
            const auto it = input_scalar_types.find(specs[index].input_index);
            if (it == input_scalar_types.end()) {
                input_scalar_types.emplace(specs[index].input_index,
                                           specs[index].scalar_type);
            } else if (it->second != specs[index].scalar_type) {
                throw std::invalid_argument(
                    "all specs sharing an input_index must agree on scalar_type");
            }
        }
    }
    return std::make_unique<tqex_grouped_aggregate_state>(
        device, initial_group_capacity, active_group_count, max_group_count,
        group_id_scalar_type, std::move(spec_states),
        std::move(specs_by_input_index));
}

const TqexBatchColumn &ValidateGroupedDistinctOnceColumn(
    const tqex_batch_state *batch, int32_t slot, const char *role) {
    if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
        throw std::out_of_range(
            std::string("grouped distinct ") + role + " slot is out of range");
    }
    const auto &column = batch->columns[static_cast<size_t>(slot)];
    if ((column.scalar_type != TQEX_BATCH_SCALAR_INT32 &&
         column.scalar_type != TQEX_BATCH_SCALAR_INT64) ||
        !column.values.defined() ||
        column.values.device() != batch->device ||
        column.values.scalar_type() != ToAtenScalarType(column.scalar_type) ||
        column.values.numel() != batch->row_count ||
        !column.validity.defined() ||
        column.validity.device() != batch->device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            std::string("grouped distinct ") + role +
            " must be a resident INT32/INT64 column");
    }
    return column;
}

std::unique_ptr<tqex_grouped_distinct_once_result>
CreateGroupedDistinctOnceResult(
    const tqex_batch_state *batch, int32_t group_key_slot,
    int32_t distinct_value_slot, int64_t max_input_rows) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (max_input_rows < 0) {
        throw std::invalid_argument(
            "grouped distinct max_input_rows must be non-negative");
    }
    if (batch->row_count < 0 || batch->row_count > max_input_rows) {
        throw std::out_of_range(
            "resident batch row count exceeds grouped distinct morsel cap");
    }
    if (!batch->selection.defined() ||
        batch->selection.device() != batch->device ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "grouped distinct selection has an invalid resident layout");
    }
    const auto &group_column = ValidateGroupedDistinctOnceColumn(
        batch, group_key_slot, "group key");
    const auto &value_column = ValidateGroupedDistinctOnceColumn(
        batch, distinct_value_slot, "value");

    auto selected_group_values = group_column.values.masked_select(
        batch->selection);
    auto selected_group_validity = group_column.validity.masked_select(
        batch->selection);
    auto valid_group_values = selected_group_values.masked_select(
        selected_group_validity);
    auto unique_group_result = at::_unique2(
        valid_group_values, true, false, false);
    auto sorted_group_keys =
        std::get<0>(unique_group_result).contiguous();
    const auto valid_group_count = sorted_group_keys.numel();
    auto has_null_group = selected_group_validity.logical_not()
                              .any()
                              .reshape({1});

    auto pair_mask = batch->selection.logical_and(value_column.validity);
    auto pair_group_values = group_column.values.masked_select(pair_mask);
    auto pair_group_validity = group_column.validity.masked_select(pair_mask);
    auto pair_values = value_column.values.masked_select(pair_mask).to(at::kLong);
    auto valid_group_ids = at::searchsorted(
        sorted_group_keys.to(at::kLong), pair_group_values.to(at::kLong));
    auto pair_group_ids = at::where(
        pair_group_validity, valid_group_ids,
        at::full_like(valid_group_ids, valid_group_count));
    auto exact_pairs = SortUniqueDistinctPairs(pair_group_ids, pair_values);

    auto all_counts = at::zeros(
        {valid_group_count + 1},
        at::TensorOptions().dtype(at::kLong).device(batch->device));
    if (exact_pairs.groups.numel() > 0) {
        all_counts.scatter_add_(
            0, exact_pairs.groups,
            at::ones_like(exact_pairs.groups,
                          all_counts.options().dtype(at::kLong)));
    }
    auto distinct_counts =
        all_counts.narrow(0, 0, valid_group_count).contiguous();
    auto null_distinct_count =
        all_counts.narrow(0, valid_group_count, 1).contiguous();
    return std::make_unique<tqex_grouped_distinct_once_result>(
        std::move(sorted_group_keys), std::move(distinct_counts),
        std::move(has_null_group), std::move(null_distinct_count));
}

const TqexBatchColumn &ValidateDictionaryGroupedDistinctColumn(
    const tqex_batch_state *batch, int32_t slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
        throw std::out_of_range(
            "dictionary grouped distinct group key slot is out of range");
    }
    const auto &column = batch->columns[static_cast<size_t>(slot)];
    const auto &domain = column.dictionary_domain;
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.validity.defined() ||
        column.validity.device() != batch->device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.numel() != batch->row_count ||
        !column.dictionary_codes.defined() ||
        column.dictionary_codes.device() != batch->device ||
        column.dictionary_codes.scalar_type() != at::kInt ||
        column.dictionary_codes.numel() != batch->row_count ||
        domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        domain.id == 0 || domain.cardinality < 0 ||
        domain.cardinality > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument(
            "dictionary grouped distinct requires an authoritative exact-lex VARCHAR dictionary");
    }
    return column;
}

void ValidateDictionaryGroupedDistinctOrder(
    const tqex_grouped_distinct_once_order_spec &spec) {
    if ((spec.descending != 0 && spec.descending != 1) ||
        (spec.nulls_first != 0 && spec.nulls_first != 1)) {
        throw std::invalid_argument(
            "dictionary grouped distinct order flags must be boolean");
    }
    if (spec.limit < 0 || spec.offset < 0) {
        throw std::invalid_argument(
            "dictionary grouped distinct limit and offset must be non-negative");
    }
    if (spec.limit > kDictionaryDistinctMaxOutputRows ||
        spec.offset > kDictionaryDistinctMaxOutputRows) {
        throw std::invalid_argument(
            "dictionary grouped distinct limit and offset must not exceed 10000");
    }
}

std::unique_ptr<tqex_grouped_dictionary_distinct_once_result>
CreateDictionaryGroupedDistinctOnceResult(
    const tqex_batch_state *batch, int32_t group_string_slot,
    int32_t distinct_value_slot, int64_t max_input_rows,
    const tqex_grouped_distinct_once_order_spec &spec) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (max_input_rows < 0) {
        throw std::invalid_argument(
            "dictionary grouped distinct max_input_rows must be non-negative");
    }
    if (batch->row_count < 0 || batch->row_count > max_input_rows) {
        throw std::out_of_range(
            "resident batch row count exceeds dictionary grouped distinct morsel cap");
    }
    if (!batch->selection.defined() ||
        batch->selection.device() != batch->device ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "dictionary grouped distinct selection has an invalid resident layout");
    }
    ValidateDictionaryGroupedDistinctOrder(spec);
    const auto &group_column =
        ValidateDictionaryGroupedDistinctColumn(batch, group_string_slot);
    const auto &value_column = ValidateGroupedDistinctOnceColumn(
        batch, distinct_value_slot, "dictionary distinct value");

    const auto domain_cardinality =
        group_column.dictionary_domain.cardinality;
    const auto dense_size = domain_cardinality + 1;
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(batch->device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(batch->device);
    const auto int_options =
        at::TensorOptions().dtype(at::kInt).device(batch->device);

    // Activity must not depend on value validity: SQL retains groups whose
    // selected rows all have NULL distinct values and reports count zero.
    auto all_group_ids = at::where(
        group_column.validity, group_column.dictionary_codes.to(at::kLong),
        at::full({batch->row_count}, domain_cardinality, long_options));
    auto selected_group_ids = all_group_ids.masked_select(batch->selection);
    auto activity_counts = at::bincount(
        selected_group_ids, std::nullopt, dense_size);

    auto pair_mask = batch->selection.logical_and(value_column.validity);
    auto pair_group_ids = all_group_ids.masked_select(pair_mask);
    auto pair_values = value_column.values.masked_select(pair_mask).to(at::kLong);
    auto exact_pairs = SortUniqueDistinctPairs(pair_group_ids, pair_values);
    auto distinct_counts = at::bincount(
        exact_pairs.groups, std::nullopt, dense_size);

    auto group_codes = at::cat(
        {at::arange(domain_cardinality, int_options),
         at::zeros({1}, int_options)},
        0);
    auto group_key_validity = at::cat(
        {at::ones({domain_cardinality}, bool_options),
         at::zeros({1}, bool_options)},
        0);
    auto active_rows = activity_counts.gt(0)
                           .nonzero()
                           .reshape({-1})
                           .to(at::kLong);
    group_codes = group_codes.index_select(0, active_rows);
    group_key_validity = group_key_validity.index_select(0, active_rows);
    distinct_counts = distinct_counts.index_select(0, active_rows);

    // Active rows begin in dictionary-code order with NULL last. A stable
    // validity sort sets the requested NULL tie placement, then the stable
    // count sort preserves that deterministic secondary ordering.
    auto order = at::argsort(
        group_key_validity.to(at::kLong), true, -1,
        spec.nulls_first == 0);
    group_codes = group_codes.index_select(0, order);
    group_key_validity = group_key_validity.index_select(0, order);
    distinct_counts = distinct_counts.index_select(0, order);
    order = at::argsort(
        distinct_counts, true, -1, spec.descending != 0);
    group_codes = group_codes.index_select(0, order);
    group_key_validity = group_key_validity.index_select(0, order);
    distinct_counts = distinct_counts.index_select(0, order);

    const auto active_count = group_codes.numel();
    const auto selected_count =
        (spec.limit == 0 || spec.offset >= active_count)
            ? 0
            : std::min(spec.limit, active_count - spec.offset);
    if (selected_count == 0) {
        return std::make_unique<
            tqex_grouped_dictionary_distinct_once_result>(
            at::empty({0}, int_options), at::empty({0}, bool_options),
            at::empty({0}, long_options));
    }
    return std::make_unique<tqex_grouped_dictionary_distinct_once_result>(
        group_codes.narrow(0, spec.offset, selected_count).contiguous(),
        group_key_validity.narrow(0, spec.offset, selected_count).contiguous(),
        distinct_counts.narrow(0, spec.offset, selected_count).contiguous());
}

struct OrderedGroupedDistinctOnceResult {
    at::Tensor group_keys;
    at::Tensor group_key_validity;
    at::Tensor distinct_counts;
};

OrderedGroupedDistinctOnceResult OrderGroupedDistinctOnce(
    const tqex_grouped_distinct_once_result *result,
    const tqex_grouped_distinct_once_order_spec &spec) {
    if ((spec.descending != 0 && spec.descending != 1) ||
        (spec.nulls_first != 0 && spec.nulls_first != 1)) {
        throw std::invalid_argument(
            "grouped distinct order flags must be boolean");
    }
    if (spec.limit < 0 || spec.offset < 0) {
        throw std::invalid_argument(
            "grouped distinct limit and offset must be non-negative");
    }
    const auto device = result->distinct_counts.device();
    const auto valid_group_count = result->sorted_group_keys.numel();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(device);
    auto group_keys = at::cat(
        {result->sorted_group_keys.to(at::kLong),
         at::zeros({1}, long_options)},
        0);
    auto group_key_validity = at::cat(
        {at::ones({valid_group_count}, bool_options),
         at::zeros({1}, bool_options)},
        0);
    auto distinct_counts = at::cat(
        {result->distinct_counts, result->null_distinct_count}, 0);
    auto active = at::cat(
        {at::ones({valid_group_count}, bool_options),
         result->has_null_group.to(at::kBool)},
        0);
    auto active_rows = active.nonzero().reshape({-1}).to(at::kLong);
    group_keys = group_keys.index_select(0, active_rows);
    group_key_validity = group_key_validity.index_select(0, active_rows);
    distinct_counts = distinct_counts.index_select(0, active_rows);

    // Valid keys started ascending. Stable secondary ordering fixes NULL tie
    // placement; stable primary ordering then produces COUNT order while
    // preserving ascending valid-key ties.
    auto order = at::argsort(
        group_key_validity.to(at::kLong), true, -1,
        spec.nulls_first == 0);
    group_keys = group_keys.index_select(0, order);
    group_key_validity = group_key_validity.index_select(0, order);
    distinct_counts = distinct_counts.index_select(0, order);
    order = at::argsort(
        distinct_counts, true, -1, spec.descending != 0);
    group_keys = group_keys.index_select(0, order);
    group_key_validity = group_key_validity.index_select(0, order);
    distinct_counts = distinct_counts.index_select(0, order);

    const auto row_count = group_keys.numel();
    if (spec.offset >= row_count || spec.limit == 0) {
        return {at::empty({0}, long_options),
                at::empty({0}, bool_options),
                at::empty({0}, long_options)};
    }
    const auto selected_count =
        std::min(spec.limit, row_count - spec.offset);
    return {
        group_keys.narrow(0, spec.offset, selected_count).contiguous(),
        group_key_validity.narrow(0, spec.offset, selected_count).contiguous(),
        distinct_counts.narrow(0, spec.offset, selected_count).contiguous()};
}

} // namespace

extern "C" uint32_t tqex_grouped_aggregate_c_api_version(void) {
    return TQEX_GROUPED_AGGREGATE_C_API_VERSION;
}

extern "C" int32_t tqex_grouped_aggregate_backend_available(int32_t device_index, char *error,
                                                            size_t error_capacity) {
    try {
        EnsureGroupedAggregateCpuThreadCap();
        auto device = ResolveDevice(device_index);
        if (device.is_cpu()) {
            return 1;
        }
        auto probe = at::empty({0}, at::TensorOptions().dtype(at::kByte).device(device));
        (void)probe;
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    }
}

extern "C" int32_t tqex_grouped_aggregate_state_create(
    const tqex_grouped_aggregate_spec *specs, int64_t spec_count, int64_t group_count,
    int32_t group_id_scalar_type, int32_t device_index, tqex_grouped_aggregate_state **state,
    char *error, size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state output pointer must not be null");
        }
        *state = nullptr;
        EnsureGroupedAggregateCpuThreadCap();
        if (group_count < 0) {
            throw std::invalid_argument("group_count must be non-negative");
        }
        *state = MakeGroupedAggregateState(
                     specs, spec_count, group_count, group_count, group_count,
                     group_id_scalar_type, device_index)
                     .release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_grouped_aggregate_state_create_bounded(
    const tqex_grouped_aggregate_spec *specs, int64_t spec_count,
    int64_t initial_group_capacity, int64_t max_group_count,
    int32_t group_id_scalar_type, int32_t device_index,
    tqex_grouped_aggregate_state **state, char *error, size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state output pointer must not be null");
        }
        *state = nullptr;
        EnsureGroupedAggregateCpuThreadCap();
        *state = MakeGroupedAggregateState(
                     specs, spec_count, initial_group_capacity, 0,
                     max_group_count, group_id_scalar_type, device_index)
                     .release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_grouped_aggregate_state_reserve(
    tqex_grouped_aggregate_state *state, int64_t active_group_count,
    char *error, size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state must not be null");
        }
        EnsureGroupedAggregateCpuThreadCap();
        ReserveActiveGroups(state, active_group_count);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int64_t tqex_grouped_aggregate_state_active_group_count(
    const tqex_grouped_aggregate_state *state) {
    return state ? state->active_group_count : -1;
}

extern "C" int64_t tqex_grouped_aggregate_state_allocated_group_capacity(
    const tqex_grouped_aggregate_state *state) {
    return state ? state->group_count : -1;
}

extern "C" int64_t tqex_grouped_aggregate_state_max_group_count(
    const tqex_grouped_aggregate_state *state) {
    return state ? state->max_group_count : -1;
}

extern "C" int32_t tqex_grouped_aggregate_state_update(tqex_grouped_aggregate_state *state, int32_t input_index,
                                                       const void *group_ids, const void *data, int64_t count,
                                                       const uint8_t *validity, char *error,
                                                       size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state must not be null");
        }
        EnsureGroupedAggregateCpuThreadCap();
        if (count < 0) {
            throw std::invalid_argument("count must be non-negative");
        }

        auto matching_specs = MatchSpecs(*state, input_index);
        if (matching_specs.empty()) {
            throw std::invalid_argument("no aggregate spec is bound to the requested input_index");
        }
        if (count == 0) {
            return 0;
        }
        if (!group_ids) {
            throw std::invalid_argument("group_ids must not be null when count is positive");
        }

        bool requires_data = false;
        int32_t input_scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
        for (auto spec_index : matching_specs) {
            const auto &spec = state->specs[spec_index].spec;
            if (SpecUsesData(spec.kind)) {
                requires_data = true;
                input_scalar_type = spec.scalar_type;
                break;
            }
        }
        if (requires_data && !data) {
            throw std::invalid_argument("data must not be null for non-COUNT_STAR aggregates");
        }

        auto groups = LoadTensorFromBlob(group_ids, count, ToGroupIdScalarType(state->group_id_scalar_type),
                                         state->device)
                          .to(at::kLong);
        if (groups.numel() > 0) {
            auto min_group = groups.min().item<int64_t>();
            auto max_group = groups.max().item<int64_t>();
            if (min_group < 0 || max_group >= state->max_group_count ||
                max_group == std::numeric_limits<int64_t>::max()) {
                throw std::out_of_range(
                    "group id is outside the configured maximum group count");
            }
            ReserveActiveGroups(
                state, std::max(state->active_group_count, max_group + 1));
        }

        at::Tensor data_tensor;
        if (requires_data) {
            data_tensor = LoadTensorFromBlob(data, count, ToAtenScalarType(input_scalar_type), state->device);
        }
        auto valid_mask = LoadBooleanMask(validity, count, state->device);
        ApplyResidentUpdate(state, matching_specs, groups, requires_data ? &data_tensor : nullptr, nullptr,
                            valid_mask.defined() ? &valid_mask : nullptr);

        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_grouped_aggregate_state_update_batch(
    tqex_grouped_aggregate_state *state, int32_t input_index, const tqex_batch_state *batch,
    int32_t group_id_slot, int32_t data_slot, char *error, size_t error_capacity) {
    try {
        if (!state || !batch) {
            throw std::invalid_argument("state and resident batch must not be null");
        }
        EnsureGroupedAggregateCpuThreadCap();
        if (batch->device != state->device) {
            throw std::invalid_argument("resident batch device differs from aggregate state device");
        }
        if (batch->row_count < 0) {
            throw std::invalid_argument("resident batch row count must be non-negative");
        }

        auto matching_specs = MatchSpecs(*state, input_index);
        if (matching_specs.empty()) {
            throw std::invalid_argument("no aggregate spec is bound to the requested input_index");
        }

        if (group_id_slot < 0 || static_cast<size_t>(group_id_slot) >= batch->columns.size()) {
            throw std::out_of_range("resident batch group-id slot is out of range");
        }
        const auto &group_column = batch->columns[static_cast<size_t>(group_id_slot)];
        if (group_column.scalar_type != TQEX_GROUPED_AGGREGATE_SCALAR_INT32 &&
            group_column.scalar_type != TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
            throw std::invalid_argument("resident batch group-id slot must be int32 or int64");
        }
        if (!group_column.values.defined() ||
            group_column.values.scalar_type() !=
                ToAtenScalarType(group_column.scalar_type)) {
            throw std::invalid_argument(
                "resident batch group-id physical carrier is invalid");
        }
        if (group_column.values.device() != state->device ||
            (group_column.validity.defined() && group_column.validity.device() != state->device)) {
            throw std::invalid_argument("resident batch group-id slot device differs from aggregate state device");
        }

        bool requires_data = false;
        int32_t input_scalar_type = TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
        for (auto spec_index : matching_specs) {
            const auto &spec = state->specs[spec_index].spec;
            if (SpecUsesData(spec.kind)) {
                requires_data = true;
                input_scalar_type = spec.scalar_type;
                break;
            }
        }

        const TqexBatchColumn *data_column = nullptr;
        if (requires_data) {
            if (data_slot < 0 || static_cast<size_t>(data_slot) >= batch->columns.size()) {
                throw std::out_of_range("resident batch data slot is out of range");
            }
            data_column = &batch->columns[static_cast<size_t>(data_slot)];
            if (data_column->scalar_type != input_scalar_type ||
                !data_column->values.defined() ||
                data_column->values.scalar_type() !=
                    ToAtenScalarType(input_scalar_type)) {
                throw std::invalid_argument("resident batch data slot scalar type differs from aggregate spec");
            }
            if (data_column->values.device() != state->device ||
                (data_column->validity.defined() && data_column->validity.device() != state->device)) {
                throw std::invalid_argument("resident batch data slot device differs from aggregate state device");
            }
        } else if (data_slot != -1) {
            throw std::invalid_argument("COUNT_STAR resident update expects data_slot=-1");
        }

        auto group_mask = batch->selection.logical_and(group_column.validity);
        auto value_mask = group_mask;
        if (data_column) {
            value_mask = value_mask.logical_and(data_column->validity);
        }

        auto groups = group_column.values.to(at::kLong);
        auto checked_groups = group_mask.defined() ? groups.masked_select(group_mask) : groups;
        if (checked_groups.numel() > 0) {
            auto min_group = checked_groups.min().item<int64_t>();
            auto max_group = checked_groups.max().item<int64_t>();
            if (min_group < 0 || max_group >= state->max_group_count ||
                max_group == std::numeric_limits<int64_t>::max()) {
                throw std::out_of_range(
                    "resident batch group id is outside the configured maximum group count");
            }
            ReserveActiveGroups(
                state, std::max(state->active_group_count, max_group + 1));
        }

        ApplyResidentUpdate(state, matching_specs, groups, data_column ? &data_column->values : nullptr,
                            group_mask.defined() ? &group_mask : nullptr,
                            value_mask.defined() ? &value_mask : nullptr);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_grouped_aggregate_state_update_many_batch(
    tqex_grouped_aggregate_state *state, const tqex_batch_state *batch,
    int32_t group_id_slot,
    const tqex_grouped_aggregate_batch_input *inputs, int64_t input_count,
    char *error, size_t error_capacity) {
    try {
        if (!state || !batch) {
            throw std::invalid_argument(
                "state and resident batch must not be null");
        }
        EnsureGroupedAggregateCpuThreadCap();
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
                "multi-input grouped update requires at least one input");
        }
        if (!inputs) {
            throw std::invalid_argument(
                "multi-input descriptors must not be null when input_count is positive");
        }
        if (group_id_slot < 0 ||
            static_cast<size_t>(group_id_slot) >= batch->columns.size()) {
            throw std::out_of_range(
                "resident batch group-id slot is out of range");
        }
        const auto &group_column =
            batch->columns[static_cast<size_t>(group_id_slot)];
        if (group_column.scalar_type !=
                TQEX_GROUPED_AGGREGATE_SCALAR_INT32 &&
            group_column.scalar_type !=
                TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
            throw std::invalid_argument(
                "resident batch group-id slot must be int32 or int64");
        }
        if (!group_column.values.defined() ||
            group_column.values.scalar_type() !=
                ToAtenScalarType(group_column.scalar_type)) {
            throw std::invalid_argument(
                "resident batch group-id physical carrier is invalid");
        }
        if (group_column.values.device() != state->device ||
            (group_column.validity.defined() &&
             group_column.validity.device() != state->device)) {
            throw std::invalid_argument(
                "resident batch group-id slot device differs from aggregate state device");
        }

        AdditiveResidentInput count_star_input;
        bool has_count_star_input = false;
        std::vector<AdditiveResidentInput> data_inputs;
        data_inputs.reserve(static_cast<size_t>(input_count));
        std::unordered_set<int32_t> seen_input_indices;
        for (int64_t input_position = 0; input_position < input_count;
             ++input_position) {
            const auto &descriptor = inputs[input_position];
            if (!seen_input_indices.insert(descriptor.input_index).second) {
                throw std::invalid_argument(
                    "multi-input grouped update contains a duplicate input_index");
            }
            auto matching_specs = MatchSpecs(*state, descriptor.input_index);
            if (matching_specs.empty()) {
                throw std::invalid_argument(
                    "no aggregate spec is bound to a requested multi-input input_index");
            }

            bool requires_data = false;
            int32_t input_scalar_type =
                TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
            for (const auto spec_index : matching_specs) {
                const auto &spec = state->specs[spec_index].spec;
                if (!IsManyUpdateKind(spec.kind)) {
                    throw std::invalid_argument(
                        "multi-input grouped update supports only COUNT/SUM/AVG aggregate kinds");
                }
                if (SpecUsesData(spec.kind)) {
                    requires_data = true;
                    input_scalar_type = spec.scalar_type;
                }
            }

            AdditiveResidentInput input;
            input.input_index = descriptor.input_index;
            input.scalar_type = input_scalar_type;
            input.matching_specs = std::move(matching_specs);
            if (!requires_data) {
                if (descriptor.data_slot != -1) {
                    throw std::invalid_argument(
                        "COUNT_STAR multi-input update expects data_slot=-1");
                }
                count_star_input = std::move(input);
                has_count_star_input = true;
                continue;
            }

            if (descriptor.data_slot < 0 ||
                static_cast<size_t>(descriptor.data_slot) >=
                    batch->columns.size()) {
                throw std::out_of_range(
                    "resident batch data slot is out of range");
            }
            const auto &data_column =
                batch->columns[static_cast<size_t>(descriptor.data_slot)];
            if (data_column.scalar_type != input_scalar_type ||
                !data_column.values.defined() ||
                data_column.values.scalar_type() !=
                    ToAtenScalarType(input_scalar_type)) {
                throw std::invalid_argument(
                    "resident batch data slot scalar type differs from aggregate spec");
            }
            if (data_column.values.device() != state->device ||
                (data_column.validity.defined() &&
                 data_column.validity.device() != state->device)) {
                throw std::invalid_argument(
                    "resident batch data slot device differs from aggregate state device");
            }
            input.data_column = &data_column;
            data_inputs.push_back(std::move(input));
        }

        auto group_mask =
            batch->selection.logical_and(group_column.validity);
        auto groups = group_column.values.to(at::kLong);
        auto checked_groups = groups.masked_select(group_mask);
        if (checked_groups.numel() > 0) {
            const auto min_group = checked_groups.min().item<int64_t>();
            const auto max_group = checked_groups.max().item<int64_t>();
            if (min_group < 0 || max_group >= state->max_group_count ||
                max_group == std::numeric_limits<int64_t>::max()) {
                throw std::out_of_range(
                    "resident batch group id is outside the configured maximum group count");
            }
            ReserveActiveGroups(
                state,
                std::max(state->active_group_count, max_group + 1));
        }

        ApplyResidentManyUpdate(
            state, has_count_star_input ? &count_star_input : nullptr,
            data_inputs, groups, group_mask);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_grouped_distinct_once_create_batch(
    const tqex_batch_state *batch, int32_t group_key_slot,
    int32_t distinct_value_slot, int64_t max_input_rows,
    tqex_grouped_distinct_once_result **result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        *result = nullptr;
    }
    try {
        if (!result) {
            throw std::invalid_argument(
                "grouped distinct result output must not be null");
        }
        EnsureGroupedAggregateCpuThreadCap();
        auto created = CreateGroupedDistinctOnceResult(
            batch, group_key_slot, distinct_value_slot, max_input_rows);
        *result = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown one-shot grouped distinct error");
        return 1;
    }
}

extern "C" int64_t tqex_grouped_distinct_once_group_count(
    const tqex_grouped_distinct_once_result *result) {
    if (!result) {
        return -1;
    }
    try {
        return result->sorted_group_keys.numel() +
               (result->has_null_group.item<bool>() ? 1 : 0);
    } catch (...) {
        return -1;
    }
}

extern "C" int32_t tqex_grouped_distinct_once_export_count_ordered(
    const tqex_grouped_distinct_once_result *result,
    const tqex_grouped_distinct_once_order_spec *spec,
    int64_t *group_keys_out, uint8_t *group_key_validity_out,
    int64_t *distinct_counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (rows_written) {
        *rows_written = 0;
    }
    try {
        if (!result || !spec || !rows_written) {
            throw std::invalid_argument(
                "grouped distinct result, order spec, and rows_written must not be null");
        }
        if (output_capacity < 0) {
            throw std::invalid_argument(
                "grouped distinct output capacity must be non-negative");
        }
        auto ordered = OrderGroupedDistinctOnce(result, *spec);
        const auto row_count = ordered.group_keys.numel();
        if (row_count > output_capacity) {
            throw std::invalid_argument(
                "grouped distinct output capacity is below the selected row count");
        }
        if (row_count == 0) {
            return 0;
        }
        if (!group_keys_out || !group_key_validity_out ||
            !distinct_counts_out) {
            throw std::invalid_argument(
                "grouped distinct output buffers must not be null");
        }
        auto host_keys = ordered.group_keys.to(at::kCPU).contiguous();
        auto host_validity = ordered.group_key_validity
                                 .to(at::kByte)
                                 .to(at::kCPU)
                                 .contiguous();
        auto host_counts = ordered.distinct_counts.to(at::kCPU).contiguous();
        std::memcpy(
            group_keys_out, host_keys.data_ptr<int64_t>(),
            static_cast<size_t>(row_count) * sizeof(int64_t));
        std::memcpy(
            group_key_validity_out, host_validity.data_ptr<uint8_t>(),
            static_cast<size_t>(row_count) * sizeof(uint8_t));
        std::memcpy(
            distinct_counts_out, host_counts.data_ptr<int64_t>(),
            static_cast<size_t>(row_count) * sizeof(int64_t));
        *rows_written = row_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown ordered one-shot grouped distinct export error");
        return 1;
    }
}

extern "C" void tqex_grouped_distinct_once_destroy(
    tqex_grouped_distinct_once_result *result) {
    delete result;
}

extern "C" int32_t tqex_grouped_dictionary_distinct_once_create_batch(
    const tqex_batch_state *batch, int32_t group_string_slot,
    int32_t distinct_value_slot, int64_t max_input_rows,
    const tqex_grouped_distinct_once_order_spec *spec,
    tqex_grouped_dictionary_distinct_once_result **result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        *result = nullptr;
    }
    try {
        if (!spec || !result) {
            throw std::invalid_argument(
                "dictionary grouped distinct order spec and result output must not be null");
        }
        EnsureGroupedAggregateCpuThreadCap();
        auto created = CreateDictionaryGroupedDistinctOnceResult(
            batch, group_string_slot, distinct_value_slot, max_input_rows,
            *spec);
        *result = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dense dictionary grouped distinct error");
        return 1;
    }
}

extern "C" int64_t tqex_grouped_dictionary_distinct_once_row_count(
    const tqex_grouped_dictionary_distinct_once_result *result) {
    if (!result) {
        return -1;
    }
    try {
        return result->group_codes.numel();
    } catch (...) {
        return -1;
    }
}

extern "C" int32_t tqex_grouped_dictionary_distinct_once_export_count(
    const tqex_grouped_dictionary_distinct_once_result *result,
    int32_t *group_codes_out, uint8_t *group_key_validity_out,
    int64_t *distinct_counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (rows_written) {
        *rows_written = 0;
    }
    try {
        if (!result || !rows_written) {
            throw std::invalid_argument(
                "dictionary grouped distinct result and rows_written must not be null");
        }
        if (output_capacity < 0) {
            throw std::invalid_argument(
                "dictionary grouped distinct output capacity must be non-negative");
        }
        const auto row_count = result->group_codes.numel();
        if (row_count > output_capacity) {
            throw std::invalid_argument(
                "dictionary grouped distinct output capacity is below the selected row count");
        }
        if (row_count == 0) {
            return 0;
        }
        if (!group_codes_out || !group_key_validity_out ||
            !distinct_counts_out) {
            throw std::invalid_argument(
                "dictionary grouped distinct output buffers must not be null");
        }
        auto host_codes = result->group_codes.to(at::kCPU).contiguous();
        auto host_validity = result->group_key_validity
                                 .to(at::kByte)
                                 .to(at::kCPU)
                                 .contiguous();
        auto host_counts = result->distinct_counts.to(at::kCPU).contiguous();
        std::memcpy(group_codes_out, host_codes.data_ptr<int32_t>(),
                    static_cast<size_t>(row_count) * sizeof(int32_t));
        std::memcpy(group_key_validity_out,
                    host_validity.data_ptr<uint8_t>(),
                    static_cast<size_t>(row_count) * sizeof(uint8_t));
        std::memcpy(distinct_counts_out, host_counts.data_ptr<int64_t>(),
                    static_cast<size_t>(row_count) * sizeof(int64_t));
        *rows_written = row_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown dense dictionary grouped distinct export error");
        return 1;
    }
}

extern "C" void tqex_grouped_dictionary_distinct_once_destroy(
    tqex_grouped_dictionary_distinct_once_result *result) {
    delete result;
}

extern "C" int32_t tqex_grouped_aggregate_state_gather_batch(
    const tqex_grouped_aggregate_state *state, int32_t aggregate_index,
    tqex_batch_state *batch, int32_t group_id_slot, int32_t *output_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        if (!state || !batch) {
            throw std::invalid_argument(
                "grouped gather state and resident batch must not be null");
        }
        if (!output_slot) {
            throw std::invalid_argument(
                "grouped gather output slot must not be null");
        }
        EnsureGroupedAggregateCpuThreadCap();
        if (aggregate_index < 0 ||
            static_cast<size_t>(aggregate_index) >= state->specs.size()) {
            throw std::out_of_range(
                "grouped gather aggregate_index is out of range");
        }
        const auto &aggregate =
            state->specs[static_cast<size_t>(aggregate_index)];
        if ((aggregate.spec.kind != TQEX_GROUPED_AGGREGATE_KIND_MIN &&
             aggregate.spec.kind != TQEX_GROUPED_AGGREGATE_KIND_MAX &&
             aggregate.spec.kind != TQEX_GROUPED_AGGREGATE_KIND_AVG) ||
            aggregate.spec.scalar_type !=
                TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
            throw std::invalid_argument(
                "grouped gather supports MIN(INT64), MAX(INT64), and AVG(INT64) only");
        }
        if (batch->device != state->device || batch->row_count < 0 ||
            !batch->selection.defined() ||
            batch->selection.device() != state->device ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument(
                "grouped gather batch selection has an invalid layout");
        }
        if (group_id_slot < 0 ||
            static_cast<size_t>(group_id_slot) >= batch->columns.size()) {
            throw std::out_of_range(
                "grouped gather group-id slot is out of range");
        }
        const auto &group_column =
            batch->columns[static_cast<size_t>(group_id_slot)];
        if ((group_column.scalar_type != TQEX_BATCH_SCALAR_INT32 &&
             group_column.scalar_type != TQEX_BATCH_SCALAR_INT64) ||
            !group_column.values.defined() ||
            group_column.values.device() != state->device ||
            group_column.values.scalar_type() !=
                ToAtenScalarType(group_column.scalar_type) ||
            group_column.values.numel() != batch->row_count ||
            (group_column.validity.defined() &&
             (group_column.validity.device() != state->device ||
              group_column.validity.scalar_type() != at::kBool ||
              group_column.validity.numel() != batch->row_count))) {
            throw std::invalid_argument(
                "grouped gather group-id column has an invalid resident layout");
        }
        auto gathered = GatherInt64Aggregate(
            state, aggregate, group_column, batch->selection,
            batch->row_count);
        const auto output_type =
            aggregate.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_AVG
                ? TQEX_GROUPED_AGGREGATE_SCALAR_FLOAT64
                : TQEX_GROUPED_AGGREGATE_SCALAR_INT64;
        AppendGroupedGatherColumn(
            batch, output_type, std::move(gathered.first),
            std::move(gathered.second), output_slot, state->device);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native grouped gather error");
        return 1;
    }
}

extern "C" int32_t
tqex_grouped_aggregate_state_gather_sum_greater_than_batch(
    const tqex_grouped_aggregate_state *state, int32_t aggregate_index,
    uint64_t constant_lower, int64_t constant_upper,
    tqex_batch_state *batch, int32_t group_id_slot, int32_t *output_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        if (!state || !batch) {
            throw std::invalid_argument(
                "grouped SUM predicate state and resident batch must not be null");
        }
        if (!output_slot) {
            throw std::invalid_argument(
                "grouped SUM predicate output slot must not be null");
        }
        EnsureGroupedAggregateCpuThreadCap();
        if (aggregate_index < 0 ||
            static_cast<size_t>(aggregate_index) >= state->specs.size()) {
            throw std::out_of_range(
                "grouped SUM predicate aggregate_index is out of range");
        }
        const auto &aggregate =
            state->specs[static_cast<size_t>(aggregate_index)];
        if (aggregate.spec.kind != TQEX_GROUPED_AGGREGATE_KIND_SUM ||
            !IsIntegerScalarType(aggregate.spec.scalar_type)) {
            throw std::invalid_argument(
                "grouped SUM predicate requires an integer SUM aggregate");
        }
        if (batch->device != state->device || batch->row_count < 0 ||
            !batch->selection.defined() ||
            batch->selection.device() != state->device ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument(
                "grouped SUM predicate batch selection has an invalid layout");
        }
        if (group_id_slot < 0 ||
            static_cast<size_t>(group_id_slot) >= batch->columns.size()) {
            throw std::out_of_range(
                "grouped SUM predicate group-id slot is out of range");
        }
        const auto &group_column =
            batch->columns[static_cast<size_t>(group_id_slot)];
        if ((group_column.scalar_type != TQEX_BATCH_SCALAR_INT32 &&
             group_column.scalar_type != TQEX_BATCH_SCALAR_INT64) ||
            !group_column.values.defined() ||
            group_column.values.device() != state->device ||
            group_column.values.scalar_type() !=
                ToAtenScalarType(group_column.scalar_type) ||
            group_column.values.numel() != batch->row_count ||
            (group_column.validity.defined() &&
             (group_column.validity.device() != state->device ||
              group_column.validity.scalar_type() != at::kBool ||
              group_column.validity.numel() != batch->row_count))) {
            throw std::invalid_argument(
                "grouped SUM predicate group-id column has an invalid resident layout");
        }

        auto gathered = GatherIntegerSumGreaterThan(
            state, aggregate, group_column, batch->selection,
            batch->row_count, constant_lower, constant_upper);
        AppendGroupedGatherColumn(
            batch, TQEX_BATCH_SCALAR_BOOL, std::move(gathered.first),
            std::move(gathered.second), output_slot, state->device);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native grouped SUM predicate gather error");
        return 1;
    }
}

extern "C" int32_t
tqex_grouped_aggregate_state_gather_probe_scaled_greater_than_sum_batch(
    const tqex_grouped_aggregate_state *state, int32_t aggregate_index,
    uint64_t probe_multiplier, uint64_t sum_multiplier,
    tqex_batch_state *batch, int32_t group_id_slot, int32_t probe_slot,
    int32_t *output_slot, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        if (!state || !batch) {
            throw std::invalid_argument(
                "scaled SUM comparison state and resident batch must not be null");
        }
        if (!output_slot) {
            throw std::invalid_argument(
                "scaled SUM comparison output slot must not be null");
        }
        if (probe_multiplier == 0 || sum_multiplier == 0) {
            throw std::invalid_argument(
                "scaled SUM comparison multipliers must be positive");
        }
        EnsureGroupedAggregateCpuThreadCap();
        if (aggregate_index < 0 ||
            static_cast<size_t>(aggregate_index) >= state->specs.size()) {
            throw std::out_of_range(
                "scaled SUM comparison aggregate_index is out of range");
        }
        const auto &aggregate =
            state->specs[static_cast<size_t>(aggregate_index)];
        if (aggregate.spec.kind != TQEX_GROUPED_AGGREGATE_KIND_SUM ||
            aggregate.spec.scalar_type !=
                TQEX_GROUPED_AGGREGATE_SCALAR_INT64) {
            throw std::invalid_argument(
                "scaled SUM comparison requires SUM(INT64) with exact INT128 state");
        }
        if (batch->device != state->device || batch->row_count < 0 ||
            !batch->selection.defined() ||
            batch->selection.device() != state->device ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument(
                "scaled SUM comparison batch selection has an invalid layout");
        }
        if (group_id_slot < 0 || probe_slot < 0 ||
            static_cast<size_t>(group_id_slot) >= batch->columns.size() ||
            static_cast<size_t>(probe_slot) >= batch->columns.size()) {
            throw std::out_of_range(
                "scaled SUM comparison batch slot is out of range");
        }
        const auto &group_column =
            batch->columns[static_cast<size_t>(group_id_slot)];
        const auto &probe_column =
            batch->columns[static_cast<size_t>(probe_slot)];
        if ((group_column.scalar_type != TQEX_BATCH_SCALAR_INT32 &&
             group_column.scalar_type != TQEX_BATCH_SCALAR_INT64) ||
            !group_column.values.defined() ||
            group_column.values.device() != state->device ||
            group_column.values.scalar_type() !=
                ToAtenScalarType(group_column.scalar_type) ||
            group_column.values.numel() != batch->row_count ||
            (group_column.validity.defined() &&
             (group_column.validity.device() != state->device ||
              group_column.validity.scalar_type() != at::kBool ||
              group_column.validity.numel() != batch->row_count))) {
            throw std::invalid_argument(
                "scaled SUM comparison group-id column has an invalid resident layout");
        }
        if ((probe_column.scalar_type != TQEX_BATCH_SCALAR_INT32 &&
             probe_column.scalar_type != TQEX_BATCH_SCALAR_INT64) ||
            !probe_column.values.defined() ||
            probe_column.values.device() != state->device ||
            probe_column.values.scalar_type() !=
                ToAtenScalarType(probe_column.scalar_type) ||
            probe_column.values.numel() != batch->row_count ||
            (probe_column.validity.defined() &&
             (probe_column.validity.device() != state->device ||
              probe_column.validity.scalar_type() != at::kBool ||
              probe_column.validity.numel() != batch->row_count))) {
            throw std::invalid_argument(
                "scaled SUM comparison probe column must be resident INT32 or INT64");
        }
        auto gathered = GatherProbeScaledGreaterThanSum(
            state, aggregate, group_column, probe_column,
            batch->selection, batch->row_count, probe_multiplier,
            sum_multiplier);
        AppendGroupedGatherColumn(
            batch, TQEX_BATCH_SCALAR_BOOL, std::move(gathered.first),
            std::move(gathered.second), output_slot, state->device);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown scaled SUM comparison gather error");
        return 1;
    }
}

extern "C" int32_t tqex_grouped_aggregate_state_finalize(tqex_grouped_aggregate_state *state,
                                                         tqex_grouped_aggregate_result *results,
                                                         int64_t result_count, char *error,
                                                         size_t error_capacity) {
    try {
        if (!state) {
            throw std::invalid_argument("state must not be null");
        }
        EnsureGroupedAggregateCpuThreadCap();
        if (!results && result_count > 0) {
            throw std::invalid_argument("results must not be null when result_count is positive");
        }
        if (result_count < 0) {
            throw std::invalid_argument("result_count must be non-negative");
        }

        const auto spec_count = static_cast<int64_t>(state->specs.size());
        if (spec_count <= 0 || result_count % spec_count != 0) {
            throw std::invalid_argument("result_count must be divisible by spec_count");
        }
        const auto output_group_count = result_count / spec_count;
        if (output_group_count < 0 ||
            output_group_count > state->active_group_count) {
            throw std::invalid_argument(
                "result_count requests more groups than the logical active group count");
        }
        auto output_group_ids = at::arange(
            output_group_count,
            at::TensorOptions().dtype(at::kLong).device(state->device));

        for (int64_t spec_index = 0; spec_index < spec_count; ++spec_index) {
            auto &spec_state = state->specs[static_cast<size_t>(spec_index)];
            const at::Tensor *distinct_counts_ptr = nullptr;
            if (spec_state.spec.kind == TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT) {
                distinct_counts_ptr =
                    &ResidentDistinctCounts(spec_state, state->group_count,
                                            state->device);
            }
            FillResultsFromSpecSelection(
                spec_state, spec_index, output_group_ids, nullptr,
                distinct_counts_ptr, results);
        }

        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_grouped_aggregate_state_select_topn_group_ids(
    tqex_grouped_aggregate_state *state, const tqex_grouped_topn_spec *spec,
    int64_t *group_ids_out, int64_t capacity, int64_t *written,
    char *error, size_t error_capacity) {
    if (written) {
        *written = 0;
    }
    try {
        EnsureGroupedAggregateCpuThreadCap();
        if (!state || !spec || !written) {
            throw std::invalid_argument(
                "Top-N state, spec, and written output must not be null");
        }
        if (capacity < 0) {
            throw std::invalid_argument("Top-N output capacity must be non-negative");
        }
        auto selected = SelectResidentTopNGroupIds(state, *spec);
        const auto selected_count = selected.numel();
        if (selected_count > capacity) {
            throw std::invalid_argument("Top-N output capacity is too small");
        }
        if (selected_count > 0 && !group_ids_out) {
            throw std::invalid_argument(
                "Top-N group_ids_out must not be null when rows are selected");
        }
        if (selected_count > 0) {
            auto host_selected = selected.to(at::kCPU).contiguous();
            std::memcpy(group_ids_out, host_selected.data_ptr<int64_t>(),
                        static_cast<size_t>(selected_count) * sizeof(int64_t));
        }
        *written = selected_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_grouped_aggregate_state_select_filtered_topn_group_ids(
    tqex_grouped_aggregate_state *state,
    const tqex_grouped_filtered_topn_spec *spec,
    int64_t *group_ids_out, int64_t capacity, int64_t *written,
    char *error, size_t error_capacity) {
    if (written) {
        *written = 0;
    }
    try {
        EnsureGroupedAggregateCpuThreadCap();
        if (!state || !spec || !written) {
            throw std::invalid_argument(
                "filtered Top-N state, spec, and written output must not be null");
        }
        if (capacity < 0) {
            throw std::invalid_argument(
                "filtered Top-N output capacity must be non-negative");
        }
        auto selected = SelectResidentFilteredTopNGroupIds(state, *spec);
        const auto selected_count = selected.numel();
        if (selected_count > capacity) {
            throw std::invalid_argument(
                "filtered Top-N output capacity is too small");
        }
        if (selected_count > 0 && !group_ids_out) {
            throw std::invalid_argument(
                "filtered Top-N group_ids_out must not be null when rows are selected");
        }
        if (selected_count > 0) {
            // HAVING and AVG ordering remain resident. Only the bounded final
            // dense-id window crosses to the caller for selected finalization.
            auto host_selected = selected.to(at::kCPU).contiguous();
            std::memcpy(group_ids_out, host_selected.data_ptr<int64_t>(),
                        static_cast<size_t>(selected_count) * sizeof(int64_t));
        }
        *written = selected_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t
tqex_grouped_aggregate_state_estimate_ordered_topn_workspace(
    const tqex_grouped_aggregate_state *state,
    const tqex_grouped_order_key_spec *keys, int64_t key_count,
    int64_t active_group_count, int64_t limit, int64_t offset,
    int64_t *required_workspace_payload_bytes,
    char *error, size_t error_capacity) {
    if (required_workspace_payload_bytes) {
        *required_workspace_payload_bytes = 0;
    }
    try {
        EnsureGroupedAggregateCpuThreadCap();
        if (!required_workspace_payload_bytes) {
            throw std::invalid_argument(
                "ordered Top-N required workspace output must not be null");
        }
        *required_workspace_payload_bytes =
            ValidateAndEstimateOrderedTopNWorkspace(
                state, keys, key_count, active_group_count, limit, offset);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t
tqex_grouped_aggregate_state_select_ordered_topn_group_ids(
    tqex_grouped_aggregate_state *state,
    const tqex_grouped_order_key_spec *keys, int64_t key_count,
    int64_t active_group_count, int64_t limit, int64_t offset,
    int64_t max_workspace_payload_bytes,
    int64_t *group_ids_out, int64_t capacity, int64_t *written,
    char *error, size_t error_capacity) {
    if (written) {
        *written = 0;
    }
    try {
        EnsureGroupedAggregateCpuThreadCap();
        if (!written) {
            throw std::invalid_argument(
                "ordered Top-N written output must not be null");
        }
        if (capacity < 0) {
            throw std::invalid_argument(
                "ordered Top-N output capacity must be non-negative");
        }
        if (max_workspace_payload_bytes < 0) {
            throw std::invalid_argument(
                "ordered Top-N max_workspace_payload_bytes must be non-negative");
        }
        const auto required_workspace =
            ValidateAndEstimateOrderedTopNWorkspace(
                state, keys, key_count, active_group_count, limit, offset);
        if (required_workspace > max_workspace_payload_bytes) {
            throw std::length_error(
                "ordered Top-N workspace requested=" +
                std::to_string(required_workspace) + " budget=" +
                std::to_string(max_workspace_payload_bytes));
        }
        const auto selected_count =
            std::min(limit, active_group_count - offset);
        if (selected_count > capacity) {
            throw std::invalid_argument(
                "ordered Top-N output capacity is too small");
        }
        if (selected_count > 0 && !group_ids_out) {
            throw std::invalid_argument(
                "ordered Top-N group_ids_out must not be null when rows are selected");
        }

        // All aggregate ordering stays resident. Only this bounded final dense
        // id window crosses to the caller for selected finalization.
        auto selected = SelectResidentOrderedTopNGroupIds(
            state, keys, key_count, active_group_count, limit, offset);
        if (selected_count > 0) {
            auto host_selected = selected.to(at::kCPU).contiguous();
            std::memcpy(group_ids_out, host_selected.data_ptr<int64_t>(),
                        static_cast<size_t>(selected_count) * sizeof(int64_t));
        }
        *written = selected_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" int32_t tqex_grouped_aggregate_state_finalize_selected(
    tqex_grouped_aggregate_state *state, const int64_t *group_ids,
    int64_t group_id_count, tqex_grouped_aggregate_result *results,
    int64_t result_count, char *error, size_t error_capacity) {
    try {
        EnsureGroupedAggregateCpuThreadCap();
        if (!state) {
            throw std::invalid_argument("selected finalize state must not be null");
        }
        if (result_count < 0) {
            throw std::invalid_argument(
                "selected finalize result_count must be non-negative");
        }
        if (group_id_count < 0) {
            throw std::invalid_argument(
                "selected finalize group_id_count must be non-negative");
        }
        const auto spec_count = static_cast<int64_t>(state->specs.size());
        if (spec_count <= 0) {
            throw std::invalid_argument(
                "selected finalize requires at least one aggregate spec");
        }
        if (group_id_count > 0 &&
            spec_count > std::numeric_limits<int64_t>::max() / group_id_count) {
            throw std::overflow_error(
                "selected finalize result shape exceeds signed 64-bit range");
        }
        const auto expected_results = spec_count * group_id_count;
        if (result_count != expected_results) {
            throw std::invalid_argument(
                "selected finalize result_count must equal spec_count times group_id_count");
        }
        if (result_count > 0 && !results) {
            throw std::invalid_argument(
                "selected finalize results must not be null when result_count is positive");
        }
        auto selected =
            ValidateSelectedGroupIds(state, group_ids, group_id_count);
        for (int64_t spec_index = 0; spec_index < spec_count; ++spec_index) {
            auto &spec_state = state->specs[static_cast<size_t>(spec_index)];
            const at::Tensor *distinct_counts_ptr = nullptr;
            if (spec_state.spec.kind ==
                TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT) {
                distinct_counts_ptr =
                    &ResidentDistinctCounts(spec_state, state->group_count,
                                            state->device);
            }
            FillResultsFromSpecSelection(
                spec_state, spec_index, selected, group_ids,
                distinct_counts_ptr, results);
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    }
}

extern "C" void tqex_grouped_aggregate_state_destroy(tqex_grouped_aggregate_state *state) {
    delete state;
}
