#include "tqex_group_key_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_string_tcr_internal.hpp"
#include "tqex_thread_config_internal.hpp"
#if defined(TQEX_ROCM_STRING_KERNELS)
#include "tqex_rocm_string_kernels.hpp"
#endif

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <iostream>
#include <utility>
#include <vector>

struct StringLookupRun {
    at::Tensor primary;
    at::Tensor secondary;
    at::Tensor lengths;
    at::Tensor dense_ids;
    int64_t row_count = 0;
};

enum class StringEncodingMode : uint8_t {
    UNDECIDED,
    RAW_EXACT,
    AUTHORITATIVE_DICTIONARY,
};

struct tqex_group_key_state {
    tqex_group_key_state(at::Device device_p, int32_t scalar_type_p)
        : device(std::move(device_p)), scalar_type(scalar_type_p) {
        const auto options = at::TensorOptions().dtype(at::kLong).device(device);
        numeric_dense_keys = at::empty({0}, options);
        numeric_sorted_values = at::empty({0}, options);
        numeric_sorted_dense_ids = at::empty({0}, options);
        if (scalar_type == TQEX_GROUP_KEY_SCALAR_STRING) {
            string_dense_offsets = at::empty({16}, options);
            string_dense_offsets.narrow(0, 0, 1).zero_();
            string_dense_bytes = at::empty(
                {64}, at::TensorOptions().dtype(at::kByte).device(device));
            string_sorted_dense_ids = at::empty({0}, options);
        }
    }

    at::Device device;
    int32_t scalar_type;
    int64_t null_group_id = -1;
    bool poisoned = false;
    bool resource_bounded = false;
    int64_t max_groups = std::numeric_limits<int64_t>::max();
    int64_t max_string_bytes = std::numeric_limits<int64_t>::max();
    int64_t max_live_payload_bytes = std::numeric_limits<int64_t>::max();
    mutable int64_t peak_live_payload_bytes = 0;

    // Dense ids preserve selected-row discovery order. Lookup rank is kept in
    // separate sorted resident tensors and is never exposed as a group id.
    at::Tensor numeric_dense_keys;
    at::Tensor numeric_sorted_values;
    at::Tensor numeric_sorted_dense_ids;

    // Geometrically grown compact TCR arena in append-only dense-id order.
    // Fingerprint LSM runs only narrow candidates; bytes remain authoritative.
    at::Tensor string_dense_offsets;
    at::Tensor string_dense_bytes;
    int64_t string_dense_count = 0;
    int64_t string_dense_byte_size = 0;
    int32_t string_fingerprint_bits = 64;
    std::vector<StringLookupRun> string_lookup_levels;
    // Exact byte-lexicographic rank, rebuilt lazily after append-only growth.
    // The tensor and TCR payload remain resident; only the final selected
    // dense-id window crosses the C ABI boundary.
    mutable at::Tensor string_sorted_dense_ids;
    mutable int64_t string_sorted_group_count = -1;
    StringEncodingMode string_encoding_mode = StringEncodingMode::UNDECIDED;
    TqexDictionaryDomain dictionary_domain;
    at::Tensor dictionary_code_to_dense;
    at::Tensor dictionary_dense_codes;
};

struct tqex_group_key_unique_count_result {
    tqex_group_key_unique_count_result(at::Tensor sorted_keys_p,
                                       at::Tensor counts_p,
                                       at::Tensor null_count_p)
        : sorted_keys(std::move(sorted_keys_p)), counts(std::move(counts_p)),
          null_count(std::move(null_count_p)) {
    }

    // _unique2(sort=true, return_counts=true) establishes the persistent
    // ascending-key contract without materializing dense row ids.
    at::Tensor sorted_keys;
    at::Tensor counts;
    // Keep the scalar resident too; accessors are the explicit synchronization
    // boundary for NULL metadata.
    at::Tensor null_count;
};

namespace {

constexpr int32_t kMaxCpuThreads = 8;
constexpr int64_t kUniqueCountDenseMinimumRows = 4096;
constexpr int64_t kUniqueCountDenseMaximumSpan = 65536;
constexpr int64_t kStringRadix = 257;
constexpr int64_t kStringRadixBytes = 7;
constexpr int64_t kFingerprintBase1 = 1315423911LL;
constexpr int64_t kFingerprintBase2 = 2654435761LL;

struct StringPhaseProfile {
    bool enabled = false;
    int64_t input_rows = 0;
    int64_t radix_rounds = 0;
    int64_t radix_rows = 0;
    int64_t local_fingerprint_groups = 0;
    int64_t local_collision_rows = 0;
    int64_t lookup_candidates = 0;
    int64_t exact_candidates = 0;
    double local_encode_ms = 0.0;
    double fingerprint_ms = 0.0;
    double lookup_ms = 0.0;
    double append_ms = 0.0;
};

using ProfileClock = std::chrono::steady_clock;

double ElapsedMilliseconds(ProfileClock::time_point started) {
    return std::chrono::duration<double, std::milli>(ProfileClock::now() - started)
        .count();
}

bool StringProfilingEnabled() {
    const auto configured = std::getenv("TQEX_PROFILE_STRINGS");
    return configured && configured[0] == '1' && configured[1] == '\0';
}

void EmitStringProfile(const StringPhaseProfile &profile) {
    if (!profile.enabled) {
        return;
    }
    std::cerr << "[TQEX-STR] rows=" << profile.input_rows
              << " radix_rounds=" << profile.radix_rounds
              << " radix_rows=" << profile.radix_rows
              << " local_fingerprint_groups=" << profile.local_fingerprint_groups
              << " local_collision_rows=" << profile.local_collision_rows
              << " lookup_candidates=" << profile.lookup_candidates
              << " exact_candidates=" << profile.exact_candidates
              << " local_encode_ms=" << profile.local_encode_ms
              << " fingerprint_ms=" << profile.fingerprint_ms
              << " lookup_ms=" << profile.lookup_ms
              << " append_ms=" << profile.append_ms << std::endl;
}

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

int32_t ConfiguredFingerprintBits() {
    const auto configured = std::getenv("TQEX_TEST_STRING_FINGERPRINT_BITS");
    if (!configured || !configured[0]) {
        return 64;
    }
    char *end = nullptr;
    const auto parsed = std::strtol(configured, &end, 10);
    if (!end || *end != '\0' || parsed < 0 || parsed > 64) {
        throw std::invalid_argument(
            "TQEX_TEST_STRING_FINGERPRINT_BITS must be between 0 and 64");
    }
    return static_cast<int32_t>(parsed);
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

bool IsSupportedScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_GROUP_KEY_SCALAR_INT32 || scalar_type == TQEX_GROUP_KEY_SCALAR_INT64 ||
           scalar_type == TQEX_GROUP_KEY_SCALAR_STRING;
}

bool IsStringScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_GROUP_KEY_SCALAR_STRING;
}

int64_t SaturatingAdd(int64_t left, int64_t right) {
    if (left < 0 || right < 0) {
        throw std::invalid_argument("logical tensor payload terms must be non-negative");
    }
    if (left > std::numeric_limits<int64_t>::max() - right) {
        return std::numeric_limits<int64_t>::max();
    }
    return left + right;
}

int64_t SaturatingMultiply(int64_t left, int64_t right) {
    if (left < 0 || right < 0) {
        throw std::invalid_argument("logical tensor payload terms must be non-negative");
    }
    if (left == 0 || right == 0) {
        return 0;
    }
    if (left > std::numeric_limits<int64_t>::max() / right) {
        return std::numeric_limits<int64_t>::max();
    }
    return left * right;
}

int64_t TensorPayloadBytes(const at::Tensor &tensor) {
    if (!tensor.defined()) {
        return 0;
    }
    return SaturatingMultiply(
        tensor.numel(), static_cast<int64_t>(tensor.element_size()));
}

int64_t PersistentPayloadBytes(const tqex_group_key_state *state) {
    int64_t payload = 0;
    const auto add_tensor = [&](const at::Tensor &tensor) {
        payload = SaturatingAdd(payload, TensorPayloadBytes(tensor));
    };
    add_tensor(state->numeric_dense_keys);
    add_tensor(state->numeric_sorted_values);
    add_tensor(state->numeric_sorted_dense_ids);
    add_tensor(state->string_dense_offsets);
    add_tensor(state->string_dense_bytes);
    add_tensor(state->string_sorted_dense_ids);
    add_tensor(state->dictionary_code_to_dense);
    add_tensor(state->dictionary_dense_codes);
    for (const auto &run : state->string_lookup_levels) {
        add_tensor(run.primary);
        add_tensor(run.secondary);
        add_tensor(run.lengths);
        add_tensor(run.dense_ids);
    }
    return payload;
}

void AdmitLivePayload(const tqex_group_key_state *state, int64_t required,
                      const char *phase) {
    if (required > state->max_live_payload_bytes) {
        throw std::runtime_error(
            std::string("group key ") + phase +
            " live payload " + std::to_string(required) +
            " exceeds max_live_payload_bytes " +
            std::to_string(state->max_live_payload_bytes));
    }
    state->peak_live_payload_bytes =
        std::max(state->peak_live_payload_bytes, required);
}

void RecordPersistentPayload(const tqex_group_key_state *state) {
    const auto current = PersistentPayloadBytes(state);
    if (current > state->max_live_payload_bytes) {
        throw std::runtime_error(
            "group key persistent payload " + std::to_string(current) +
            " exceeds max_live_payload_bytes " +
            std::to_string(state->max_live_payload_bytes) +
            " after an underestimated preflight");
    }
    state->peak_live_payload_bytes =
        std::max(state->peak_live_payload_bytes, current);
}

void EnsureStateUsable(const tqex_group_key_state *state) {
    if (state->poisoned) {
        throw std::runtime_error(
            "group key state is poisoned after a failed encode");
    }
}

bool InjectFailureAfterStringAppend() {
    const auto configured =
        std::getenv("TQEX_TEST_GROUP_KEY_FAIL_AFTER_STRING_APPEND");
    return configured && configured[0] == '1' && configured[1] == '\0';
}

at::Tensor LoadResidentValues(const TqexBatchColumn &column, int32_t scalar_type, const at::Device &device,
                              int64_t row_count) {
    if (column.scalar_type != scalar_type) {
        throw std::invalid_argument(
            "resident batch column scalar type differs from group key state");
    }
    if (!column.values.defined()) {
        throw std::invalid_argument("resident batch column is missing values");
    }
    const auto expected_type = scalar_type == TQEX_GROUP_KEY_SCALAR_INT32 ? at::kInt : at::kLong;
    if (column.values.scalar_type() != expected_type) {
        throw std::invalid_argument(
            "resident batch column physical carrier differs from group key state");
    }
    if (column.values.device() != device) {
        throw std::invalid_argument("resident batch column device differs from group key state device");
    }
    if (column.values.numel() != row_count) {
        throw std::invalid_argument("resident batch column length differs from batch row count");
    }
    return column.values;
}

at::Tensor LoadResidentValidity(const TqexBatchColumn &column, const at::Device &device, int64_t row_count) {
    if (row_count == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    if (!column.validity.defined()) {
        return at::ones({row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    if (column.validity.device() != device) {
        throw std::invalid_argument("resident batch column validity device differs from batch device");
    }
    if (column.validity.numel() != row_count) {
        throw std::invalid_argument("resident batch column validity length differs from batch row count");
    }
    return column.validity;
}

at::Tensor SelectRows(const at::Tensor &mask) {
    if (mask.numel() == 0) {
        return at::empty({0}, at::TensorOptions().dtype(at::kLong).device(mask.device()));
    }
    return mask.nonzero().reshape({-1}).to(at::kLong);
}

void AppendResidentInt64Column(tqex_batch_state *batch, at::Tensor values, at::Tensor validity,
                               int32_t *output_slot, const at::Device &device) {
    if (batch->columns.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("batch column count exceeds int32 range");
    }
    if (!values.defined() || values.device() != device || values.scalar_type() != at::kLong ||
        values.numel() != batch->row_count) {
        throw std::invalid_argument("encoded resident values must be a row-aligned INT64 tensor");
    }
    if (!validity.defined() || validity.device() != device || validity.scalar_type() != at::kBool ||
        validity.numel() != batch->row_count) {
        throw std::invalid_argument("encoded resident validity must be a row-aligned BOOL tensor");
    }
    TqexBatchColumn column;
    column.scalar_type = TQEX_BATCH_SCALAR_INT64;
    column.values = std::move(values);
    column.validity = std::move(validity);
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(column));
}

int64_t NumericGroupCount(const tqex_group_key_state *state) {
    return state->numeric_dense_keys.numel();
}

int64_t ConservativeNumericEncodePayload(
    const tqex_group_key_state *state, int64_t row_count) {
    auto payload = PersistentPayloadBytes(state);
    const auto worst_groups = SaturatingAdd(NumericGroupCount(state),
                                            row_count);
    // Numeric encoding keeps the caller batch resident while it builds
    // selected/value/validity vectors, unique+inverse metadata, candidate
    // discovery order, append cat destinations, merged sorted lookup columns,
    // and two stable-sort outputs. The coefficient is deliberately
    // conservative and bounds the all-distinct morsel without relying on host
    // cardinality guesses.
    payload = SaturatingAdd(
        payload,
        SaturatingMultiply(SaturatingAdd(row_count, 1), 512));
    payload = SaturatingAdd(
        payload,
        SaturatingMultiply(SaturatingAdd(worst_groups, 1), 256));
    return payload;
}

void EnforceNumericPersistentLimits(const tqex_group_key_state *state,
                                    int64_t appended_groups) {
    const auto required_groups = SaturatingAdd(
        NumericGroupCount(state), appended_groups);
    if (required_groups > state->max_groups) {
        throw std::runtime_error(
            "group key group count " + std::to_string(required_groups) +
            " exceeds max_groups " + std::to_string(state->max_groups));
    }
}

int64_t StringGroupCount(const tqex_group_key_state *state) {
    return state->string_dense_count;
}

at::Tensor SelectNumericDenseIdWindow(const tqex_group_key_state *state,
                                      const tqex_group_key_topn_spec &spec) {
    if (IsStringScalarType(state->scalar_type)) {
        throw std::invalid_argument(
            "numeric dense-id ordering is not available for string group keys");
    }
    if ((spec.descending != 0 && spec.descending != 1) ||
        (spec.nulls_first != 0 && spec.nulls_first != 1)) {
        throw std::invalid_argument(
            "group key Top-N direction and null ordering must be boolean flags");
    }
    if (spec.limit < 0 || spec.offset < 0) {
        throw std::invalid_argument(
            "group key Top-N limit and offset must be non-negative");
    }
    if (spec.limit > std::numeric_limits<int64_t>::max() - spec.offset) {
        throw std::overflow_error(
            "group key Top-N limit plus offset exceeds signed 64-bit range");
    }

    const auto group_count = NumericGroupCount(state);
    const auto valid_count = state->numeric_sorted_dense_ids.numel();
    const bool has_null = state->null_group_id >= 0;
    if (valid_count + (has_null ? 1 : 0) != group_count) {
        throw std::runtime_error(
            "numeric group key sorted lookup and dense arenas are inconsistent");
    }
    if (spec.offset > group_count) {
        throw std::out_of_range(
            "group key Top-N offset is past the active dense-id range");
    }
    const auto selected_count =
        std::min(spec.limit, group_count - spec.offset);
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (selected_count == 0) {
        return at::empty({0}, long_options);
    }

    const auto window_start = spec.offset;
    const auto window_end = window_start + selected_count;
    const int64_t valid_logical_start = has_null && spec.nulls_first != 0 ? 1 : 0;
    const auto valid_logical_end = valid_logical_start + valid_count;
    const auto valid_window_start =
        std::max<int64_t>(window_start, valid_logical_start);
    const auto valid_window_end =
        std::min<int64_t>(window_end, valid_logical_end);
    const int64_t null_position =
        !has_null ? -1 : (spec.nulls_first != 0 ? 0 : valid_count);

    std::vector<at::Tensor> pieces;
    pieces.reserve(2);
    const auto append_null_if_selected = [&]() {
        if (has_null && window_start <= null_position && null_position < window_end) {
            pieces.push_back(at::full({1}, state->null_group_id, long_options));
        }
    };
    const auto append_valid_window = [&]() {
        if (valid_window_start >= valid_window_end) {
            return;
        }
        const auto local_start = valid_window_start - valid_logical_start;
        const auto local_count = valid_window_end - valid_window_start;
        if (spec.descending == 0) {
            pieces.push_back(
                state->numeric_sorted_dense_ids.narrow(0, local_start, local_count));
        } else {
            const auto source_start = valid_count - local_start - local_count;
            pieces.push_back(state->numeric_sorted_dense_ids
                                 .narrow(0, source_start, local_count)
                                 .flip({0}));
        }
    };

    if (has_null && spec.nulls_first != 0) {
        append_null_if_selected();
        append_valid_window();
    } else {
        append_valid_window();
        append_null_if_selected();
    }
    if (pieces.empty()) {
        throw std::runtime_error("group key Top-N selected window is unexpectedly empty");
    }
    auto selected = pieces.size() == 1 ? pieces.front().contiguous()
                                       : at::cat(pieces, 0).contiguous();
    if (selected.numel() != selected_count) {
        throw std::runtime_error("group key Top-N selected window has inconsistent length");
    }
    return selected;
}

std::pair<at::Tensor, at::Tensor> UniqueNumericKeys(const at::Tensor &values) {
    if (values.is_cuda() && values.numel() >= kUniqueCountDenseMinimumRows) {
        const auto [minimum, maximum] = values.aminmax();
        const auto low = minimum.item<int64_t>();
        const auto high = maximum.item<int64_t>();
        // Use unsigned subtraction so even INT64_MIN..INT64_MAX is safe.
        const auto distance = static_cast<uint64_t>(high) - static_cast<uint64_t>(low);
        if (distance < kUniqueCountDenseMaximumSpan &&
            distance < static_cast<uint64_t>(values.numel())) {
            auto slots = values - low;
            auto present = at::zeros({static_cast<int64_t>(distance) + 1},
                                     values.options().dtype(at::kBool));
            present.index_fill_(0, slots, true);
            auto keys = SelectRows(present) + low;
            // Prefix ranks preserve the ascending key order of _unique2.
            auto ranks = at::cumsum(present, 0, at::kLong) - 1;
            return {std::move(keys), ranks.index_select(0, slots)};
        }
    }
    auto [keys, inverse, counts] = at::_unique2(values, true, true, false);
    return {std::move(keys), std::move(inverse)};
}

at::Tensor EncodeNumericResident(tqex_group_key_state *state, const TqexBatchColumn &column,
                                 const at::Tensor &selection, int64_t row_count,
                                 bool &persistent_update_started) {
    if (state->resource_bounded) {
        AdmitLivePayload(
            state, ConservativeNumericEncodePayload(state, row_count),
            "numeric encode");
    }
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(state->device);
    auto validity = LoadResidentValidity(column, state->device, row_count).to(at::kBool);
    // A full, non-null batch is already in output row order. Prove both
    // masks before bypassing index construction and the two scatter steps.
    const bool identity = selection.is_cuda() && row_count >= kUniqueCountDenseMinimumRows &&
                          (selection.all() & validity.all()).item<bool>();
    at::Tensor output, selected_rows, valid_positions, null_positions, selected_dense_ids;
    if (!identity) {
        output = at::zeros({row_count}, long_options);
        selected_rows = SelectRows(selection);
        if (selected_rows.numel() == 0) return output;
        auto selected_validity = validity.index_select(0, selected_rows);
        valid_positions = SelectRows(selected_validity);
        null_positions = SelectRows(~selected_validity);
        selected_dense_ids = at::zeros({selected_rows.numel()}, long_options);
    }
    auto values = LoadResidentValues(column, state->scalar_type, state->device, row_count).to(at::kLong);

    auto unique_values = at::empty({0}, long_options);
    auto inverse = at::empty({0}, long_options);
    auto dense_ids_by_unique = at::empty({0}, long_options);
    auto new_unique_indices = at::empty({0}, long_options);
    if (identity || valid_positions.numel() > 0) {
        auto valid_values = identity ? values : values.index_select(0, selected_rows.index_select(0, valid_positions));
        std::tie(unique_values, inverse) = UniqueNumericKeys(valid_values);

        dense_ids_by_unique = at::full({unique_values.numel()}, -1, long_options);
        if (state->numeric_sorted_values.numel() > 0) {
            auto positions = at::searchsorted(state->numeric_sorted_values, unique_values);
            auto bounded = positions.clamp_max(state->numeric_sorted_values.numel() - 1);
            auto found = positions.lt(state->numeric_sorted_values.numel()) &
                         state->numeric_sorted_values.index_select(0, bounded).eq(unique_values);
            auto found_indices = SelectRows(found);
            if (found_indices.numel() > 0) {
                dense_ids_by_unique.index_copy_(
                    0, found_indices,
                    state->numeric_sorted_dense_ids.index_select(
                        0, bounded.index_select(0, found_indices)));
            }
        }
        new_unique_indices = SelectRows(dense_ids_by_unique.lt(0));
    }

    const bool create_null = !identity && state->null_group_id < 0 && null_positions.numel() > 0;
    if (new_unique_indices.numel() > 0 || create_null) {
        if (state->resource_bounded) {
            EnforceNumericPersistentLimits(
                state, new_unique_indices.numel() + (create_null ? 1 : 0));
        }
        // Assign new dense ids in ascending value order. unique_values is
        // sorted by UniqueNumericKeys and new_unique_indices is ascending, so the
        // persistent key order and the new id order agree. First-occurrence
        // numbering would need a per-morsel scatter/sort of row positions;
        // only the final tie choice among equal counts can observe the
        // numbering, and the verifier compares that count window.
        if (new_unique_indices.numel() > 0) {
            auto new_dense_ids =
                at::arange(new_unique_indices.numel(), long_options) +
                NumericGroupCount(state);
            dense_ids_by_unique.index_copy_(
                0, new_unique_indices, new_dense_ids);
            persistent_update_started = true;
            state->numeric_dense_keys = at::cat(
                {state->numeric_dense_keys,
                 unique_values.index_select(0, new_unique_indices)},
                0);
        }
        if (create_null) {
            persistent_update_started = true;
            state->null_group_id = NumericGroupCount(state);
            state->numeric_dense_keys = at::cat(
                {state->numeric_dense_keys,
                 at::zeros({1}, long_options)},
                0);
        }

        // new_unique_indices enumerates this morsel's new value codes in
        // ascending value order, so the new values arrive sorted. Splice them
        // into the persistent sorted domain with a searchsorted/prefix-sum
        // merge instead of re-sorting all discovered values every morsel.
        // That repeated full argsort dominated high-cardinality integer group
        // queries where the distinct key domain grows by a whole morsel each time.
        if (new_unique_indices.numel() > 0) {
            auto sorted_new_values = unique_values.index_select(0, new_unique_indices);
            auto sorted_new_dense_ids =
                dense_ids_by_unique.index_select(0, new_unique_indices);
            const auto existing_count = state->numeric_sorted_values.numel();
            if (existing_count == 0) {
                state->numeric_sorted_values = sorted_new_values;
                state->numeric_sorted_dense_ids = sorted_new_dense_ids;
            } else {
                const auto new_count = sorted_new_values.numel();
                auto insert_positions =
                    at::searchsorted(state->numeric_sorted_values, sorted_new_values);
                auto insertion_hist =
                    at::zeros({existing_count + 1}, long_options);
                insertion_hist.scatter_add_(
                    0, insert_positions,
                    at::ones({new_count}, long_options));
                auto insert_before =
                    at::cumsum(insertion_hist, 0).narrow(0, 0, existing_count);
                auto existing_out =
                    at::arange(existing_count, long_options) + insert_before;
                auto new_out =
                    insert_positions + at::arange(new_count, long_options);
                auto merged_values =
                    at::empty({existing_count + new_count}, long_options);
                auto merged_dense_ids =
                    at::empty({existing_count + new_count}, long_options);
                merged_values.index_copy_(
                    0, existing_out, state->numeric_sorted_values);
                merged_values.index_copy_(0, new_out, sorted_new_values);
                merged_dense_ids.index_copy_(
                    0, existing_out, state->numeric_sorted_dense_ids);
                merged_dense_ids.index_copy_(0, new_out, sorted_new_dense_ids);
                state->numeric_sorted_values = std::move(merged_values);
                state->numeric_sorted_dense_ids = std::move(merged_dense_ids);
            }
        }
    }

    if (identity) return dense_ids_by_unique.index_select(0, inverse);
    if (valid_positions.numel() > 0) {
        selected_dense_ids.index_copy_(0, valid_positions, dense_ids_by_unique.index_select(0, inverse));
    }
    if (null_positions.numel() > 0) {
        if (state->null_group_id < 0) {
            throw std::runtime_error("numeric NULL group was not assigned");
        }
        selected_dense_ids.index_fill_(0, null_positions, state->null_group_id);
    }
    output.index_copy_(0, selected_rows, selected_dense_ids);
    return output;
}

std::pair<at::Tensor, at::Tensor> LookupNumericResident(
    const tqex_group_key_state *state, const TqexBatchColumn &column,
    const at::Tensor &selection, int64_t row_count) {
    if (IsStringScalarType(state->scalar_type)) {
        throw std::invalid_argument(
            "resident group key lookup supports INT32/INT64 states only");
    }
    auto values = LoadResidentValues(column, state->scalar_type, state->device,
                                     row_count)
                      .to(at::kLong);
    auto input_validity =
        LoadResidentValidity(column, state->device, row_count).to(at::kBool);
    auto output = at::zeros(
        {row_count}, at::TensorOptions().dtype(at::kLong).device(state->device));
    auto output_validity = at::zeros(
        {row_count}, at::TensorOptions().dtype(at::kBool).device(state->device));
    if (state->numeric_sorted_values.numel() == 0) {
        return {std::move(output), std::move(output_validity)};
    }

    auto eligible = selection.logical_and(input_validity);
    auto safe_queries = at::where(eligible, values, at::zeros_like(values));
    auto positions = at::searchsorted(state->numeric_sorted_values, safe_queries);
    auto bounded = positions.clamp_max(state->numeric_sorted_values.numel() - 1);
    auto found = eligible.logical_and(
        positions.lt(state->numeric_sorted_values.numel()))
                     .logical_and(state->numeric_sorted_values
                                      .index_select(0, bounded)
                                      .eq(safe_queries));
    auto matched_dense_ids =
        state->numeric_sorted_dense_ids.index_select(0, bounded);
    output = at::where(found, matched_dense_ids, output);
    output_validity = std::move(found);
    return {std::move(output), std::move(output_validity)};
}

struct ResidentStringBuffer {
    at::Tensor offsets;
    at::Tensor bytes;
};

struct ResidentStringSlices {
    at::Tensor starts;
    at::Tensor lengths;
    at::Tensor bytes;
};

ResidentStringBuffer EmptyStringBuffer(const at::Device &device) {
    return {
        at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(device)),
        at::empty({0}, at::TensorOptions().dtype(at::kByte).device(device)),
    };
}

void ValidateResidentStringColumn(const TqexBatchColumn &column, const at::Device &device,
                                  int64_t row_count) {
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING || !column.offsets.defined() ||
        !column.bytes.defined()) {
        throw std::invalid_argument("resident batch column is not a complete string column");
    }
    if (column.offsets.device() != device || column.bytes.device() != device ||
        column.offsets.scalar_type() != at::kLong || column.bytes.scalar_type() != at::kByte ||
        column.offsets.numel() != row_count + 1) {
        throw std::invalid_argument("resident batch string offsets or bytes are invalid");
    }
}

ResidentStringBuffer PackStrings(const ResidentStringSlices &slices) {
    const auto &starts = slices.starts;
    const auto &lengths = slices.lengths;
    const auto &source_bytes = slices.bytes;
    const auto device = starts.device();
    if (starts.numel() == 0) {
        return EmptyStringBuffer(device);
    }
    auto cumulative = at::cumsum(lengths, 0);
    ResidentStringBuffer result;
    result.offsets = at::cat(
        {at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(device)), cumulative}, 0);
    const auto byte_count = cumulative.narrow(0, cumulative.numel() - 1, 1).item<int64_t>();
    if (byte_count == 0) {
        result.bytes = source_bytes.narrow(0, 0, 0);
        return result;
    }
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (device.is_cuda() && starts.is_contiguous() && source_bytes.is_contiguous()) {
        result.bytes = at::empty({byte_count}, source_bytes.options());
        RunRocmPackStrings(starts, result.offsets, source_bytes, result.bytes);
        return result;
    }
#endif
    auto destination = at::arange(byte_count, at::TensorOptions().dtype(at::kLong).device(device));
    auto owner = at::bucketize(destination, cumulative, false, true);
    auto destination_starts = cumulative - lengths;
    auto source_positions = starts.index_select(0, owner) + destination -
                            destination_starts.index_select(0, owner);
    result.bytes = source_bytes.index_select(0, source_positions);
    return result;
}

ResidentStringBuffer GatherStrings(const at::Tensor &source_offsets, const at::Tensor &source_bytes,
                                   const at::Tensor &rows, const at::Tensor &include) {
    const auto device = source_offsets.device();
    if (rows.numel() == 0) {
        return EmptyStringBuffer(device);
    }
    if (rows.device() != device || rows.scalar_type() != at::kLong || include.device() != device ||
        include.scalar_type() != at::kBool || include.numel() != rows.numel()) {
        throw std::invalid_argument("resident string gather arguments are invalid");
    }
    auto safe_rows = rows.clamp_min(0);
    auto starts = source_offsets.index_select(0, safe_rows);
    auto ends = source_offsets.index_select(0, safe_rows + 1);
    return PackStrings({starts, at::where(include, ends - starts, at::zeros_like(starts)), source_bytes});
}

ResidentStringBuffer GatherStrings(const ResidentStringSlices &slices, const at::Tensor &rows) {
    return PackStrings({slices.starts.index_select(0, rows),
                        slices.lengths.index_select(0, rows), slices.bytes});
}

ResidentStringBuffer GatherStrings(const at::Tensor &source_offsets, const at::Tensor &source_bytes,
                                   const at::Tensor &rows) {
    return GatherStrings(source_offsets, source_bytes, rows,
                         at::ones({rows.numel()},
                                  at::TensorOptions().dtype(at::kBool).device(rows.device())));
}

struct LexEncodeResult {
    at::Tensor codes;
    at::Tensor representatives;
};

int64_t ConservativeStringTopNPayload(const tqex_group_key_state *state,
                                      int64_t selected_count);

at::Tensor BuildRadixWords(const at::Tensor &starts, const at::Tensor &lengths,
                           const at::Tensor &bytes, int64_t base);
at::Tensor BuildRadixWordsAtOffsets(const at::Tensor &starts,
                                    const at::Tensor &lengths,
                                    const at::Tensor &bytes,
                                    const at::Tensor &bases);

// Exact LibTorch port of main:tcr_string_encode. Each stable refinement sorts
// (old-prefix-class, next-seven-byte-word). A true base-257 Horner word uses
// sentinel 0 and byte+1, so all uint8 values (including NUL and 0xff) are exact.
LexEncodeResult ExactLexEncode(const ResidentStringBuffer &strings,
                               StringPhaseProfile *profile = nullptr) {
    const auto device = strings.offsets.device();
    const auto row_count = strings.offsets.numel() - 1;
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return {at::empty({0}, long_options), at::empty({0}, long_options)};
    }
    auto starts = strings.offsets.narrow(0, 0, row_count);
    auto lengths = strings.offsets.narrow(0, 1, row_count) - starts;
    const auto max_length = lengths.max().item<int64_t>();
    auto order = at::arange(row_count, long_options);
    auto groups = at::zeros({row_count}, long_options);
    auto sub_order = order;
    auto block_starts = at::zeros({1}, long_options);
    auto block_lengths = at::full({1}, row_count, long_options);
    auto next_free_id = at::zeros({}, long_options);
    auto duplicate_checked = at::zeros(
        {row_count}, at::TensorOptions().dtype(at::kBool).device(device));

    int64_t round = 0;
    for (int64_t base = 0; base < max_length;
         base += kStringRadixBytes, ++round) {
        const auto active_rows = sub_order.numel();
        if (profile) {
            profile->radix_rounds += 1;
            profile->radix_rows += active_rows;
        }
        auto sub_lengths = lengths.index_select(0, sub_order);
        auto words = BuildRadixWords(
            starts.index_select(0, sub_order), sub_lengths, strings.bytes, base);
        auto old_groups = groups.index_select(0, sub_order);
        auto dense_old_groups = at::zeros_like(old_groups);
        if (active_rows > 1) {
            dense_old_groups.narrow(0, 1, active_rows - 1)
                .copy_(at::cumsum(
                    old_groups.narrow(0, 1, active_rows - 1)
                        .ne(old_groups.narrow(0, 0, active_rows - 1))
                        .to(at::kLong),
                    0));
        }

        auto permutation = at::argsort(words, true, -1, false);
        sub_order = sub_order.index_select(0, permutation);
        sub_lengths = sub_lengths.index_select(0, permutation);
        words = words.index_select(0, permutation);
        dense_old_groups = dense_old_groups.index_select(0, permutation);
        permutation = at::argsort(dense_old_groups, true, -1, false);
        sub_order = sub_order.index_select(0, permutation);
        sub_lengths = sub_lengths.index_select(0, permutation);
        words = words.index_select(0, permutation);
        dense_old_groups = dense_old_groups.index_select(0, permutation);

        auto block_first = at::cumsum(block_lengths, 0) - block_lengths;
        auto within_block = at::arange(active_rows, long_options) -
                            at::repeat_interleave(block_first, block_lengths);
        auto destinations =
            block_starts.index_select(0, dense_old_groups) + within_block;
        order.index_copy_(0, destinations, sub_order);

        auto class_boundary = at::ones(
            {active_rows},
            at::TensorOptions().dtype(at::kBool).device(device));
        if (active_rows > 1) {
            class_boundary.narrow(0, 1, active_rows - 1)
                .copy_(dense_old_groups.narrow(0, 1, active_rows - 1)
                           .ne(dense_old_groups.narrow(0, 0, active_rows - 1)) |
                       words.narrow(0, 1, active_rows - 1)
                           .ne(words.narrow(0, 0, active_rows - 1)));
        }
        auto class_ids = at::cumsum(class_boundary.to(at::kLong), 0) - 1;
        groups.index_copy_(0, sub_order, class_ids + next_free_id);
        next_free_id += class_ids.select(0, active_rows - 1) + 1;

        auto counts = at::bincount(class_ids);
        auto max_lengths = at::zeros({counts.numel()}, long_options);
        max_lengths.scatter_reduce_(0, class_ids, sub_lengths, "amax", false);
        auto unresolved = counts.gt(1) & max_lengths.gt(base + kStringRadixBytes);

        // Match the master long-duplicate shortcut: a class proven identical
        // byte-for-byte can never split, so remove it from subsequent rounds.
        if (round < 8 && unresolved.any().item<bool>()) {
            auto class_first = at::cumsum(counts, 0) - counts;
            auto long_unresolved = unresolved & max_lengths.gt(56);
            if (long_unresolved.any().item<bool>()) {
                auto representative_rows = at::repeat_interleave(
                    sub_order.index_select(0, class_first), counts);
                auto check_mask = long_unresolved.index_select(0, class_ids) &
                                  ~duplicate_checked.index_select(0, sub_order);
                const auto check_count = check_mask.sum().item<int64_t>();
                const auto max_check_length =
                    max_lengths.index_select(0, SelectRows(long_unresolved))
                        .max()
                        .item<int64_t>();
                if (check_count > 0 &&
                    check_count <= 300000000LL / std::max<int64_t>(max_check_length, 1)) {
                    auto check_positions = SelectRows(check_mask);
                    auto check_rows = sub_order.index_select(0, check_positions);
                    auto check_classes = class_ids.index_select(0, check_positions);
                    auto representatives =
                        representative_rows.index_select(0, check_positions);
                    auto check_lengths = lengths.index_select(0, check_rows);
                    auto representative_lengths =
                        lengths.index_select(0, representatives);
                    auto row_equal = check_lengths.eq(representative_lengths);
                    for (int64_t compare_base = 0;
                         compare_base < max_check_length;
                         compare_base += kStringRadixBytes) {
                        row_equal &=
                            BuildRadixWords(starts.index_select(0, check_rows),
                                            check_lengths, strings.bytes,
                                            compare_base)
                                .eq(BuildRadixWords(
                                    starts.index_select(0, representatives),
                                    representative_lengths, strings.bytes,
                                    compare_base));
                    }
                    duplicate_checked.index_fill_(0, check_rows, true);
                    auto class_non_duplicates =
                        at::zeros({counts.numel()}, long_options);
                    class_non_duplicates.scatter_add_(
                        0, check_classes, (~row_equal).to(at::kLong));
                    auto checked_classes = at::zeros(
                        {counts.numel()},
                        at::TensorOptions().dtype(at::kBool).device(device));
                    checked_classes.index_fill_(0, check_classes, true);
                    unresolved &= (~checked_classes | class_non_duplicates.gt(0));
                }
            }
        }

        if (!unresolved.any().item<bool>()) {
            break;
        }
        auto keep_rows = unresolved.index_select(0, class_ids);
        sub_order = sub_order.index_select(0, SelectRows(keep_rows));
        auto active_classes = SelectRows(unresolved);
        auto class_first = at::cumsum(counts, 0) - counts;
        block_starts = destinations.index_select(
            0, class_first.index_select(0, active_classes));
        block_lengths = counts.index_select(0, active_classes);
    }

    auto ordered_groups = groups.index_select(0, order);
    auto boundary = at::ones({row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    if (row_count > 1) {
        boundary.narrow(0, 1, row_count - 1)
            .copy_(ordered_groups.narrow(0, 1, row_count - 1)
                       .ne(ordered_groups.narrow(0, 0, row_count - 1)));
    }
    auto dense_sequence = at::cumsum(boundary.to(at::kLong), 0) - 1;
    groups.index_copy_(0, order, dense_sequence);
    // Stable refinements keep equal strings in input order, so the first
    // representative of each exact class is also its first input row.
    return {groups, order.index_select(0, SelectRows(boundary))};
}

void RefreshStringSortedDenseIds(const tqex_group_key_state *state) {
    const auto group_count = StringGroupCount(state);
    const bool has_null = state->null_group_id >= 0;
    const auto valid_count = group_count - (has_null ? 1 : 0);
    if (state->string_sorted_group_count == group_count &&
        state->string_sorted_dense_ids.defined() &&
        state->string_sorted_dense_ids.device() == state->device &&
        state->string_sorted_dense_ids.scalar_type() == at::kLong &&
        state->string_sorted_dense_ids.numel() == valid_count) {
        return;
    }
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (valid_count == 0) {
        state->string_sorted_dense_ids = at::empty({0}, long_options);
        state->string_sorted_group_count = group_count;
        return;
    }
    auto dense_ids = at::arange(group_count, long_options);
    if (has_null) {
        dense_ids = dense_ids.masked_select(dense_ids.ne(state->null_group_id));
    }
    if (dense_ids.numel() != valid_count) {
        throw std::runtime_error(
            "string group key NULL id and dense arena are inconsistent");
    }
    auto dense_strings = GatherStrings(
        state->string_dense_offsets, state->string_dense_bytes, dense_ids);
    auto exact = ExactLexEncode(dense_strings);
    if (exact.representatives.numel() != valid_count) {
        throw std::runtime_error(
            "string group key exact lex ordering found duplicate dense keys");
    }
    state->string_sorted_dense_ids =
        dense_ids.index_select(0, exact.representatives).contiguous();
    state->string_sorted_group_count = group_count;
}

at::Tensor SelectStringDenseIdWindow(
    const tqex_group_key_state *state,
    const tqex_group_key_topn_spec &spec) {
    if (!IsStringScalarType(state->scalar_type)) {
        throw std::invalid_argument(
            "string dense-id ordering requires a string group key state");
    }
    if ((spec.descending != 0 && spec.descending != 1) ||
        (spec.nulls_first != 0 && spec.nulls_first != 1)) {
        throw std::invalid_argument(
            "group key Top-N direction and null ordering must be boolean flags");
    }
    if (spec.limit < 0 || spec.offset < 0) {
        throw std::invalid_argument(
            "group key Top-N limit and offset must be non-negative");
    }
    if (spec.limit > std::numeric_limits<int64_t>::max() - spec.offset) {
        throw std::overflow_error(
            "group key Top-N limit plus offset exceeds signed 64-bit range");
    }

    const auto group_count = StringGroupCount(state);
    if (spec.offset > group_count) {
        throw std::out_of_range(
            "group key Top-N offset is past the active dense-id range");
    }
    const auto selected_count =
        std::min(spec.limit, group_count - spec.offset);
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (selected_count == 0) {
        return at::empty({0}, long_options);
    }
    AdmitLivePayload(
        state, ConservativeStringTopNPayload(state, selected_count),
        "string Top-N");
    RefreshStringSortedDenseIds(state);
    const bool has_null = state->null_group_id >= 0;
    const auto valid_count = state->string_sorted_dense_ids.numel();
    if (valid_count + (has_null ? 1 : 0) != group_count) {
        throw std::runtime_error(
            "string group key sorted rank and dense arena are inconsistent");
    }
    const auto window_start = spec.offset;
    const auto window_end = window_start + selected_count;
    const int64_t valid_logical_start =
        has_null && spec.nulls_first != 0 ? 1 : 0;
    const auto valid_logical_end = valid_logical_start + valid_count;
    const auto valid_window_start =
        std::max<int64_t>(window_start, valid_logical_start);
    const auto valid_window_end =
        std::min<int64_t>(window_end, valid_logical_end);
    const int64_t null_position =
        !has_null ? -1 : (spec.nulls_first != 0 ? 0 : valid_count);

    std::vector<at::Tensor> pieces;
    pieces.reserve(2);
    const auto append_null_if_selected = [&]() {
        if (has_null && window_start <= null_position &&
            null_position < window_end) {
            pieces.push_back(
                at::full({1}, state->null_group_id, long_options));
        }
    };
    const auto append_valid_window = [&]() {
        if (valid_window_start >= valid_window_end) {
            return;
        }
        const auto local_start =
            valid_window_start - valid_logical_start;
        const auto local_count = valid_window_end - valid_window_start;
        if (spec.descending == 0) {
            pieces.push_back(state->string_sorted_dense_ids.narrow(
                0, local_start, local_count));
        } else {
            const auto source_start =
                valid_count - local_start - local_count;
            pieces.push_back(state->string_sorted_dense_ids
                                 .narrow(0, source_start, local_count)
                                 .flip({0}));
        }
    };
    if (has_null && spec.nulls_first != 0) {
        append_null_if_selected();
        append_valid_window();
    } else {
        append_valid_window();
        append_null_if_selected();
    }
    if (pieces.empty()) {
        throw std::runtime_error(
            "string group key Top-N selected window is unexpectedly empty");
    }
    auto selected = pieces.size() == 1 ? pieces.front().contiguous()
                                       : at::cat(pieces, 0).contiguous();
    if (selected.numel() != selected_count) {
        throw std::runtime_error(
            "string group key Top-N selected window has inconsistent length");
    }
    return selected;
}

at::Tensor ApplyFingerprintMask(const at::Tensor &fingerprint, int32_t bits) {
    if (bits == 64) {
        return fingerprint;
    }
    if (bits == 0) {
        return at::zeros_like(fingerprint);
    }
    const auto mask = static_cast<int64_t>((uint64_t {1} << bits) - 1);
    return fingerprint.bitwise_and(mask);
}

struct StringFingerprints {
    at::Tensor primary;
    at::Tensor secondary;
    at::Tensor lengths;
};

StringFingerprints BuildStringFingerprints(tqex_group_key_state *state,
                                           const ResidentStringSlices &strings) {
    const auto &starts = strings.starts;
    const auto &lengths = strings.lengths;
    const auto device = starts.device();
    const auto row_count = starts.numel();
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return {at::empty({0}, long_options), at::empty({0}, long_options), lengths};
    }
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (device.is_cuda()) {
        at::Tensor primary;
        at::Tensor secondary;
        RunRocmStringFingerprints(starts, lengths, strings.bytes, primary, secondary);
        return {ApplyFingerprintMask(primary, state->string_fingerprint_bits).contiguous(),
                ApplyFingerprintMask(secondary, state->string_fingerprint_bits).contiguous(),
                lengths};
    }
#endif
    auto primary = lengths * kFingerprintBase1;
    auto secondary = lengths * kFingerprintBase2;
    auto last_bases = (lengths - kStringRadixBytes).clamp_min(0);
    constexpr int64_t kFingerprintSamples = 9;
    for (int64_t sample = 0; sample < kFingerprintSamples; ++sample) {
        auto bases = at::floor_divide(
            last_bases * sample, kFingerprintSamples - 1);
        auto word = BuildRadixWordsAtOffsets(
            starts, lengths, strings.bytes, bases);
        primary = primary * kFingerprintBase1 + word;
        secondary = secondary * kFingerprintBase2 + word * (sample + 1);
    }
    return {ApplyFingerprintMask(primary, state->string_fingerprint_bits).contiguous(),
            ApplyFingerprintMask(secondary, state->string_fingerprint_bits).contiguous(),
            lengths.contiguous()};
}

at::Tensor StableArgsort(const at::Tensor &values, const at::Tensor &order) {
    if (order.numel() <= 1) {
        return order;
    }
    return order.index_select(
        0, at::argsort(values.index_select(0, order), true, -1, false));
}

at::Tensor RowsEqualRepresentatives(const ResidentStringSlices &strings,
                                    const at::Tensor &rows,
                                    const at::Tensor &representatives) {
    const auto pair_count = rows.numel();
    const auto device = strings.starts.device();
    if (pair_count == 0) {
        return at::empty(
            {0}, at::TensorOptions().dtype(at::kBool).device(device));
    }
    auto starts = strings.starts.index_select(0, rows);
    auto lengths = strings.lengths.index_select(0, rows);
    auto representative_starts = strings.starts.index_select(0, representatives);
    auto representative_lengths = strings.lengths.index_select(0, representatives);
    auto equal = lengths.eq(representative_lengths);
    auto compare_lengths = at::minimum(lengths, representative_lengths);
    const auto total_bytes = compare_lengths.sum().item<int64_t>();
    if (total_bytes > 0) {
        const auto long_options =
            at::TensorOptions().dtype(at::kLong).device(device);
        auto pair_ids = at::repeat_interleave(
            at::arange(pair_count, long_options), compare_lengths);
        auto prefix = at::cumsum(compare_lengths, 0) - compare_lengths;
        auto within = at::arange(total_bytes, long_options) -
                      at::repeat_interleave(prefix, compare_lengths);
        auto source_positions = starts.index_select(0, pair_ids) + within;
        auto representative_positions =
            representative_starts.index_select(0, pair_ids) + within;
        auto mismatches = strings.bytes.index_select(0, source_positions)
                              .ne(strings.bytes.index_select(
                                  0, representative_positions));
        auto mismatch_counts = at::zeros({pair_count}, long_options);
        mismatch_counts.scatter_add_(
            0, pair_ids, mismatches.to(at::kLong));
        equal &= mismatch_counts.eq(0);
    }
    return equal;
}

ResidentStringBuffer ConcatenateLocalStrings(const ResidentStringBuffer &left,
                                             const ResidentStringBuffer &right) {
    if (left.offsets.numel() == 1) {
        return right;
    }
    if (right.offsets.numel() == 1) {
        return left;
    }
    return {
        at::cat({left.offsets,
                 right.offsets.narrow(0, 1, right.offsets.numel() - 1) +
                     left.bytes.numel()},
                0),
        at::cat({left.bytes, right.bytes}, 0),
    };
}

struct LocalStringEncodeResult {
    at::Tensor codes;
    ResidentStringBuffer categories;
    StringFingerprints fingerprints;
    at::Tensor first_valid_rows;
    bool primary_sorted;
};

LocalStringEncodeResult EncodeLocalStrings(tqex_group_key_state *state,
                                           const ResidentStringSlices &strings,
                                           StringPhaseProfile *profile) {
    const auto started = ProfileClock::now();
    const auto device = strings.starts.device();
    const auto row_count = strings.starts.numel();
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
    auto fingerprint_started = ProfileClock::now();
    auto row_fingerprints = BuildStringFingerprints(state, strings);
    if (profile) {
        profile->fingerprint_ms += ElapsedMilliseconds(fingerprint_started);
    }
#if defined(TQEX_ROCM_STRING_KERNELS)
    const bool use_row_kernel = device.is_cuda();
    if (use_row_kernel) {
        auto first = TryRocmLocalRepresentatives(strings.starts, strings.lengths, strings.bytes,
                                                row_fingerprints.primary);
        if (first.defined()) {
            auto first_mask = first.eq(at::arange(row_count, long_options));
            auto representatives = SelectRows(first_mask);
            auto codes = at::cumsum(first_mask, 0, at::kLong).index_select(0, first) - 1;
            auto categories = GatherStrings(strings, representatives);
            StringFingerprints fingerprints{
                row_fingerprints.primary.index_select(0, representatives),
                row_fingerprints.secondary.index_select(0, representatives),
                row_fingerprints.lengths.index_select(0, representatives)};
            if (profile) {
                profile->local_fingerprint_groups += representatives.numel();
                profile->local_encode_ms += ElapsedMilliseconds(started);
            }
            return {std::move(codes), std::move(categories), std::move(fingerprints),
                    std::move(representatives), false};
        }
    }
#else
    constexpr bool use_row_kernel = false;
#endif
    auto unique_result = at::_unique2(
        row_fingerprints.primary, true, true, !use_row_kernel);
    auto group_by_row = std::get<1>(unique_result).to(at::kLong);
    const auto group_count = std::get<0>(unique_result).numel();
    auto row_indices = at::arange(row_count, long_options);
    auto group_first = at::full({group_count}, row_count, long_options);
    group_first.scatter_reduce_(0, group_by_row, row_indices, "amin", false);
    at::Tensor row_exact;
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (use_row_kernel) {
        row_exact = RunRocmStringGroupEquality(
            strings.starts, strings.lengths, strings.bytes, group_by_row, group_first);
    } else
#endif
    {
        const auto &counts = std::get<2>(unique_result);
        auto duplicate_rows = SelectRows(counts.gt(1).index_select(0, group_by_row));
        row_exact = at::ones(
            {row_count}, at::TensorOptions().dtype(at::kBool).device(device));
        if (duplicate_rows.numel() > 0) {
            auto duplicate_groups = group_by_row.index_select(0, duplicate_rows);
            row_exact.index_copy_(0, duplicate_rows, RowsEqualRepresentatives(
                strings, duplicate_rows, group_first.index_select(0, duplicate_groups)));
        }
    }
    auto collision_counts = at::zeros({group_count}, long_options);
    collision_counts.scatter_add_(0, group_by_row, (~row_exact).to(at::kLong));
    auto collision_groups = collision_counts.gt(0);
    auto clean_groups = ~collision_groups;

    auto clean_group_ids = SelectRows(clean_groups);
    auto clean_count = clean_group_ids.numel();
    auto clean_code_by_group = at::full({group_count}, -1, long_options);
    clean_code_by_group.index_copy_(
        0, clean_group_ids, at::arange(clean_count, long_options));
    auto clean_row_mask = clean_groups.index_select(0, group_by_row);
    auto clean_rows = SelectRows(clean_row_mask);
    auto codes = at::empty({row_count}, long_options);
    if (clean_rows.numel() > 0) {
        codes.index_copy_(
            0, clean_rows,
            clean_code_by_group.index_select(
                0, group_by_row.index_select(0, clean_rows)));
    }
    auto clean_representatives = group_first.index_select(0, clean_group_ids);
    auto clean_categories = GatherStrings(strings, clean_representatives);

    auto collision_rows = SelectRows(~clean_row_mask);
    auto collision_categories = EmptyStringBuffer(device);
    auto collision_codes = at::empty({0}, long_options);
    auto collision_representatives = at::empty({0}, long_options);
    if (collision_rows.numel() > 0) {
        auto collision_strings = GatherStrings(strings, collision_rows);
        auto collision_encoded = ExactLexEncode(collision_strings, profile);
        collision_codes = collision_encoded.codes;
        collision_representatives =
            collision_rows.index_select(0, collision_encoded.representatives);
        collision_categories = GatherStrings(
            collision_strings.offsets, collision_strings.bytes,
            collision_encoded.representatives);
        codes.index_copy_(0, collision_rows, collision_codes + clean_count);
    }

    auto category_representatives = at::cat(
        {clean_representatives, collision_representatives}, 0);
    StringFingerprints category_fingerprints {
        row_fingerprints.primary.index_select(0, category_representatives),
        row_fingerprints.secondary.index_select(0, category_representatives),
        row_fingerprints.lengths.index_select(0, category_representatives),
    };
    if (profile) {
        profile->local_fingerprint_groups += group_count;
        profile->local_collision_rows += collision_rows.numel();
        profile->local_encode_ms += ElapsedMilliseconds(started);
    }
    // Non-colliding representatives follow _unique2's signed primary order.
    // Appended lexical collision groups do not carry that ordering proof.
    return {codes,
            ConcatenateLocalStrings(clean_categories, collision_categories),
            std::move(category_fingerprints),
            std::move(category_representatives), collision_rows.numel() == 0};
}

StringLookupRun MakeLookupRun(at::Tensor primary, at::Tensor secondary,
                              at::Tensor lengths, at::Tensor dense_ids, bool primary_sorted = false) {
    const auto row_count = dense_ids.numel();
    if (primary.numel() != row_count || secondary.numel() != row_count ||
        lengths.numel() != row_count) {
        throw std::invalid_argument("string lookup run columns have different lengths");
    }
    if (primary_sorted) {
        return {std::move(primary), std::move(secondary), std::move(lengths), std::move(dense_ids), row_count};
    }
    auto order = at::arange(
        row_count, at::TensorOptions().dtype(at::kLong).device(dense_ids.device()));
    // Lookup narrows ranges with searchsorted(primary), then checks secondary,
    // length, and full bytes explicitly.  Only primary must be sorted; the
    // other two stable refinements only add work to every LSM merge.
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (row_count > 1 && primary.is_cuda()) {
        auto sorted = at::empty_like(primary);
        auto indices = at::empty_like(order);
        RunRocmRunSort(primary, order, sorted, indices);
        return {std::move(sorted), secondary.index_select(0, indices),
                lengths.index_select(0, indices), dense_ids.index_select(0, indices), row_count};
    }
#endif
    order = StableArgsort(primary, order);
    return {primary.index_select(0, order), secondary.index_select(0, order),
            lengths.index_select(0, order), dense_ids.index_select(0, order),
            row_count};
}

StringLookupRun MergeLookupRuns(const StringLookupRun &left,
                                const StringLookupRun &right) {
    if (left.row_count == 0) {
        return right;
    }
    if (right.row_count == 0) {
        return left;
    }
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (left.primary.is_cuda()) {
        auto input = [](const StringLookupRun &r) -> RocmLookupRunInput {
            return {r.primary.const_data_ptr<int64_t>(), r.secondary.const_data_ptr<int64_t>(),
                    r.lengths.const_data_ptr<int64_t>(), r.dense_ids.const_data_ptr<int64_t>(), r.row_count};
        };
        const auto count = left.row_count + right.row_count;
        const auto opts = left.primary.options();
        StringLookupRun out{at::empty({count}, opts), at::empty({count}, opts),
                            at::empty({count}, opts), at::empty({count}, opts), count};
        RunRocmMergeRuns(input(left), input(right),
                         {out.primary.data_ptr<int64_t>(), out.secondary.data_ptr<int64_t>(),
                          out.lengths.data_ptr<int64_t>(), out.dense_ids.data_ptr<int64_t>()}, left.primary.get_device());
        return out;
    }
#endif
    return MakeLookupRun(at::cat({left.primary, right.primary}, 0),
                         at::cat({left.secondary, right.secondary}, 0),
                         at::cat({left.lengths, right.lengths}, 0),
                         at::cat({left.dense_ids, right.dense_ids}, 0));
}

void InsertLookupRun(tqex_group_key_state *state, StringLookupRun run) {
    if (run.row_count == 0) {
        return;
    }
    auto carry = std::move(run);
    for (size_t level = 0;; ++level) {
        if (level >= state->string_lookup_levels.size()) {
            state->string_lookup_levels.push_back(std::move(carry));
            return;
        }
        auto &slot = state->string_lookup_levels[level];
        if (slot.row_count == 0) {
            slot = std::move(carry);
            return;
        }
        carry = MergeLookupRuns(slot, carry);
        slot = StringLookupRun {};
    }
}

at::Tensor BuildRadixWords(const at::Tensor &starts, const at::Tensor &lengths,
                           const at::Tensor &bytes, int64_t base) {
    const auto row_count = starts.numel();
    const auto device = starts.device();
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return at::empty({0}, long_options);
    }
    auto offsets = at::arange(kStringRadixBytes, long_options);
    auto positions = starts.reshape({-1, 1}) + offsets.reshape({1, -1}) + base;
    auto valid = offsets.reshape({1, -1}) <
                 (lengths - base).clamp_min(0).reshape({-1, 1});
    auto safe_bytes = bytes.numel() == 0
                          ? at::zeros({1},
                                      at::TensorOptions().dtype(at::kByte).device(device))
                          : bytes;
    auto characters = safe_bytes
                          .index_select(
                              0, positions.clamp(0, safe_bytes.numel() - 1).reshape({-1}))
                          .reshape({row_count, kStringRadixBytes})
                          .to(at::kLong);
    auto words = at::zeros({row_count}, long_options);
    for (int64_t index = 0; index < kStringRadixBytes; ++index) {
        auto digit = (characters.select(1, index) + 1) *
                     valid.select(1, index).to(at::kLong);
        words = words * kStringRadix + digit;
    }
    return words;
}

at::Tensor BuildRadixWordsAtOffsets(const at::Tensor &starts,
                                    const at::Tensor &lengths,
                                    const at::Tensor &bytes,
                                    const at::Tensor &bases) {
    const auto row_count = starts.numel();
    const auto device = starts.device();
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return at::empty({0}, long_options);
    }
    auto offsets = at::arange(kStringRadixBytes, long_options);
    auto positions = starts.reshape({-1, 1}) + bases.reshape({-1, 1}) +
                     offsets.reshape({1, -1});
    auto valid = offsets.reshape({1, -1}) <
                 (lengths - bases).clamp_min(0).reshape({-1, 1});
    auto safe_bytes = bytes.numel() == 0
                          ? at::zeros(
                                {1},
                                at::TensorOptions().dtype(at::kByte).device(device))
                          : bytes;
    auto characters = safe_bytes
                          .index_select(
                              0, positions.clamp(0, safe_bytes.numel() - 1)
                                     .reshape({-1}))
                          .reshape({row_count, kStringRadixBytes})
                          .to(at::kLong);
    auto words = at::zeros({row_count}, long_options);
    for (int64_t index = 0; index < kStringRadixBytes; ++index) {
        auto digit = (characters.select(1, index) + 1) *
                     valid.select(1, index).to(at::kLong);
        words = words * kStringRadix + digit;
    }
    return words;
}

at::Tensor ExactCandidateMatches(const tqex_group_key_state *state,
                                 const ResidentStringBuffer &queries,
                                 const at::Tensor &query_ids,
                                 const at::Tensor &dense_ids) {
    const auto pair_count = query_ids.numel();
    auto matches = at::ones(
        {pair_count},
        at::TensorOptions().dtype(at::kBool).device(state->device));
    if (pair_count == 0) {
        return matches;
    }
    auto query_starts = queries.offsets.index_select(0, query_ids);
    auto query_lengths = queries.offsets.index_select(0, query_ids + 1) - query_starts;
    auto dense_starts = state->string_dense_offsets.index_select(0, dense_ids);
    auto dense_lengths =
        state->string_dense_offsets.index_select(0, dense_ids + 1) - dense_starts;
    matches &= query_lengths.eq(dense_lengths);
    auto compare_lengths = at::minimum(query_lengths, dense_lengths);
    const auto total_bytes = compare_lengths.sum().item<int64_t>();
    if (total_bytes > 0) {
        const auto long_options =
            at::TensorOptions().dtype(at::kLong).device(state->device);
        auto pair_ids = at::repeat_interleave(
            at::arange(pair_count, long_options), compare_lengths);
        auto prefix = at::cumsum(compare_lengths, 0) - compare_lengths;
        auto within = at::arange(total_bytes, long_options) -
                      at::repeat_interleave(prefix, compare_lengths);
        auto query_positions = query_starts.index_select(0, pair_ids) + within;
        auto dense_positions = dense_starts.index_select(0, pair_ids) + within;
        auto mismatches = queries.bytes.index_select(0, query_positions)
                              .ne(state->string_dense_bytes.index_select(
                                  0, dense_positions));
        auto mismatch_counts = at::zeros({pair_count}, long_options);
        mismatch_counts.scatter_add_(
            0, pair_ids, mismatches.to(at::kLong));
        matches &= mismatch_counts.eq(0);
    }
    return matches;
}

at::Tensor LookupExistingDenseIds(const tqex_group_key_state *state,
                                  const ResidentStringBuffer &queries,
                                  const StringFingerprints &fingerprints,
                                  StringPhaseProfile *profile = nullptr) {
    const auto query_count = queries.offsets.numel() - 1;
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto matched_dense_ids = at::full({query_count}, -1, long_options);
#if defined(TQEX_ROCM_STRING_KERNELS)
    if (state->device.is_cuda() && query_count > 0) {
        const RocmStringLookupView query_view{
            fingerprints.primary.const_data_ptr<int64_t>(), fingerprints.secondary.const_data_ptr<int64_t>(),
            queries.offsets.const_data_ptr<int64_t>(), queries.bytes.const_data_ptr<uint8_t>(), query_count};
        at::Tensor counts;
        if (profile && profile->enabled) {
            counts = at::zeros({2}, long_options);
        }
        bool probed = false;
        for (const auto &run : state->string_lookup_levels) {
            if (!run.row_count) {
                continue;
            }
            const RocmStringLookupView run_view{
                run.primary.const_data_ptr<int64_t>(), run.secondary.const_data_ptr<int64_t>(),
                state->string_dense_offsets.const_data_ptr<int64_t>(),
                state->string_dense_bytes.const_data_ptr<uint8_t>(), run.row_count};
            RunRocmStringLookup(query_view, run_view, run.lengths.const_data_ptr<int64_t>(),
                                run.dense_ids.const_data_ptr<int64_t>(), matched_dense_ids,
                                counts.defined() ? &counts : nullptr);
            probed = true;
        }
        if (probed && matched_dense_ids.min().item<int64_t>() < -1) {
            throw std::runtime_error("string fingerprint run contains duplicate exact keys");
        }
        if (counts.defined()) {
            const auto cpu = counts.cpu();
            profile->lookup_candidates += cpu.const_data_ptr<int64_t>()[0];
            profile->exact_candidates += cpu.const_data_ptr<int64_t>()[1];
        }
        return matched_dense_ids;
    }
#endif
    for (const auto &run : state->string_lookup_levels) {
        if (run.row_count == 0) {
            continue;
        }
        auto unresolved = SelectRows(matched_dense_ids.lt(0));
        if (unresolved.numel() == 0) {
            break;
        }
        auto query_primary = fingerprints.primary.index_select(0, unresolved);
        auto lower = at::searchsorted(run.primary, query_primary);
        auto upper = at::searchsorted(run.primary, query_primary, false, true);
        auto counts = upper - lower;
        const auto candidate_count = counts.sum().item<int64_t>();
        if (profile) {
            profile->lookup_candidates += candidate_count;
        }
        if (candidate_count == 0) {
            continue;
        }
        auto unresolved_positions = at::arange(unresolved.numel(), long_options);
        auto repeated_positions = at::repeat_interleave(unresolved_positions, counts);
        auto repeated_prefix = at::repeat_interleave(at::cumsum(counts, 0) - counts,
                                                     counts);
        auto within_range = at::arange(candidate_count, long_options) - repeated_prefix;
        auto run_positions = lower.index_select(0, repeated_positions) + within_range;
        auto query_ids = unresolved.index_select(0, repeated_positions);

        auto fingerprint_match =
            run.secondary.index_select(0, run_positions)
                    .eq(fingerprints.secondary.index_select(0, query_ids)) &
            run.lengths.index_select(0, run_positions)
                    .eq(fingerprints.lengths.index_select(0, query_ids));
        auto fingerprint_pairs = SelectRows(fingerprint_match);
        if (profile) {
            profile->exact_candidates += fingerprint_pairs.numel();
        }
        if (fingerprint_pairs.numel() == 0) {
            continue;
        }
        query_ids = query_ids.index_select(0, fingerprint_pairs);
        auto candidate_dense_ids =
            run.dense_ids.index_select(
                0, run_positions.index_select(0, fingerprint_pairs));
        auto exact_pairs = SelectRows(
            ExactCandidateMatches(state, queries, query_ids, candidate_dense_ids));
        if (exact_pairs.numel() > 0) {
            auto exact_query_ids = query_ids.index_select(0, exact_pairs);
            auto exact_match_counts = at::zeros({query_count}, long_options);
            exact_match_counts.scatter_add_(
                0, exact_query_ids,
                at::ones({exact_query_ids.numel()}, long_options));
            if (exact_match_counts.gt(1).any().item<bool>()) {
                throw std::runtime_error(
                    "string fingerprint run contains duplicate exact keys");
            }
            matched_dense_ids.index_copy_(
                0, exact_query_ids,
                candidate_dense_ids.index_select(0, exact_pairs));
        }
    }
    return matched_dense_ids;
}

int64_t GeometricCapacity(int64_t current, int64_t required, int64_t minimum) {
    auto capacity = std::max(current, minimum);
    while (capacity < required) {
        if (capacity > std::numeric_limits<int64_t>::max() / 2) {
            throw std::overflow_error("string arena capacity exceeds signed 64-bit range");
        }
        capacity *= 2;
    }
    return capacity;
}

int64_t StringArenaGrowthOverlapPayload(const tqex_group_key_state *state,
                                        int64_t required_groups,
                                        int64_t required_bytes) {
    auto payload = PersistentPayloadBytes(state);
    const auto required_offsets = SaturatingAdd(required_groups, 1);
    if (required_offsets > state->string_dense_offsets.numel()) {
        const auto new_capacity = GeometricCapacity(
            state->string_dense_offsets.numel(), required_offsets, 16);
        // The old arena is already part of payload. Count the new allocation as
        // well because copy-and-swap keeps both logical tensor payloads live.
        payload = SaturatingAdd(
            payload,
            SaturatingMultiply(
                new_capacity, static_cast<int64_t>(sizeof(int64_t))));
    }
    if (required_bytes > state->string_dense_bytes.numel()) {
        const auto new_capacity = GeometricCapacity(
            state->string_dense_bytes.numel(), required_bytes, 64);
        payload = SaturatingAdd(payload, new_capacity);
    }
    return payload;
}

int64_t ConservativeStringEncodePayload(const tqex_group_key_state *state,
                                        int64_t row_count,
                                        int64_t input_bytes) {
    if (row_count == 0) {
        return PersistentPayloadBytes(state);
    }
    const auto old_groups = StringGroupCount(state);
    const auto worst_groups = SaturatingAdd(old_groups, row_count);
    const auto worst_bytes =
        SaturatingAdd(state->string_dense_byte_size, input_bytes);
    auto payload = StringArenaGrowthOverlapPayload(
        state, worst_groups, worst_bytes);

    // Logical tensor upper bound for the resident string pipeline. Per-row and
    // per-byte factors cover both sides of every GatherStrings copy, all
    // base-257 matrices and stable-sort products in ExactLexEncode, the nine
    // sampled fingerprint passes, local category materialization, and the four
    // INT64 columns of new/merged LSM lookup runs. Candidate and exact-byte
    // products cover the deliberately adversarial all-fingerprints-collide
    // case. Loop temporaries do not accumulate across radix rounds.
    payload = SaturatingAdd(
        payload, SaturatingMultiply(SaturatingAdd(row_count, 1), 8192));
    payload = SaturatingAdd(
        payload, SaturatingMultiply(SaturatingAdd(input_bytes, 1), 128));
    payload = SaturatingAdd(
        payload,
        SaturatingMultiply(SaturatingAdd(worst_groups, 1), 512));
    payload = SaturatingAdd(
        payload,
        SaturatingMultiply(
            SaturatingMultiply(row_count, old_groups), 512));
    payload = SaturatingAdd(
        payload,
        SaturatingMultiply(
            SaturatingMultiply(input_bytes, old_groups), 64));
    return payload;
}

int64_t ConservativeStringTopNPayload(const tqex_group_key_state *state,
                                      int64_t selected_count) {
    auto payload = PersistentPayloadBytes(state);
    const auto group_count = StringGroupCount(state);
    const bool cache_valid =
        state->string_sorted_group_count == group_count &&
        state->string_sorted_dense_ids.defined() &&
        state->string_sorted_dense_ids.numel() ==
            group_count - (state->null_group_id >= 0 ? 1 : 0);
    if (cache_valid) {
        // narrow/flip/cat/contiguous and the final CPU copy can coexist.
        return SaturatingAdd(
            payload,
            SaturatingMultiply(SaturatingAdd(selected_count, 1), 64));
    }

    // The old (possibly stale) sorted rank remains live until replacement.
    // Count a complete new rank, full TCR gather, and the exact base-257
    // ordering workspace. The byte coefficient includes gather destination,
    // owner/source position vectors, and gathered byte payload.
    payload = SaturatingAdd(
        payload, SaturatingMultiply(SaturatingAdd(group_count, 1), 8192));
    payload = SaturatingAdd(
        payload,
        SaturatingMultiply(
            SaturatingAdd(state->string_dense_byte_size, 1), 256));
    payload = SaturatingAdd(
        payload, SaturatingMultiply(SaturatingAdd(group_count, 1), 8));
    payload = SaturatingAdd(
        payload,
        SaturatingMultiply(SaturatingAdd(selected_count, 1), 64));
    return payload;
}

void EnforceStringPersistentLimits(const tqex_group_key_state *state,
                                   int64_t appended_groups,
                                   int64_t appended_bytes) {
    const auto required_groups =
        SaturatingAdd(StringGroupCount(state), appended_groups);
    if (required_groups > state->max_groups) {
        throw std::runtime_error(
            "group key group count " + std::to_string(required_groups) +
            " exceeds max_groups " + std::to_string(state->max_groups));
    }
    const auto required_bytes =
        SaturatingAdd(state->string_dense_byte_size, appended_bytes);
    if (required_bytes > state->max_string_bytes) {
        throw std::runtime_error(
            "group key string bytes " + std::to_string(required_bytes) +
            " exceeds max_string_bytes " +
            std::to_string(state->max_string_bytes));
    }
}

void EnsureStringArenaCapacity(tqex_group_key_state *state,
                               int64_t required_groups,
                               int64_t required_bytes) {
    const auto required_offsets = required_groups + 1;
    if (state->string_dense_offsets.numel() < required_offsets) {
        const auto capacity = GeometricCapacity(
            state->string_dense_offsets.numel(), required_offsets, 16);
        auto grown = at::empty(
            {capacity},
            at::TensorOptions().dtype(at::kLong).device(state->device));
        grown.narrow(0, 0, state->string_dense_count + 1)
            .copy_(state->string_dense_offsets.narrow(
                0, 0, state->string_dense_count + 1));
        state->string_dense_offsets = std::move(grown);
    }
    if (state->string_dense_bytes.numel() < required_bytes) {
        const auto capacity = GeometricCapacity(
            state->string_dense_bytes.numel(), required_bytes, 64);
        auto grown = at::empty(
            {capacity},
            at::TensorOptions().dtype(at::kByte).device(state->device));
        if (state->string_dense_byte_size > 0) {
            grown.narrow(0, 0, state->string_dense_byte_size)
                .copy_(state->string_dense_bytes.narrow(
                    0, 0, state->string_dense_byte_size));
        }
        state->string_dense_bytes = std::move(grown);
    }
}

void AppendDenseStrings(tqex_group_key_state *state,
                        const ResidentStringBuffer &strings) {
    const auto appended_groups = strings.offsets.numel() - 1;
    const auto appended_bytes = strings.bytes.numel();
    if (appended_groups == 0) {
        return;
    }
    const auto new_group_count = state->string_dense_count + appended_groups;
    const auto new_byte_size = state->string_dense_byte_size + appended_bytes;
    EnsureStringArenaCapacity(state, new_group_count, new_byte_size);
    state->string_dense_offsets
        .narrow(0, state->string_dense_count + 1, appended_groups)
        .copy_(strings.offsets.narrow(0, 1, appended_groups) +
               state->string_dense_byte_size);
    if (appended_bytes > 0) {
        state->string_dense_bytes
            .narrow(0, state->string_dense_byte_size, appended_bytes)
            .copy_(strings.bytes);
    }
    state->string_dense_count = new_group_count;
    state->string_dense_byte_size = new_byte_size;
    state->string_sorted_dense_ids = at::Tensor();
    state->string_sorted_group_count = -1;
}

at::Tensor EncodeStringsResidentRaw(
    tqex_group_key_state *state, const TqexBatchColumn &column,
    const at::Tensor &selection, int64_t row_count,
    bool &persistent_update_started) {
    ValidateResidentStringColumn(column, state->device, row_count);
    StringPhaseProfile profile;
    profile.enabled = StringProfilingEnabled();
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(state->device);
    auto selected_rows = SelectRows(selection);
    const int64_t selected_count = selected_rows.numel();
    profile.input_rows = selected_count;
    int64_t selected_bytes = column.bytes.numel();
    if (selected_count == 0) {
        selected_bytes = 0;
    } else if (selected_count < row_count) {
        auto sel_starts = column.offsets.index_select(0, selected_rows);
        auto sel_ends = column.offsets.index_select(0, selected_rows + 1);
        selected_bytes = (sel_ends - sel_starts).sum().item<int64_t>();
    }
    AdmitLivePayload(
        state,
        selected_count == 0
            ? SaturatingAdd(PersistentPayloadBytes(state),
                            SaturatingMultiply(row_count, 16))
            : SaturatingAdd(
                  ConservativeStringEncodePayload(state, selected_count, selected_bytes),
                  SaturatingMultiply(row_count, 16)),
        "string encode");
    auto output = at::zeros({row_count}, long_options);
    if (selected_count == 0) {
        EmitStringProfile(profile);
        return output;
    }

    auto validity = LoadResidentValidity(column, state->device, row_count).to(at::kBool);
    auto selected_validity = validity.index_select(0, selected_rows);
    auto valid_positions = SelectRows(selected_validity);
    auto null_positions = SelectRows(~selected_validity);
    auto valid_rows = selected_rows.index_select(0, valid_positions);
    auto selected_dense_ids = at::zeros({selected_rows.numel()}, long_options);

    auto local_codes = at::empty({0}, long_options);
    bool local_primary_sorted = false;
    auto local_categories = EmptyStringBuffer(state->device);
    StringFingerprints fingerprints {
        at::empty({0}, long_options),
        at::empty({0}, long_options),
        at::empty({0}, long_options),
    };
    auto dense_ids_by_local_category = at::empty({0}, long_options);
    auto first_positions_by_local_category = at::empty({0}, long_options);
    auto new_local_categories = at::empty({0}, long_options);
    if (valid_rows.numel() > 0) {
        // Borrow input bytes; only representatives and collision buckets are packed.
        auto starts = column.offsets.index_select(0, valid_rows);
        auto lengths = column.offsets.index_select(0, valid_rows + 1) - starts;
        ResidentStringSlices local {std::move(starts), std::move(lengths), column.bytes};
        auto local_encoded = EncodeLocalStrings(state, local, &profile);
        local_primary_sorted = local_encoded.primary_sorted;
        local_codes = std::move(local_encoded.codes);
        local_categories = std::move(local_encoded.categories);
        fingerprints = std::move(local_encoded.fingerprints);
        auto lookup_started = ProfileClock::now();
        dense_ids_by_local_category =
            LookupExistingDenseIds(state, local_categories, fingerprints, &profile);
        profile.lookup_ms += ElapsedMilliseconds(lookup_started);
        new_local_categories = SelectRows(dense_ids_by_local_category.lt(0));
        if (new_local_categories.numel() > 0) {
            // Map compact valid-row indices back to selected-row positions
            // before interleaving new valid keys with the first NULL.
            first_positions_by_local_category =
                valid_positions.index_select(0, local_encoded.first_valid_rows);
        }
    }

    const bool create_null = state->null_group_id < 0 && null_positions.numel() > 0;
    int64_t appended_bytes = 0;
    if (new_local_categories.numel() > 0) {
        auto new_starts = local_categories.offsets.index_select(
            0, new_local_categories);
        auto new_ends = local_categories.offsets.index_select(
            0, new_local_categories + 1);
        appended_bytes = (new_ends - new_starts).sum().item<int64_t>();
    }
    EnforceStringPersistentLimits(
        state, new_local_categories.numel() + (create_null ? 1 : 0),
        appended_bytes);
    auto candidate_tokens = new_local_categories;
    auto candidate_positions = new_local_categories.numel() == 0
                                   ? at::empty({0}, long_options)
                                   : first_positions_by_local_category.index_select(
                                         0, new_local_categories);
    if (create_null) {
        candidate_tokens = at::cat({candidate_tokens, at::full({1}, -1, long_options)}, 0);
        candidate_positions = at::cat({candidate_positions, null_positions.narrow(0, 0, 1)}, 0);
    }

    if (candidate_tokens.numel() > 0) {
        // Count the unique candidate positions into selected-row order instead
        // of sorting them. See the numeric path above; the same discovery sort
        // is repeated for every resident string morsel.
        auto position_order = at::full({selected_rows.numel()}, -1, long_options);
        position_order.index_copy_(
            0, candidate_positions,
            at::arange(candidate_tokens.numel(), long_options));
        auto discovery_order = position_order.masked_select(position_order.ge(0));
        auto ordered_tokens = candidate_tokens.index_select(0, discovery_order);
        const auto dense_id_base = state->string_dense_count;
        auto ordered_dense_ids = at::arange(candidate_tokens.numel(), long_options) + dense_id_base;
        auto dense_ids_by_candidate = at::empty_like(ordered_dense_ids);
        dense_ids_by_candidate.index_copy_(0, discovery_order, ordered_dense_ids);

        auto valid_candidate_indices = SelectRows(candidate_tokens.ge(0));
        if (valid_candidate_indices.numel() > 0) {
            dense_ids_by_local_category.index_copy_(
                0, candidate_tokens.index_select(0, valid_candidate_indices),
                dense_ids_by_candidate.index_select(0, valid_candidate_indices));
        }
        if (create_null) {
            persistent_update_started = true;
            state->null_group_id = dense_ids_by_candidate
                                       .index_select(0, SelectRows(candidate_tokens.lt(0)))
                                       .item<int64_t>();
        }

        auto ordered_valid = ordered_tokens.ge(0);
        auto append_started = ProfileClock::now();
        persistent_update_started = true;
        ResidentStringBuffer ordered_categories;
        if (!create_null) {
            // The common all-valid path keeps the original single gather.
            ordered_categories = GatherStrings(
                local_categories.offsets, local_categories.bytes,
                ordered_tokens);
        } else {
            // local_categories only contains valid representatives. Gather
            // those rows first, then restore zero-length entries for NULL
            // candidates so dense IDs retain candidate order without indexing
            // an empty category buffer.
            auto valid_ordered_indices = SelectRows(ordered_valid);
            auto valid_ordered_tokens = ordered_tokens.index_select(
                0, valid_ordered_indices);
            auto valid_categories = GatherStrings(
                local_categories.offsets, local_categories.bytes,
                valid_ordered_tokens);
            auto ordered_lengths = at::zeros(
                {ordered_tokens.numel()}, long_options);
            if (valid_ordered_indices.numel() > 0) {
                auto valid_lengths = valid_categories.offsets.narrow(
                    0, 1, valid_ordered_indices.numel()) -
                    valid_categories.offsets.narrow(
                        0, 0, valid_ordered_indices.numel());
                ordered_lengths.index_copy_(
                    0, valid_ordered_indices, valid_lengths);
            }
            ordered_categories = ResidentStringBuffer {
                at::cat({at::zeros({1}, long_options),
                         at::cumsum(ordered_lengths, 0)}, 0),
                valid_categories.bytes,
            };
        }
        AppendDenseStrings(state, ordered_categories);
        if (InjectFailureAfterStringAppend()) {
            throw std::runtime_error(
                "injected group key failure after string arena append");
        }

        if (new_local_categories.numel() > 0) {
            InsertLookupRun(
                state,
                MakeLookupRun(
                    fingerprints.primary.index_select(0, new_local_categories),
                    fingerprints.secondary.index_select(0, new_local_categories),
                    fingerprints.lengths.index_select(0, new_local_categories),
                    dense_ids_by_local_category.index_select(
                        0, new_local_categories), local_primary_sorted));
        }
        profile.append_ms += ElapsedMilliseconds(append_started);
    }

    if (valid_rows.numel() > 0) {
        selected_dense_ids.index_copy_(
            0, valid_positions,
            dense_ids_by_local_category.index_select(0, local_codes));
    }
    if (null_positions.numel() > 0) {
        if (state->null_group_id < 0) {
            throw std::runtime_error("string NULL group was not assigned");
        }
        selected_dense_ids.index_fill_(0, null_positions, state->null_group_id);
    }
    output.index_copy_(0, selected_rows, selected_dense_ids);
    EmitStringProfile(profile);
    return output;
}

int64_t ConservativeDictionaryEncodePayload(
    const tqex_group_key_state *state, int64_t row_count,
    int64_t input_bytes, int64_t dictionary_cardinality) {
    const auto required_groups = SaturatingAdd(
        StringGroupCount(state), row_count);
    const auto required_bytes = SaturatingAdd(
        state->string_dense_byte_size, input_bytes);
    auto payload = StringArenaGrowthOverlapPayload(
        state, required_groups, required_bytes);
    if (!state->dictionary_code_to_dense.defined()) {
        payload = SaturatingAdd(
            payload, SaturatingMultiply(dictionary_cardinality, 8));
    }
    // Domain discovery keeps a BOOL observed bitmap and, when new codes are
    // present, an INT64 first-position table. Row-scaled terms below cover
    // the compact present-code/index tensors.
    payload = SaturatingAdd(
        payload, SaturatingMultiply(dictionary_cardinality, 9));
    payload = SaturatingAdd(payload, SaturatingMultiply(row_count, 192));
    payload = SaturatingAdd(payload, input_bytes);
    payload = SaturatingAdd(
        payload,
        tqex::string_tcr::GatherStringsWorkspaceBytes(input_bytes));
    payload = SaturatingAdd(
        payload,
        SaturatingMultiply(SaturatingAdd(state->string_dense_count, row_count),
                           24));
    return payload;
}

bool SameDictionaryDomain(const TqexDictionaryDomain &left,
                          const TqexDictionaryDomain &right) {
    return left.id == right.id &&
           left.cardinality == right.cardinality &&
           left.semantics == right.semantics;
}

at::Tensor EncodeStringsResidentDictionary(
    tqex_group_key_state *state, const TqexBatchColumn &column,
    const at::Tensor &selection, int64_t row_count,
    bool &persistent_update_started) {
    ValidateResidentStringColumn(column, state->device, row_count);
    const auto domain = TqexQueryDictionaryDomain(column);
    if (domain.semantics !=
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 ||
        !column.dictionary_codes.defined() ||
        column.dictionary_codes.scalar_type() != at::kInt ||
        column.dictionary_codes.device() != state->device ||
        column.dictionary_codes.numel() != row_count) {
        throw std::invalid_argument(
            "dictionary-bound string group key requires authoritative resident INT32 codes");
    }
    if (state->string_encoding_mode ==
            StringEncodingMode::AUTHORITATIVE_DICTIONARY &&
        !SameDictionaryDomain(state->dictionary_domain, domain)) {
        throw std::invalid_argument(
            "string group key dictionary domain mismatch");
    }
    const bool bind_domain =
        state->string_encoding_mode == StringEncodingMode::UNDECIDED;
    AdmitLivePayload(
        state,
        ConservativeDictionaryEncodePayload(
            state, row_count, column.bytes.numel(), domain.cardinality),
        "authoritative dictionary encode");

    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto output = at::zeros({row_count}, long_options);
    auto selected_rows = SelectRows(selection);
    if (selected_rows.numel() == 0) {
        if (bind_domain) {
            persistent_update_started = true;
            state->dictionary_code_to_dense =
                at::full({domain.cardinality}, -1, long_options);
            state->dictionary_dense_codes = at::empty({0}, long_options);
            state->dictionary_domain = domain;
            state->string_encoding_mode =
                StringEncodingMode::AUTHORITATIVE_DICTIONARY;
        }
        return output;
    }

    auto selected_validity =
        column.validity.index_select(0, selected_rows).to(at::kBool);
    auto valid_positions = SelectRows(selected_validity);
    auto null_positions = SelectRows(selected_validity.logical_not());
    auto valid_rows = selected_rows.index_select(0, valid_positions);
    auto valid_codes = column.dictionary_codes
                           .index_select(0, valid_rows)
                           .to(at::kLong);
    // GLOBAL_EXACT_BINARY_LEX_V1 is attachment-time proof: the public attach
    // validates every valid-row code, while the internal validated attach is
    // fed only by the finalized dictionary producer or projections of an
    // already validated domain. Rechecking the range here would add a host
    // synchronization to every grouped morsel before the resident LUT read.
    auto code_to_dense = bind_domain
                             ? at::full({domain.cardinality}, -1, long_options)
                             : state->dictionary_code_to_dense;

    auto new_codes = at::empty({0}, long_options);
    if (valid_codes.numel() > 0) {
        // The authoritative query dictionary already proves exact equality
        // and bounds every code. Mark its compact domain directly instead of
        // sorting the full morsel through _unique2. Warm morsels only perform
        // this bitmap probe and the final code-to-dense LUT lookup; VARCHAR
        // bytes are touched below solely for newly observed representatives.
        auto observed_codes = at::zeros(
            {domain.cardinality},
            at::TensorOptions().dtype(at::kBool).device(state->device));
        observed_codes.index_fill_(0, valid_codes, true);
        auto present_codes = SelectRows(observed_codes);
        auto present_dense_ids = code_to_dense.index_select(0, present_codes);
        auto new_present_indices = SelectRows(present_dense_ids.lt(0));
        if (new_present_indices.numel() > 0) {
            new_codes = present_codes.index_select(0, new_present_indices);
        }
    }

    auto new_valid_positions = at::empty({0}, long_options);
    if (new_codes.numel() > 0) {
        auto first_position_by_code = at::full(
            {domain.cardinality}, valid_codes.numel(), long_options);
        first_position_by_code.scatter_reduce_(
            0, valid_codes, at::arange(valid_codes.numel(), long_options),
            "amin", false);
        new_valid_positions =
            first_position_by_code.index_select(0, new_codes);
    }
    auto candidate_tokens = new_codes;
    auto candidate_positions = new_valid_positions.numel() == 0
                                   ? at::empty({0}, long_options)
                                   : valid_positions.index_select(
                                         0, new_valid_positions);
    auto candidate_rows = new_valid_positions.numel() == 0
                              ? at::empty({0}, long_options)
                              : valid_rows.index_select(
                                    0, new_valid_positions);
    const bool create_null =
        state->null_group_id < 0 && null_positions.numel() > 0;
    if (create_null) {
        candidate_tokens = at::cat(
            {candidate_tokens, at::full({1}, -1, long_options)}, 0);
        candidate_positions = at::cat(
            {candidate_positions, null_positions.narrow(0, 0, 1)}, 0);
        candidate_rows = at::cat(
            {candidate_rows,
             selected_rows.index_select(
                 0, null_positions.narrow(0, 0, 1))},
            0);
    }

    at::Tensor ordered_tokens = candidate_tokens;
    at::Tensor ordered_rows = candidate_rows;
    at::Tensor ordered_dense_ids = at::empty({0}, long_options);
    at::Tensor ordered_valid = at::empty(
        {0}, at::TensorOptions().dtype(at::kBool).device(state->device));
    ResidentStringBuffer representatives = EmptyStringBuffer(state->device);
    if (candidate_tokens.numel() > 0) {
        const auto next_groups =
            SaturatingAdd(StringGroupCount(state), candidate_tokens.numel());
        if (next_groups > state->max_groups) {
            throw std::runtime_error(
                "group key group count exceeds max_groups before dictionary mutation");
        }
        auto order = at::argsort(candidate_positions, true, -1, false);
        ordered_tokens = candidate_tokens.index_select(0, order);
        ordered_rows = candidate_rows.index_select(0, order);
        ordered_valid = ordered_tokens.ge(0);
        auto bounded_representatives = tqex::string_tcr::GatherStrings(
            column.offsets, column.bytes, ordered_rows, ordered_valid);
        representatives = ResidentStringBuffer {
            std::move(bounded_representatives.offsets),
            std::move(bounded_representatives.bytes)};
        if (representatives.bytes.numel() >
            state->max_string_bytes - state->string_dense_byte_size) {
            throw std::runtime_error(
                "group key string bytes exceed max_string_bytes before dictionary mutation");
        }
        ordered_dense_ids =
            at::arange(candidate_tokens.numel(), long_options) +
            StringGroupCount(state);
    }

    persistent_update_started = bind_domain || candidate_tokens.numel() > 0;
    if (bind_domain) {
        state->dictionary_code_to_dense = std::move(code_to_dense);
        state->dictionary_dense_codes = at::empty({0}, long_options);
        state->dictionary_domain = domain;
        state->string_encoding_mode =
            StringEncodingMode::AUTHORITATIVE_DICTIONARY;
    }
    auto &published_code_to_dense = state->dictionary_code_to_dense;
    if (candidate_tokens.numel() > 0) {
        AppendDenseStrings(state, representatives);
        auto valid_candidate_indices = SelectRows(ordered_valid);
        if (valid_candidate_indices.numel() > 0) {
            auto ordered_codes = ordered_tokens.index_select(
                0, valid_candidate_indices);
            auto valid_dense_ids = ordered_dense_ids.index_select(
                0, valid_candidate_indices);
            published_code_to_dense.index_copy_(0, ordered_codes,
                                                valid_dense_ids);
        }
        auto dense_codes = at::where(
            ordered_valid, ordered_tokens, at::zeros_like(ordered_tokens));
        state->dictionary_dense_codes = at::cat(
            {state->dictionary_dense_codes, dense_codes}, 0);
        if (create_null) {
            const auto null_index = SelectRows(ordered_valid.logical_not());
            state->null_group_id = ordered_dense_ids
                                       .index_select(0, null_index)
                                       .item<int64_t>();
        }
    }

    auto selected_dense_ids = at::zeros({selected_rows.numel()}, long_options);
    if (valid_positions.numel() > 0) {
        selected_dense_ids.index_copy_(
            0, valid_positions,
            published_code_to_dense.index_select(0, valid_codes));
    }
    if (null_positions.numel() > 0) {
        if (state->null_group_id < 0) {
            throw std::runtime_error(
                "dictionary string NULL group was not assigned");
        }
        selected_dense_ids.index_fill_(0, null_positions,
                                       state->null_group_id);
    }
    output.index_copy_(0, selected_rows, selected_dense_ids);
    return output;
}

at::Tensor EncodeStringsResident(
    tqex_group_key_state *state, const TqexBatchColumn &column,
    const at::Tensor &selection, int64_t row_count,
    bool &persistent_update_started) {
    const auto domain = TqexQueryDictionaryDomain(column);
    const bool authoritative =
        domain.semantics ==
        TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1;
    if (state->string_encoding_mode ==
        StringEncodingMode::AUTHORITATIVE_DICTIONARY) {
        if (!authoritative) {
            throw std::invalid_argument(
                "dictionary-bound string group key cannot consume raw or batch-local codes");
        }
        return EncodeStringsResidentDictionary(
            state, column, selection, row_count, persistent_update_started);
    }
    if (state->string_encoding_mode == StringEncodingMode::RAW_EXACT ||
        !authoritative) {
        auto result = EncodeStringsResidentRaw(
            state, column, selection, row_count, persistent_update_started);
        if (state->string_encoding_mode == StringEncodingMode::UNDECIDED) {
            state->string_encoding_mode = StringEncodingMode::RAW_EXACT;
        }
        return result;
    }
    return EncodeStringsResidentDictionary(
        state, column, selection, row_count, persistent_update_started);
}

std::unique_ptr<tqex_group_key_state> CreateGroupKeyState(
    int32_t scalar_type, int32_t device_index, bool resource_bounded,
    int64_t max_groups, int64_t max_string_bytes,
    int64_t max_live_payload_bytes) {
    if (!IsSupportedScalarType(scalar_type)) {
        throw std::invalid_argument("unsupported group key scalar type");
    }
    if (resource_bounded) {
        if (max_groups < 0 || max_string_bytes < 0 ||
            max_live_payload_bytes < 0) {
            throw std::invalid_argument(
                "bounded group key limits must be non-negative");
        }
        if (IsStringScalarType(scalar_type)) {
            // Constructor arena capacities are 16 INT64 offsets (including
            // the required zero sentinel) and 64 raw bytes. Reject before
            // allocating.
            constexpr int64_t kInitialStringPayloadBytes =
                16 * static_cast<int64_t>(sizeof(int64_t)) + 64;
            if (max_live_payload_bytes < kInitialStringPayloadBytes) {
                throw std::runtime_error(
                    "initial group key live payload 192 exceeds "
                    "max_live_payload_bytes " +
                    std::to_string(max_live_payload_bytes));
            }
        }
    }

    EnsureCpuThreadCap();
    auto device = ResolveDevice(device_index);
    if (!device.is_cpu()) {
        auto probe =
            at::empty({0}, at::TensorOptions().dtype(at::kByte).device(device));
        (void)probe;
    }
    auto created = std::make_unique<tqex_group_key_state>(device, scalar_type);
    created->resource_bounded = resource_bounded;
    created->max_groups = max_groups;
    created->max_string_bytes = max_string_bytes;
    created->max_live_payload_bytes = max_live_payload_bytes;
    if (IsStringScalarType(scalar_type)) {
        created->string_fingerprint_bits = ConfiguredFingerprintBits();
    }
    const auto initial_payload = PersistentPayloadBytes(created.get());
    AdmitLivePayload(created.get(), initial_payload, "creation");
    return created;
}

std::unique_ptr<tqex_group_key_unique_count_result> CreateUniqueCountResult(
    const tqex_batch_state *batch, int32_t key_slot,
    std::optional<int64_t> proven_zero_based_maximum = std::nullopt) {
    if (!batch) {
        throw std::invalid_argument("resident batch must not be null");
    }
    if (batch->row_count < 0 || !batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != batch->device ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "resident unique-count selection has an invalid layout");
    }
    if (key_slot < 0 ||
        static_cast<size_t>(key_slot) >= batch->columns.size()) {
        throw std::out_of_range(
            "resident unique-count key slot is out of range");
    }
    const auto &column = batch->columns[static_cast<size_t>(key_slot)];
    if (column.scalar_type != TQEX_BATCH_SCALAR_INT32 &&
        column.scalar_type != TQEX_BATCH_SCALAR_INT64) {
        throw std::invalid_argument(
            "resident unique-count supports INT32/INT64 keys only");
    }
    if (proven_zero_based_maximum.has_value() &&
        (*proven_zero_based_maximum < 0 ||
         *proven_zero_based_maximum >= kUniqueCountDenseMaximumSpan)) {
        throw std::invalid_argument(
            "proven zero-based unique-count maximum must be between 0 and 65535");
    }

    auto values = LoadResidentValues(
        column, column.scalar_type, batch->device, batch->row_count);
    auto validity =
        LoadResidentValidity(column, batch->device, batch->row_count)
            .to(at::kBool);
    auto selected_valid = batch->selection.logical_and(validity);
    auto selected_values = values.masked_select(selected_valid);
    auto sorted_keys = at::empty(
        {0}, at::TensorOptions().dtype(values.scalar_type()).device(batch->device));
    auto counts = at::empty(
        {0}, at::TensorOptions().dtype(at::kLong).device(batch->device));
    bool use_dense_histogram = false;
    int64_t dense_minimum = 0;
    int64_t dense_span = 0;
    if (selected_values.numel() >= kUniqueCountDenseMinimumRows) {
        if (proven_zero_based_maximum.has_value()) {
            dense_span = *proven_zero_based_maximum + 1;
            use_dense_histogram = dense_span <= selected_values.numel();
        } else {
            auto bounds = selected_values.aminmax();
            dense_minimum = std::get<0>(bounds).item<int64_t>();
            const auto dense_maximum = std::get<1>(bounds).item<int64_t>();
            if (dense_minimum >= 0 && dense_maximum >= dense_minimum &&
                dense_maximum - dense_minimum <
                    kUniqueCountDenseMaximumSpan) {
                dense_span = dense_maximum - dense_minimum + 1;
                use_dense_histogram = dense_span <= selected_values.numel();
            }
        }
    }
    if (use_dense_histogram) {
        auto histogram = at::bincount(
            selected_values.to(at::kLong) - dense_minimum,
            std::nullopt, dense_span);
        auto active_bins = SelectRows(histogram.gt(0));
        sorted_keys =
            (active_bins + dense_minimum).to(values.scalar_type()).contiguous();
        counts = histogram.index_select(0, active_bins).to(at::kLong).contiguous();
    } else {
        auto unique = at::_unique2(selected_values, true, false, true);
        sorted_keys = std::get<0>(unique).contiguous();
        counts = std::get<2>(unique).to(at::kLong).contiguous();
    }
    auto null_count = batch->selection
                          .logical_and(validity.logical_not())
                          .to(at::kLong)
                          .sum()
                          .reshape({1});
    return std::make_unique<tqex_group_key_unique_count_result>(
        std::move(sorted_keys), std::move(counts), std::move(null_count));
}

struct OrderedUniqueCountResult {
    at::Tensor keys;
    at::Tensor validity;
    at::Tensor counts;
};

OrderedUniqueCountResult OrderUniqueCountResident(
    const tqex_group_key_unique_count_result *result,
    const tqex_group_key_unique_count_order_spec &spec) {
    if ((spec.descending != 0 && spec.descending != 1) ||
        (spec.nulls_first != 0 && spec.nulls_first != 1)) {
        throw std::invalid_argument(
            "unique-count order flags must be boolean");
    }
    const auto device = result->counts.device();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(device);
    const auto valid_group_count = result->sorted_keys.numel();

    auto candidate_keys = at::cat(
        {result->sorted_keys.to(at::kLong), at::zeros({1}, long_options)}, 0);
    auto candidate_counts = at::cat({result->counts, result->null_count}, 0);
    auto candidate_validity = at::cat(
        {at::ones({valid_group_count}, bool_options),
         at::zeros({1}, bool_options)},
        0);
    auto active = at::cat(
        {at::ones({valid_group_count}, bool_options),
         result->null_count.gt(0).to(at::kBool)},
        0);
    auto active_rows = SelectRows(active);
    auto keys = candidate_keys.index_select(0, active_rows);
    auto validity = candidate_validity.index_select(0, active_rows);
    auto counts = candidate_counts.index_select(0, active_rows);

    // _unique2 already left valid keys ascending. Stable-sort from the
    // remaining secondary key to the primary key: NULL placement, then COUNT.
    // Each validity partition preserves the ascending valid-key tie order.
    auto order = at::argsort(
        validity.to(at::kLong), true, -1, spec.nulls_first == 0);
    keys = keys.index_select(0, order);
    validity = validity.index_select(0, order);
    counts = counts.index_select(0, order);

    order = at::argsort(counts, true, -1, spec.descending != 0);
    return {keys.index_select(0, order).contiguous(),
            validity.index_select(0, order).contiguous(),
            counts.index_select(0, order).contiguous()};
}

} // namespace

extern "C" uint32_t tqex_group_key_c_api_version(void) {
    return TQEX_GROUP_KEY_C_API_VERSION;
}

extern "C" int32_t tqex_group_key_backend_available(int32_t device_index, char *error,
                                                    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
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
    } catch (...) {
        CopyError(error, error_capacity, "unknown native group key backend error");
        return 0;
    }
}

extern "C" int32_t tqex_group_key_state_create(int32_t scalar_type, int32_t device_index,
                                                tqex_group_key_state **state, char *error,
                                                size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state) {
            throw std::invalid_argument("group key state output pointer must not be null");
        }
        auto created = CreateGroupKeyState(
            scalar_type, device_index, false,
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::max());
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native group key creation error");
        return 1;
    }
}

extern "C" int32_t tqex_group_key_state_create_bounded(
    int32_t scalar_type, int32_t device_index, int64_t max_groups,
    int64_t max_string_bytes, int64_t max_live_payload_bytes,
    tqex_group_key_state **state, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state) {
            throw std::invalid_argument(
                "group key state output pointer must not be null");
        }
        auto created = CreateGroupKeyState(
            scalar_type, device_index, true, max_groups, max_string_bytes,
            max_live_payload_bytes);
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown bounded native group key creation error");
        return 1;
    }
}

extern "C" int32_t tqex_group_key_state_encode_batch(tqex_group_key_state *state,
                                                      tqex_batch_state *batch, int32_t key_slot,
                                                      int32_t *output_slot, char *error,
                                                      size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    bool persistent_update_started = false;
    try {
        if (!state) {
            throw std::invalid_argument("group key state must not be null");
        }
        EnsureStateUsable(state);
        if (!batch) {
            throw std::invalid_argument("resident batch must not be null");
        }
        if (!output_slot) {
            throw std::invalid_argument("output slot must not be null");
        }
        EnsureCpuThreadCap();
        if (batch->device != state->device) {
            throw std::invalid_argument("resident batch device differs from group key state device");
        }
        if (batch->row_count < 0) {
            throw std::invalid_argument("resident batch row count must be non-negative");
        }
        if (batch->selection.device() != state->device) {
            throw std::invalid_argument("resident batch selection device differs from group key state device");
        }
        if (key_slot < 0 || static_cast<size_t>(key_slot) >= batch->columns.size()) {
            throw std::out_of_range("resident batch key slot is out of range");
        }

        const auto &column = batch->columns[static_cast<size_t>(key_slot)];
        auto selected_mask = batch->selection;
        auto resident_encoded = IsStringScalarType(state->scalar_type)
                                    ? EncodeStringsResident(
                                          state, column, selected_mask,
                                          batch->row_count,
                                          persistent_update_started)
                                    : EncodeNumericResident(
                                          state, column, selected_mask,
                                          batch->row_count,
                                          persistent_update_started);
        // Payload accessors are defined for every state kind. Record successful
        // numeric publication too, and verify bounded string preflights before
        // transferring the encoded output into the caller-owned batch.
        RecordPersistentPayload(state);
        // The encoded column outlives the current selection state. Keep an
        // independent validity mask so a later reset cannot expose filtered rows.
        AppendResidentInt64Column(batch, std::move(resident_encoded), selected_mask.clone(), output_slot,
                                  state->device);
        return 0;
    } catch (const std::exception &exception) {
        if (state && persistent_update_started) {
            state->poisoned = true;
        }
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        if (state && persistent_update_started) {
            state->poisoned = true;
        }
        CopyError(error, error_capacity, "unknown native group key encoding error");
        return 1;
    }
}

extern "C" int32_t tqex_group_key_state_lookup_batch(
    const tqex_group_key_state *state, tqex_batch_state *batch,
    int32_t key_slot, int32_t *output_slot, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        if (!state || !batch) {
            throw std::invalid_argument(
                "group key lookup state and resident batch must not be null");
        }
        EnsureStateUsable(state);
        if (!output_slot) {
            throw std::invalid_argument(
                "group key lookup output slot must not be null");
        }
        EnsureCpuThreadCap();
        if (batch->device != state->device) {
            throw std::invalid_argument(
                "resident batch device differs from group key lookup state device");
        }
        if (batch->row_count < 0 || !batch->selection.defined() ||
            batch->selection.device() != state->device ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument(
                "resident group key lookup selection has an invalid layout");
        }
        if (key_slot < 0 ||
            static_cast<size_t>(key_slot) >= batch->columns.size()) {
            throw std::out_of_range(
                "resident group key lookup slot is out of range");
        }
        const auto &column =
            batch->columns[static_cast<size_t>(key_slot)];
        auto result = LookupNumericResident(
            state, column, batch->selection, batch->row_count);
        AppendResidentInt64Column(batch, std::move(result.first),
                                  std::move(result.second), output_slot,
                                  state->device);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native group key lookup error");
        return 1;
    }
}

extern "C" int32_t tqex_group_key_unique_count_create_batch(
    const tqex_batch_state *batch, int32_t key_slot,
    tqex_group_key_unique_count_result **result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        *result = nullptr;
    }
    try {
        if (!result) {
            throw std::invalid_argument(
                "unique-count result output must not be null");
        }
        EnsureCpuThreadCap();
        auto created = CreateUniqueCountResult(batch, key_slot);
        *result = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native group key unique-count error");
        return 1;
    }
}

extern "C" int32_t
tqex_group_key_unique_count_create_batch_proven_zero_based_domain(
    const tqex_batch_state *batch, int32_t key_slot, int64_t maximum_value,
    tqex_group_key_unique_count_result **result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        *result = nullptr;
    }
    try {
        if (!result) {
            throw std::invalid_argument(
                "unique-count result output must not be null");
        }
        EnsureCpuThreadCap();
        auto created =
            CreateUniqueCountResult(batch, key_slot, maximum_value);
        *result = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(
            error, error_capacity,
            "unknown proven-domain native group key unique-count error");
        return 1;
    }
}

extern "C" int64_t tqex_group_key_unique_count_valid_group_count(
    const tqex_group_key_unique_count_result *result) {
    return result ? result->sorted_keys.numel() : 0;
}

extern "C" int32_t tqex_group_key_unique_count_has_null(
    const tqex_group_key_unique_count_result *result) {
    if (!result) {
        return 0;
    }
    try {
        return result->null_count.item<int64_t>() > 0 ? 1 : 0;
    } catch (...) {
        return -1;
    }
}

extern "C" int64_t tqex_group_key_unique_count_null_count(
    const tqex_group_key_unique_count_result *result) {
    if (!result) {
        return -1;
    }
    try {
        return result->null_count.item<int64_t>();
    } catch (...) {
        return -1;
    }
}

extern "C" int32_t tqex_group_key_unique_count_export(
    const tqex_group_key_unique_count_result *result, int64_t start_index,
    int64_t *keys_out, int64_t *counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (rows_written) {
        *rows_written = 0;
    }
    try {
        if (!result || !rows_written) {
            throw std::invalid_argument(
                "unique-count result and rows_written must not be null");
        }
        if (start_index < 0 || output_capacity < 0) {
            throw std::invalid_argument(
                "unique-count export index and capacity must be non-negative");
        }
        const auto group_count = result->sorted_keys.numel();
        if (start_index > group_count) {
            throw std::out_of_range(
                "unique-count start_index is past the valid-key range");
        }
        const auto write_count = std::min<int64_t>(
            group_count - start_index, output_capacity);
        if (write_count == 0) {
            return 0;
        }
        if (!keys_out || !counts_out) {
            throw std::invalid_argument(
                "unique-count output buffers must not be null when rows are exported");
        }
        auto host_keys = result->sorted_keys
                             .narrow(0, start_index, write_count)
                             .to(at::kLong)
                             .to(at::kCPU)
                             .contiguous();
        auto host_counts = result->counts
                               .narrow(0, start_index, write_count)
                               .to(at::kCPU)
                               .contiguous();
        std::memcpy(keys_out, host_keys.data_ptr<int64_t>(),
                    static_cast<size_t>(write_count) * sizeof(int64_t));
        std::memcpy(counts_out, host_counts.data_ptr<int64_t>(),
                    static_cast<size_t>(write_count) * sizeof(int64_t));
        *rows_written = write_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native group key unique-count export error");
        return 1;
    }
}

extern "C" int32_t tqex_group_key_unique_count_export_ordered(
    const tqex_group_key_unique_count_result *result,
    const tqex_group_key_unique_count_order_spec *spec, int64_t *keys_out,
    uint8_t *key_validity_out, int64_t *counts_out, int64_t output_capacity,
    int64_t *rows_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (rows_written) {
        *rows_written = 0;
    }
    try {
        if (!result || !spec || !rows_written) {
            throw std::invalid_argument(
                "ordered unique-count result, spec, and rows_written must not be null");
        }
        if (output_capacity < 0) {
            throw std::invalid_argument(
                "ordered unique-count capacity must be non-negative");
        }
        const auto required_rows = result->sorted_keys.numel() +
                                   (result->null_count.item<int64_t>() > 0 ? 1 : 0);
        if (required_rows > output_capacity) {
            throw std::invalid_argument(
                "ordered unique-count output capacity is below the complete group count");
        }
        auto ordered = OrderUniqueCountResident(result, *spec);
        const auto row_count = ordered.keys.numel();
        if (row_count != required_rows) {
            throw std::runtime_error(
                "ordered unique-count resident result has an inconsistent group count");
        }
        if (row_count == 0) {
            return 0;
        }
        if (!keys_out || !key_validity_out || !counts_out) {
            throw std::invalid_argument(
                "ordered unique-count output buffers must not be null");
        }
        auto host_keys = ordered.keys.to(at::kCPU).contiguous();
        auto host_validity =
            ordered.validity.to(at::kByte).to(at::kCPU).contiguous();
        auto host_counts = ordered.counts.to(at::kCPU).contiguous();
        std::memcpy(keys_out, host_keys.data_ptr<int64_t>(),
                    static_cast<size_t>(row_count) * sizeof(int64_t));
        std::memcpy(key_validity_out, host_validity.data_ptr<uint8_t>(),
                    static_cast<size_t>(row_count) * sizeof(uint8_t));
        std::memcpy(counts_out, host_counts.data_ptr<int64_t>(),
                    static_cast<size_t>(row_count) * sizeof(int64_t));
        *rows_written = row_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown ordered native group key unique-count export error");
        return 1;
    }
}

extern "C" int32_t tqex_group_key_unique_count_export_ordered_window(
    const tqex_group_key_unique_count_result *result,
    const tqex_group_key_unique_count_order_spec *spec, int64_t limit,
    int64_t offset, int64_t *keys_out, uint8_t *key_validity_out,
    int64_t *counts_out, int64_t output_capacity, int64_t *rows_written,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (rows_written) {
        *rows_written = 0;
    }
    try {
        if (!result || !spec || !rows_written) {
            throw std::invalid_argument(
                "bounded ordered unique-count result, spec, and rows_written must not be null");
        }
        if (limit < 0 || offset < 0 || output_capacity < 0) {
            throw std::invalid_argument(
                "bounded ordered unique-count limit, offset, and capacity must be non-negative");
        }
        auto ordered = OrderUniqueCountResident(result, *spec);
        const auto row_count = ordered.keys.numel();
        const auto selected_count = offset >= row_count
                                        ? int64_t {0}
                                        : std::min<int64_t>(
                                              limit, row_count - offset);
        if (selected_count > output_capacity) {
            throw std::invalid_argument(
                "bounded ordered unique-count output capacity is below the selected window");
        }
        if (selected_count == 0) {
            return 0;
        }
        if (!keys_out || !key_validity_out || !counts_out) {
            throw std::invalid_argument(
                "bounded ordered unique-count output buffers must not be null");
        }

        auto selected_keys =
            ordered.keys.narrow(0, offset, selected_count).contiguous();
        auto selected_validity =
            ordered.validity.narrow(0, offset, selected_count).contiguous();
        auto selected_counts =
            ordered.counts.narrow(0, offset, selected_count).contiguous();
        auto host_keys = selected_keys.to(at::kCPU).contiguous();
        auto host_validity =
            selected_validity.to(at::kByte).to(at::kCPU).contiguous();
        auto host_counts = selected_counts.to(at::kCPU).contiguous();
        std::memcpy(keys_out, host_keys.data_ptr<int64_t>(),
                    static_cast<size_t>(selected_count) * sizeof(int64_t));
        std::memcpy(key_validity_out, host_validity.data_ptr<uint8_t>(),
                    static_cast<size_t>(selected_count) * sizeof(uint8_t));
        std::memcpy(counts_out, host_counts.data_ptr<int64_t>(),
                    static_cast<size_t>(selected_count) * sizeof(int64_t));
        *rows_written = selected_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(
            error, error_capacity,
            "unknown bounded ordered native group key unique-count export error");
        return 1;
    }
}

extern "C" void tqex_group_key_unique_count_destroy(
    tqex_group_key_unique_count_result *result) {
    delete result;
}

extern "C" int64_t tqex_group_key_active_group_count(const tqex_group_key_state *state) {
    if (!state) {
        return 0;
    }
    if (state->poisoned) {
        return -1;
    }
    if (IsStringScalarType(state->scalar_type)) {
        return StringGroupCount(state);
    }
    return NumericGroupCount(state);
}

extern "C" int64_t tqex_group_key_null_group_id(const tqex_group_key_state *state) {
    if (!state) {
        return -1;
    }
    if (state->poisoned) {
        return -2;
    }
    return state->null_group_id;
}

extern "C" int64_t tqex_group_key_state_current_payload_bytes(
    const tqex_group_key_state *state) {
    if (!state || state->poisoned) {
        return -1;
    }
    try {
        return PersistentPayloadBytes(state);
    } catch (...) {
        return -1;
    }
}

extern "C" int64_t tqex_group_key_state_peak_payload_bytes(
    const tqex_group_key_state *state) {
    if (!state || state->poisoned) {
        return -1;
    }
    return state->peak_live_payload_bytes;
}

extern "C" int32_t tqex_group_key_state_export_dense_keys(const tqex_group_key_state *state,
                                                           int64_t start_index, int64_t *keys_out,
                                                           int64_t keys_out_capacity,
                                                           int64_t *keys_written, char *error,
                                                           size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (keys_written) {
        *keys_written = 0;
    }
    try {
        if (!state) {
            throw std::invalid_argument("group key state must not be null");
        }
        EnsureStateUsable(state);
        if (IsStringScalarType(state->scalar_type)) {
            throw std::invalid_argument("numeric dense key export is not available for string group keys");
        }
        if (!keys_written) {
            throw std::invalid_argument("keys_written output must not be null");
        }
        if (start_index < 0) {
            throw std::invalid_argument("start_index must be non-negative");
        }
        if (keys_out_capacity < 0) {
            throw std::invalid_argument("keys_out_capacity must be non-negative");
        }
        const auto group_count = NumericGroupCount(state);
        if (start_index > group_count) {
            throw std::out_of_range("start_index is past the exported dense key range");
        }
        const auto remaining = group_count - start_index;
        const auto write_count = std::min<int64_t>(remaining, keys_out_capacity);
        if (write_count == 0) {
            *keys_written = 0;
            return 0;
        }
        if (!keys_out) {
            throw std::invalid_argument("keys_out must not be null when write_count is positive");
        }
        // The only numeric key transfer is the explicit final-export boundary.
        auto exported = state->numeric_dense_keys.narrow(0, start_index, write_count).to(at::kCPU).contiguous();
        std::memcpy(keys_out, exported.data_ptr<int64_t>(),
                    static_cast<size_t>(write_count) * sizeof(int64_t));
        *keys_written = write_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native group key export error");
        return 1;
    }
}

extern "C" int32_t tqex_group_key_state_select_topn_dense_ids(
    const tqex_group_key_state *state, const tqex_group_key_topn_spec *spec,
    int64_t *group_ids_out, int64_t group_ids_out_capacity,
    int64_t *group_ids_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (group_ids_written) {
        *group_ids_written = 0;
    }
    try {
        if (!state || !spec || !group_ids_written) {
            throw std::invalid_argument(
                "group key Top-N state, spec, and written output must not be null");
        }
        EnsureStateUsable(state);
        if (group_ids_out_capacity < 0) {
            throw std::invalid_argument(
                "group key Top-N output capacity must be non-negative");
        }
        auto selected = IsStringScalarType(state->scalar_type)
                            ? SelectStringDenseIdWindow(state, *spec)
                            : SelectNumericDenseIdWindow(state, *spec);
        const auto selected_count = selected.numel();
        if (selected_count > group_ids_out_capacity) {
            throw std::invalid_argument(
                "group key Top-N output capacity is too small");
        }
        if (selected_count > 0 && !group_ids_out) {
            throw std::invalid_argument(
                "group key Top-N output must not be null when rows are selected");
        }
        if (selected_count > 0) {
            // Ordering and windowing stay resident; this is the bounded final
            // selection boundary consumed by selected aggregate finalization.
            auto host_selected = selected.to(at::kCPU).contiguous();
            std::memcpy(group_ids_out, host_selected.data_ptr<int64_t>(),
                        static_cast<size_t>(selected_count) * sizeof(int64_t));
        }
        *group_ids_written = selected_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native group key Top-N selection error");
        return 1;
    }
}

extern "C" int32_t tqex_group_key_state_export_dense_strings(
    const tqex_group_key_state *state, int64_t start_index, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out, int64_t bytes_out_capacity,
    int64_t *offsets_written, int64_t *bytes_written, int64_t *null_group_id, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (offsets_written) {
        *offsets_written = 0;
    }
    if (bytes_written) {
        *bytes_written = 0;
    }
    if (null_group_id) {
        *null_group_id = -1;
    }
    try {
        if (!state) {
            throw std::invalid_argument("group key state must not be null");
        }
        EnsureStateUsable(state);
        if (!IsStringScalarType(state->scalar_type)) {
            throw std::invalid_argument("string dense key export is only available for string group keys");
        }
        if (!offsets_written || !bytes_written || !null_group_id) {
            throw std::invalid_argument("output pointers must not be null");
        }
        if (start_index < 0) {
            throw std::invalid_argument("start_index must be non-negative");
        }
        if (offsets_out_capacity < 0 || bytes_out_capacity < 0) {
            throw std::invalid_argument("capacities must be non-negative");
        }
        *null_group_id = state->null_group_id;

        const auto group_count = StringGroupCount(state);
        if (start_index > group_count) {
            throw std::out_of_range("start_index is past the exported dense key range");
        }
        if (start_index == group_count) {
            return 0;
        }
        if (offsets_out_capacity < 2) {
            throw std::invalid_argument("offsets_out_capacity must be at least 2 when exporting strings");
        }
        if (!offsets_out || (bytes_out_capacity > 0 && !bytes_out)) {
            throw std::invalid_argument("output buffers must not be null when exporting strings");
        }

        // Host transfer is confined to this explicit final-export boundary.
        const auto candidate_count =
            std::min<int64_t>(group_count - start_index, offsets_out_capacity - 1);
        auto host_offsets = state->string_dense_offsets
                                .narrow(0, start_index, candidate_count + 1)
                                .to(at::kCPU)
                                .contiguous();
        const auto *offset_data = host_offsets.data_ptr<int64_t>();
        const auto byte_start = offset_data[0];
        int64_t write_count = 0;
        while (write_count < candidate_count &&
               offset_data[write_count + 1] - byte_start <= bytes_out_capacity) {
            ++write_count;
        }
        offsets_out[0] = 0;
        for (int64_t index = 0; index < write_count; ++index) {
            offsets_out[index + 1] = offset_data[index + 1] - byte_start;
        }
        const auto write_bytes = offsets_out[write_count];
        if (write_bytes > 0) {
            auto host_bytes = state->string_dense_bytes.narrow(0, byte_start, write_bytes)
                                  .to(at::kCPU)
                                  .contiguous();
            std::memcpy(bytes_out, host_bytes.data_ptr<uint8_t>(), static_cast<size_t>(write_bytes));
        }
        *offsets_written = write_count + 1;
        *bytes_written = write_bytes;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native group key export error");
        return 1;
    }
}

extern "C" void tqex_group_key_state_destroy(tqex_group_key_state *state) {
    delete state;
}
