#include "tqex_composite_group_key_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"
#ifdef TQEX_ROCM_STRING_KERNELS
#include "tqex_rocm_string_kernels.hpp"
#endif

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct CompositeLookupRun {
    at::Tensor primary;
    at::Tensor secondary;
    at::Tensor dense_ids;
    int64_t row_count = 0;
    bool packed_numeric = false;
};

struct CompositeStringArena {
    at::Tensor offsets;
    at::Tensor bytes;
    int64_t byte_size = 0;
};

enum class CompositeStringInputMode : int32_t {
    UNBOUND = 0,
    RAW = 1,
    DICTIONARY = 2,
};

enum class PackedComponentKind : uint8_t {
    NUMERIC_RANGE,
    AUTHORITATIVE_DICTIONARY,
};

struct PackedComponent {
    int64_t min_value = 0;
    int64_t max_value = 0;
    int64_t radix = 0;
    int64_t multiplier = 0;
    bool nullable = false;
    PackedComponentKind kind = PackedComponentKind::NUMERIC_RANGE;
};

struct tqex_composite_group_key_state {
    tqex_composite_group_key_state(at::Device device_p,
                                   std::vector<int32_t> scalar_types_p,
                                   int64_t max_groups_p,
                                   int64_t max_string_bytes_p,
                                   int64_t max_live_payload_bytes_p,
                                   bool bounded_p,
                                   std::vector<PackedComponent>
                                       packed_components_p,
                                   std::vector<TqexDictionaryDomain>
                                       expected_dictionary_domains_p,
                                   bool packed_domains_trusted_p)
        : device(std::move(device_p)), scalar_types(std::move(scalar_types_p)),
          packed_components(std::move(packed_components_p)),
          expected_dictionary_domains(
              std::move(expected_dictionary_domains_p)),
          packed_domains_trusted(packed_domains_trusted_p),
          max_groups(max_groups_p), max_string_bytes(max_string_bytes_p),
          max_live_payload_bytes(max_live_payload_bytes_p),
          bounded(bounded_p) {
        const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
        const auto bool_options = at::TensorOptions().dtype(at::kBool).device(device);
        dense_values.reserve(scalar_types.size());
        dense_validity.reserve(scalar_types.size());
        dense_strings.reserve(scalar_types.size());
        string_input_modes.reserve(scalar_types.size());
        string_dictionary_domains.reserve(scalar_types.size());
        for (size_t component = 0; component < scalar_types.size(); ++component) {
            dense_validity.push_back(at::empty({16}, bool_options));
            CompositeStringArena strings;
            if (scalar_types[component] ==
                TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
                dense_values.push_back(at::Tensor());
                strings.offsets = at::empty({16}, long_options);
                strings.offsets.narrow(0, 0, 1).zero_();
                strings.bytes = at::empty(
                    {64}, at::TensorOptions().dtype(at::kByte).device(device));
            } else {
                dense_values.push_back(at::empty({16}, long_options));
            }
            dense_strings.push_back(std::move(strings));
            string_input_modes.push_back(CompositeStringInputMode::UNBOUND);
            string_dictionary_domains.push_back(TqexDictionaryDomain {});
        }
    }

    at::Device device;
    std::vector<int32_t> scalar_types;
    std::vector<PackedComponent> packed_components;
    // Entries with exact global dictionary semantics are constructor-declared
    // domain identities. Empty entries leave the existing first-batch binding
    // contract unchanged. They are retained even when mixed-radix packing is
    // disabled by an unknown domain or checked product overflow.
    std::vector<TqexDictionaryDomain> expected_dictionary_domains;
    // The mixed constructor consumes planner/schema proofs. Legacy packed
    // numeric keeps its historical runtime range/nullability validation.
    bool packed_domains_trusted = false;

    // Component payloads live in geometrically grown append-only arenas in
    // dense-id discovery order. Device-resident fingerprint LSM runs only
    // narrow candidates; every candidate is verified against these payloads.
    std::vector<at::Tensor> dense_values;
    std::vector<at::Tensor> dense_validity;
    std::vector<CompositeStringArena> dense_strings;
    std::vector<CompositeStringInputMode> string_input_modes;
    std::vector<TqexDictionaryDomain> string_dictionary_domains;
    int64_t dense_count = 0;
    int64_t dense_capacity = 16;
    int32_t fingerprint_bits = 64;
    std::vector<CompositeLookupRun> lookup_levels;
    int64_t max_groups = std::numeric_limits<int64_t>::max();
    int64_t max_string_bytes = std::numeric_limits<int64_t>::max();
    int64_t max_live_payload_bytes = std::numeric_limits<int64_t>::max();
    int64_t current_live_payload_bytes = 0;
    int64_t peak_live_payload_bytes = 0;
    bool poisoned = false;
    bool bounded = false;
};

namespace {

constexpr int32_t kMaxCpuThreads = 8;
constexpr int64_t kFingerprintBase1 = 1315423911LL;
constexpr int64_t kFingerprintBase2 = 2654435761LL;
constexpr int64_t kFingerprintValidity1 = 97531LL;
constexpr int64_t kFingerprintValidity2 = 314159LL;
constexpr int64_t kMaxCandidatePairs = 1LL << 18;
constexpr int64_t kCandidateQueryChunk = kMaxCandidatePairs;
constexpr int64_t kMaxAverageCandidatePairs = 8;
constexpr int64_t kStringRadix = 257;
constexpr int64_t kStringRadixBytes = 7;
constexpr int64_t kBoundedEncodeChunkRows = 64LL * 1024LL;
constexpr int64_t kBoundedChunkStringBytes = 8LL << 20;
constexpr int64_t kMaxCompositeDictionaryCardinality =
    static_cast<int64_t>(std::numeric_limits<int32_t>::max());

class CompositeBudgetExceeded : public std::runtime_error {
public:
    explicit CompositeBudgetExceeded(const std::string &message)
        : std::runtime_error(message) {
    }
};

int64_t CheckedAdd(int64_t left, int64_t right,
                   const char *description) {
    if (left < 0 || right < 0 ||
        right > std::numeric_limits<int64_t>::max() - left) {
        throw std::overflow_error(description);
    }
    return left + right;
}

int64_t CheckedMultiply(int64_t left, int64_t right,
                        const char *description) {
    if (left < 0 || right < 0 ||
        (left != 0 && right > std::numeric_limits<int64_t>::max() / left)) {
        throw std::overflow_error(description);
    }
    return left * right;
}

int64_t TensorPayloadBytes(const at::Tensor &tensor) {
    if (!tensor.defined()) {
        return 0;
    }
    return CheckedMultiply(
        tensor.numel(), static_cast<int64_t>(tensor.element_size()),
        "composite tensor payload exceeds signed 64-bit range");
}

void EnsureStateUsable(const tqex_composite_group_key_state *state) {
    if (!state) {
        throw std::invalid_argument("composite group key state must not be null");
    }
    if (state->poisoned) {
        throw std::runtime_error(
            "composite group key state is poisoned by an interrupted mutation");
    }
}

bool FaultAfterArenaAppendEnabled() {
    const auto configured =
        std::getenv("TQEX_TEST_COMPOSITE_FAULT_AFTER_ARENA_APPEND");
    return configured && std::strcmp(configured, "1") == 0;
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
    const auto configured = std::getenv("TQEX_TEST_COMPOSITE_FINGERPRINT_BITS");
    if (!configured || !configured[0]) {
        return 64;
    }
    char *end = nullptr;
    const auto parsed = std::strtol(configured, &end, 10);
    if (!end || *end != '\0' || parsed < 0 || parsed > 64) {
        throw std::invalid_argument(
            "TQEX_TEST_COMPOSITE_FINGERPRINT_BITS must be between 0 and 64");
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
        throw std::runtime_error(
            "ATen inter-op thread pool exceeds the 8-thread TQEX cap");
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

bool IsSupportedScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 ||
           scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 ||
           scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING;
}

bool IsStringScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING;
}

bool UsesDictionaryCodes(const tqex_composite_group_key_state *state,
                         size_t component) {
    return IsStringScalarType(state->scalar_types[component]) &&
           state->string_input_modes[component] ==
               CompositeStringInputMode::DICTIONARY;
}

bool UsesPackedKeys(const tqex_composite_group_key_state *state) {
    if (state->packed_components.size() != state->scalar_types.size()) {
        return false;
    }
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        if (IsStringScalarType(state->scalar_types[component]) &&
            !UsesDictionaryCodes(state, component)) {
            return false;
        }
    }
    return true;
}

bool UsesExactInt32PairKeys(const tqex_composite_group_key_state *state) {
#ifdef TQEX_ROCM_STRING_KERNELS
    return state->device.is_cuda() && state->fingerprint_bits == 64 &&
           state->scalar_types.size() == 2 &&
           std::all_of(state->scalar_types.begin(), state->scalar_types.end(),
                       [](int32_t type) { return type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32; });
#else
    (void)state;
    return false;
#endif
}

bool UsesExactMixedWidthPair(const tqex_composite_group_key_state *state) {
#ifdef TQEX_ROCM_STRING_KERNELS
    if (!state->device.is_cuda() || state->fingerprint_bits != 64 || state->scalar_types.size() != 2) return false;
    const auto a = state->scalar_types[0], b = state->scalar_types[1];
    return (a == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 && b == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32) ||
           (b == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 && a == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32);
#else
    (void)state;
    return false;
#endif
}

at::Tensor SelectRows(const at::Tensor &mask) {
    if (mask.numel() == 0) {
        return at::empty(
            {0}, at::TensorOptions().dtype(at::kLong).device(mask.device()));
    }
    return mask.nonzero().reshape({-1}).to(at::kLong);
}

void AppendResidentInt64Column(tqex_batch_state *batch, at::Tensor values,
                               at::Tensor validity, int32_t *output_slot,
                               const at::Device &device) {
    if (batch->columns.size() >=
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("batch column count exceeds int32 range");
    }
    if (!values.defined() || values.device() != device ||
        values.scalar_type() != at::kLong || values.numel() != batch->row_count) {
        throw std::invalid_argument(
            "composite encoded values must be a row-aligned resident INT64 tensor");
    }
    if (!validity.defined() || validity.device() != device ||
        validity.scalar_type() != at::kBool || validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "composite encoded validity must be a row-aligned resident BOOL tensor");
    }
    TqexBatchColumn column;
    column.scalar_type = TQEX_BATCH_SCALAR_INT64;
    column.values = std::move(values);
    column.validity = std::move(validity);
    *output_slot = static_cast<int32_t>(batch->columns.size());
    batch->columns.push_back(std::move(column));
}

struct ResidentTuple {
    std::vector<at::Tensor> values;
    std::vector<at::Tensor> validity;

    int64_t RowCount() const {
        return values.empty() ? 0 : values.front().numel();
    }
};

struct ResidentStringBuffer {
    at::Tensor offsets;
    at::Tensor bytes;

    int64_t RowCount() const {
        return offsets.defined() ? offsets.numel() - 1 : 0;
    }
};

ResidentStringBuffer EmptyStringBuffer(const at::Device &device) {
    return {
        at::zeros(
            {1}, at::TensorOptions().dtype(at::kLong).device(device)),
        at::empty(
            {0}, at::TensorOptions().dtype(at::kByte).device(device)),
    };
}

void ValidateResidentStringColumn(const TqexBatchColumn &column,
                                  const at::Device &device,
                                  int64_t row_count) {
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.offsets.defined() || !column.bytes.defined()) {
        throw std::invalid_argument(
            "resident composite component is not a complete string column");
    }
    if (column.offsets.device() != device || column.bytes.device() != device ||
        column.offsets.scalar_type() != at::kLong ||
        column.bytes.scalar_type() != at::kByte ||
        column.offsets.numel() != row_count + 1) {
        throw std::invalid_argument(
            "resident composite string offsets or bytes are invalid");
    }
}

// Compact TCR gather matching old TQEX VarChar_String.apply_index. The include
// mask canonicalizes SQL NULL to an empty byte span without changing validity.
ResidentStringBuffer GatherStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows, const at::Tensor &include) {
    const auto device = source_offsets.device();
    if (rows.numel() == 0) {
        return EmptyStringBuffer(device);
    }
    if (rows.device() != device || rows.scalar_type() != at::kLong ||
        include.device() != device || include.scalar_type() != at::kBool ||
        include.numel() != rows.numel()) {
        throw std::invalid_argument(
            "resident composite string gather arguments are invalid");
    }
    auto safe_rows = rows.clamp_min(0);
    auto starts = source_offsets.index_select(0, safe_rows);
    auto ends = source_offsets.index_select(0, safe_rows + 1);
    auto lengths = at::where(include, ends - starts, at::zeros_like(starts));
    auto cumulative = at::cumsum(lengths, 0);
    ResidentStringBuffer result;
    result.offsets = at::cat(
        {at::zeros(
             {1}, at::TensorOptions().dtype(at::kLong).device(device)),
         cumulative},
        0);
    const auto byte_count =
        cumulative.select(0, cumulative.numel() - 1).item<int64_t>();
    if (byte_count == 0) {
        result.bytes = source_bytes.narrow(0, 0, 0);
        return result;
    }
#ifdef TQEX_ROCM_STRING_KERNELS
    if (device.is_cuda() && source_bytes.is_contiguous()) {
        result.bytes = at::empty({byte_count}, source_bytes.options());
        RunRocmPackStrings(starts, result.offsets, source_bytes, result.bytes);
        return result;
    }
#endif
    auto destination = at::arange(
        byte_count,
        at::TensorOptions().dtype(at::kLong).device(device));
    auto owner = at::bucketize(destination, cumulative, false, true);
    auto destination_starts = cumulative - lengths;
    auto source_positions = starts.index_select(0, owner) + destination -
                            destination_starts.index_select(0, owner);
    result.bytes = source_bytes.index_select(0, source_positions);
    return result;
}

ResidentStringBuffer GatherStrings(
    const at::Tensor &source_offsets, const at::Tensor &source_bytes,
    const at::Tensor &rows) {
    return GatherStrings(
        source_offsets, source_bytes, rows,
        at::ones({rows.numel()},
                 at::TensorOptions().dtype(at::kBool).device(rows.device())));
}

ResidentStringBuffer ConcatenateStrings(
    const ResidentStringBuffer &left,
    const ResidentStringBuffer &right) {
    if (left.RowCount() == 0) {
        return right;
    }
    if (right.RowCount() == 0) {
        return left;
    }
    return {
        at::cat(
            {left.offsets,
             right.offsets.narrow(0, 1, right.offsets.numel() - 1) +
                 left.bytes.numel()},
            0),
        at::cat({left.bytes, right.bytes}, 0),
    };
}

at::Tensor BuildRadixWords(
    const at::Tensor &starts, const at::Tensor &lengths,
    const at::Tensor &bytes, int64_t base) {
    const auto row_count = starts.numel();
    const auto device = starts.device();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return at::empty({0}, long_options);
    }
    auto offsets = at::arange(kStringRadixBytes, long_options);
    auto positions = starts.reshape({-1, 1}) +
                     offsets.reshape({1, -1}) + base;
    auto valid = offsets.reshape({1, -1}) <
                 (lengths - base).clamp_min(0).reshape({-1, 1});
    auto safe_bytes = bytes.numel() == 0
                          ? at::zeros(
                                {1}, at::TensorOptions()
                                         .dtype(at::kByte)
                                         .device(device))
                          : bytes;
    auto characters = safe_bytes
                          .index_select(
                              0, positions
                                     .clamp(0, safe_bytes.numel() - 1)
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

struct LexEncodeResult {
    at::Tensor codes;
    at::Tensor representatives;
};

// Exact LibTorch/ATen translation of old TQEX tcr_string_encode: refine only
// still-ambiguous prefix classes using stable base-257 words of seven bytes.
// Sentinel zero and byte+1 keep every uint8 value, including NUL and 0xff,
// distinct and preserve byte-wise lexicographic order without hashing.
LexEncodeResult ExactLexEncode(const ResidentStringBuffer &strings) {
    const auto device = strings.offsets.device();
    const auto row_count = strings.RowCount();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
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
        {row_count},
        at::TensorOptions().dtype(at::kBool).device(device));

    int64_t round = 0;
    for (int64_t base = 0; base < max_length;
         base += kStringRadixBytes, ++round) {
        const auto active_rows = sub_order.numel();
        auto sub_lengths = lengths.index_select(0, sub_order);
        auto words = BuildRadixWords(
            starts.index_select(0, sub_order), sub_lengths,
            strings.bytes, base);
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
                           .ne(dense_old_groups.narrow(
                               0, 0, active_rows - 1)) |
                       words.narrow(0, 1, active_rows - 1)
                           .ne(words.narrow(0, 0, active_rows - 1)));
        }
        auto class_ids = at::cumsum(class_boundary.to(at::kLong), 0) - 1;
        groups.index_copy_(0, sub_order, class_ids + next_free_id);
        next_free_id += class_ids.select(0, active_rows - 1) + 1;

        auto counts = at::bincount(class_ids);
        auto max_lengths = at::zeros({counts.numel()}, long_options);
        max_lengths.scatter_reduce_(
            0, class_ids, sub_lengths, "amax", false);
        auto unresolved =
            counts.gt(1) & max_lengths.gt(base + kStringRadixBytes);

        // Faithfully retain old TQEX's active-subset long-duplicate shortcut.
        if (round < 8 && unresolved.any().item<bool>()) {
            auto class_first = at::cumsum(counts, 0) - counts;
            auto long_unresolved = unresolved & max_lengths.gt(56);
            if (long_unresolved.any().item<bool>()) {
                auto representatives = at::repeat_interleave(
                    sub_order.index_select(0, class_first), counts);
                auto check_mask =
                    long_unresolved.index_select(0, class_ids) &
                    ~duplicate_checked.index_select(0, sub_order);
                const auto check_count = check_mask.sum().item<int64_t>();
                const auto max_check_length =
                    max_lengths
                        .index_select(0, SelectRows(long_unresolved))
                        .max()
                        .item<int64_t>();
                if (check_count > 0 &&
                    check_count <=
                        300000000LL /
                            std::max<int64_t>(max_check_length, 1)) {
                    auto check_positions = SelectRows(check_mask);
                    auto check_rows =
                        sub_order.index_select(0, check_positions);
                    auto check_classes =
                        class_ids.index_select(0, check_positions);
                    auto representative_rows =
                        representatives.index_select(0, check_positions);
                    auto check_lengths = lengths.index_select(0, check_rows);
                    auto representative_lengths =
                        lengths.index_select(0, representative_rows);
                    auto row_equal =
                        check_lengths.eq(representative_lengths);
                    for (int64_t compare_base = 0;
                         compare_base < max_check_length;
                         compare_base += kStringRadixBytes) {
                        row_equal &=
                            BuildRadixWords(
                                starts.index_select(0, check_rows),
                                check_lengths, strings.bytes, compare_base)
                                .eq(BuildRadixWords(
                                    starts.index_select(
                                        0, representative_rows),
                                    representative_lengths, strings.bytes,
                                    compare_base));
                    }
                    duplicate_checked.index_fill_(0, check_rows, true);
                    auto non_duplicates =
                        at::zeros({counts.numel()}, long_options);
                    non_duplicates.scatter_add_(
                        0, check_classes, (~row_equal).to(at::kLong));
                    auto checked_classes = at::zeros(
                        {counts.numel()},
                        at::TensorOptions()
                            .dtype(at::kBool)
                            .device(device));
                    checked_classes.index_fill_(0, check_classes, true);
                    unresolved &=
                        (~checked_classes | non_duplicates.gt(0));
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
    auto boundary = at::ones(
        {row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    if (row_count > 1) {
        boundary.narrow(0, 1, row_count - 1)
            .copy_(ordered_groups.narrow(0, 1, row_count - 1)
                       .ne(ordered_groups.narrow(0, 0, row_count - 1)));
    }
    auto dense_sequence = at::cumsum(boundary.to(at::kLong), 0) - 1;
    groups.index_copy_(0, order, dense_sequence);
    return {groups, order.index_select(0, SelectRows(boundary))};
}

struct ResidentMixedTuple {
    std::vector<at::Tensor> values;
    std::vector<at::Tensor> validity;
    std::vector<ResidentStringBuffer> strings;

    int64_t RowCount() const {
        return validity.empty() ? 0 : validity.front().numel();
    }
};

ResidentMixedTuple GatherMixedTuple(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &source, const at::Tensor &rows) {
    ResidentMixedTuple result;
    result.values.reserve(state->scalar_types.size());
    result.validity.reserve(state->scalar_types.size());
    result.strings.reserve(state->scalar_types.size());
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        result.validity.push_back(
            source.validity[component].index_select(0, rows));
        if (IsStringScalarType(state->scalar_types[component])) {
            result.values.push_back(
                UsesDictionaryCodes(state, component)
                    ? source.values[component].index_select(0, rows)
                    : at::Tensor());
            result.strings.push_back(GatherStrings(
                source.strings[component].offsets,
                source.strings[component].bytes, rows));
        } else {
            result.values.push_back(
                source.values[component].index_select(0, rows));
            result.strings.push_back(ResidentStringBuffer {});
        }
    }
    return result;
}

ResidentMixedTuple ConcatenateMixedTuples(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &left,
    const ResidentMixedTuple &right) {
    ResidentMixedTuple result;
    result.values.reserve(state->scalar_types.size());
    result.validity.reserve(state->scalar_types.size());
    result.strings.reserve(state->scalar_types.size());
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        result.validity.push_back(at::cat(
            {left.validity[component], right.validity[component]}, 0));
        if (IsStringScalarType(state->scalar_types[component])) {
            result.values.push_back(
                UsesDictionaryCodes(state, component)
                    ? at::cat({left.values[component], right.values[component]}, 0)
                    : at::Tensor());
            result.strings.push_back(ConcatenateStrings(
                left.strings[component], right.strings[component]));
        } else {
            result.values.push_back(at::cat(
                {left.values[component], right.values[component]}, 0));
            result.strings.push_back(ResidentStringBuffer {});
        }
    }
    return result;
}

struct TupleEncodeResult {
    at::Tensor codes;
    at::Tensor representatives;
};

// Exact translation of old TQEX multi-column Group_By: stable-sort tuple
// components from last to first, then form exact adjacent boundaries and the
// inverse. NULL is a separate canonical symbol ordered before valid values.
// There is no mixed-radix packing and therefore no overflow identity.
TupleEncodeResult ExactTupleEncode(const ResidentTuple &tuple,
                                   const at::Device &device) {
    const auto row_count = tuple.RowCount();
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(device);
    if (row_count == 0) {
        return {at::empty({0}, long_options), at::empty({0}, long_options)};
    }
    auto order = at::arange(row_count, long_options);
    for (int64_t component = static_cast<int64_t>(tuple.values.size()) - 1;
         component >= 0; --component) {
        auto permutation = at::argsort(
            tuple.values[static_cast<size_t>(component)].index_select(0, order),
            true, -1, false);
        order = order.index_select(0, permutation);
        permutation = at::argsort(
            tuple.validity[static_cast<size_t>(component)]
                .index_select(0, order)
                .to(at::kLong),
            true, -1, false);
        order = order.index_select(0, permutation);
    }

    auto boundary = at::ones(
        {row_count}, at::TensorOptions().dtype(at::kBool).device(device));
    if (row_count > 1) {
        auto changed = at::zeros(
            {row_count - 1},
            at::TensorOptions().dtype(at::kBool).device(device));
        for (size_t component = 0; component < tuple.values.size(); ++component) {
            auto ordered_values = tuple.values[component].index_select(0, order);
            auto ordered_validity = tuple.validity[component].index_select(0, order);
            changed |= ordered_validity.narrow(0, 1, row_count - 1)
                           .ne(ordered_validity.narrow(0, 0, row_count - 1));
            changed |= ordered_values.narrow(0, 1, row_count - 1)
                           .ne(ordered_values.narrow(0, 0, row_count - 1));
        }
        boundary.narrow(0, 1, row_count - 1).copy_(changed);
    }
    auto sorted_codes = at::cumsum(boundary.to(at::kLong), 0) - 1;
    auto inverse = at::empty({row_count}, long_options);
    inverse.index_copy_(0, order, sorted_codes);
    return {inverse, order.index_select(0, SelectRows(boundary))};
}

ResidentTuple BuildSortableTuple(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &tuple) {
    ResidentTuple sortable;
    sortable.values.reserve(state->scalar_types.size());
    sortable.validity = tuple.validity;
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        if (IsStringScalarType(state->scalar_types[component])) {
            if (UsesDictionaryCodes(state, component)) {
                sortable.values.push_back(tuple.values[component]);
            } else {
                auto encoded = ExactLexEncode(tuple.strings[component]);
                sortable.values.push_back(at::where(
                    tuple.validity[component], encoded.codes,
                    at::zeros_like(encoded.codes)));
            }
        } else {
            sortable.values.push_back(tuple.values[component]);
        }
    }
    return sortable;
}

TupleEncodeResult ExactMixedTupleEncode(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &tuple) {
    return ExactTupleEncode(BuildSortableTuple(state, tuple), state->device);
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

struct TupleFingerprints {
    at::Tensor primary;
    at::Tensor secondary;
};

TupleFingerprints BuildStringFingerprints(
    const ResidentStringBuffer &strings) {
    const auto row_count = strings.RowCount();
    const auto device = strings.offsets.device();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    auto starts = strings.offsets.narrow(0, 0, row_count);
    auto lengths = strings.offsets.narrow(0, 1, row_count) - starts;
    if (row_count == 0) {
        return {at::empty({0}, long_options), at::empty({0}, long_options)};
    }
#ifdef TQEX_ROCM_STRING_KERNELS
    if (device.is_cuda()) {
        at::Tensor first, second;
        RunRocmStringFingerprints(starts.contiguous(), lengths.contiguous(), strings.bytes.contiguous(), first, second);
        return {std::move(first), std::move(second)};
    }
#endif
    // The TCR bytes are already compact and row ordered. Map every byte to its
    // owner once, derive its within-string position once, then scatter two
    // independent position-sensitive mixes. This replaces nine sampled
    // seven-byte gathers (and their host loop) while retaining exact byte
    // validation wherever the fingerprints meet. Integer overflow is the
    // intended modulo-2^64 fingerprint arithmetic, never tuple identity.
    auto byte_positions = at::arange(strings.bytes.numel(), long_options);
    auto byte_owners = at::bucketize(
        byte_positions,
        strings.offsets.narrow(0, 1, row_count), false, true);
    auto byte_ordinals =
        byte_positions - starts.index_select(0, byte_owners) + 1;
    auto byte_symbols = strings.bytes.to(at::kLong) + 1;

    auto primary_terms =
        (byte_ordinals * 6364136223846793005LL)
            .bitwise_xor(byte_symbols * 1442695040888963407LL);
    primary_terms = primary_terms.bitwise_xor(
        primary_terms.bitwise_right_shift(29));
    auto primary = lengths * kFingerprintBase1;
    primary.scatter_add_(0, byte_owners, primary_terms);

    auto secondary_terms =
        (byte_ordinals * byte_ordinals * 2862933555777941757LL)
            .bitwise_xor(byte_symbols * 3202034522624059733LL +
                         byte_ordinals * kFingerprintBase2);
    secondary_terms = secondary_terms.bitwise_xor(
        secondary_terms.bitwise_right_shift(31));
    auto secondary = lengths * kFingerprintBase2;
    secondary.scatter_add_(0, byte_owners, secondary_terms);
    return {primary.contiguous(), secondary.contiguous()};
}

at::Tensor PackExactMixedTuple(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &tuple) {
    if (!UsesPackedKeys(state) ||
        tuple.values.size() != state->packed_components.size()) {
        throw std::invalid_argument(
            "packed composite state and tuple widths differ");
    }
    const auto row_count = tuple.RowCount();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    if (!state->packed_domains_trusted) {
        auto outside_range = at::zeros({row_count}, bool_options);
        auto unexpected_null = at::zeros({row_count}, bool_options);
        for (size_t component = 0;
             component < state->packed_components.size(); ++component) {
            const auto &range = state->packed_components[component];
            const auto &values = tuple.values[component];
            const auto &validity = tuple.validity[component];
            outside_range |= validity.logical_and(
                values.lt(range.min_value).logical_or(
                    values.gt(range.max_value)));
            if (!range.nullable) {
                unexpected_null |= validity.logical_not();
            }
        }
        auto violations = at::stack(
                              {outside_range.any(), unexpected_null.any()})
                              .to(at::kCPU)
                              .contiguous();
        if (violations.select(0, 0).item<bool>()) {
            throw std::out_of_range(
                "selected composite value is outside its declared range/domain");
        }
        if (violations.select(0, 1).item<bool>()) {
            throw std::invalid_argument(
                "selected composite NULL violates declared packed nullability");
        }
    }

    auto packed = at::zeros({row_count}, long_options);
    for (size_t component = 0; component < state->packed_components.size();
         ++component) {
        const auto &range = state->packed_components[component];
        const auto &validity = tuple.validity[component];
        // Authoritative VARCHAR codes arrive as INT32. Widen before applying
        // a potentially large mixed-radix multiplier so the digit product is
        // computed in INT64 rather than overflowing its physical carrier.
        auto digit = tuple.values[component].to(at::kLong) - range.min_value;
        if (range.nullable) {
            digit = digit + 1;
        }
        digit = at::where(validity, digit, at::zeros_like(digit));
        packed = packed + digit * range.multiplier;
    }
    return packed.contiguous();
}

// Fingerprints are indexing metadata, never tuple identity. Values are already
// canonical zero for NULL, while the validity contribution keeps distinct NULL
// patterns apart in the normal fast path. Exact comparison remains mandatory.
TupleFingerprints BuildTupleFingerprints(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &tuple) {
    const auto row_count = tuple.RowCount();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (UsesPackedKeys(state)) {
        auto packed = PackExactMixedTuple(state, tuple);
        return {std::move(packed), at::zeros({row_count}, long_options)};
    }
    if (UsesExactMixedWidthPair(state)) {
        // NULL components have already been canonicalized to zero. The narrow
        // component and both validity bits fit in a signed 64-bit word.
        const int wide = state->scalar_types[0] == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64 ? 0 : 1;
        auto second = tuple.values[1 - wide] * 4 + tuple.validity[0].to(at::kLong) * 2 + tuple.validity[1].to(at::kLong);
        return {tuple.values[wide], std::move(second)};
    }
    if (UsesExactInt32PairKeys(state)) {
        // The signed high word and unsigned low word together fit in INT64.
        // Canonical NULL values are zero; the second word distinguishes their
        // validity patterns from real zeros without losing either value bit.
        constexpr int64_t word = int64_t{1} << 32;
        auto primary = tuple.values[0] * word + tuple.values[1].bitwise_and(word - 1);
        auto validity = tuple.validity[0].to(at::kLong) * 2 +
                        tuple.validity[1].to(at::kLong);
        return {std::move(primary), std::move(validity)};
    }
    auto primary = at::full({row_count}, 1469598103934665603LL, long_options);
    auto secondary = at::full({row_count}, 1099511628211LL, long_options);
    for (size_t component = 0; component < tuple.values.size(); ++component) {
        auto validity = tuple.validity[component].to(at::kLong);
        const auto ordinal = static_cast<int64_t>(component + 1);
        at::Tensor primary_value;
        at::Tensor secondary_value;
        if (IsStringScalarType(state->scalar_types[component])) {
            if (UsesDictionaryCodes(state, component)) {
                primary_value = tuple.values[component];
                secondary_value = tuple.values[component];
            } else {
                auto string_fingerprints =
                    BuildStringFingerprints(tuple.strings[component]);
                primary_value = at::where(
                    tuple.validity[component], string_fingerprints.primary,
                    at::zeros_like(string_fingerprints.primary));
                secondary_value = at::where(
                    tuple.validity[component], string_fingerprints.secondary,
                    at::zeros_like(string_fingerprints.secondary));
            }
        } else {
            primary_value = tuple.values[component];
            secondary_value = tuple.values[component];
        }
        primary = primary * kFingerprintBase1 + primary_value +
                  validity * kFingerprintValidity1 + ordinal * 17;
        secondary = secondary * kFingerprintBase2 +
                    secondary_value * (ordinal * 2 + 1) +
                    validity * kFingerprintValidity2 + ordinal * 97;
    }
    return {
        ApplyFingerprintMask(primary, state->fingerprint_bits).contiguous(),
        ApplyFingerprintMask(secondary, state->fingerprint_bits).contiguous(),
    };
}

ResidentMixedTuple LoadSelectedMixedTuple(
    const tqex_composite_group_key_state *state,
    const tqex_batch_state *batch, const int32_t *key_slots,
    const at::Tensor &selected_rows) {
    ResidentMixedTuple result;
    result.values.reserve(state->scalar_types.size());
    result.validity.reserve(state->scalar_types.size());
    result.strings.reserve(state->scalar_types.size());
    for (size_t component = 0; component < state->scalar_types.size(); ++component) {
        const auto slot = key_slots[component];
        if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
            throw std::out_of_range("composite group key slot is out of range");
        }
        const auto &column = batch->columns[static_cast<size_t>(slot)];
        at::Tensor validity;
        if (column.validity.defined()) {
            if (column.validity.device() != state->device ||
                column.validity.scalar_type() != at::kBool ||
                column.validity.numel() != batch->row_count) {
                throw std::invalid_argument(
                    "resident composite component validity is invalid");
            }
            validity = column.validity.to(at::kBool).index_select(0, selected_rows);
        } else {
            validity = at::ones(
                {selected_rows.numel()},
                at::TensorOptions().dtype(at::kBool).device(state->device));
        }
        if (IsStringScalarType(state->scalar_types[component])) {
            ValidateResidentStringColumn(
                column, state->device, batch->row_count);
            if (UsesDictionaryCodes(state, component)) {
                auto codes =
                    column.dictionary_codes.index_select(0, selected_rows);
                result.values.push_back(
                    at::where(validity, codes, at::zeros_like(codes)));
            } else {
                result.values.push_back(at::Tensor());
            }
            result.strings.push_back(GatherStrings(
                column.offsets, column.bytes, selected_rows, validity));
        } else {
            if (column.scalar_type != state->scalar_types[component] ||
                !column.values.defined() ||
                column.values.device() != state->device ||
                column.values.numel() != batch->row_count) {
                throw std::invalid_argument(
                    "resident composite numeric component type, device, or row count differs from state");
            }
            auto values =
                column.values.to(at::kLong).index_select(0, selected_rows);
            result.values.push_back(
                at::where(validity, values, at::zeros_like(values)));
            result.strings.push_back(ResidentStringBuffer {});
        }
        result.validity.push_back(std::move(validity));
    }
    return result;
}

at::Tensor StableArgsort(const at::Tensor &values, const at::Tensor &order) {
    if (order.numel() <= 1) {
        return order;
    }
    return order.index_select(
        0, at::argsort(values.index_select(0, order), true, -1, false));
}

at::Tensor ExactLocalStringMatches(
    const ResidentStringBuffer &strings, const at::Tensor &row_ids,
    const at::Tensor &representative_ids) {
    if (row_ids.numel() != representative_ids.numel()) {
        throw std::invalid_argument(
            "local string comparison row columns have different lengths");
    }
    const auto pair_count = row_ids.numel();
    const auto device = row_ids.device();
#ifdef TQEX_ROCM_STRING_KERNELS
    if (device.is_cuda()) {
        return RunRocmStringPairEquality(strings.offsets, strings.bytes, row_ids,
                                         strings.offsets, strings.bytes, representative_ids);
    }
#endif
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(device);
    auto starts = strings.offsets.narrow(0, 0, strings.RowCount());
    auto lengths = strings.offsets.narrow(0, 1, strings.RowCount()) -
                   starts;
    auto row_lengths = lengths.index_select(0, row_ids);
    auto representative_lengths =
        lengths.index_select(0, representative_ids);
    auto same_length = row_lengths.eq(representative_lengths);

    // Expand only equal-length pairs to their compact TCR byte positions.
    // Every selected source row contributes at most its own payload once, so
    // the surrounding bounded-morsel byte budget also bounds this workspace.
    // This is one device-side ragged compare, rather than a host-controlled
    // seven-byte loop with a synchronization on the maximum string length.
    auto compared_lengths = at::where(
        same_length, row_lengths, at::zeros_like(row_lengths));
    auto pair_ids = at::arange(pair_count, long_options);
    auto byte_pair_ids = at::repeat_interleave(pair_ids, compared_lengths);
    auto byte_prefix = at::cumsum(compared_lengths, 0) - compared_lengths;
    auto byte_offsets =
        at::arange(byte_pair_ids.numel(), long_options) -
        at::repeat_interleave(byte_prefix, compared_lengths);
    auto row_byte_positions =
        starts.index_select(0, row_ids.index_select(0, byte_pair_ids)) +
        byte_offsets;
    auto representative_byte_positions =
        starts.index_select(
            0, representative_ids.index_select(0, byte_pair_ids)) +
        byte_offsets;
    auto byte_mismatches =
        strings.bytes.index_select(0, row_byte_positions)
            .ne(strings.bytes.index_select(
                0, representative_byte_positions));
    auto mismatch_counts = at::zeros({pair_count}, long_options);
    mismatch_counts.scatter_add_(
        0, byte_pair_ids, byte_mismatches.to(at::kLong));
    return same_length & mismatch_counts.eq(0);
}

at::Tensor ExactLocalTupleMatches(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &tuple, const at::Tensor &row_ids,
    const at::Tensor &representative_ids) {
    if (row_ids.numel() != representative_ids.numel()) {
        throw std::invalid_argument(
            "local tuple comparison row columns have different lengths");
    }
    auto matches = at::ones(
        {row_ids.numel()},
        at::TensorOptions().dtype(at::kBool).device(state->device));
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        matches &= tuple.validity[component]
                       .index_select(0, row_ids)
                       .eq(tuple.validity[component].index_select(
                           0, representative_ids));
        if (IsStringScalarType(state->scalar_types[component])) {
            if (UsesDictionaryCodes(state, component)) {
                matches &= tuple.values[component]
                               .index_select(0, row_ids)
                               .eq(tuple.values[component].index_select(
                                   0, representative_ids));
            } else {
                matches &= ExactLocalStringMatches(
                    tuple.strings[component], row_ids, representative_ids);
            }
        } else {
            matches &= tuple.values[component]
                           .index_select(0, row_ids)
                           .eq(tuple.values[component].index_select(
                               0, representative_ids));
        }
    }
    return matches;
}

struct FingerprintFirstEncodeResult {
    TupleEncodeResult encoded;
    TupleFingerprints row_fingerprints;
};

// Fuse local tuple discovery with the fingerprint metadata required by the
// persistent lookup. This follows the old TQEX Group_By contract: stable
// grouping tokens are only an acceleration structure, exact component/byte
// equality remains tuple identity, and the later discovery-order pass assigns
// dense ids from the first source row. A real dual-fingerprint collision is
// exceptional and falls back to the original exact TCR/radix tuple encoder.
FingerprintFirstEncodeResult FingerprintFirstExactMixedTupleEncode(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &tuple) {
    const auto row_count = tuple.RowCount();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto fingerprints = BuildTupleFingerprints(state, tuple);
    if (row_count == 0) {
        return {{at::empty({0}, long_options),
                 at::empty({0}, long_options)},
                std::move(fingerprints)};
    }

    at::Tensor order;
    if (UsesExactMixedWidthPair(state) && !UsesPackedKeys(state)) {
        order = at::argsort(fingerprints.primary, true, -1, false);
    } else {
        order = at::arange(row_count, long_options);
        if (!UsesPackedKeys(state)) {
            order = StableArgsort(fingerprints.secondary, order);
        }
        order = StableArgsort(fingerprints.primary, order);
    }
    auto ordered_primary = fingerprints.primary.index_select(0, order);
    auto ordered_secondary = fingerprints.secondary.index_select(0, order);
    if (row_count > 1 && UsesExactMixedWidthPair(state) && !UsesPackedKeys(state)) {
        // A stable primary sort is already a stable pair sort unless a tie
        // contains a descending secondary word. Check this batch in full.
        auto prev = ordered_primary.narrow(0, 0, row_count - 1);
        auto next = ordered_primary.narrow(0, 1, row_count - 1);
        auto descending = ordered_secondary.narrow(0, 0, row_count - 1) >
                          ordered_secondary.narrow(0, 1, row_count - 1);
        if ((prev.eq(next) & descending).any().item<bool>()) {
            order = StableArgsort(fingerprints.primary, at::argsort(fingerprints.secondary, true, -1, false));
            // Sorted primary words are identical for either order.
            ordered_secondary = fingerprints.secondary.index_select(0, order);
        }
    }
    auto boundary = at::ones(
        {row_count},
        at::TensorOptions().dtype(at::kBool).device(state->device));
    if (row_count > 1) {
        boundary.narrow(0, 1, row_count - 1)
            .copy_(ordered_primary.narrow(0, 1, row_count - 1)
                       .ne(ordered_primary.narrow(0, 0, row_count - 1)) |
                   ordered_secondary.narrow(0, 1, row_count - 1)
                       .ne(ordered_secondary.narrow(0, 0,
                                                    row_count - 1)));
    }
    auto ordered_codes = at::cumsum(boundary.to(at::kLong), 0) - 1;
    auto codes = at::empty({row_count}, long_options);
    codes.index_copy_(0, order, ordered_codes);
    auto representative_positions = SelectRows(boundary);
    auto representatives = order.index_select(0, representative_positions);

    // Packed keys are injective over the declared numeric ranges and exact
    // authoritative dictionary-code domains, including reserved NULL digits.
    // Equal packed keys are exact tuple identity and need no collision check.
    if (UsesPackedKeys(state) || UsesExactInt32PairKeys(state) || UsesExactMixedWidthPair(state)) {
        return {{std::move(codes), std::move(representatives)},
                std::move(fingerprints)};
    }

    // Only adjacent rows inside a dual-fingerprint run need exact validation:
    // equality is transitive, so all adjacent matches prove the whole run is
    // one exact tuple. SelectRows keeps the all-unique normal path empty and
    // therefore avoids expanding any string bytes.
    auto duplicate_positions = SelectRows(~boundary);
    if (duplicate_positions.numel() == 0) {
        return {{std::move(codes), std::move(representatives)},
                std::move(fingerprints)};
    }
    auto exact = ExactLocalTupleMatches(
        state, tuple, order.index_select(0, duplicate_positions),
        order.index_select(0, duplicate_positions - 1));
    if ((~exact).any().item<bool>()) {
        return {ExactMixedTupleEncode(state, tuple),
                std::move(fingerprints)};
    }
    return {{std::move(codes), std::move(representatives)},
            std::move(fingerprints)};
}

CompositeLookupRun MakeLookupRun(at::Tensor primary, at::Tensor secondary,
                                 at::Tensor dense_ids,
                                 bool packed_numeric = false) {
    const auto row_count = dense_ids.numel();
    if (primary.numel() != row_count || secondary.numel() != row_count) {
        throw std::invalid_argument(
            "composite lookup run columns have different lengths");
    }
    auto order = at::arange(
        row_count,
        at::TensorOptions().dtype(at::kLong).device(dense_ids.device()));
    if (!packed_numeric) {
        order = StableArgsort(secondary, order);
    }
    order = StableArgsort(primary, order);
    return {primary.index_select(0, order), secondary.index_select(0, order),
            dense_ids.index_select(0, order), row_count, packed_numeric};
}

CompositeLookupRun MergeLookupRuns(const CompositeLookupRun &left,
                                   const CompositeLookupRun &right) {
    if (left.row_count == 0) {
        return right;
    }
    if (right.row_count == 0) {
        return left;
    }
    return MakeLookupRun(at::cat({left.primary, right.primary}, 0),
                         at::cat({left.secondary, right.secondary}, 0),
                         at::cat({left.dense_ids, right.dense_ids}, 0),
                         left.packed_numeric);
}

void InsertLookupRun(tqex_composite_group_key_state *state,
                     CompositeLookupRun run) {
    if (run.row_count == 0) {
        return;
    }
    auto carry = std::move(run);
    for (size_t level = 0;; ++level) {
        if (level >= state->lookup_levels.size()) {
            state->lookup_levels.push_back(std::move(carry));
            return;
        }
        auto &slot = state->lookup_levels[level];
        if (slot.row_count == 0) {
            slot = std::move(carry);
            return;
        }
#ifdef TQEX_ROCM_STRING_KERNELS
        if (UsesExactMixedWidthPair(state) && !UsesPackedKeys(state) &&
            slot.row_count + carry.row_count <= std::numeric_limits<int32_t>::max()) {
            const auto total = slot.row_count + carry.row_count;
            auto cols = TryRocmMergePairRuns(slot.primary, slot.secondary, slot.dense_ids,
                                             carry.primary, carry.secondary, carry.dense_ids);
            if (cols.defined()) {
                carry = {cols[0], cols[1], cols[2], total, false};
                slot = CompositeLookupRun {};
                continue;
            }
        }
#endif
        carry = MergeLookupRuns(slot, carry);
        slot = CompositeLookupRun {};
    }
}

at::Tensor ExactStringCandidateMatches(
    const tqex_composite_group_key_state *state, size_t component,
    const ResidentStringBuffer &queries, const at::Tensor &query_ids,
    const at::Tensor &dense_ids) {
    const auto pair_count = query_ids.numel();
    auto matches = at::ones(
        {pair_count},
        at::TensorOptions().dtype(at::kBool).device(state->device));
    if (pair_count == 0) {
        return matches;
    }
    const auto &arena = state->dense_strings[component];
#ifdef TQEX_ROCM_STRING_KERNELS
    if (state->device.is_cuda()) {
        return RunRocmStringPairEquality(queries.offsets, queries.bytes, query_ids,
                                         arena.offsets, arena.bytes, dense_ids);
    }
#endif
    auto query_starts = queries.offsets.index_select(0, query_ids);
    auto query_lengths =
        queries.offsets.index_select(0, query_ids + 1) - query_starts;
    auto dense_starts = arena.offsets.index_select(0, dense_ids);
    auto dense_lengths =
        arena.offsets.index_select(0, dense_ids + 1) - dense_starts;
    matches &= query_lengths.eq(dense_lengths);
    const auto max_length = query_lengths.numel() == 0
                                ? 0
                                : query_lengths.max().item<int64_t>();
    for (int64_t base = 0; base < max_length;
         base += kStringRadixBytes) {
        auto active = SelectRows(matches & query_lengths.gt(base));
        if (active.numel() == 0) {
            break;
        }
        auto equal = BuildRadixWords(
                         query_starts.index_select(0, active),
                         query_lengths.index_select(0, active),
                         queries.bytes, base)
                         .eq(BuildRadixWords(
                             dense_starts.index_select(0, active),
                             dense_lengths.index_select(0, active),
                             arena.bytes, base));
        matches.index_copy_(0, active, equal);
    }
    return matches;
}

at::Tensor ExactCandidateMatches(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries, const at::Tensor &query_ids,
    const at::Tensor &dense_ids) {
    const auto pair_count = query_ids.numel();
    if (dense_ids.numel() != pair_count) {
        throw std::invalid_argument(
            "composite exact-match candidate columns have different lengths");
    }
    auto matches = at::ones(
        {pair_count},
        at::TensorOptions().dtype(at::kBool).device(state->device));
    for (size_t component = 0; component < queries.values.size(); ++component) {
        auto query_validity =
            queries.validity[component].index_select(0, query_ids);
        auto dense_validity =
            state->dense_validity[component].index_select(0, dense_ids);
        matches &= query_validity.eq(dense_validity);
        if (IsStringScalarType(state->scalar_types[component])) {
            if (UsesDictionaryCodes(state, component)) {
                matches &= queries.values[component]
                               .index_select(0, query_ids)
                               .eq(state->dense_values[component].index_select(
                                   0, dense_ids));
            } else {
                matches &= ExactStringCandidateMatches(
                    state, component, queries.strings[component], query_ids,
                    dense_ids);
            }
        } else {
            matches &= queries.values[component]
                           .index_select(0, query_ids)
                           .eq(state->dense_values[component].index_select(
                               0, dense_ids));
        }
    }
    return matches;
}

at::Tensor SecondaryBoundWithinPrimaryRange(
    const CompositeLookupRun &run, const at::Tensor &query_secondary,
    const at::Tensor &primary_lower, const at::Tensor &primary_upper,
    bool upper_bound, int64_t max_width = std::numeric_limits<int64_t>::max()) {
    auto lower = primary_lower.clone();
    auto upper = primary_upper.clone();
    int64_t iterations = 0;
    for (auto width = std::min(run.row_count, max_width); width > 0; width /= 2) {
        ++iterations;
    }
    for (int64_t iteration = 0; iteration < iterations; ++iteration) {
        auto active = lower.lt(upper);
        auto middle = at::floor_divide(lower + upper, 2);
        auto safe_middle = middle.clamp_max(run.row_count - 1);
        auto middle_values = run.secondary.index_select(0, safe_middle);
        auto advance = upper_bound ? middle_values.le(query_secondary)
                                   : middle_values.lt(query_secondary);
        advance &= active;
        lower = at::where(advance, middle + 1, lower);
        upper = at::where(active & ~advance, middle, upper);
    }
    return lower;
}

void ApplyExactCandidatePairs(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries, const at::Tensor &query_ids,
    const at::Tensor &candidate_dense_ids,
    at::Tensor *matched_dense_ids) {
    auto exact_pairs = SelectRows(ExactCandidateMatches(
        state, queries, query_ids, candidate_dense_ids));
    if (exact_pairs.numel() == 0) {
        return;
    }
    auto exact_query_ids = query_ids.index_select(0, exact_pairs);
    auto exact_query_unique =
        at::_unique2(exact_query_ids, true, false, true);
    if (std::get<2>(exact_query_unique).gt(1).any().item<bool>()) {
        throw std::runtime_error(
            "composite fingerprint run contains duplicate exact keys");
    }
    matched_dense_ids->index_copy_(
        0, exact_query_ids,
        candidate_dense_ids.index_select(0, exact_pairs));
}

int64_t ChunkWorkspacePayloadBytes(
    const tqex_composite_group_key_state *state, int64_t row_count,
    const std::vector<int64_t> &string_bytes,
    bool includes_fingerprint_workspace);
void EnforceLivePayloadBudget(
    const tqex_composite_group_key_state *state, int64_t projected_peak);

// Pathological dual-fingerprint collisions fall back to one exact resident
// tuple sort/merge for the run. This preserves the old TQEX exact tuple
// semantics while keeping work O((R+Q) log(R+Q)), rather than scanning R for
// every query. It is never used on the normal bounded-candidate path.
void ExactLookupRunFallback(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries, const CompositeLookupRun &run,
    const at::Tensor &unresolved,
    at::Tensor *matched_dense_ids, int64_t call_owned_payload_bytes,
    int64_t *peak_live_payload_bytes) {
    std::vector<int64_t> fallback_string_bytes(
        state->scalar_types.size(), 0);
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        if (IsStringScalarType(state->scalar_types[component])) {
            fallback_string_bytes[component] = CheckedAdd(
                state->dense_strings[component].byte_size,
                queries.strings[component].bytes.numel(),
                "composite exact-fallback strings exceed signed 64-bit range");
        }
    }
    auto fallback_peak = CheckedAdd(
        state->current_live_payload_bytes, call_owned_payload_bytes,
        "composite exact-fallback live payload exceeds signed 64-bit range");
    fallback_peak = CheckedAdd(
        fallback_peak,
        ChunkWorkspacePayloadBytes(
            state,
            CheckedAdd(
                run.row_count, unresolved.numel(),
                "composite exact-fallback rows exceed signed 64-bit range"),
            fallback_string_bytes, false),
        "composite exact-fallback live payload exceeds signed 64-bit range");
    EnforceLivePayloadBudget(state, fallback_peak);
    *peak_live_payload_bytes =
        std::max(*peak_live_payload_bytes, fallback_peak);

    ResidentMixedTuple run_categories;
    run_categories.values.reserve(state->scalar_types.size());
    run_categories.validity.reserve(state->scalar_types.size());
    run_categories.strings.reserve(state->scalar_types.size());
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        run_categories.validity.push_back(
            state->dense_validity[component].index_select(
                0, run.dense_ids));
        if (IsStringScalarType(state->scalar_types[component])) {
            const auto &arena = state->dense_strings[component];
            run_categories.values.push_back(
                UsesDictionaryCodes(state, component)
                    ? state->dense_values[component].index_select(
                          0, run.dense_ids)
                    : at::Tensor());
            run_categories.strings.push_back(GatherStrings(
                arena.offsets, arena.bytes, run.dense_ids));
        } else {
            run_categories.values.push_back(
                state->dense_values[component].index_select(
                    0, run.dense_ids));
            run_categories.strings.push_back(ResidentStringBuffer {});
        }
    }
    auto query_categories =
        GatherMixedTuple(state, queries, unresolved);
    auto merged = ConcatenateMixedTuples(
        state, run_categories, query_categories);
    auto encoded = ExactMixedTupleEncode(state, merged);
    const auto group_count = encoded.representatives.numel();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto run_codes = encoded.codes.narrow(0, 0, run.row_count);
    auto run_code_unique = at::_unique2(run_codes, true, false, true);
    if (std::get<2>(run_code_unique).gt(1).any().item<bool>()) {
        throw std::runtime_error(
            "composite lookup run contains duplicate exact keys");
    }
    auto code_to_dense = at::full({group_count}, -1, long_options);
    code_to_dense.index_copy_(0, run_codes, run.dense_ids);
    auto query_dense_ids = code_to_dense.index_select(
        0, encoded.codes.narrow(0, run.row_count, unresolved.numel()));
    auto found = SelectRows(query_dense_ids.ge(0));
    if (found.numel() > 0) {
        matched_dense_ids->index_copy_(
            0, unresolved.index_select(0, found),
            query_dense_ids.index_select(0, found));
    }
}

struct CandidatePairStats {
    int64_t total = 0;
    bool requires_exact_fallback = false;
};

CandidatePairStats AnalyzeCandidatePairs(const at::Tensor &counts,
                                         int64_t query_count) {
    if (query_count == 0) {
        return {};
    }
    // One two-scalar transfer replaces separate max, total, and normal-path
    // chunk-sum synchronizations. These are bounded shape counters, never key
    // payload; all candidate construction and exact comparison stay resident.
    auto host_stats = at::stack({counts.max(), counts.sum()})
                          .to(at::kCPU)
                          .contiguous();
    const auto maximum = host_stats.select(0, 0).item<int64_t>();
    const auto total = host_stats.select(0, 1).item<int64_t>();
    if (maximum > kMaxCandidatePairs) {
        return {total, true};
    }
    if (total <= kMaxCandidatePairs) {
        return {total, false};
    }
    if (query_count >
        std::numeric_limits<int64_t>::max() /
            kMaxAverageCandidatePairs) {
        return {total, true};
    }
    return {total, total > query_count * kMaxAverageCandidatePairs};
}

void ResolveBoundedCandidatePairs(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries, const CompositeLookupRun &run,
    const at::Tensor &unresolved, const at::Tensor &pair_lower,
    const at::Tensor &counts, int64_t total_candidate_count,
    at::Tensor *matched_dense_ids) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    for (int64_t query_start = 0; query_start < unresolved.numel();) {
        auto query_chunk = std::min<int64_t>(
            kCandidateQueryChunk, unresolved.numel() - query_start);
        auto candidate_count =
            query_start == 0 && query_chunk == unresolved.numel()
                ? total_candidate_count
                : counts.narrow(0, query_start, query_chunk)
                      .sum()
                      .item<int64_t>();
        while (candidate_count > kMaxCandidatePairs && query_chunk > 1) {
            query_chunk = (query_chunk + 1) / 2;
            candidate_count = counts.narrow(0, query_start, query_chunk)
                                  .sum()
                                  .item<int64_t>();
        }
        if (candidate_count > kMaxCandidatePairs) {
            throw std::runtime_error(
                "composite bounded candidate invariant was violated");
        }
        if (candidate_count > 0) {
            auto chunk_counts =
                counts.narrow(0, query_start, query_chunk);
            auto chunk_lower =
                pair_lower.narrow(0, query_start, query_chunk);
            auto chunk_queries =
                unresolved.narrow(0, query_start, query_chunk);
            auto chunk_positions = at::arange(query_chunk, long_options);
            auto repeated_positions =
                at::repeat_interleave(chunk_positions, chunk_counts);
            auto repeated_prefix = at::repeat_interleave(
                at::cumsum(chunk_counts, 0) - chunk_counts,
                chunk_counts);
            auto within_range =
                at::arange(candidate_count, long_options) - repeated_prefix;
            auto run_positions =
                chunk_lower.index_select(0, repeated_positions) + within_range;
            auto query_ids =
                chunk_queries.index_select(0, repeated_positions);
            auto candidate_dense_ids =
                run.dense_ids.index_select(0, run_positions);
            ApplyExactCandidatePairs(
                state, queries, query_ids, candidate_dense_ids,
                matched_dense_ids);
        }
        query_start += query_chunk;
    }
}

at::Tensor LookupPackedNumericDenseIds(
    const tqex_composite_group_key_state *state,
    const at::Tensor &packed_keys) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto matched_dense_ids =
        at::full({packed_keys.numel()}, -1, long_options);
    for (const auto &run : state->lookup_levels) {
        if (run.row_count == 0) {
            continue;
        }
        auto positions = at::searchsorted(run.primary, packed_keys);
        auto in_range = positions.lt(run.row_count);
        auto safe_positions = positions.clamp_max(run.row_count - 1);
        auto exact = in_range.logical_and(
            run.primary.index_select(0, safe_positions).eq(packed_keys));
        auto publish = matched_dense_ids.lt(0).logical_and(exact);
        matched_dense_ids = at::where(
            publish, run.dense_ids.index_select(0, safe_positions),
            matched_dense_ids);
    }
    return matched_dense_ids;
}

at::Tensor LookupExactInt32PairDenseIds(
    const tqex_composite_group_key_state *state,
    const TupleFingerprints &keys) {
    auto matched = at::full_like(keys.primary, -1);
    for (const auto &run : state->lookup_levels) {
        if (run.row_count == 0) {
            continue;
        }
        const auto lower = at::searchsorted(run.primary, keys.primary);
        const auto upper = at::searchsorted(run.primary, keys.primary, false, true);
        // A primary word has at most four different validity patterns.
        const auto position = SecondaryBoundWithinPrimaryRange(
            run, keys.secondary, lower, upper, false, 4);
        const auto safe = position.clamp_max(run.row_count - 1);
        const auto same_key = position.lt(upper).logical_and(
            run.secondary.index_select(0, safe).eq(keys.secondary));
        const auto publish = matched.lt(0).logical_and(same_key);
        matched = at::where(publish, run.dense_ids.index_select(0, safe), matched);
    }
    return matched;
}

at::Tensor LookupExistingDenseIds(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &queries,
    const TupleFingerprints &fingerprints,
    int64_t call_owned_payload_bytes,
    int64_t *peak_live_payload_bytes) {
    const auto query_count = queries.RowCount();
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    if (UsesPackedKeys(state)) {
        return LookupPackedNumericDenseIds(state, fingerprints.primary);
    }
    if (UsesExactInt32PairKeys(state)) {
        return LookupExactInt32PairDenseIds(state, fingerprints);
    }
#ifdef TQEX_ROCM_STRING_KERNELS
    if (UsesExactMixedWidthPair(state)) {
        auto matched = at::full_like(fingerprints.primary, -1);
        for (const auto &run : state->lookup_levels) {
            if (run.row_count) RunRocmExactPairLookup(fingerprints.primary, fingerprints.secondary,
                                                      run.primary, run.secondary, run.dense_ids, matched);
        }
        return matched;
    }
#endif
    auto matched_dense_ids = at::full({query_count}, -1, long_options);
    auto query_ids = at::arange(query_count, long_options);
    for (const auto &run : state->lookup_levels) {
        if (run.row_count == 0) {
            continue;
        }
        auto active = matched_dense_ids.lt(0);
        auto query_primary = fingerprints.primary;
        auto primary_lower = at::searchsorted(run.primary, query_primary);
        auto primary_upper =
            at::searchsorted(run.primary, query_primary, false, true);
        auto query_secondary = fingerprints.secondary;
        auto pair_lower = SecondaryBoundWithinPrimaryRange(
            run, query_secondary, primary_lower, primary_upper, false);
        auto pair_upper = SecondaryBoundWithinPrimaryRange(
            run, query_secondary, primary_lower, primary_upper, true);
        auto counts = at::where(
            active, pair_upper - pair_lower,
            at::zeros_like(pair_lower));
        auto stats = AnalyzeCandidatePairs(counts, query_count);
        if (stats.requires_exact_fallback) {
            auto unresolved = SelectRows(active);
            ExactLookupRunFallback(
                state, queries, run, unresolved, &matched_dense_ids,
                call_owned_payload_bytes, peak_live_payload_bytes);
            continue;
        }
        ResolveBoundedCandidatePairs(
            state, queries, run, query_ids, pair_lower, counts,
            stats.total, &matched_dense_ids);
    }
    return matched_dense_ids;
}

int64_t GeometricCapacity(int64_t current, int64_t required) {
    auto capacity = std::max<int64_t>(current, 16);
    while (capacity < required) {
        if (capacity > std::numeric_limits<int64_t>::max() / 2) {
            throw std::overflow_error(
                "composite category arena capacity exceeds signed 64-bit range");
        }
        capacity *= 2;
    }
    return capacity;
}

int64_t CurrentStringBytes(
    const tqex_composite_group_key_state *state) {
    int64_t total = 0;
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        if (IsStringScalarType(state->scalar_types[component])) {
            total = CheckedAdd(
                total, state->dense_strings[component].byte_size,
                "composite authoritative string bytes exceed signed 64-bit range");
        }
    }
    return total;
}

int64_t CurrentPersistentPayloadBytes(
    const tqex_composite_group_key_state *state) {
    int64_t total = 0;
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        total = CheckedAdd(
            total, TensorPayloadBytes(state->dense_validity[component]),
            "composite persistent payload exceeds signed 64-bit range");
        total = CheckedAdd(
            total, TensorPayloadBytes(state->dense_values[component]),
            "composite persistent payload exceeds signed 64-bit range");
        total = CheckedAdd(
            total, TensorPayloadBytes(state->dense_strings[component].offsets),
            "composite persistent payload exceeds signed 64-bit range");
        total = CheckedAdd(
            total, TensorPayloadBytes(state->dense_strings[component].bytes),
            "composite persistent payload exceeds signed 64-bit range");
    }
    for (const auto &run : state->lookup_levels) {
        total = CheckedAdd(
            total, TensorPayloadBytes(run.primary),
            "composite persistent payload exceeds signed 64-bit range");
        total = CheckedAdd(
            total, TensorPayloadBytes(run.secondary),
            "composite persistent payload exceeds signed 64-bit range");
        total = CheckedAdd(
            total, TensorPayloadBytes(run.dense_ids),
            "composite persistent payload exceeds signed 64-bit range");
    }
    return total;
}

int64_t ProjectedPersistentPayloadBytes(
    const tqex_composite_group_key_state *state, int64_t appended_groups,
    const std::vector<int64_t> &appended_string_bytes) {
    const auto required_groups = CheckedAdd(
        state->dense_count, appended_groups,
        "composite projected group count exceeds signed 64-bit range");
    const auto dense_capacity =
        GeometricCapacity(state->dense_capacity, required_groups);
    int64_t total = 0;
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        total = CheckedAdd(
            total, dense_capacity,
            "composite projected validity payload exceeds signed 64-bit range");
        if (IsStringScalarType(state->scalar_types[component])) {
            if (UsesDictionaryCodes(state, component)) {
                total = CheckedAdd(
                    total,
                    CheckedMultiply(
                        dense_capacity,
                        static_cast<int64_t>(sizeof(int32_t)),
                        "composite projected dictionary-code payload exceeds signed 64-bit range"),
                    "composite projected payload exceeds signed 64-bit range");
            }
            const auto required_offsets = CheckedAdd(
                required_groups, 1,
                "composite projected string offsets exceed signed 64-bit range");
            const auto offset_capacity = GeometricCapacity(
                state->dense_strings[component].offsets.numel(),
                required_offsets);
            total = CheckedAdd(
                total,
                CheckedMultiply(
                    offset_capacity, static_cast<int64_t>(sizeof(int64_t)),
                    "composite projected string offsets exceed signed 64-bit range"),
                "composite projected payload exceeds signed 64-bit range");
            const auto required_bytes = CheckedAdd(
                state->dense_strings[component].byte_size,
                appended_string_bytes[component],
                "composite projected string bytes exceed signed 64-bit range");
            const auto byte_capacity = GeometricCapacity(
                state->dense_strings[component].bytes.numel(),
                required_bytes);
            total = CheckedAdd(
                total, byte_capacity,
                "composite projected payload exceeds signed 64-bit range");
        } else {
            total = CheckedAdd(
                total,
                CheckedMultiply(
                    dense_capacity, static_cast<int64_t>(sizeof(int64_t)),
                    "composite projected numeric payload exceeds signed 64-bit range"),
                "composite projected payload exceeds signed 64-bit range");
        }
    }
    const auto lookup_rows = CheckedAdd(
        state->dense_count, appended_groups,
        "composite projected lookup rows exceed signed 64-bit range");
    total = CheckedAdd(
        total,
        CheckedMultiply(
            lookup_rows, 3 * static_cast<int64_t>(sizeof(int64_t)),
            "composite projected lookup payload exceeds signed 64-bit range"),
        "composite projected payload exceeds signed 64-bit range");
    return total;
}

void ValidateEncodeColumns(
    const tqex_composite_group_key_state *state,
    const tqex_batch_state *batch, const int32_t *key_slots) {
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        const auto slot = key_slots[component];
        if (slot < 0 || static_cast<size_t>(slot) >= batch->columns.size()) {
            throw std::out_of_range("composite group key slot is out of range");
        }
        const auto &column = batch->columns[static_cast<size_t>(slot)];
        if (column.validity.defined() &&
            (column.validity.device() != state->device ||
             column.validity.scalar_type() != at::kBool ||
             column.validity.numel() != batch->row_count)) {
            throw std::invalid_argument(
                "resident composite component validity is invalid");
        }
        if (IsStringScalarType(state->scalar_types[component])) {
            ValidateResidentStringColumn(column, state->device,
                                         batch->row_count);
        } else if (column.scalar_type != state->scalar_types[component] ||
                   !column.values.defined() ||
                   column.values.device() != state->device ||
                   column.values.numel() != batch->row_count) {
            throw std::invalid_argument(
                "resident composite numeric component type, device, or row count differs from state");
        }
    }
}

bool SameDictionaryDomain(const TqexDictionaryDomain &left,
                          const TqexDictionaryDomain &right) {
    return left.id == right.id && left.cardinality == right.cardinality &&
           left.semantics == right.semantics;
}

struct CompositeDictionaryBindingSnapshot {
    std::vector<CompositeStringInputMode> modes;
    std::vector<TqexDictionaryDomain> domains;
    std::vector<at::Tensor> dense_values;
    int64_t current_live_payload_bytes = 0;
};

void RestoreCompositeDictionaryBindings(
    tqex_composite_group_key_state *state,
    CompositeDictionaryBindingSnapshot snapshot) {
    state->string_input_modes = std::move(snapshot.modes);
    state->string_dictionary_domains = std::move(snapshot.domains);
    state->dense_values = std::move(snapshot.dense_values);
    state->current_live_payload_bytes = snapshot.current_live_payload_bytes;
}

CompositeDictionaryBindingSnapshot BindCompositeDictionaryDomains(
    tqex_composite_group_key_state *state,
    const tqex_batch_state *batch, const int32_t *key_slots) {
    CompositeDictionaryBindingSnapshot snapshot {
        state->string_input_modes, state->string_dictionary_domains,
        state->dense_values, state->current_live_payload_bytes};
    auto proposed_modes = state->string_input_modes;
    auto proposed_domains = state->string_dictionary_domains;
    int64_t new_dictionary_components = 0;
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        if (!IsStringScalarType(state->scalar_types[component])) {
            continue;
        }
        if (state->string_input_modes[component] ==
            CompositeStringInputMode::RAW) {
            continue;
        }
        const auto &column = batch->columns[static_cast<size_t>(key_slots[component])];
        const auto domain = TqexQueryDictionaryDomain(column);
        if (domain.semantics ==
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
            (domain.id == 0 || domain.cardinality < 0 ||
             domain.cardinality > kMaxCompositeDictionaryCardinality)) {
            throw std::invalid_argument(
                "authoritative composite dictionary metadata is invalid or exceeds its bounded cardinality");
        }
        const auto authoritative =
            domain.semantics ==
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
            domain.id != 0 && domain.cardinality >= 0;
        const auto &expected_domain =
            state->expected_dictionary_domains[component];
        if (authoritative &&
            expected_domain.semantics ==
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
            !SameDictionaryDomain(expected_domain, domain)) {
            throw std::invalid_argument(
                "authoritative composite dictionary domain mismatch");
        }
        if (state->string_input_modes[component] ==
            CompositeStringInputMode::DICTIONARY) {
            if (!authoritative ||
                !SameDictionaryDomain(
                    state->string_dictionary_domains[component], domain)) {
                throw std::invalid_argument(
                    "authoritative composite dictionary domain mismatch");
            }
        } else if (authoritative) {
            proposed_modes[component] = CompositeStringInputMode::DICTIONARY;
            proposed_domains[component] = domain;
            ++new_dictionary_components;
        } else {
            proposed_modes[component] = CompositeStringInputMode::RAW;
        }
        if (proposed_modes[component] ==
            CompositeStringInputMode::DICTIONARY) {
            if (!column.dictionary_codes.defined() ||
                column.dictionary_codes.scalar_type() != at::kInt ||
                column.dictionary_codes.device() != state->device ||
                column.dictionary_codes.numel() != batch->row_count) {
                throw std::invalid_argument(
                    "authoritative composite dictionary codes are invalid");
            }
            if (column.validity.defined()) {
                auto invalid = column.validity.logical_and(
                    column.dictionary_codes.lt(0) |
                    column.dictionary_codes.ge(domain.cardinality));
                if (invalid.any().item<bool>()) {
                    throw std::out_of_range(
                        "authoritative composite dictionary code is out of range");
                }
            } else if ((column.dictionary_codes.lt(0) |
                        column.dictionary_codes.ge(domain.cardinality))
                           .any()
                           .item<bool>()) {
                throw std::out_of_range(
                    "authoritative composite dictionary code is out of range");
            }
        }
    }

    auto projected = state->current_live_payload_bytes;
    projected = CheckedAdd(
        projected,
        CheckedMultiply(
            new_dictionary_components,
            CheckedMultiply(
                state->dense_capacity,
                static_cast<int64_t>(sizeof(int32_t)),
                "composite dictionary initial payload exceeds signed 64-bit range"),
            "composite dictionary initial payload exceeds signed 64-bit range"),
        "composite dictionary binding payload exceeds signed 64-bit range");
    EnforceLivePayloadBudget(state, projected);
    try {
        state->string_input_modes = std::move(proposed_modes);
        state->string_dictionary_domains = std::move(proposed_domains);
        const auto code_options =
            at::TensorOptions().dtype(at::kInt).device(state->device);
        for (size_t component = 0; component < state->scalar_types.size();
             ++component) {
            if (UsesDictionaryCodes(state, component) &&
                !state->dense_values[component].defined()) {
                state->dense_values[component] =
                    at::empty({state->dense_capacity}, code_options);
            }
        }
        state->current_live_payload_bytes = CurrentPersistentPayloadBytes(state);
    } catch (...) {
        RestoreCompositeDictionaryBindings(state, snapshot);
        throw;
    }
    return snapshot;
}

std::vector<int64_t> SelectedStringBytesByComponent(
    const tqex_composite_group_key_state *state,
    const tqex_batch_state *batch, const int32_t *key_slots,
    const at::Tensor &selected_rows) {
    std::vector<int64_t> string_bytes(state->scalar_types.size(), 0);
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        if (!IsStringScalarType(state->scalar_types[component]) ||
            selected_rows.numel() == 0) {
            continue;
        }
        const auto &column =
            batch->columns[static_cast<size_t>(key_slots[component])];
        auto starts = column.offsets.index_select(0, selected_rows);
        auto lengths =
            column.offsets.index_select(0, selected_rows + 1) - starts;
        if (column.validity.defined()) {
            auto validity =
                column.validity.index_select(0, selected_rows).to(at::kBool);
            lengths = at::where(validity, lengths, at::zeros_like(lengths));
        }
        string_bytes[component] = lengths.sum().item<int64_t>();
    }
    return string_bytes;
}

int64_t SumStringBytes(const std::vector<int64_t> &string_bytes) {
    int64_t total = 0;
    for (const auto bytes : string_bytes) {
        total = CheckedAdd(
            total, bytes,
            "composite string payload exceeds signed 64-bit range");
    }
    return total;
}

int64_t CallOwnedPayloadBytes(int64_t row_count) {
    // Encoded INT64 output, copied BOOL validity, and selected-row INT64
    // indices are the only whole-call resident tensors. The caller-owned input
    // NativeBatch is intentionally excluded by the ABI contract.
    return CheckedMultiply(
        row_count,
        2 * static_cast<int64_t>(sizeof(int64_t)) +
            static_cast<int64_t>(sizeof(uint8_t)),
        "composite call-owned payload exceeds signed 64-bit range");
}

int64_t LookupCallOwnedPayloadBytes(int64_t row_count) {
    // Row-aligned dense-id output, output validity, selected-row indices, and
    // the non-NULL lookup mask. Query tuple/fingerprint tensors are covered by
    // ChunkWorkspacePayloadBytes.
    return CheckedMultiply(
        row_count,
        2 * static_cast<int64_t>(sizeof(int64_t)) +
            2 * static_cast<int64_t>(sizeof(uint8_t)),
        "composite lookup call-owned payload exceeds signed 64-bit range");
}

int64_t ChunkWorkspacePayloadBytes(
    const tqex_composite_group_key_state *state, int64_t row_count,
    const std::vector<int64_t> &string_bytes,
    bool includes_fingerprint_workspace) {
    if (row_count == 0) {
        return 0;
    }
    const auto component_count =
        static_cast<int64_t>(state->scalar_types.size());
    // Simultaneous per-row tensors, audited from the implementation below:
    // selected mixed tuple (value/offset + validity), retained sortable codes,
    // gathered local categories, tuple-sort order/permutation/boundaries,
    // two fingerprints, local/dense-id maps, and lookup bounds. ExactLexEncode
    // processes VARCHAR components one at a time; its seven-byte radix matrix
    // and refinement vectors contribute the separate 224-byte scratch term.
    const auto retained_component_bytes = CheckedMultiply(
        component_count, 26,
        "composite retained tuple width exceeds signed 64-bit range");
    const auto per_row_bytes = CheckedAdd(
        retained_component_bytes, 320,
        "composite workspace row width exceeds signed 64-bit range");
    auto workspace = CheckedMultiply(
        row_count, per_row_bytes,
        "composite workspace payload exceeds signed 64-bit range");
    workspace = CheckedAdd(
        workspace,
        CheckedMultiply(
            row_count, 224,
            "composite VARCHAR radix workspace exceeds signed 64-bit range"),
        "composite workspace payload exceeds signed 64-bit range");
    // The exact radix fallback retains only compact byte payload plus a small
    // gather margin. The normal fingerprint path can additionally retain
    // position, owner, ordinal, symbol, and one mixed INT64 term. A local
    // dual-fingerprint collision can instead retain ragged pair ownership,
    // offsets, positions, and gathered bytes. Eighty bytes per source byte
    // conservatively covers the larger
    // tensorized peak without relying on allocator reuse.
    const auto string_workspace_multiplier =
        includes_fingerprint_workspace ? 80 : 4;
    workspace = CheckedAdd(
        workspace,
        CheckedMultiply(
            SumStringBytes(string_bytes), string_workspace_multiplier,
            "composite string workspace exceeds signed 64-bit range"),
        "composite workspace payload exceeds signed 64-bit range");
    // Normal lookup expands no more than kMaxCandidatePairs resident candidate
    // tuples at once. Pathological whole-run collisions have their own
    // preflight immediately before ExactLookupRunFallback materializes them.
    const auto candidate_rows = std::min<int64_t>(
        CheckedAdd(state->dense_count, row_count,
                   "composite candidate rows exceed signed 64-bit range"),
        kMaxCandidatePairs);
    return CheckedAdd(
        workspace,
        CheckedMultiply(
            candidate_rows, 4 * static_cast<int64_t>(sizeof(int64_t)),
            "composite candidate workspace exceeds signed 64-bit range"),
        "composite workspace payload exceeds signed 64-bit range");
}

void EnforceLivePayloadBudget(const tqex_composite_group_key_state *state,
                              int64_t projected_peak) {
    if (projected_peak > state->max_live_payload_bytes) {
        throw CompositeBudgetExceeded(
            "composite max_live_payload_bytes budget exceeded before mutation");
    }
}

void EnsureDenseCapacity(tqex_composite_group_key_state *state,
                         int64_t required_count) {
    const auto current_capacity = state->dense_capacity;
    if (current_capacity >= required_count) {
        return;
    }
    const auto new_capacity =
        GeometricCapacity(current_capacity, required_count);
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    const auto bool_options =
        at::TensorOptions().dtype(at::kBool).device(state->device);
    for (size_t component = 0; component < state->dense_values.size(); ++component) {
        auto grown_validity = at::empty({new_capacity}, bool_options);
        if (state->dense_count > 0) {
            grown_validity.narrow(0, 0, state->dense_count)
                .copy_(state->dense_validity[component].narrow(
                    0, 0, state->dense_count));
        }
        if (!IsStringScalarType(state->scalar_types[component]) ||
            UsesDictionaryCodes(state, component)) {
            const auto value_options = UsesDictionaryCodes(state, component)
                                           ? state->dense_values[component].options()
                                           : long_options;
            auto grown_values = at::empty({new_capacity}, value_options);
            if (state->dense_count > 0) {
                grown_values.narrow(0, 0, state->dense_count)
                    .copy_(state->dense_values[component].narrow(
                        0, 0, state->dense_count));
            }
            state->dense_values[component] = std::move(grown_values);
        }
        state->dense_validity[component] = std::move(grown_validity);
    }
    state->dense_capacity = new_capacity;
}

void EnsureDenseStringCapacity(tqex_composite_group_key_state *state,
                               size_t component,
                               int64_t required_groups,
                               int64_t required_bytes) {
    auto &arena = state->dense_strings[component];
    if (required_groups == std::numeric_limits<int64_t>::max()) {
        throw std::overflow_error(
            "composite string offset count exceeds signed 64-bit range");
    }
    const auto required_offsets = required_groups + 1;
    if (arena.offsets.numel() < required_offsets) {
        const auto capacity =
            GeometricCapacity(arena.offsets.numel(), required_offsets);
        auto grown = at::empty(
            {capacity},
            at::TensorOptions().dtype(at::kLong).device(state->device));
        grown.narrow(0, 0, state->dense_count + 1)
            .copy_(arena.offsets.narrow(0, 0, state->dense_count + 1));
        arena.offsets = std::move(grown);
    }
    if (arena.bytes.numel() < required_bytes) {
        const auto capacity =
            GeometricCapacity(arena.bytes.numel(), required_bytes);
        auto grown = at::empty(
            {capacity},
            at::TensorOptions().dtype(at::kByte).device(state->device));
        if (arena.byte_size > 0) {
            grown.narrow(0, 0, arena.byte_size)
                .copy_(arena.bytes.narrow(0, 0, arena.byte_size));
        }
        arena.bytes = std::move(grown);
    }
}

void AppendDenseStringComponent(
    tqex_composite_group_key_state *state, size_t component,
    const ResidentStringBuffer &strings, const at::Tensor &validity,
    int64_t append_count, int64_t required_count) {
    auto rows = at::arange(
        append_count,
        at::TensorOptions().dtype(at::kLong).device(state->device));
    auto canonical = GatherStrings(
        strings.offsets, strings.bytes, rows, validity);
    const auto append_bytes = canonical.bytes.numel();
    auto &arena = state->dense_strings[component];
    if (append_bytes >
        std::numeric_limits<int64_t>::max() - arena.byte_size) {
        throw std::overflow_error(
            "composite string arena exceeds signed 64-bit range");
    }
    const auto required_bytes = arena.byte_size + append_bytes;
    EnsureDenseStringCapacity(
        state, component, required_count, required_bytes);
    arena.offsets.narrow(0, state->dense_count + 1, append_count)
        .copy_(canonical.offsets.narrow(0, 1, append_count) +
               arena.byte_size);
    if (append_bytes > 0) {
        arena.bytes.narrow(0, arena.byte_size, append_bytes)
            .copy_(canonical.bytes);
    }
    arena.byte_size = required_bytes;
}

void AppendDenseCategories(tqex_composite_group_key_state *state,
                           const ResidentMixedTuple &categories) {
    const auto append_count = categories.RowCount();
    if (append_count == 0) {
        return;
    }
    if (append_count >
        std::numeric_limits<int64_t>::max() - state->dense_count) {
        throw std::overflow_error(
            "composite category count exceeds signed 64-bit range");
    }
    const auto required_count = state->dense_count + append_count;
    EnsureDenseCapacity(state, required_count);
    for (size_t component = 0; component < state->dense_values.size(); ++component) {
        if (IsStringScalarType(state->scalar_types[component])) {
            AppendDenseStringComponent(
                state, component, categories.strings[component],
                categories.validity[component], append_count,
                required_count);
            if (UsesDictionaryCodes(state, component)) {
                state->dense_values[component]
                    .narrow(0, state->dense_count, append_count)
                    .copy_(categories.values[component]);
            }
        } else {
            state->dense_values[component]
                .narrow(0, state->dense_count, append_count)
                .copy_(categories.values[component]);
        }
        state->dense_validity[component]
            .narrow(0, state->dense_count, append_count)
            .copy_(categories.validity[component]);
    }
    state->dense_count = required_count;
}

int64_t ActiveGroupCount(const tqex_composite_group_key_state *state) {
    return state->dense_count;
}

void EnforceLogicalBudgetsBeforeMutation(
    const tqex_composite_group_key_state *state,
    const ResidentMixedTuple &new_categories) {
    const auto required_groups = CheckedAdd(
        state->dense_count, new_categories.RowCount(),
        "composite category count exceeds signed 64-bit range");
    if (required_groups > state->max_groups) {
        throw CompositeBudgetExceeded(
            "composite max_groups budget exceeded before mutation");
    }
    auto required_string_bytes = CurrentStringBytes(state);
    for (size_t component = 0; component < state->scalar_types.size();
         ++component) {
        if (IsStringScalarType(state->scalar_types[component])) {
            required_string_bytes = CheckedAdd(
                required_string_bytes,
                new_categories.strings[component].bytes.numel(),
                "composite authoritative string bytes exceed signed 64-bit range");
        }
    }
    if (required_string_bytes > state->max_string_bytes) {
        throw CompositeBudgetExceeded(
            "composite max_string_bytes budget exceeded before mutation");
    }
}

struct CompositeEncodeChunkPlan {
    at::Tensor selected_rows;
    std::vector<int64_t> string_bytes;
    int64_t workspace_peak_bytes = 0;
};

CompositeEncodeChunkPlan PlanEncodeChunk(
    const tqex_composite_group_key_state *state,
    const tqex_batch_state *batch, const int32_t *key_slots,
    const at::Tensor &all_selected_rows, int64_t start,
    int64_t call_owned_payload_bytes) {
    const auto rows_remaining = all_selected_rows.numel() - start;
    auto candidate_count = rows_remaining;
    if (state->bounded) {
        // Chunk width is a physical launch/workspace choice, not a logical
        // group-cap probe. EnforceLogicalBudgetsBeforeMutation validates the
        // exact number of new categories before publication, while the loop
        // below halves this candidate for live/string budgets.
        candidate_count = std::min(candidate_count,
                                   kBoundedEncodeChunkRows);
    }

    for (;;) {
        auto rows = all_selected_rows.narrow(0, start, candidate_count);
        auto string_bytes = SelectedStringBytesByComponent(
            state, batch, key_slots, rows);
        const auto workspace =
            ChunkWorkspacePayloadBytes(
                state, candidate_count, string_bytes, true);
        auto peak = CheckedAdd(
            state->current_live_payload_bytes, call_owned_payload_bytes,
            "composite chunk live payload exceeds signed 64-bit range");
        peak = CheckedAdd(
            peak, workspace,
            "composite chunk live payload exceeds signed 64-bit range");
        const auto too_many_string_bytes =
            SumStringBytes(string_bytes) > kBoundedChunkStringBytes;
        const auto exceeds_live_budget =
            peak > state->max_live_payload_bytes;
        if (state->bounded && candidate_count > 1 &&
            (too_many_string_bytes || exceeds_live_budget)) {
            candidate_count = std::max<int64_t>(1, candidate_count / 2);
            continue;
        }
        EnforceLivePayloadBudget(state, peak);
        return {std::move(rows), std::move(string_bytes), peak};
    }
}

int64_t LookupMergeWorkspaceBytes(int64_t existing_groups,
                                  int64_t appended_groups) {
    if (appended_groups == 0) {
        return 0;
    }
    const auto merge_rows = CheckedAdd(
        existing_groups, appended_groups,
        "composite lookup merge rows exceed signed 64-bit range");
    // MergeLookupRuns retains old runs while constructing three concatenated
    // columns, stable-sort order/permutations, and the three final columns.
    return CheckedMultiply(
        merge_rows, 12 * static_cast<int64_t>(sizeof(int64_t)),
        "composite lookup merge workspace exceeds signed 64-bit range");
}

void EncodeResidentTupleChunk(
    tqex_composite_group_key_state *state,
    const tqex_batch_state *batch, const int32_t *key_slots,
    const CompositeEncodeChunkPlan &chunk, at::Tensor *output,
    bool *mutation_started, int64_t call_owned_payload_bytes,
    int64_t *peak_live_payload_bytes) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    const auto &selected_rows = chunk.selected_rows;
    auto local = LoadSelectedMixedTuple(
        state, batch, key_slots, selected_rows);
    auto local_result = FingerprintFirstExactMixedTupleEncode(state, local);
    auto &local_encoded = local_result.encoded;
    auto local_categories = GatherMixedTuple(
        state, local, local_encoded.representatives);
    TupleFingerprints fingerprints {
        local_result.row_fingerprints.primary.index_select(
            0, local_encoded.representatives),
        local_result.row_fingerprints.secondary.index_select(
            0, local_encoded.representatives)};
    auto dense_ids_by_local_category =
        LookupExistingDenseIds(
            state, local_categories, fingerprints,
            call_owned_payload_bytes, peak_live_payload_bytes);

    const auto local_category_count = local_categories.RowCount();
    const bool sorted_pair = UsesExactMixedWidthPair(state) && !UsesPackedKeys(state);
    auto first_positions = local_encoded.representatives;
    if (!sorted_pair) {
        first_positions = at::full({local_category_count}, std::numeric_limits<int64_t>::max(), long_options);
        first_positions.scatter_reduce_(0, local_encoded.codes, at::arange(selected_rows.numel(), long_options), "amin", false);
    }
    auto new_local_categories =
        SelectRows(dense_ids_by_local_category.lt(0));
    if (new_local_categories.numel() > 0) {
        auto discovery_order = at::argsort(
            first_positions.index_select(0, new_local_categories),
            true, -1, false);
        auto ordered_new_categories =
            new_local_categories.index_select(0, discovery_order);
        auto ordered_dense_ids =
            at::arange(ordered_new_categories.numel(), long_options) +
            ActiveGroupCount(state);
        dense_ids_by_local_category.index_copy_(
            0, ordered_new_categories, ordered_dense_ids);

        auto categories_to_append = GatherMixedTuple(
            state, local_categories, ordered_new_categories);
        EnforceLogicalBudgetsBeforeMutation(state, categories_to_append);
        std::vector<int64_t> appended_string_bytes(
            state->scalar_types.size(), 0);
        for (size_t component = 0;
             component < state->scalar_types.size(); ++component) {
            if (IsStringScalarType(state->scalar_types[component])) {
                appended_string_bytes[component] =
                    categories_to_append.strings[component].bytes.numel();
            }
        }
        const auto projected_persistent = ProjectedPersistentPayloadBytes(
            state, ordered_new_categories.numel(), appended_string_bytes);
        auto mutation_peak = CheckedAdd(
            state->current_live_payload_bytes, projected_persistent,
            "composite mutation overlap exceeds signed 64-bit range");
        mutation_peak = CheckedAdd(
            mutation_peak, call_owned_payload_bytes,
            "composite mutation live payload exceeds signed 64-bit range");
        mutation_peak = CheckedAdd(
            mutation_peak,
            ChunkWorkspacePayloadBytes(
                state, selected_rows.numel(), chunk.string_bytes, true),
            "composite mutation live payload exceeds signed 64-bit range");
        mutation_peak = CheckedAdd(
            mutation_peak,
            LookupMergeWorkspaceBytes(
                state->dense_count, ordered_new_categories.numel()),
            "composite mutation live payload exceeds signed 64-bit range");
        EnforceLivePayloadBudget(state, mutation_peak);
        *peak_live_payload_bytes =
            std::max(*peak_live_payload_bytes, mutation_peak);
        *mutation_started = true;
        AppendDenseCategories(state, categories_to_append);
        if (FaultAfterArenaAppendEnabled()) {
            throw std::runtime_error(
                "injected composite fault after arena append");
        }
        // Stable local pair sorting already selected the earliest row per key,
        // in lexicographic order. Keep that order for lookup, not for dense ids.
        if (sorted_pair) {
            InsertLookupRun(state, {fingerprints.primary.index_select(0, new_local_categories),
                                    fingerprints.secondary.index_select(0, new_local_categories),
                                    dense_ids_by_local_category.index_select(0, new_local_categories),
                                    new_local_categories.numel(), false});
        } else {
            InsertLookupRun(state, MakeLookupRun(
                fingerprints.primary.index_select(0, ordered_new_categories),
                fingerprints.secondary.index_select(0, ordered_new_categories),
                ordered_dense_ids, UsesPackedKeys(state)));
        }
        state->current_live_payload_bytes =
            CurrentPersistentPayloadBytes(state);
    }

    output->index_copy_(
        0, selected_rows,
        dense_ids_by_local_category.index_select(0, local_encoded.codes));
}

at::Tensor EncodeResidentTuple(tqex_composite_group_key_state *state,
                               const tqex_batch_state *batch,
                               const int32_t *key_slots,
                               bool *mutation_started,
                               int64_t call_owned_payload_bytes,
                               int64_t *peak_live_payload_bytes) {
    const auto long_options =
        at::TensorOptions().dtype(at::kLong).device(state->device);
    auto output = at::zeros({batch->row_count}, long_options);
    auto selected_rows = SelectRows(batch->selection);
    if (selected_rows.numel() == 0) {
        *peak_live_payload_bytes = std::max(
            *peak_live_payload_bytes,
            state->current_live_payload_bytes);
        return output;
    }

    for (int64_t start = 0; start < selected_rows.numel();) {
        auto chunk = PlanEncodeChunk(
            state, batch, key_slots, selected_rows, start,
            call_owned_payload_bytes);
        *peak_live_payload_bytes = std::max(
            *peak_live_payload_bytes, chunk.workspace_peak_bytes);
        EncodeResidentTupleChunk(
            state, batch, key_slots, chunk, &output, mutation_started,
            call_owned_payload_bytes, peak_live_payload_bytes);
        start += chunk.selected_rows.numel();
    }
    return output;
}

int64_t InitialPersistentPayloadBytes(
    const std::vector<int32_t> &scalar_types) {
    int64_t total = 0;
    for (const auto scalar_type : scalar_types) {
        total = CheckedAdd(
            total, 16,
            "composite initial validity payload exceeds signed 64-bit range");
        if (IsStringScalarType(scalar_type)) {
            total = CheckedAdd(
                total, 16 * static_cast<int64_t>(sizeof(int64_t)) + 64,
                "composite initial VARCHAR payload exceeds signed 64-bit range");
        } else {
            total = CheckedAdd(
                total, 16 * static_cast<int64_t>(sizeof(int64_t)),
                "composite initial numeric payload exceeds signed 64-bit range");
        }
    }
    return total;
}

std::vector<PackedComponent> ValidatePackedNumericRanges(
    const int32_t *scalar_types,
    const tqex_composite_group_key_numeric_range *ranges,
    int32_t key_count) {
    if (!scalar_types || !ranges) {
        throw std::invalid_argument(
            "packed composite scalar types and ranges must not be null");
    }
    if (key_count < 1 ||
        key_count >
            static_cast<int32_t>(TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS)) {
        throw std::invalid_argument(
            "composite key count must be between one and eight");
    }

    std::vector<PackedComponent> result;
    result.reserve(static_cast<size_t>(key_count));
    auto product = static_cast<unsigned __int128>(1);
    const auto max_product = static_cast<unsigned __int128>(
        std::numeric_limits<int64_t>::max());
    for (int32_t component = 0; component < key_count; ++component) {
        const auto scalar_type = scalar_types[component];
        if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
            scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64) {
            throw std::invalid_argument(
                "packed composite keys support INT32/INT64 components only");
        }
        const auto &range = ranges[component];
        if (range.nullable != 0 && range.nullable != 1) {
            throw std::invalid_argument(
                "packed composite range nullable must be zero or one");
        }
        if (range.min_value > range.max_value) {
            throw std::invalid_argument(
                "packed composite range min_value exceeds max_value");
        }
        if (scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
            (range.min_value < std::numeric_limits<int32_t>::min() ||
             range.max_value > std::numeric_limits<int32_t>::max())) {
            throw std::invalid_argument(
                "packed composite range exceeds its physical INT32 domain");
        }
        const auto width =
            static_cast<unsigned __int128>(
                static_cast<__int128>(range.max_value) -
                static_cast<__int128>(range.min_value) + 1) +
            static_cast<unsigned __int128>(range.nullable);
        if (width == 0 || width > max_product ||
            product > max_product / width) {
            throw std::overflow_error(
                "packed composite mixed-radix product exceeds INT64_MAX");
        }
        result.push_back(
            {range.min_value, range.max_value,
             static_cast<int64_t>(width), static_cast<int64_t>(product),
             range.nullable != 0});
        product *= width;
    }
    return result;
}

struct PackedMixedValidation {
    std::vector<PackedComponent> packed_components;
    std::vector<TqexDictionaryDomain> expected_dictionary_domains;
};

PackedMixedValidation ValidatePackedMixedDomains(
    const int32_t *scalar_types,
    const tqex_composite_group_key_component_domain *domains,
    int32_t key_count) {
    if (!scalar_types || !domains) {
        throw std::invalid_argument(
            "packed mixed scalar types and domains must not be null");
    }
    if (key_count < 1 ||
        key_count >
            static_cast<int32_t>(TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS)) {
        throw std::invalid_argument(
            "composite key count must be between one and eight");
    }

    PackedMixedValidation result;
    result.packed_components.reserve(static_cast<size_t>(key_count));
    result.expected_dictionary_domains.resize(
        static_cast<size_t>(key_count));
    auto product = static_cast<unsigned __int128>(1);
    const auto max_product = static_cast<unsigned __int128>(
        std::numeric_limits<int64_t>::max());
    bool packable = true;
    for (int32_t component = 0; component < key_count; ++component) {
        const auto scalar_type = scalar_types[component];
        if (!IsSupportedScalarType(scalar_type)) {
            throw std::invalid_argument(
                "unsupported composite group key scalar type");
        }
        const auto &domain = domains[component];
        if (domain.kind ==
            TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_UNKNOWN) {
            packable = false;
            result.packed_components.push_back(PackedComponent {});
            continue;
        }
        if (domain.nullable != 0 && domain.nullable != 1) {
            throw std::invalid_argument(
                "packed mixed domain nullable must be zero or one");
        }

        unsigned __int128 width = 0;
        PackedComponent packed;
        packed.nullable = domain.nullable != 0;
        if (domain.kind ==
            TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_NUMERIC_RANGE) {
            if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
                scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64) {
                throw std::invalid_argument(
                    "packed mixed numeric domains require INT32/INT64 components");
            }
            if (domain.min_value > domain.max_value) {
                throw std::invalid_argument(
                    "packed mixed numeric min_value exceeds max_value");
            }
            if (scalar_type == TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
                (domain.min_value < std::numeric_limits<int32_t>::min() ||
                 domain.max_value > std::numeric_limits<int32_t>::max())) {
                throw std::invalid_argument(
                    "packed mixed numeric range exceeds its physical INT32 domain");
            }
            width = static_cast<unsigned __int128>(
                        static_cast<__int128>(domain.max_value) -
                        static_cast<__int128>(domain.min_value) + 1) +
                    static_cast<unsigned __int128>(domain.nullable);
            packed.min_value = domain.min_value;
            packed.max_value = domain.max_value;
            packed.kind = PackedComponentKind::NUMERIC_RANGE;
        } else if (
            domain.kind ==
            TQEX_COMPOSITE_GROUP_KEY_COMPONENT_DOMAIN_AUTHORITATIVE_DICTIONARY) {
            if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_STRING) {
                throw std::invalid_argument(
                    "packed mixed dictionary domains require VARCHAR components");
            }
            if (domain.dictionary_domain_id == 0 ||
                domain.dictionary_cardinality < 0 ||
                domain.dictionary_cardinality >
                    kMaxCompositeDictionaryCardinality) {
                throw std::invalid_argument(
                    "packed mixed authoritative dictionary metadata is invalid");
            }
            width = static_cast<unsigned __int128>(
                        domain.dictionary_cardinality) +
                    static_cast<unsigned __int128>(domain.nullable);
            packed.min_value = 0;
            packed.max_value = domain.dictionary_cardinality - 1;
            packed.kind = PackedComponentKind::AUTHORITATIVE_DICTIONARY;
            result.expected_dictionary_domains[
                static_cast<size_t>(component)] = {
                domain.dictionary_domain_id,
                domain.dictionary_cardinality,
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1};
        } else {
            throw std::invalid_argument(
                "unsupported packed mixed component domain kind");
        }

        if (width == 0 || width > max_product ||
            product > max_product / width) {
            packable = false;
        }
        if (packable) {
            packed.radix = static_cast<int64_t>(width);
            packed.multiplier = static_cast<int64_t>(product);
            product *= width;
        }
        result.packed_components.push_back(std::move(packed));
    }
    if (!packable) {
        result.packed_components.clear();
    }
    return result;
}

void CreateCompositeState(
    const int32_t *scalar_types, int32_t key_count, int32_t device_index,
    int64_t max_groups, int64_t max_string_bytes,
    int64_t max_live_payload_bytes, bool bounded,
    std::vector<PackedComponent> packed_components,
    std::vector<TqexDictionaryDomain> expected_dictionary_domains,
    bool packed_domains_trusted,
    tqex_composite_group_key_state **state) {
    if (!state || !scalar_types) {
        throw std::invalid_argument(
            "composite scalar types and state output must not be null");
    }
    if (key_count < 1 ||
        key_count >
            static_cast<int32_t>(TQEX_COMPOSITE_GROUP_KEY_MAX_COMPONENTS)) {
        throw std::invalid_argument(
            "composite key count must be between one and eight");
    }
    if (max_groups < 0 || max_string_bytes < 0 ||
        max_live_payload_bytes < 0) {
        throw std::invalid_argument(
            "composite group, string, and live payload bounds must be non-negative");
    }
    std::vector<int32_t> types;
    types.reserve(static_cast<size_t>(key_count));
    for (int32_t component = 0; component < key_count; ++component) {
        if (!IsSupportedScalarType(scalar_types[component])) {
            throw std::invalid_argument(
                "unsupported composite group key scalar type");
        }
        types.push_back(scalar_types[component]);
    }
    if (expected_dictionary_domains.empty()) {
        expected_dictionary_domains.resize(static_cast<size_t>(key_count));
    } else if (expected_dictionary_domains.size() !=
               static_cast<size_t>(key_count)) {
        throw std::invalid_argument(
            "composite expected dictionary-domain width differs from key count");
    }
    const auto initial_payload = InitialPersistentPayloadBytes(types);
    if (initial_payload > max_live_payload_bytes) {
        throw CompositeBudgetExceeded(
            "composite max_live_payload_bytes budget is smaller than the initial resident arenas");
    }
    EnsureCpuThreadCap();
    auto device = ResolveDevice(device_index);
    if (!device.is_cpu()) {
        auto probe = at::empty(
            {0}, at::TensorOptions().dtype(at::kByte).device(device));
        (void)probe;
    }
    auto created = std::make_unique<tqex_composite_group_key_state>(
        device, std::move(types), max_groups, max_string_bytes,
        max_live_payload_bytes, bounded, std::move(packed_components),
        std::move(expected_dictionary_domains), packed_domains_trusted);
    created->fingerprint_bits = ConfiguredFingerprintBits();
    created->current_live_payload_bytes =
        CurrentPersistentPayloadBytes(created.get());
    created->peak_live_payload_bytes = created->current_live_payload_bytes;
    *state = created.release();
}

size_t ValidateSelectedExportComponent(
    const tqex_composite_group_key_state *state, int32_t component_index,
    bool require_string) {
    EnsureStateUsable(state);
    if (component_index < 0 ||
        static_cast<size_t>(component_index) >= state->scalar_types.size()) {
        throw std::out_of_range(
            "composite selected export component is out of range");
    }
    const auto component = static_cast<size_t>(component_index);
    const auto is_string = IsStringScalarType(state->scalar_types[component]);
    if (require_string != is_string) {
        throw std::invalid_argument(
            require_string
                ? "selected string composite export requires a VARCHAR component"
                : "selected numeric composite export does not accept VARCHAR components");
    }
    return component;
}

at::Tensor LoadSelectedDenseIds(
    const tqex_composite_group_key_state *state, const int64_t *dense_ids,
    int64_t dense_id_count) {
    if (dense_id_count < 0) {
        throw std::invalid_argument(
            "composite selected export dense-id count must be non-negative");
    }
    const auto cpu_options =
        at::TensorOptions().dtype(at::kLong).device(at::kCPU);
    if (dense_id_count == 0) {
        return at::empty({0}, cpu_options).to(state->device);
    }
    if (!dense_ids) {
        throw std::invalid_argument(
            "composite selected export dense ids must not be null");
    }
    auto host_ids = at::from_blob(
        const_cast<int64_t *>(dense_ids), {dense_id_count}, cpu_options);
    const auto minimum = host_ids.min().item<int64_t>();
    const auto maximum = host_ids.max().item<int64_t>();
    if (minimum < 0 || maximum >= ActiveGroupCount(state)) {
        throw std::out_of_range(
            "composite selected export dense id is out of range");
    }
    // Exactly one host-to-device transfer for the whole selected page.
    return host_ids.to(state->device);
}

void EnforceSelectedExportRowBudget(
    const tqex_composite_group_key_state *state, int64_t row_count,
    bool string_component) {
    const auto bytes_per_row = string_component ? 96 : 32;
    const auto projected = CheckedAdd(
        state->current_live_payload_bytes,
        CheckedMultiply(
            row_count, bytes_per_row,
            "composite selected export row workspace exceeds signed 64-bit range"),
        "composite selected export live payload exceeds signed 64-bit range");
    EnforceLivePayloadBudget(state, projected);
}

void EnforceSelectedStringByteBudget(
    const tqex_composite_group_key_state *state, int64_t row_count,
    int64_t byte_count) {
    auto workspace = CheckedMultiply(
        row_count, 96,
        "composite selected VARCHAR row workspace exceeds signed 64-bit range");
    workspace = CheckedAdd(
        workspace,
        CheckedMultiply(
            byte_count, 32,
            "composite selected VARCHAR byte workspace exceeds signed 64-bit range"),
        "composite selected VARCHAR workspace exceeds signed 64-bit range");
    EnforceLivePayloadBudget(
        state,
        CheckedAdd(
            state->current_live_payload_bytes, workspace,
            "composite selected VARCHAR live payload exceeds signed 64-bit range"));
}

} // namespace

extern "C" uint32_t tqex_composite_group_key_c_api_version(void) {
    return TQEX_COMPOSITE_GROUP_KEY_C_API_VERSION;
}

extern "C" int32_t tqex_composite_group_key_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        auto device = ResolveDevice(device_index);
        if (!device.is_cpu()) {
            auto probe = at::empty(
                {0}, at::TensorOptions().dtype(at::kByte).device(device));
            (void)probe;
        }
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite group key backend error");
        return 0;
    }
}

extern "C" int32_t tqex_composite_group_key_state_create(
    const int32_t *scalar_types, int32_t key_count, int32_t device_index,
    tqex_composite_group_key_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        CreateCompositeState(
            scalar_types, key_count, device_index,
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::max(), false, {}, {}, false,
            state);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite group key creation error");
        return 1;
    }
}

extern "C" int32_t
tqex_composite_group_key_state_create_packed_numeric(
    const int32_t *scalar_types,
    const tqex_composite_group_key_numeric_range *ranges,
    int32_t key_count, int32_t device_index,
    tqex_composite_group_key_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        auto packed_numeric =
            ValidatePackedNumericRanges(scalar_types, ranges, key_count);
        CreateCompositeState(
            scalar_types, key_count, device_index,
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::max(), false,
            std::move(packed_numeric), {}, false, state);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native packed composite group key creation error");
        return 1;
    }
}

extern "C" int32_t
tqex_composite_group_key_state_create_packed_mixed(
    const int32_t *scalar_types,
    const tqex_composite_group_key_component_domain *domains,
    int32_t key_count, int32_t device_index,
    tqex_composite_group_key_state **state, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        auto validated =
            ValidatePackedMixedDomains(scalar_types, domains, key_count);
        CreateCompositeState(
            scalar_types, key_count, device_index,
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::max(), false,
            std::move(validated.packed_components),
            std::move(validated.expected_dictionary_domains), true, state);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native packed mixed composite group key creation error");
        return 1;
    }
}

extern "C" int32_t tqex_composite_group_key_state_create_bounded(
    const int32_t *scalar_types, int32_t key_count, int32_t device_index,
    int64_t max_groups, int64_t max_string_bytes,
    int64_t max_live_payload_bytes, tqex_composite_group_key_state **state,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        CreateCompositeState(
            scalar_types, key_count, device_index, max_groups,
            max_string_bytes, max_live_payload_bytes, true, {}, {}, false,
            state);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native bounded composite group key creation error");
        return 1;
    }
}

extern "C" int32_t tqex_composite_group_key_state_encode_batch(
    tqex_composite_group_key_state *state, tqex_batch_state *batch,
    const int32_t *key_slots, int32_t key_count, int32_t *output_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    bool mutation_started = false;
    bool bindings_prepared = false;
    CompositeDictionaryBindingSnapshot binding_snapshot;
    try {
        if (!state || !batch || !key_slots || !output_slot) {
            throw std::invalid_argument(
                "composite state, batch, key slots, and output slot must not be null");
        }
        EnsureStateUsable(state);
        if (key_count != static_cast<int32_t>(state->scalar_types.size())) {
            throw std::invalid_argument(
                "composite encode key count differs from state");
        }
        EnsureCpuThreadCap();
        if (batch->device != state->device || batch->row_count < 0 ||
            !batch->selection.defined() ||
            batch->selection.device() != state->device ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument(
                "resident batch device, row count, or selection is invalid");
        }
        ValidateEncodeColumns(state, batch, key_slots);
        binding_snapshot =
            BindCompositeDictionaryDomains(state, batch, key_slots);
        bindings_prepared = true;
        const auto call_owned_payload_bytes =
            CallOwnedPayloadBytes(batch->row_count);
        auto call_peak = CheckedAdd(
            state->current_live_payload_bytes, call_owned_payload_bytes,
            "composite call live payload exceeds signed 64-bit range");
        EnforceLivePayloadBudget(state, call_peak);
        auto output_validity = batch->selection.clone();
        auto encoded = EncodeResidentTuple(
            state, batch, key_slots, &mutation_started,
            call_owned_payload_bytes, &call_peak);
        AppendResidentInt64Column(batch, std::move(encoded),
                                  std::move(output_validity), output_slot,
                                  state->device);
        state->current_live_payload_bytes =
            CurrentPersistentPayloadBytes(state);
        state->peak_live_payload_bytes =
            std::max(state->peak_live_payload_bytes, call_peak);
        return 0;
    } catch (const CompositeBudgetExceeded &exception) {
        if (state && bindings_prepared && !mutation_started) {
            RestoreCompositeDictionaryBindings(
                state, std::move(binding_snapshot));
        }
        if (state && mutation_started) {
            state->poisoned = true;
        }
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (const std::exception &exception) {
        if (state && bindings_prepared && !mutation_started) {
            RestoreCompositeDictionaryBindings(
                state, std::move(binding_snapshot));
        }
        if (state && mutation_started) {
            state->poisoned = true;
        }
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        if (state && bindings_prepared && !mutation_started) {
            RestoreCompositeDictionaryBindings(
                state, std::move(binding_snapshot));
        }
        if (state && mutation_started) {
            state->poisoned = true;
        }
        CopyError(error, error_capacity,
                  "unknown native composite group key encoding error");
        return 1;
    }
}

extern "C" int32_t tqex_composite_group_key_state_lookup_batch(
    const tqex_composite_group_key_state *state, tqex_batch_state *batch,
    const int32_t *key_slots, int32_t key_count, int32_t *output_slot,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (output_slot) {
        *output_slot = -1;
    }
    try {
        if (!state || !batch || !key_slots || !output_slot) {
            throw std::invalid_argument(
                "composite lookup state, batch, key slots, and output slot must not be null");
        }
        EnsureStateUsable(state);
        if (key_count != static_cast<int32_t>(state->scalar_types.size())) {
            throw std::invalid_argument(
                "composite lookup key count differs from state");
        }
        for (const auto scalar_type : state->scalar_types) {
            if (scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT32 &&
                scalar_type != TQEX_COMPOSITE_GROUP_KEY_SCALAR_INT64) {
                throw std::invalid_argument(
                    "composite lookup supports INT32/INT64 components only");
            }
        }
        EnsureCpuThreadCap();
        if (batch->device != state->device || batch->row_count < 0 ||
            !batch->selection.defined() ||
            batch->selection.device() != state->device ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument(
                "resident lookup batch device, row count, or selection is invalid");
        }
        ValidateEncodeColumns(state, batch, key_slots);
        const auto bool_options =
            at::TensorOptions().dtype(at::kBool).device(state->device);
        const auto long_options =
            at::TensorOptions().dtype(at::kLong).device(state->device);
        auto lookup_mask = batch->selection.clone();
        for (int32_t component = 0; component < key_count; ++component) {
            const auto &column =
                batch->columns[static_cast<size_t>(key_slots[component])];
            if (column.validity.defined()) {
                lookup_mask &= column.validity;
            }
        }
        auto lookup_rows = SelectRows(lookup_mask);
        auto output = at::zeros({batch->row_count}, long_options);
        auto output_validity = at::zeros({batch->row_count}, bool_options);
        const auto call_owned_payload_bytes =
            LookupCallOwnedPayloadBytes(batch->row_count);
        auto call_peak = CheckedAdd(
            state->current_live_payload_bytes, call_owned_payload_bytes,
            "composite lookup live payload exceeds signed 64-bit range");
        if (lookup_rows.numel() > 0) {
            auto string_bytes = SelectedStringBytesByComponent(
                state, batch, key_slots, lookup_rows);
            call_peak = CheckedAdd(
                call_peak,
                ChunkWorkspacePayloadBytes(
                    state, lookup_rows.numel(), string_bytes, true),
                "composite lookup workspace exceeds signed 64-bit range");
        }
        EnforceLivePayloadBudget(state, call_peak);
        if (lookup_rows.numel() > 0 && state->dense_count > 0) {
            auto queries = LoadSelectedMixedTuple(
                state, batch, key_slots, lookup_rows);
            auto fingerprints = BuildTupleFingerprints(state, queries);
            auto matched = LookupExistingDenseIds(
                state, queries, fingerprints, call_owned_payload_bytes,
                &call_peak);
            auto found = matched.ge(0);
            output.index_copy_(0, lookup_rows, matched.clamp_min(0));
            output_validity.index_copy_(0, lookup_rows, found);
        }
        AppendResidentInt64Column(
            batch, std::move(output), std::move(output_validity),
            output_slot, state->device);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite group key lookup error");
        return 1;
    }
}

extern "C" int64_t tqex_composite_group_key_active_group_count(
    const tqex_composite_group_key_state *state) {
    return state ? (state->poisoned ? -1 : ActiveGroupCount(state)) : 0;
}

extern "C" int64_t tqex_composite_group_key_current_string_bytes(
    const tqex_composite_group_key_state *state) {
    return !state || state->poisoned ? -1 : CurrentStringBytes(state);
}

extern "C" int64_t tqex_composite_group_key_current_live_payload_bytes(
    const tqex_composite_group_key_state *state) {
    return !state || state->poisoned ? -1
                                     : state->current_live_payload_bytes;
}

extern "C" int64_t tqex_composite_group_key_peak_live_payload_bytes(
    const tqex_composite_group_key_state *state) {
    return !state || state->poisoned ? -1
                                     : state->peak_live_payload_bytes;
}

extern "C" int32_t tqex_composite_group_key_state_export_dense_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    int64_t start_index, int64_t *values_out, uint8_t *validity_out,
    int64_t capacity, int64_t *written, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    try {
        if (!state || !written) {
            throw std::invalid_argument(
                "composite state and written output must not be null");
        }
        EnsureStateUsable(state);
        if (component_index < 0 ||
            static_cast<size_t>(component_index) >= state->dense_values.size()) {
            throw std::out_of_range(
                "composite export component is out of range");
        }
        if (IsStringScalarType(
                state->scalar_types[static_cast<size_t>(component_index)])) {
            throw std::invalid_argument(
                "numeric composite export does not accept VARCHAR components");
        }
        if (start_index < 0 || capacity < 0) {
            throw std::invalid_argument(
                "composite export start and capacity must be non-negative");
        }
        const auto group_count = ActiveGroupCount(state);
        if (start_index > group_count) {
            throw std::out_of_range(
                "composite export start is past the dense key range");
        }
        const auto write_count =
            std::min<int64_t>(group_count - start_index, capacity);
        if (write_count == 0) {
            return 0;
        }
        if (!values_out || !validity_out) {
            throw std::invalid_argument(
                "composite export buffers must not be null");
        }

        // Key payload transfer is confined to this explicit final-export API.
        auto host_values = state->dense_values[static_cast<size_t>(component_index)]
                               .narrow(0, start_index, write_count)
                               .to(at::kCPU)
                               .contiguous();
        auto host_validity = state->dense_validity[static_cast<size_t>(component_index)]
                                 .narrow(0, start_index, write_count)
                                 .to(at::kByte)
                                 .to(at::kCPU)
                                 .contiguous();
        std::memcpy(values_out, host_values.data_ptr<int64_t>(),
                    static_cast<size_t>(write_count) * sizeof(int64_t));
        std::memcpy(validity_out, host_validity.data_ptr<uint8_t>(),
                    static_cast<size_t>(write_count) * sizeof(uint8_t));
        *written = write_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite group key export error");
        return 1;
    }
}

extern "C" int32_t
tqex_composite_group_key_state_export_dense_string_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    int64_t start_index, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out,
    int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *offsets_written,
    int64_t *bytes_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (offsets_written) {
        *offsets_written = 0;
    }
    if (bytes_written) {
        *bytes_written = 0;
    }
    try {
        if (!state || !offsets_written || !bytes_written) {
            throw std::invalid_argument(
                "composite string state and output counters must not be null");
        }
        EnsureStateUsable(state);
        if (component_index < 0 ||
            static_cast<size_t>(component_index) >=
                state->dense_strings.size()) {
            throw std::out_of_range(
                "composite string export component is out of range");
        }
        const auto component = static_cast<size_t>(component_index);
        if (!IsStringScalarType(state->scalar_types[component])) {
            throw std::invalid_argument(
                "string composite export requires a VARCHAR component");
        }
        if (start_index < 0 || offsets_out_capacity < 0 ||
            bytes_out_capacity < 0 || validity_out_capacity < 0) {
            throw std::invalid_argument(
                "composite string export start and capacities must be non-negative");
        }
        const auto group_count = ActiveGroupCount(state);
        if (start_index > group_count) {
            throw std::out_of_range(
                "composite string export start is past the dense key range");
        }
        if (start_index == group_count) {
            return 0;
        }
        if (offsets_out_capacity < 2 || validity_out_capacity < 1) {
            throw std::invalid_argument(
                "composite string export requires offset and validity capacity");
        }
        if (!offsets_out || !validity_out ||
            (bytes_out_capacity > 0 && !bytes_out)) {
            throw std::invalid_argument(
                "composite string export buffers must not be null");
        }

        const auto candidate_count = std::min<int64_t>(
            group_count - start_index,
            std::min<int64_t>(offsets_out_capacity - 1,
                              validity_out_capacity));
        const auto &arena = state->dense_strings[component];
        auto host_offsets = arena.offsets
                                .narrow(0, start_index,
                                        candidate_count + 1)
                                .to(at::kCPU)
                                .contiguous();
        const auto *offset_data = host_offsets.data_ptr<int64_t>();
        const auto byte_start = offset_data[0];
        int64_t write_count = 0;
        while (write_count < candidate_count &&
               offset_data[write_count + 1] - byte_start <=
                   bytes_out_capacity) {
            ++write_count;
        }
        offsets_out[0] = 0;
        for (int64_t index = 0; index < write_count; ++index) {
            offsets_out[index + 1] =
                offset_data[index + 1] - byte_start;
        }
        const auto write_bytes = offsets_out[write_count];
        if (write_bytes > 0) {
            auto host_bytes = arena.bytes
                                  .narrow(0, byte_start, write_bytes)
                                  .to(at::kCPU)
                                  .contiguous();
            std::memcpy(bytes_out, host_bytes.data_ptr<uint8_t>(),
                        static_cast<size_t>(write_bytes));
        }
        if (write_count > 0) {
            auto host_validity = state->dense_validity[component]
                                     .narrow(0, start_index, write_count)
                                     .to(at::kByte)
                                     .to(at::kCPU)
                                     .contiguous();
            std::memcpy(validity_out,
                        host_validity.data_ptr<uint8_t>(),
                        static_cast<size_t>(write_count));
        }
        *offsets_written = write_count + 1;
        *bytes_written = write_bytes;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native composite string export error");
        return 1;
    }
}

extern "C" int32_t
tqex_composite_group_key_state_export_selected_dense_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    const int64_t *dense_ids, int64_t dense_id_count, int64_t *values_out,
    uint8_t *validity_out, int64_t output_capacity, int64_t *written,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    try {
        if (!state || !written) {
            throw std::invalid_argument(
                "composite selected numeric state and written output must not be null");
        }
        const auto component =
            ValidateSelectedExportComponent(state, component_index, false);
        if (output_capacity < 0 || dense_id_count < 0) {
            throw std::invalid_argument(
                "composite selected numeric capacities must be non-negative");
        }
        if (output_capacity < dense_id_count) {
            throw std::invalid_argument(
                "composite selected numeric output capacity is too small");
        }
        if (dense_id_count == 0) {
            return 0;
        }
        if (!values_out || !validity_out) {
            throw std::invalid_argument(
                "composite selected numeric output buffers must not be null");
        }
        EnforceSelectedExportRowBudget(state, dense_id_count, false);
        auto selected_ids =
            LoadSelectedDenseIds(state, dense_ids, dense_id_count);
        auto selected_values = state->dense_values[component]
                                   .index_select(0, selected_ids)
                                   .to(at::kCPU)
                                   .contiguous();
        auto selected_validity = state->dense_validity[component]
                                     .index_select(0, selected_ids)
                                     .to(at::kByte)
                                     .to(at::kCPU)
                                     .contiguous();
        std::memcpy(values_out, selected_values.data_ptr<int64_t>(),
                    static_cast<size_t>(dense_id_count) * sizeof(int64_t));
        std::memcpy(validity_out, selected_validity.data_ptr<uint8_t>(),
                    static_cast<size_t>(dense_id_count));
        *written = dense_id_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native selected composite numeric export error");
        return 1;
    }
}

extern "C" int32_t
tqex_composite_group_key_state_export_selected_dense_string_component(
    const tqex_composite_group_key_state *state, int32_t component_index,
    const int64_t *dense_ids, int64_t dense_id_count, int64_t *offsets_out,
    int64_t offsets_out_capacity, uint8_t *bytes_out,
    int64_t bytes_out_capacity, uint8_t *validity_out,
    int64_t validity_out_capacity, int64_t *offsets_written,
    int64_t *bytes_written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (offsets_written) {
        *offsets_written = 0;
    }
    if (bytes_written) {
        *bytes_written = 0;
    }
    try {
        if (!state || !offsets_written || !bytes_written) {
            throw std::invalid_argument(
                "composite selected string state and output counters must not be null");
        }
        const auto component =
            ValidateSelectedExportComponent(state, component_index, true);
        if (dense_id_count < 0 || offsets_out_capacity < 0 ||
            bytes_out_capacity < 0 || validity_out_capacity < 0) {
            throw std::invalid_argument(
                "composite selected string capacities must be non-negative");
        }
        if (dense_id_count == std::numeric_limits<int64_t>::max() ||
            offsets_out_capacity < dense_id_count + 1 ||
            validity_out_capacity < dense_id_count) {
            throw std::invalid_argument(
                "composite selected string offset or validity capacity is too small");
        }
        if (!offsets_out || (dense_id_count > 0 && !validity_out) ||
            (bytes_out_capacity > 0 && !bytes_out)) {
            throw std::invalid_argument(
                "composite selected string output buffers must not be null");
        }
        if (dense_id_count == 0) {
            offsets_out[0] = 0;
            *offsets_written = 1;
            return 0;
        }

        EnforceSelectedExportRowBudget(state, dense_id_count, true);
        auto selected_ids =
            LoadSelectedDenseIds(state, dense_ids, dense_id_count);
        const auto &arena = state->dense_strings[component];
        auto starts = arena.offsets.index_select(0, selected_ids);
        auto ends = arena.offsets.index_select(0, selected_ids + 1);
        auto selected_validity =
            state->dense_validity[component].index_select(0, selected_ids);
        auto lengths = at::where(
            selected_validity, ends - starts, at::zeros_like(starts));
        auto cumulative = at::cumsum(lengths, 0);
        const auto byte_count =
            cumulative.select(0, dense_id_count - 1).item<int64_t>();
        EnforceSelectedStringByteBudget(state, dense_id_count, byte_count);
        if (byte_count > bytes_out_capacity) {
            throw std::invalid_argument(
                "composite selected string byte capacity is too small");
        }

        auto destination = at::arange(
            byte_count,
            at::TensorOptions().dtype(at::kLong).device(state->device));
        auto owner = at::bucketize(destination, cumulative, false, true);
        auto destination_starts = cumulative - lengths;
        auto source_positions = starts.index_select(0, owner) + destination -
                                destination_starts.index_select(0, owner);
        auto selected_bytes =
            arena.bytes.index_select(0, source_positions).to(at::kCPU).contiguous();
        auto packed_offsets = at::cat(
                                  {at::zeros(
                                       {1}, at::TensorOptions()
                                                .dtype(at::kLong)
                                                .device(state->device)),
                                   cumulative},
                                  0)
                                  .to(at::kCPU)
                                  .contiguous();
        auto host_validity = selected_validity
                                 .to(at::kByte)
                                 .to(at::kCPU)
                                 .contiguous();
        std::memcpy(offsets_out, packed_offsets.data_ptr<int64_t>(),
                    static_cast<size_t>(dense_id_count + 1) * sizeof(int64_t));
        if (byte_count > 0) {
            std::memcpy(bytes_out, selected_bytes.data_ptr<uint8_t>(),
                        static_cast<size_t>(byte_count));
        }
        std::memcpy(validity_out, host_validity.data_ptr<uint8_t>(),
                    static_cast<size_t>(dense_id_count));
        *offsets_written = dense_id_count + 1;
        *bytes_written = byte_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native selected composite string export error");
        return 1;
    }
}

extern "C" int32_t
tqex_composite_group_key_state_export_selected_dense_dictionary_codes(
    const tqex_composite_group_key_state *state, int32_t component_index,
    const int64_t *dense_ids, int64_t dense_id_count, int32_t *codes_out,
    uint8_t *validity_out, int64_t output_capacity,
    uint64_t *domain_id_out, int64_t *domain_cardinality_out,
    int32_t *domain_semantics_out, int64_t *written,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (domain_id_out) {
        *domain_id_out = 0;
    }
    if (domain_cardinality_out) {
        *domain_cardinality_out = 0;
    }
    if (domain_semantics_out) {
        *domain_semantics_out = TQEX_DICTIONARY_SEMANTICS_NONE;
    }
    if (written) {
        *written = 0;
    }
    try {
        if (!state || !domain_id_out || !domain_cardinality_out ||
            !domain_semantics_out || !written) {
            throw std::invalid_argument(
                "composite selected dictionary state, domain, and written outputs must not be null");
        }
        EnsureStateUsable(state);
        if (component_index < 0 ||
            static_cast<size_t>(component_index) >=
                state->scalar_types.size()) {
            throw std::out_of_range(
                "composite selected dictionary component is out of range");
        }
        const auto component = static_cast<size_t>(component_index);
        if (!IsStringScalarType(state->scalar_types[component]) ||
            !UsesDictionaryCodes(state, component)) {
            throw std::invalid_argument(
                "composite selected dictionary export requires an authoritative VARCHAR component");
        }
        const auto &domain = state->string_dictionary_domains[component];
        if (domain.id == 0 || domain.cardinality < 0 ||
            domain.semantics !=
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
            throw std::runtime_error(
                "composite selected dictionary domain is invalid");
        }
        if (dense_id_count < 0 || output_capacity < dense_id_count) {
            throw std::invalid_argument(
                "composite selected dictionary output capacity is too small");
        }
        if (dense_id_count > 0 && (!codes_out || !validity_out)) {
            throw std::invalid_argument(
                "composite selected dictionary output buffers must not be null");
        }
        EnforceSelectedExportRowBudget(state, dense_id_count, false);
        auto selected_ids =
            LoadSelectedDenseIds(state, dense_ids, dense_id_count);
        auto selected_validity = state->dense_validity[component]
                                     .index_select(0, selected_ids);
        auto selected_codes = at::where(
                                  selected_validity,
                                  state->dense_values[component]
                                      .index_select(0, selected_ids),
                                  at::zeros(
                                      {dense_id_count},
                                      at::TensorOptions()
                                          .dtype(at::kInt)
                                          .device(state->device)))
                                  .to(at::kCPU)
                                  .contiguous();
        auto host_validity = selected_validity
                                 .to(at::kByte)
                                 .to(at::kCPU)
                                 .contiguous();
        if (dense_id_count > 0) {
            std::memcpy(codes_out, selected_codes.data_ptr<int32_t>(),
                        static_cast<size_t>(dense_id_count) *
                            sizeof(int32_t));
            std::memcpy(validity_out,
                        host_validity.data_ptr<uint8_t>(),
                        static_cast<size_t>(dense_id_count));
        }
        *domain_id_out = domain.id;
        *domain_cardinality_out = domain.cardinality;
        *domain_semantics_out = domain.semantics;
        *written = dense_id_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown native selected composite dictionary export error");
        return 1;
    }
}

extern "C" void tqex_composite_group_key_state_destroy(
    tqex_composite_group_key_state *state) {
    delete state;
}
