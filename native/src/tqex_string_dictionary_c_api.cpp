// SPDX-License-Identifier: Apache-2.0
#include "tqex_string_dictionary_c_api.h"

#include "tqex_batch_internal.hpp"
#include "tqex_string_dictionary_internal.hpp"
#include "tqex_string_c_api.h"
#include "tqex_string_internal.hpp"
#include "tqex_string_tcr_internal.hpp"
#include "tqex_thread_config_internal.hpp"
#ifdef TQEX_ROCM_STRING_KERNELS
#include "tqex_rocm_device_probe.hpp"
#endif

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using tqex::string_tcr::GatherStrings;
using tqex::string_tcr::GatherStringsWorkspaceBytes;
using tqex::string_tcr::ExactLexWorkspaceBytes;
using tqex::string_tcr::ResidentStringBuffer;
using tqex::string_tcr::SaturatingAdd;
using tqex::string_tcr::SaturatingMultiply;
using tqex::string_tcr::TensorPayloadBytes;

struct TqexStringDictionaryPredicateLutEntry {
    std::string key;
    at::Tensor values;
};

struct TqexStringDictionaryTransformLutEntry {
    std::string key;
    at::Tensor values;
    int64_t derived_cardinality = 0;
};

struct tqex_string_dictionary_state {
    tqex_string_dictionary_state(
        at::Device device_p, int32_t device_index_p,
        int64_t max_rows_p, int64_t max_unique_values_p,
        int64_t max_string_bytes_p, int64_t max_live_payload_bytes_p,
        uint64_t domain_id_p)
        : device(std::move(device_p)), device_index(device_index_p),
          max_rows(max_rows_p), max_unique_values(max_unique_values_p),
          max_string_bytes(max_string_bytes_p),
          max_live_payload_bytes(max_live_payload_bytes_p),
          domain_id(domain_id_p) {
        const auto long_options =
            at::TensorOptions().dtype(at::kLong).device(device);
        const auto bool_options =
            at::TensorOptions().dtype(at::kBool).device(device);
        build_row_ids = at::empty({0}, long_options);
        build_offsets = at::zeros({1}, long_options);
        build_bytes = at::empty(
            {0}, at::TensorOptions().dtype(at::kByte).device(device));
        build_validity = at::empty({0}, bool_options);
    }

    at::Device device;
    int32_t device_index;
    int32_t phase = TQEX_STRING_DICTIONARY_BUILDING;
    int64_t max_rows;
    int64_t max_unique_values;
    int64_t max_string_bytes;
    int64_t max_live_payload_bytes;
    uint64_t domain_id;
    mutable int64_t peak_live_payload_bytes = 0;
    int64_t current_live_payload_bytes = 0;

    // BUILDING-only full-column TCR and explicit ROWID identity.
    at::Tensor build_row_ids;
    at::Tensor build_offsets;
    at::Tensor build_bytes;
    at::Tensor build_validity;

    // FINALIZED immutable dictionary and row lookup tensors.
    at::Tensor sorted_row_ids;
    at::Tensor row_codes;
    at::Tensor row_validity;
    at::Tensor category_offsets;
    at::Tensor category_bytes;

    // Configured only while BUILDING and published with the immutable domain.
    // CPU dictionaries alias existing categories; CUDA mirrors own an extra
    // host TCR, charged to the same state/registry logical payload budget.
    int64_t host_category_mirror_budget = 0;
    int64_t host_category_mirror_owned_bytes = 0;
    at::Tensor host_category_offsets;
    at::Tensor host_category_bytes;

    // FINALIZED-only, dictionary-owned predicate results. A fixed entry cap,
    // caller admission bound, and the state's original live-payload bound
    // make keys and BOOL LUT tensors bounded. The mutex is also the
    // single-flight gate: category evaluation completes before one atomic
    // vector publication, so readers never observe a partial LUT.
    mutable std::mutex predicate_lut_mutex;
    std::vector<TqexStringDictionaryPredicateLutEntry> predicate_luts;
    std::atomic<int64_t> predicate_lut_payload_bytes {0};
    std::atomic<int64_t> predicate_lut_build_count {0};
    std::atomic<int64_t> predicate_lut_hit_count {0};
    std::atomic<int64_t> predicate_lut_rejection_count {0};

    // FINALIZED-only category transforms. Unlike predicate LUTs these tensors
    // may use fixed-width result types such as INT64. The same admission and
    // single-flight rules ensure category work is never repeated per morsel.
    std::vector<TqexStringDictionaryTransformLutEntry> transform_luts;
    std::atomic<int64_t> transform_lut_payload_bytes {0};
};

struct tqex_string_dictionary_selected_export {
    std::vector<int64_t> offsets {0};
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> validity;
};

namespace {

constexpr int32_t kMaxCpuThreads = 8;
std::atomic<uint64_t> g_next_dictionary_domain_id {1};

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

int32_t ConfiguredCpuThreadCap() {
    const auto *configured = std::getenv("TQEX_MAX_CPU_THREADS");
    if (!configured || !configured[0]) {
        return kMaxCpuThreads;
    }
    char *end = nullptr;
    const auto parsed = std::strtol(configured, &end, 10);
    if (!end || *end != '\0' || parsed < 1) {
        return kMaxCpuThreads;
    }
    return static_cast<int32_t>(
        std::min<long>(parsed, kMaxCpuThreads));
}

void EnsureCpuThreadCap() {
    const auto configured = ConfiguredCpuThreadCap();
    const auto current = at::get_num_threads();
    const auto target = std::min(current, configured);
    if (current > target) {
        at::set_num_threads(target);
    }
    TqexInitializeInteropThreadCapOnce();
    if (at::get_num_interop_threads() > kMaxCpuThreads) {
        throw std::runtime_error(
            "ATen inter-op thread pool exceeds the 8-thread TQEX cap");
    }
}

uint64_t AllocateDomainId() {
    const auto id =
        g_next_dictionary_domain_id.fetch_add(1, std::memory_order_relaxed);
    if (id == 0 || id == std::numeric_limits<uint64_t>::max()) {
        throw std::overflow_error("string dictionary domain id space is exhausted");
    }
    return id;
}

int64_t StatePayloadBytes(const tqex_string_dictionary_state *state) {
    int64_t payload = 0;
    const auto add = [&](const at::Tensor &tensor) {
        payload = SaturatingAdd(payload, TensorPayloadBytes(tensor));
    };
    add(state->build_row_ids);
    add(state->build_offsets);
    add(state->build_bytes);
    add(state->build_validity);
    add(state->sorted_row_ids);
    add(state->row_codes);
    add(state->row_validity);
    add(state->category_offsets);
    add(state->category_bytes);
    payload = SaturatingAdd(payload, state->host_category_mirror_owned_bytes);
    payload = SaturatingAdd(
        payload,
        state->predicate_lut_payload_bytes.load(std::memory_order_relaxed));
    payload = SaturatingAdd(
        payload,
        state->transform_lut_payload_bytes.load(std::memory_order_relaxed));
    return payload;
}

void RecordAdmittedPeak(const tqex_string_dictionary_state *state,
                        int64_t projected) {
    if (projected > state->max_live_payload_bytes) {
        throw std::runtime_error(
            "string dictionary live payload " + std::to_string(projected) +
            " exceeds max_live_payload_bytes " +
            std::to_string(state->max_live_payload_bytes));
    }
    state->peak_live_payload_bytes =
        std::max(state->peak_live_payload_bytes, projected);
}

void RequireBuilding(const tqex_string_dictionary_state *state) {
    if (!state) {
        throw std::invalid_argument("string dictionary state must not be null");
    }
    if (state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        throw std::runtime_error("string dictionary state is poisoned");
    }
    if (state->phase != TQEX_STRING_DICTIONARY_BUILDING) {
        throw std::invalid_argument(
            "string dictionary state is already finalized");
    }
}

void RequireFinalized(const tqex_string_dictionary_state *state) {
    if (!state) {
        throw std::invalid_argument("string dictionary state must not be null");
    }
    if (state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        throw std::runtime_error("string dictionary state is poisoned");
    }
    if (state->phase != TQEX_STRING_DICTIONARY_FINALIZED) {
        throw std::invalid_argument(
            "string dictionary state is not finalized");
    }
}

const TqexBatchColumn &RequireRowIdColumn(
    const tqex_batch_state *batch, int32_t row_id_slot,
    const at::Device &device) {
    if (!batch || batch->device != device) {
        throw std::invalid_argument(
            "resident batch and string dictionary devices differ");
    }
    if (row_id_slot < 0 ||
        static_cast<size_t>(row_id_slot) >= batch->columns.size()) {
        throw std::out_of_range("dictionary ROWID slot is out of range");
    }
    const auto &column = batch->columns[static_cast<size_t>(row_id_slot)];
    if (column.scalar_type != TQEX_BATCH_SCALAR_INT64 ||
        !column.values.defined() || column.values.scalar_type() != at::kLong ||
        column.values.device() != device ||
        column.values.numel() != batch->row_count ||
        !column.validity.defined() ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.device() != device ||
        column.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "dictionary ROWID column must be resident non-NULL INT64");
    }
    if (batch->row_count > 0 &&
        !column.validity.all().item<bool>()) {
        throw std::invalid_argument(
            "dictionary ROWID column must not contain NULL");
    }
    return column;
}

const TqexBatchColumn &RequireStringColumn(
    const tqex_batch_state *batch, int32_t string_slot,
    const at::Device &device) {
    if (string_slot < 0 ||
        static_cast<size_t>(string_slot) >= batch->columns.size()) {
        throw std::out_of_range("dictionary VARCHAR slot is out of range");
    }
    const auto &column = batch->columns[static_cast<size_t>(string_slot)];
    if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
        !column.offsets.defined() || !column.bytes.defined() ||
        !column.validity.defined() ||
        column.offsets.scalar_type() != at::kLong ||
        column.bytes.scalar_type() != at::kByte ||
        column.validity.scalar_type() != at::kBool ||
        column.offsets.device() != device ||
        column.bytes.device() != device ||
        column.validity.device() != device ||
        column.offsets.numel() != batch->row_count + 1 ||
        column.validity.numel() != batch->row_count) {
        throw std::invalid_argument(
            "dictionary input must be a complete resident VARCHAR column");
    }
    return column;
}

int64_t BuildingPayloadFor(int64_t rows, int64_t bytes) {
    auto payload = SaturatingMultiply(rows, 8); // ROWID
    payload = SaturatingAdd(
        payload, SaturatingMultiply(SaturatingAdd(rows, 1), 8));
    payload = SaturatingAdd(payload, bytes);
    payload = SaturatingAdd(payload, rows); // validity
    return payload;
}

int64_t FinalPayloadFor(int64_t rows, int64_t categories,
                        int64_t category_bytes) {
    auto payload = SaturatingMultiply(rows, 8); // sorted ROWID
    payload = SaturatingAdd(payload, SaturatingMultiply(rows, 4));
    payload = SaturatingAdd(payload, rows); // validity
    payload = SaturatingAdd(
        payload, SaturatingMultiply(SaturatingAdd(categories, 1), 8));
    payload = SaturatingAdd(payload, category_bytes);
    return payload;
}

int64_t ConservativeUpdatePeak(
    const tqex_string_dictionary_state *state, int64_t rows,
    int64_t bytes, int64_t incoming_rows, int64_t incoming_bytes) {
    auto projected = StatePayloadBytes(state);
    projected = SaturatingAdd(projected, BuildingPayloadFor(rows, bytes));
    projected = SaturatingAdd(
        projected,
        SaturatingMultiply(SaturatingAdd(incoming_rows, 1), 80));
    projected = SaturatingAdd(projected, incoming_bytes);
    projected = SaturatingAdd(
        projected, GatherStringsWorkspaceBytes(incoming_bytes));
    return projected;
}

int64_t ConservativeFinalizePeak(
    const tqex_string_dictionary_state *state, int64_t categories,
    int64_t category_bytes) {
    const auto rows = state->build_row_ids.numel();
    const auto valid_rows = state->build_validity.sum().item<int64_t>();
    const auto persistent = StatePayloadBytes(state);
    const auto row_identity_stage =
        SaturatingMultiply(SaturatingAdd(rows, 1), 16);
    // valid row ids + compact valid offsets. The raw valid bytes alias the
    // BUILDING arena because NULL rows already own canonical zero spans.
    const auto valid_tcr_metadata =
        SaturatingMultiply(SaturatingAdd(valid_rows, 1), 16);
    auto stage_a = SaturatingAdd(
        persistent, SaturatingAdd(row_identity_stage, valid_tcr_metadata));
    auto stage_b = SaturatingAdd(
        stage_a, ExactLexWorkspaceBytes(valid_rows));
    auto stage_c = stage_a;
    if (categories > 0 || category_bytes > 0) {
        // Exact codes/representatives survive until row codes and category
        // bytes have been staged, but the radix/sort workspace from stage B
        // has already been released.
        stage_c = SaturatingAdd(
            stage_c,
            SaturatingMultiply(SaturatingAdd(valid_rows, 1), 16));
        stage_c = SaturatingAdd(
            stage_c, FinalPayloadFor(rows, categories, category_bytes));
        stage_c = SaturatingAdd(
            stage_c, SaturatingMultiply(SaturatingAdd(rows, 1), 32));
        // Representative ids and GatherStrings row metadata.
        stage_c = SaturatingAdd(
            stage_c,
            SaturatingMultiply(SaturatingAdd(categories, 1), 48));
        stage_c = SaturatingAdd(
            stage_c, GatherStringsWorkspaceBytes(category_bytes));
    }
    return std::max(stage_a, std::max(stage_b, stage_c));
}

int64_t EstimateLivePayload(
    const tqex_string_dictionary_state *state, int32_t operation,
    int64_t row_count, int64_t string_bytes) {
    if (!state) {
        throw std::invalid_argument("string dictionary state must not be null");
    }
    if (row_count < 0 || string_bytes < 0) {
        throw std::invalid_argument(
            "string dictionary estimator dimensions must be non-negative");
    }
    switch (operation) {
    case TQEX_STRING_DICTIONARY_WORKSPACE_UPDATE: {
        if (state->phase != TQEX_STRING_DICTIONARY_BUILDING) {
            throw std::invalid_argument(
                "string dictionary UPDATE estimate requires BUILDING state");
        }
        const auto total_rows =
            SaturatingAdd(state->build_row_ids.numel(), row_count);
        const auto total_bytes =
            SaturatingAdd(state->build_bytes.numel(), string_bytes);
        return ConservativeUpdatePeak(
            state, total_rows, total_bytes, row_count, string_bytes);
    }
    case TQEX_STRING_DICTIONARY_WORKSPACE_FINALIZE:
        if (state->phase != TQEX_STRING_DICTIONARY_BUILDING) {
            throw std::invalid_argument(
                "string dictionary FINALIZE estimate requires BUILDING state");
        }
        if (row_count > state->max_unique_values ||
            string_bytes > state->max_string_bytes) {
            throw std::invalid_argument(
                "string dictionary FINALIZE estimate exceeds state bounds");
        }
        return ConservativeFinalizePeak(state, row_count, string_bytes);
    case TQEX_STRING_DICTIONARY_WORKSPACE_ATTACH:
        RequireFinalized(state);
        return SaturatingAdd(
            StatePayloadBytes(state),
            SaturatingMultiply(SaturatingAdd(row_count, 1), 64));
    case TQEX_STRING_DICTIONARY_WORKSPACE_EXPORT:
        RequireFinalized(state);
        return SaturatingAdd(
            StatePayloadBytes(state),
            SaturatingAdd(
                SaturatingMultiply(SaturatingAdd(row_count, 1), 64),
                SaturatingAdd(
                    string_bytes,
                    GatherStringsWorkspaceBytes(string_bytes))));
    default:
        throw std::invalid_argument(
            "unsupported string dictionary workspace operation");
    }
}

bool InjectFailureAfterPublish() {
    const auto *configured =
        std::getenv("TQEX_TEST_STRING_DICTIONARY_FAIL_AFTER_PUBLISH");
    return configured && configured[0] == '1' && configured[1] == '\0';
}

tqex_dictionary_domain DomainFor(
    const tqex_string_dictionary_state *state) {
    tqex_dictionary_domain domain {};
    domain.id = state->domain_id;
    domain.cardinality = state->category_offsets.numel() == 0
                             ? 0
                             : state->category_offsets.numel() - 1;
    domain.semantics =
        TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1;
    return domain;
}

bool SameDictionaryDomain(
    const TqexDictionaryDomain &expected,
    const tqex_dictionary_domain &actual) {
    return expected.id == actual.id &&
           expected.cardinality == actual.cardinality &&
           expected.semantics == actual.semantics;
}

struct ResolvedDictionaryRows {
    at::Tensor codes;
    at::Tensor validity;
    bool cache_backed_view = false;
};

ResolvedDictionaryRows ResolveDictionaryRows(
    const tqex_string_dictionary_state *state,
    const at::Tensor &requested_row_ids) {
    const auto row_count = requested_row_ids.numel();
    if (row_count == 0) {
        return {
            state->row_codes.narrow(0, 0, 0),
            state->row_validity.narrow(0, 0, 0),
            true,
        };
    }

    // The common immutable full-scan case is one ordered ROWID range. Verify
    // the range against the authoritative snapshot, then retain narrow views
    // of the cache tensors without materializing row-aligned sidecars.
    auto first_position = at::searchsorted(
        state->sorted_row_ids, requested_row_ids.narrow(0, 0, 1));
    const auto range_begin = first_position.item<int64_t>();
    if (range_begin >= 0 &&
        range_begin <= state->sorted_row_ids.numel() - row_count) {
        auto cached_row_ids =
            state->sorted_row_ids.narrow(0, range_begin, row_count);
        if (cached_row_ids.eq(requested_row_ids).all().item<bool>()) {
            return {
                state->row_codes.narrow(0, range_begin, row_count),
                state->row_validity.narrow(0, range_begin, row_count),
                true,
            };
        }
    }

    // Reordered and subset ROWIDs retain the general tensor gather path.
    auto positions = at::searchsorted(
        state->sorted_row_ids, requested_row_ids);
    auto bounded = positions.clamp_max(
        std::max<int64_t>(state->sorted_row_ids.numel() - 1, 0));
    auto found = positions.lt(state->sorted_row_ids.numel());
    if (state->sorted_row_ids.numel() > 0) {
        found = found.logical_and(
            state->sorted_row_ids.index_select(0, bounded)
                .eq(requested_row_ids));
    }
    if (!found.all().item<bool>()) {
        throw std::out_of_range(
            "dictionary attach ROWID is absent from the finalized snapshot");
    }
    return {
        state->row_codes.index_select(0, bounded).contiguous(),
        state->row_validity.index_select(0, bounded).contiguous(),
        false,
    };
}

} // namespace

bool TqexStringDictionarySnapshotCategories(
    const tqex_string_dictionary_state *state,
    const TqexDictionaryDomain &expected_domain,
    const at::Device &expected_device,
    TqexStringDictionaryCategorySnapshot *snapshot) {
    if (snapshot) {
        *snapshot = {};
    }
    if (!state || !snapshot ||
        state->phase != TQEX_STRING_DICTIONARY_FINALIZED ||
        state->device != expected_device ||
        !SameDictionaryDomain(expected_domain, DomainFor(state))) {
        return false;
    }
    snapshot->offsets = state->category_offsets;
    snapshot->bytes = state->category_bytes;
    return true;
}

TqexStringDictionaryPredicateLutResult
TqexStringDictionaryAcquirePredicateLut(
    tqex_string_dictionary_state *state,
    const TqexDictionaryDomain &expected_domain,
    const at::Device &expected_device, const std::string &cache_key,
    int64_t max_cache_payload_bytes,
    const TqexStringDictionaryPredicateLutBuilder &builder) {
    TqexStringDictionaryPredicateLutResult result;
    if (!state || state->phase != TQEX_STRING_DICTIONARY_FINALIZED ||
        state->device != expected_device || max_cache_payload_bytes < 0 ||
        !SameDictionaryDomain(expected_domain, DomainFor(state))) {
        return result;
    }

    std::lock_guard<std::mutex> guard(state->predicate_lut_mutex);
    for (const auto &entry : state->predicate_luts) {
        if (entry.key == cache_key) {
            state->predicate_lut_hit_count.fetch_add(
                1, std::memory_order_relaxed);
            result.values = entry.values;
            result.cache_hit = true;
            return result;
        }
    }

    const auto category_count = state->category_offsets.numel() - 1;
    const auto candidate_payload = SaturatingAdd(
        static_cast<int64_t>(cache_key.size()), category_count);
    const auto current_cache_payload =
        state->predicate_lut_payload_bytes.load(std::memory_order_relaxed);
    const auto projected_cache_payload = SaturatingAdd(
        current_cache_payload, candidate_payload);
    const auto projected_state_payload = SaturatingAdd(
        StatePayloadBytes(state), candidate_payload);
    if (cache_key.size() > kTqexStringPredicateLutMaxKeyBytes ||
        state->predicate_luts.size() >=
            TQEX_STRING_DICTIONARY_PREDICATE_LUT_MAX_ENTRIES ||
        projected_cache_payload > max_cache_payload_bytes ||
        projected_state_payload > state->max_live_payload_bytes) {
        state->predicate_lut_rejection_count.fetch_add(
            1, std::memory_order_relaxed);
        return result;
    }

    try {
        RecordAdmittedPeak(state, projected_state_payload);
        auto candidate = builder(
            state->category_offsets, state->category_bytes);
        if (!candidate.defined() || candidate.scalar_type() != at::kBool ||
            candidate.device() != state->device ||
            candidate.numel() != category_count ||
            !candidate.is_contiguous()) {
            throw std::runtime_error(
                "string dictionary predicate LUT builder returned an invalid tensor");
        }
        TqexStringDictionaryPredicateLutEntry entry {
            cache_key, std::move(candidate)};
        result.values = entry.values;
        state->predicate_luts.push_back(std::move(entry));
        state->predicate_lut_payload_bytes.store(
            projected_cache_payload, std::memory_order_relaxed);
        state->predicate_lut_build_count.fetch_add(
            1, std::memory_order_relaxed);
        state->current_live_payload_bytes = StatePayloadBytes(state);
        return result;
    } catch (...) {
        // The staged tensor/key were never published. A caller with a complete
        // raw TCR may therefore continue through the exact raw evaluator.
        state->predicate_lut_rejection_count.fetch_add(
            1, std::memory_order_relaxed);
        return {};
    }
}

TqexStringDictionaryTransformLutResult
TqexStringDictionaryAcquireTransformLut(
    tqex_string_dictionary_state *state,
    const TqexDictionaryDomain &expected_domain,
    const at::Device &expected_device, const std::string &cache_key,
    at::ScalarType expected_scalar_type, int64_t value_width_bytes,
    int64_t max_cache_payload_bytes,
    const TqexStringDictionaryTransformLutBuilder &builder) {
    TqexStringDictionaryTransformLutResult result;
    if (!state || state->phase != TQEX_STRING_DICTIONARY_FINALIZED ||
        state->device != expected_device || value_width_bytes <= 0 ||
        max_cache_payload_bytes < 0 ||
        !SameDictionaryDomain(expected_domain, DomainFor(state))) {
        return result;
    }

    // Predicate and transform LUTs share one admission gate so their combined
    // payload cannot race past the dictionary's live-memory bound.
    std::lock_guard<std::mutex> guard(state->predicate_lut_mutex);
    for (const auto &entry : state->transform_luts) {
        if (entry.key == cache_key) {
            result.values = entry.values;
            result.cache_hit = true;
            result.derived_cardinality = entry.derived_cardinality;
            return result;
        }
    }

    const auto category_count = state->category_offsets.numel() - 1;
    const auto values_payload =
        SaturatingMultiply(category_count, value_width_bytes);
    const auto candidate_payload = SaturatingAdd(
        static_cast<int64_t>(cache_key.size()), values_payload);
    const auto current_cache_payload =
        state->transform_lut_payload_bytes.load(std::memory_order_relaxed);
    const auto projected_cache_payload = SaturatingAdd(
        current_cache_payload, candidate_payload);
    const auto projected_state_payload = SaturatingAdd(
        StatePayloadBytes(state), candidate_payload);
    if (cache_key.size() > kTqexStringPredicateLutMaxKeyBytes ||
        state->transform_luts.size() >=
            TQEX_STRING_DICTIONARY_TRANSFORM_LUT_MAX_ENTRIES ||
        projected_cache_payload > max_cache_payload_bytes ||
        projected_state_payload > state->max_live_payload_bytes) {
        return result;
    }

    try {
        RecordAdmittedPeak(state, projected_state_payload);
        auto candidate = builder(
            state->category_offsets, state->category_bytes);
        if (!candidate.defined() ||
            candidate.scalar_type() != expected_scalar_type ||
            candidate.device() != state->device || candidate.dim() != 1 ||
            candidate.numel() != category_count ||
            !candidate.is_contiguous() ||
            TensorPayloadBytes(candidate) != values_payload) {
            throw std::runtime_error(
                "string dictionary transform LUT builder returned an invalid tensor");
        }
        // The derived category cardinality is invariant for an immutable LUT.
        // Only INT32 code tensors publish it; other transform LUTs keep zero
        // so their builders pay no extra device reduction.
        int64_t derived_cardinality = 0;
        if (expected_scalar_type == at::kInt && candidate.numel() > 0) {
            derived_cardinality = candidate.max().item<int64_t>() + 1;
        }
        TqexStringDictionaryTransformLutEntry entry {
            cache_key, std::move(candidate), derived_cardinality};
        result.values = entry.values;
        result.derived_cardinality = entry.derived_cardinality;
        state->transform_luts.push_back(std::move(entry));
        state->transform_lut_payload_bytes.store(
            projected_cache_payload, std::memory_order_relaxed);
        state->current_live_payload_bytes = StatePayloadBytes(state);
        return result;
    } catch (...) {
        return {};
    }
}

extern "C" int32_t tqex_string_state_evaluate_dictionary_batch(
    const tqex_string_state *string_state,
    tqex_string_dictionary_state *dictionary,
    tqex_batch_state *batch, int32_t column_slot,
    int64_t max_predicate_lut_cache_bytes,
    int32_t *used_predicate_lut, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (used_predicate_lut) {
        *used_predicate_lut = 0;
    }
    try {
        if (!string_state || !batch || !used_predicate_lut) {
            throw std::invalid_argument(
                "string state, resident batch, and LUT usage output must not be null");
        }
        if (max_predicate_lut_cache_bytes < 0) {
            throw std::invalid_argument(
                "max_predicate_lut_cache_bytes must be non-negative");
        }
        if (column_slot < 0 ||
            static_cast<size_t>(column_slot) >= batch->columns.size()) {
            throw std::out_of_range(
                "resident string column slot is out of range");
        }
        auto &column = batch->columns[static_cast<size_t>(column_slot)];
        if (column.scalar_type != TQEX_BATCH_SCALAR_STRING) {
            throw std::invalid_argument(
                "resident column is not a string column");
        }
        const auto &string_device =
            TqexStringStateDevice(string_state);
        if (column.bytes.device() != string_device ||
            batch->device != string_device) {
            throw std::invalid_argument(
                "resident string batch and predicate devices differ");
        }

        const auto domain = TqexQueryDictionaryDomain(column);
        const auto authoritative =
            domain.semantics ==
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
            domain.id != 0 && domain.cardinality >= 0 &&
            column.dictionary_codes.defined() &&
            column.dictionary_codes.scalar_type() == at::kInt &&
            column.dictionary_codes.device() == string_device &&
            column.dictionary_codes.numel() == batch->row_count &&
            column.validity.defined() &&
            column.validity.scalar_type() == at::kBool &&
            column.validity.device() == string_device &&
            column.validity.numel() == batch->row_count;
        at::Tensor predicate_lut;
        // Authoritative attachment validates code ranges and canonical zero
        // NULL codes; internal producers and projections preserve that proof.
        // Batch-local hints do not enter this path. Avoid resynchronizing an
        // immutable authoritative sidecar on every predicate evaluation.
        if (authoritative) {
            auto acquired = TqexStringDictionaryAcquirePredicateLut(
                dictionary, domain, string_device,
                TqexStringStatePredicateLutCacheKey(string_state),
                max_predicate_lut_cache_bytes,
                [&](const at::Tensor &category_offsets,
                    const at::Tensor &category_bytes) {
                    return TqexEvaluateResidentStringPredicateValues(
                               string_state, category_offsets,
                               category_bytes, at::Tensor())
                        .contiguous();
                });
            predicate_lut = std::move(acquired.values);
        }

        if (predicate_lut.defined()) {
            at::Tensor predicate_values;
            if (predicate_lut.numel() == 0) {
                predicate_values = at::zeros(
                    {batch->row_count},
                    at::TensorOptions()
                        .dtype(at::kBool)
                        .device(string_device));
            } else {
                predicate_values = predicate_lut.index_select(
                    0, column.dictionary_codes);
            }
            batch->selection = batch->selection
                                   .logical_and(column.validity)
                                   .logical_and(predicate_values);
            batch->selection_pristine = false;
            *used_predicate_lut = 1;
            return 0;
        }

        if (!column.string_raw_payload_complete) {
            throw std::runtime_error(
                "dictionary predicate LUT is unavailable and raw VARCHAR payload is unavailable");
        }
        auto active_mask = batch->selection.logical_and(column.validity);
        auto predicate = TqexEvaluateResidentStringPredicateValues(
                             string_state, column.offsets, column.bytes,
                             at::Tensor(), active_mask)
                             .logical_and(column.validity);
        batch->selection = batch->selection.logical_and(predicate);
        batch->selection_pristine = false;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(
            error, error_capacity,
            "unknown resident dictionary string evaluation error");
        return 1;
    }
}

extern "C" uint32_t tqex_string_dictionary_c_api_version(void) {
    return TQEX_STRING_DICTIONARY_C_API_VERSION;
}

extern "C" int32_t tqex_string_dictionary_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        EnsureCpuThreadCap();
        auto device = ResolveDevice(device_index);
#ifdef TQEX_ROCM_STRING_KERNELS
        if (device.is_cuda()) {
            TqexCheckRocmDevice(device);
            return 1;
        }
#endif
        auto probe = at::ones(
            {1}, at::TensorOptions().dtype(at::kLong).device(device));
        (void)probe.sum().item<int64_t>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown string dictionary backend error");
        return 0;
    }
}

extern "C" int32_t tqex_string_dictionary_state_create_bounded(
    int64_t max_rows, int64_t max_unique_values,
    int64_t max_string_bytes, int64_t max_live_payload_bytes,
    int32_t device_index, tqex_string_dictionary_state **state,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (state) {
        *state = nullptr;
    }
    try {
        if (!state) {
            throw std::invalid_argument(
                "string dictionary state output must not be null");
        }
        if (max_rows < 0 || max_unique_values < 0 ||
            max_string_bytes < 0 || max_live_payload_bytes < 0) {
            throw std::invalid_argument(
                "string dictionary bounds must be non-negative");
        }
        if (max_unique_values > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument(
                "string dictionary max_unique_values exceeds INT32 codes");
        }
        EnsureCpuThreadCap();
        auto created = std::make_unique<tqex_string_dictionary_state>(
            ResolveDevice(device_index), device_index, max_rows,
            max_unique_values, max_string_bytes,
            max_live_payload_bytes,
            AllocateDomainId());
        created->current_live_payload_bytes = StatePayloadBytes(created.get());
        RecordAdmittedPeak(
            created.get(), created->current_live_payload_bytes);
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown string dictionary creation error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_dictionary_state_set_host_category_mirror_budget(
    tqex_string_dictionary_state *state, int64_t max_owned_bytes,
    char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        RequireBuilding(state);
        if (max_owned_bytes < 0) {
            throw std::invalid_argument(
                "host category mirror budget must be non-negative");
        }
        state->host_category_mirror_budget = max_owned_bytes;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown host category mirror configuration error");
        return 1;
    }
}

extern "C" int32_t tqex_string_dictionary_state_update_batch(
    tqex_string_dictionary_state *state, const tqex_batch_state *batch,
    int32_t row_id_slot, int32_t string_slot, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        RequireBuilding(state);
        EnsureCpuThreadCap();
        if (!batch) {
            throw std::invalid_argument(
                "string dictionary update batch must not be null");
        }
        if (!batch->selection_pristine || !batch->selection.defined() ||
            batch->selection.scalar_type() != at::kBool ||
            batch->selection.device() != state->device ||
            batch->selection.numel() != batch->row_count ||
            (batch->row_count > 0 &&
             !batch->selection.all().item<bool>())) {
            throw std::invalid_argument(
                "string dictionary build requires a pristine full batch selection");
        }
        const auto &row_ids =
            RequireRowIdColumn(batch, row_id_slot, state->device);
        const auto &strings =
            RequireStringColumn(batch, string_slot, state->device);
        const auto old_rows = state->build_row_ids.numel();
        const auto new_rows = SaturatingAdd(old_rows, batch->row_count);
        if (new_rows > state->max_rows) {
            throw std::runtime_error(
                "string dictionary row count exceeds max_rows");
        }
        auto input_lengths =
            strings.offsets.narrow(0, 1, batch->row_count) -
            strings.offsets.narrow(0, 0, batch->row_count);
        const auto incoming_bytes =
            (input_lengths * strings.validity.to(at::kLong))
                .sum()
                .item<int64_t>();
        const auto old_bytes = state->build_bytes.numel();
        const auto new_bytes = SaturatingAdd(old_bytes, incoming_bytes);
        if (new_bytes > state->max_string_bytes) {
            throw std::runtime_error(
                "string dictionary input bytes exceed max_string_bytes");
        }
        RecordAdmittedPeak(
            state, EstimateLivePayload(
                       state, TQEX_STRING_DICTIONARY_WORKSPACE_UPDATE,
                       batch->row_count, incoming_bytes));

        auto all_rows = at::arange(
            batch->row_count,
            at::TensorOptions().dtype(at::kLong).device(state->device));
        auto packed = GatherStrings(
            strings.offsets, strings.bytes, all_rows, strings.validity);
        if (packed.bytes.numel() != incoming_bytes) {
            throw std::runtime_error(
                "string dictionary valid-byte preflight is inconsistent");
        }

        auto staged_row_ids = at::cat(
            {state->build_row_ids, row_ids.values}, 0);
        auto staged_offsets = at::cat(
            {state->build_offsets,
             packed.offsets.narrow(0, 1, batch->row_count) + old_bytes},
            0);
        auto staged_bytes = at::cat(
            {state->build_bytes, packed.bytes}, 0);
        auto staged_validity = at::cat(
            {state->build_validity, strings.validity}, 0);

        state->build_row_ids = std::move(staged_row_ids);
        state->build_offsets = std::move(staged_offsets);
        state->build_bytes = std::move(staged_bytes);
        state->build_validity = std::move(staged_validity);
        state->current_live_payload_bytes = StatePayloadBytes(state);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown string dictionary update error");
        return 1;
    }
}

extern "C" int32_t tqex_string_dictionary_state_finalize(
    tqex_string_dictionary_state *state,
    int64_t expected_row_count_at_eof, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        RequireBuilding(state);
        EnsureCpuThreadCap();
        if (expected_row_count_at_eof < 0 ||
            expected_row_count_at_eof > state->max_rows) {
            throw std::invalid_argument(
                "finalize expected_row_count_at_eof is outside max_rows");
        }
        const auto row_count = state->build_row_ids.numel();
        if (row_count != expected_row_count_at_eof) {
            throw std::invalid_argument(
                "string dictionary accumulated row count differs from expected_row_count_at_eof");
        }
        RecordAdmittedPeak(
            state, EstimateLivePayload(
                       state, TQEX_STRING_DICTIONARY_WORKSPACE_FINALIZE,
                       0, 0));

        const auto long_options =
            at::TensorOptions().dtype(at::kLong).device(state->device);
        auto row_order = at::argsort(
            state->build_row_ids, true, -1, false);
        auto sorted_row_ids =
            state->build_row_ids.index_select(0, row_order).contiguous();
        if (row_count > 0 && sorted_row_ids.min().item<int64_t>() < 0) {
            throw std::invalid_argument(
                "string dictionary ROWIDs must be non-negative");
        }
        if (row_count > 1 &&
            sorted_row_ids.narrow(0, 1, row_count - 1)
                .eq(sorted_row_ids.narrow(0, 0, row_count - 1))
                .any()
                .item<bool>()) {
            throw std::invalid_argument(
                "string dictionary ROWIDs must be unique");
        }

        auto valid_rows = state->build_validity.nonzero()
                              .reshape({-1})
                              .to(at::kLong);
        auto valid_offsets = at::cat(
            {state->build_offsets.index_select(0, valid_rows),
             state->build_offsets.narrow(
                 0, state->build_offsets.numel() - 1, 1)},
            0);
        if (valid_offsets.select(0, valid_offsets.numel() - 1)
                .item<int64_t>() != state->build_bytes.numel()) {
            throw std::runtime_error(
                "canonical valid TCR offsets do not span build bytes");
        }
        ResidentStringBuffer valid_strings {
            std::move(valid_offsets), state->build_bytes};
        auto exact = tqex::string_tcr::ExactLexEncode(valid_strings);
        const auto category_count = exact.representatives.numel();
        if (category_count > state->max_unique_values ||
            category_count > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error(
                "string dictionary category count exceeds its bound");
        }
        auto valid_lengths =
            valid_strings.offsets.narrow(0, 1, valid_rows.numel()) -
            valid_strings.offsets.narrow(0, 0, valid_rows.numel());
        const auto category_bytes =
            category_count == 0
                ? 0
                : valid_lengths.index_select(0, exact.representatives)
                      .sum()
                      .item<int64_t>();
        RecordAdmittedPeak(
            state, EstimateLivePayload(
                       state, TQEX_STRING_DICTIONARY_WORKSPACE_FINALIZE,
                       category_count, category_bytes));
        auto categories = GatherStrings(
            valid_strings.offsets, valid_strings.bytes,
            exact.representatives);
        if (categories.bytes.numel() != category_bytes) {
            throw std::runtime_error(
                "string dictionary category-byte preflight is inconsistent");
        }
        if (categories.bytes.numel() > state->max_string_bytes) {
            throw std::runtime_error(
                "string dictionary category bytes exceed max_string_bytes");
        }
        auto build_codes = at::zeros(
            {row_count},
            at::TensorOptions().dtype(at::kInt).device(state->device));
        if (valid_rows.numel() > 0) {
            build_codes.index_copy_(
                0, valid_rows, exact.codes.to(at::kInt));
        }
        auto row_codes =
            build_codes.index_select(0, row_order).contiguous();
        auto row_validity =
            state->build_validity.index_select(0, row_order).contiguous();

        const auto final_payload = FinalPayloadFor(
            row_count, category_count, categories.bytes.numel());
        if (final_payload > state->max_live_payload_bytes) {
            throw std::runtime_error(
                "final string dictionary payload exceeds max_live_payload_bytes");
        }

        at::Tensor host_offsets;
        at::Tensor host_bytes;
        int64_t host_owned_bytes = 0;
        if (state->device.is_cpu()) {
            host_offsets = categories.offsets;
            host_bytes = categories.bytes;
        } else if (state->host_category_mirror_budget > 0) {
            const auto mirror_bytes = SaturatingAdd(
                TensorPayloadBytes(categories.offsets),
                TensorPayloadBytes(categories.bytes));
            // All finalize locals/build tensors remain alive until atomic
            // publication. Include their conservative overlap, not just the
            // final dictionary, when admitting the optional host allocation.
            const auto finalize_peak = EstimateLivePayload(
                state, TQEX_STRING_DICTIONARY_WORKSPACE_FINALIZE,
                category_count, category_bytes);
            const auto mirror_peak = SaturatingAdd(finalize_peak, mirror_bytes);
            if (mirror_bytes <= state->host_category_mirror_budget &&
                mirror_peak <= state->max_live_payload_bytes &&
                SaturatingAdd(final_payload, mirror_bytes) <=
                    state->max_live_payload_bytes) {
                RecordAdmittedPeak(state, mirror_peak);
                // One cold copy of unique categories, never raw input rows.
                // Blocking copies finish before either tensor is published.
                host_offsets = categories.offsets.to(at::kCPU).contiguous();
                host_bytes = categories.bytes.to(at::kCPU).contiguous();
                host_owned_bytes = SaturatingAdd(
                    TensorPayloadBytes(host_offsets), TensorPayloadBytes(host_bytes));
                if (host_owned_bytes != mirror_bytes) {
                    throw std::runtime_error("host category mirror payload is inconsistent");
                }
            }
        }

        state->sorted_row_ids = std::move(sorted_row_ids);
        state->row_codes = std::move(row_codes);
        state->row_validity = std::move(row_validity);
        state->category_offsets = std::move(categories.offsets);
        state->category_bytes = std::move(categories.bytes);
        state->host_category_offsets = std::move(host_offsets);
        state->host_category_bytes = std::move(host_bytes);
        state->host_category_mirror_owned_bytes = host_owned_bytes;
        state->build_row_ids = at::Tensor();
        state->build_offsets = at::Tensor();
        state->build_bytes = at::Tensor();
        state->build_validity = at::Tensor();
        state->phase = TQEX_STRING_DICTIONARY_FINALIZED;
        state->current_live_payload_bytes = StatePayloadBytes(state);
        state->peak_live_payload_bytes = std::max(
            state->peak_live_payload_bytes,
            state->current_live_payload_bytes);
        if (InjectFailureAfterPublish()) {
            state->phase = TQEX_STRING_DICTIONARY_POISONED;
            throw std::runtime_error(
                "injected string dictionary failure after publication");
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown string dictionary finalize error");
        return 1;
    }
}

extern "C" int32_t tqex_string_dictionary_state_attach_batch(
    const tqex_string_dictionary_state *state, tqex_batch_state *batch,
    int32_t row_id_slot, int32_t string_slot,
    int64_t max_call_live_payload_bytes,
    int64_t *attached_payload_bytes, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (attached_payload_bytes) {
        *attached_payload_bytes = 0;
    }
    try {
        RequireFinalized(state);
        if (!batch || !attached_payload_bytes) {
            throw std::invalid_argument(
                "batch and attached payload output must not be null");
        }
        if (max_call_live_payload_bytes < 0) {
            throw std::invalid_argument(
                "attach max_call_live_payload_bytes must be non-negative");
        }
        EnsureCpuThreadCap();
        const auto &row_ids =
            RequireRowIdColumn(batch, row_id_slot, state->device);
        if (string_slot < -1) {
            throw std::out_of_range(
                "dictionary VARCHAR slot must be -1 or a valid batch slot");
        }
        const auto code_only = string_slot == -1;
        const TqexBatchColumn *strings =
            code_only
                ? nullptr
                : &RequireStringColumn(batch, string_slot, state->device);
        const auto row_count = batch->row_count;
        const auto attach_peak = EstimateLivePayload(
            state, TQEX_STRING_DICTIONARY_WORKSPACE_ATTACH,
            row_count, 0);
        if (attach_peak > max_call_live_payload_bytes) {
            throw std::runtime_error(
                "dictionary attach live payload exceeds max_call_live_payload_bytes");
        }
        RecordAdmittedPeak(state, attach_peak);
        auto resolved = ResolveDictionaryRows(state, row_ids.values);
        if (strings &&
            !resolved.validity.eq(strings->validity).all().item<bool>()) {
            throw std::invalid_argument(
                "dictionary attach VARCHAR validity differs from the finalized snapshot");
        }
        const auto domain = TqexDictionaryDomain {
            state->domain_id,
            state->category_offsets.numel() - 1,
            TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1};
        if (code_only) {
            if (batch->columns.size() >=
                static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                throw std::overflow_error(
                    "dictionary code-only batch column count exceeds int32 range");
            }
            TqexBatchColumn column;
            column.scalar_type = TQEX_BATCH_SCALAR_STRING;
            column.validity = resolved.validity;
            // These are immutable cache-backed aliases, not row payload. The
            // expanded zero offset is sufficient for code-aware consumers and
            // prevents a host or device allocation proportional to row count.
            column.offsets = state->category_offsets
                                 .narrow(0, 0, 1)
                                 .expand({row_count + 1});
            column.bytes = state->category_bytes.narrow(0, 0, 0);
            column.string_raw_payload_complete = false;
            TqexAttachValidatedDictionaryDomain(
                column, resolved.codes, domain);
            batch->columns.push_back(std::move(column));
        } else {
            TqexAttachValidatedDictionaryDomain(
                batch->columns[static_cast<size_t>(string_slot)],
                resolved.codes, domain);
        }
        if (!resolved.cache_backed_view) {
            *attached_payload_bytes = TensorPayloadBytes(resolved.codes);
            if (code_only) {
                *attached_payload_bytes = SaturatingAdd(
                    *attached_payload_bytes,
                    TensorPayloadBytes(resolved.validity));
            }
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown string dictionary attach error");
        return 1;
    }
}

extern "C" int32_t
tqex_string_dictionary_state_estimate_live_payload(
    const tqex_string_dictionary_state *state, int32_t operation,
    int64_t row_count, int64_t string_bytes,
    int64_t *required_live_payload_bytes, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (required_live_payload_bytes) {
        *required_live_payload_bytes = -1;
    }
    try {
        if (!required_live_payload_bytes) {
            throw std::invalid_argument(
                "required live payload output must not be null");
        }
        *required_live_payload_bytes = EstimateLivePayload(
            state, operation, row_count, string_bytes);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown string dictionary workspace estimate error");
        return 1;
    }
}

extern "C" int32_t tqex_string_dictionary_state_domain_info(
    const tqex_string_dictionary_state *state,
    tqex_dictionary_domain *domain, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (domain) {
        *domain = tqex_dictionary_domain {};
    }
    try {
        RequireFinalized(state);
        if (!domain) {
            throw std::invalid_argument(
                "dictionary domain output must not be null");
        }
        *domain = DomainFor(state);
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown string dictionary domain error");
        return 1;
    }
}

extern "C" int32_t tqex_string_dictionary_state_export_selected(
    const tqex_string_dictionary_state *state,
    const int32_t *category_codes, const uint8_t *validity,
    int64_t code_count, int64_t max_selected_string_bytes,
    tqex_string_dictionary_selected_export **result, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (result) {
        *result = nullptr;
    }
    try {
        RequireFinalized(state);
        if (!result) {
            throw std::invalid_argument(
                "selected dictionary export output must not be null");
        }
        if (code_count < 0 ||
            code_count > TQEX_STRING_DICTIONARY_SELECTED_EXPORT_MAX_ROWS ||
            max_selected_string_bytes < 0) {
            throw std::invalid_argument(
                "selected dictionary export bounds are invalid");
        }
        if (code_count > 0 && !category_codes) {
            throw std::invalid_argument(
                "selected dictionary category codes must not be null");
        }
        const auto device = state->device;
        const auto cpu = at::Device(at::kCPU);
        const auto category_count = state->category_offsets.numel() - 1;
        if (state->host_category_offsets.defined()) {
            const auto *offsets = state->host_category_offsets.const_data_ptr<int64_t>();
            const auto *bytes = state->host_category_bytes.const_data_ptr<uint8_t>();
            int64_t selected_bytes = 0;
            // Validate all bounded host indices and the complete byte budget
            // before allocating result buffers. NULL masks arbitrary payload
            // codes, including negative/out-of-range values and empty domains.
            for (int64_t index = 0; index < code_count; ++index) {
                if (validity && validity[index] == 0) {
                    continue;
                }
                const auto code = category_codes[index];
                if (code < 0 || code >= category_count) {
                    throw std::out_of_range("selected dictionary category code is out of range");
                }
                const auto length = offsets[static_cast<int64_t>(code) + 1] - offsets[code];
                if (length > max_selected_string_bytes - selected_bytes) {
                    throw std::runtime_error(
                        "selected dictionary VARCHAR byte budget exceeds max_selected_string_bytes");
                }
                selected_bytes += length;
            }
            auto created = std::make_unique<tqex_string_dictionary_selected_export>();
            created->offsets.resize(static_cast<size_t>(code_count + 1));
            created->validity.resize(static_cast<size_t>(code_count));
            created->bytes.resize(static_cast<size_t>(selected_bytes));
            int64_t written = 0;
            for (int64_t index = 0; index < code_count; ++index) {
                const bool valid = !validity || validity[index] != 0;
                created->offsets[static_cast<size_t>(index)] = written;
                created->validity[static_cast<size_t>(index)] = valid ? 1 : 0;
                if (valid) {
                    const auto code = category_codes[index];
                    const auto begin = offsets[code];
                    const auto length = offsets[static_cast<int64_t>(code) + 1] - begin;
                    if (length > 0) {
                        std::memcpy(created->bytes.data() + written,
                                    bytes + begin, static_cast<size_t>(length));
                    }
                    written += length;
                }
            }
            created->offsets[static_cast<size_t>(code_count)] = written;
            *result = created.release();
            return 0;
        }
        auto created = std::make_unique<tqex_string_dictionary_selected_export>();
        created->validity.resize(static_cast<size_t>(code_count));
        std::vector<int64_t> host_codes(static_cast<size_t>(code_count));
        // These are already host-resident, bounded result indices, not input
        // table rows. Validate them before any GPU work and retain their
        // canonical validity rather than transferring it back from the device.
        for (int64_t index = 0; index < code_count; ++index) {
            const bool valid = !validity || validity[index] != 0;
            if (valid && (category_codes[index] < 0 || category_codes[index] >= category_count)) {
                throw std::out_of_range("selected dictionary category code is out of range");
            }
            created->validity[static_cast<size_t>(index)] = valid ? 1 : 0;
            host_codes[static_cast<size_t>(index)] = valid ? category_codes[index] : 0;
        }
        if (code_count == 0 || category_count == 0) {
            created->offsets.assign(static_cast<size_t>(code_count + 1), 0);
            *result = created.release();
            return 0;
        }
        auto safe_codes = at::from_blob(host_codes.data(), {code_count},
            at::TensorOptions().dtype(at::kLong).device(cpu)).to(device);
        auto selected_validity = at::from_blob(created->validity.data(), {code_count},
            at::TensorOptions().dtype(at::kByte).device(cpu)).to(device).to(at::kBool);
        RecordAdmittedPeak(
            state, EstimateLivePayload(
                       state, TQEX_STRING_DICTIONARY_WORKSPACE_EXPORT,
                       code_count, max_selected_string_bytes));
        auto packed = tqex::string_tcr::GatherValidatedStrings(
            state->category_offsets, state->category_bytes,
            safe_codes, selected_validity, max_selected_string_bytes);
        if (packed.bytes.numel() > max_selected_string_bytes) {
            throw std::runtime_error(
                "selected dictionary VARCHAR bytes exceed max_selected_string_bytes");
        }
        created->offsets.resize(static_cast<size_t>(code_count + 1));
        created->bytes.resize(static_cast<size_t>(packed.bytes.numel()));
        auto host_offsets = packed.offsets.to(at::kCPU).contiguous();
        std::memcpy(
            created->offsets.data(), host_offsets.data_ptr<int64_t>(),
            static_cast<size_t>(code_count + 1) * sizeof(int64_t));
        if (packed.bytes.numel() > 0) {
            auto host_bytes = packed.bytes.to(at::kCPU).contiguous();
            std::memcpy(
                created->bytes.data(), host_bytes.data_ptr<uint8_t>(),
                static_cast<size_t>(packed.bytes.numel()));
        }
        *result = created.release();
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown selected dictionary export error");
        return 1;
    }
}

extern "C" int32_t tqex_string_dictionary_selected_export_view(
    const tqex_string_dictionary_selected_export *result,
    tqex_string_dictionary_selected_view *view, char *error,
    size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (view) {
        *view = tqex_string_dictionary_selected_view {};
    }
    try {
        if (!result || !view) {
            throw std::invalid_argument(
                "selected dictionary result and view must not be null");
        }
        view->offsets = result->offsets.data();
        view->bytes = result->bytes.empty() ? nullptr : result->bytes.data();
        view->validity =
            result->validity.empty() ? nullptr : result->validity.data();
        view->row_count = static_cast<int64_t>(result->validity.size());
        view->byte_count = static_cast<int64_t>(result->bytes.size());
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity,
                  "unknown selected dictionary view error");
        return 1;
    }
}

extern "C" void tqex_string_dictionary_selected_export_destroy(
    tqex_string_dictionary_selected_export *result) {
    delete result;
}

extern "C" int32_t tqex_string_dictionary_state_phase(
    const tqex_string_dictionary_state *state) {
    return state ? state->phase : -1;
}

extern "C" int32_t tqex_string_dictionary_state_device_index(
    const tqex_string_dictionary_state *state) {
    return state ? state->device_index : -2;
}

extern "C" int64_t tqex_string_dictionary_state_row_count(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->phase == TQEX_STRING_DICTIONARY_FINALIZED
               ? state->sorted_row_ids.numel()
               : state->build_row_ids.numel();
}

extern "C" int64_t tqex_string_dictionary_state_category_count(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->phase == TQEX_STRING_DICTIONARY_FINALIZED
               ? state->category_offsets.numel() - 1
               : 0;
}

extern "C" int64_t tqex_string_dictionary_state_current_string_bytes(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->phase == TQEX_STRING_DICTIONARY_FINALIZED
               ? state->category_bytes.numel()
               : state->build_bytes.numel();
}

extern "C" int32_t
tqex_string_dictionary_state_host_category_mirror_ready(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->phase == TQEX_STRING_DICTIONARY_FINALIZED &&
           state->host_category_offsets.defined() ? 1 : 0;
}

extern "C" int64_t
tqex_string_dictionary_state_host_category_mirror_owned_bytes(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->host_category_mirror_owned_bytes;
}

extern "C" int64_t
tqex_string_dictionary_state_current_live_payload_bytes(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->current_live_payload_bytes;
}

extern "C" int64_t
tqex_string_dictionary_state_peak_live_payload_bytes(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->peak_live_payload_bytes;
}

extern "C" int64_t
tqex_string_dictionary_state_predicate_lut_entry_count(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    std::lock_guard<std::mutex> guard(state->predicate_lut_mutex);
    return static_cast<int64_t>(state->predicate_luts.size());
}

extern "C" int64_t
tqex_string_dictionary_state_predicate_lut_payload_bytes(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->predicate_lut_payload_bytes.load(
        std::memory_order_relaxed);
}

extern "C" int64_t
tqex_string_dictionary_state_predicate_lut_build_count(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->predicate_lut_build_count.load(
        std::memory_order_relaxed);
}

extern "C" int64_t
tqex_string_dictionary_state_predicate_lut_hit_count(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->predicate_lut_hit_count.load(
        std::memory_order_relaxed);
}

extern "C" int64_t
tqex_string_dictionary_state_predicate_lut_rejection_count(
    const tqex_string_dictionary_state *state) {
    if (!state || state->phase == TQEX_STRING_DICTIONARY_POISONED) {
        return -1;
    }
    return state->predicate_lut_rejection_count.load(
        std::memory_order_relaxed);
}

extern "C" void tqex_string_dictionary_state_destroy(
    tqex_string_dictionary_state *state) {
    delete state;
}
