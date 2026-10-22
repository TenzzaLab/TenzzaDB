// SPDX-License-Identifier: Apache-2.0
#include "tqex_prepared_multi_count_window_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_prepared_index_internal.hpp"
#include "tqex_thread_config_internal.hpp"
#include "tqex_expression_c_api.h"
#if defined(TQEX_HAS_CUDA_GRAPH)
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>

namespace {
// Diagnostic only; see TQEX_PREPARED_WINDOW_PHASE_TRACE in the extension. It
// separates the host-to-device selection feed from the kernel launch and the
// device-to-host export so a replay total can be attributed.
bool PhaseTraceEnabled() {
    static const bool enabled = [] {
        const auto *value = std::getenv("TQEX_PREPARED_WINDOW_PHASE_TRACE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
double PhaseMicros(const std::chrono::steady_clock::time_point &from,
                   const std::chrono::steady_clock::time_point &to) {
    return std::chrono::duration_cast<
               std::chrono::duration<double, std::micro>>(to - from)
        .count();
}
} // namespace

static_assert(sizeof(tqex_multi_key_count_once_row) == 17 * sizeof(int64_t), "multi COUNT row ABI");
static_assert(sizeof(tqex_prepared_multi_count_key_transform_metrics) == 32, "multi COUNT transform metadata ABI");
static_assert(sizeof(tqex_prepared_multi_count_case_key_spec) == 48, "multi COUNT CASE descriptor ABI");
static_assert(sizeof(tqex_prepared_multi_count_case_metrics) == 32, "multi COUNT CASE metrics ABI");
struct MultiCountSource {
    int32_t slot = -1, type = 0;
    at::Tensor values, validity;
    tqex_multi_key_count_once_domain domain {};
};
struct tqex_prepared_multi_count_window_state {
    tqex_prepared_multi_count_window_spec spec {};
    at::Device device {at::kCPU};
    uint64_t snapshot = 0;
    bool attempted_prepare = false, prepared = false, attempted_capture = false;
    bool captured = false, fallback = false, ready = false, used_graph = false;
    int64_t n = 0, g = 0, k = 0, start = 0, width = 0, replays = 0;
    int64_t estimate = 0, base_bytes = 0, pool_bytes = 0;
    std::vector<MultiCountSource> sources;
    std::array<int32_t, 8> key_transforms {};
    tqex_prepared_multi_count_key_transform_metrics transform_metrics {};
    bool has_case = false;
    tqex_prepared_multi_count_case_key_spec case_spec {};
    tqex_prepared_multi_count_case_metrics case_metrics {32, 1, 0, 0, 0};
    std::vector<MultiCountSource> predicate_sources;
    tqex_multi_key_count_once_domain case_domain {};
    // Original provenance remains in sources. Only producer-owned, full-input
    // features live here; RAW entries are undefined and never double-charged.
    std::vector<at::Tensor> feature_values, feature_validity;
    std::vector<at::Tensor> keys, validity;
    at::Tensor row_groups, scatter, lanes, partials, counts, selection, tie_rank;
    at::Tensor top_scores, top_ids, output, host_output;
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::optional<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    ~tqex_prepared_multi_count_window_state() {
        if (stream) { try { stream->synchronize(); } catch (...) {} }
        if (graph) { try { graph->reset(); } catch (...) {} }
        graph.reset();
    }
#endif
};
namespace {
using tqex_prepared_index::Require;
using tqex_prepared_index::CheckedBytes;
using tqex_prepared_index::SameTensor;
void Error(char *out, size_t size, const char *message) {
    if (!out || !size) return;
    const auto count = std::min(size - 1, std::strlen(message));
    std::memcpy(out, message, count); out[count] = 0;
}
template <class F> int32_t Check(char *error, size_t size, F &&fn) {
    Error(error, size, "");
    try { fn(); return 0; }
    catch (const std::exception &e) { Error(error, size, e.what()); return 1; }
    catch (...) { Error(error, size, "unknown prepared multi COUNT error"); return 1; }
}
bool Supported(int32_t type) {
    return type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 ||
           type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 ||
           type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
}
void Layout(const at::Tensor &tensor, int64_t rows, at::ScalarType type, const at::Device &device) {
    Require(tensor.defined() && tensor.dim() == 1 && tensor.numel() == rows &&
        tensor.device() == device && tensor.scalar_type() == type, "invalid multi COUNT tensor layout");
}
void Batch(const tqex_prepared_multi_count_window_state &s, const tqex_batch_state *batch) {
    Require(batch && batch->device == s.device && batch->row_count >= 0 &&
        batch->row_count <= s.spec.max_input_rows, "invalid multi COUNT batch");
    Layout(batch->selection, batch->row_count, at::kBool, s.device);
}
MultiCountSource Source(const tqex_batch_state &batch, const tqex_multi_key_count_once_key &key) {
    Require(key.slot >= 0 && static_cast<size_t>(key.slot) < batch.columns.size(), "invalid key slot");
    const auto &column = batch.columns[key.slot];
    const bool string = key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
    const auto batch_type = string ? TQEX_BATCH_SCALAR_STRING :
        key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 ? TQEX_BATCH_SCALAR_INT32 : TQEX_BATCH_SCALAR_INT64;
    Require(column.scalar_type == batch_type, "multi COUNT source type mismatch");
    MultiCountSource result;
    result.slot = key.slot; result.type = key.scalar_type;
    result.values = string ? column.dictionary_codes : column.values;
    result.validity = column.validity;
    Layout(result.values, batch.row_count,
        key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 ? at::kLong : at::kInt, batch.device);
    Layout(result.validity, batch.row_count, at::kBool, batch.device);
    if (string) {
        const auto domain = TqexQueryDictionaryDomain(column);
        Require(domain.id && domain.cardinality >= 0 && domain.cardinality <= std::numeric_limits<int32_t>::max() &&
            domain.semantics == TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1,
            "multi COUNT authoritative dictionary domain required");
        result.domain = {domain.id, domain.cardinality, domain.semantics};
    }
    return result;
}
int64_t Retained(const tqex_prepared_multi_count_window_state &s) {
    __int128 bytes = s.case_metrics.predicate_retained_bytes;
    for (const auto &source : s.sources) {
        bytes += source.values.storage().nbytes();
        bytes += source.validity.storage().nbytes();
    }
    for (const auto &values : {s.keys, s.validity})
        for (const auto &tensor : values) bytes += tensor.storage().nbytes();
    for (const auto &features : {s.feature_values, s.feature_validity})
        for (const auto &tensor : features)
            if (tensor.defined()) bytes += tensor.storage().nbytes();
    for (const auto &tensor : {s.row_groups, s.scatter, s.lanes, s.partials, s.counts,
                              s.selection, s.tie_rank, s.top_scores, s.top_ids, s.output, s.host_output})
        if (tensor.defined()) bytes += tensor.storage().nbytes();
    return CheckedBytes(bytes);
}
std::pair<at::Tensor, at::Tensor> ProduceMinuteFeature(
    const tqex_batch_state &batch, const MultiCountSource &source) {
    tqex_expression_instruction instructions[2] {};
    instructions[0].opcode = TQEX_EXPRESSION_OPCODE_COLUMN;
    instructions[0].result_type = TQEX_EXPRESSION_SCALAR_TIMESTAMP;
    instructions[0].input_index = 0;
    instructions[1].opcode = TQEX_EXPRESSION_OPCODE_EXTRACT_MINUTE;
    instructions[1].result_type = TQEX_EXPRESSION_SCALAR_INT64;
    const tqex_expression_output_spec output {0, 2, TQEX_EXPRESSION_SCALAR_INT64, 0};
    tqex_expression_program *raw_program = nullptr;
    std::array<char, TQEX_EXPRESSION_C_API_ERROR_CAPACITY> error {};
    const auto status = tqex_expression_program_create(instructions, 2, &output, 1,
        &raw_program, error.data(), error.size());
    std::unique_ptr<tqex_expression_program, decltype(&tqex_expression_program_destroy)>
        program(raw_program, tqex_expression_program_destroy);
    if (status != 0 || !program)
        throw std::runtime_error(std::string("multi COUNT minute producer creation failed: ") + error.data());
    tqex_batch_state local(batch.row_count, batch.device_index, batch.device);
    local.selection = at::ones({batch.row_count}, batch.selection.options());
    local.columns.push_back(batch.columns[static_cast<size_t>(source.slot)]);
    const int32_t input_slot = 0;
    int32_t output_slot = -1;
    if (tqex_expression_program_evaluate_batch(program.get(), &local, &input_slot, 1,
            &output_slot, 1, error.data(), error.size()) != 0)
        throw std::runtime_error(std::string("multi COUNT minute producer evaluation failed: ") + error.data());
    Require(output_slot == 1 && local.columns.size() == 2, "multi COUNT minute producer slot mismatch");
    const auto &feature = local.columns[1];
    Require(feature.scalar_type == TQEX_BATCH_SCALAR_INT64, "multi COUNT minute producer type mismatch");
    Layout(feature.values, batch.row_count, at::kLong, batch.device);
    Layout(feature.validity, batch.row_count, at::kBool, batch.device);
    return {feature.values, feature.validity};
}
std::pair<at::Tensor, at::Tensor> ProduceCaseFeature(
    tqex_prepared_multi_count_window_state &s, const tqex_batch_state &batch,
    const tqex_string_case_dictionary_result *metadata) {
    const auto &c = s.case_spec;
    const bool int64_predicate =
        c.predicate_kind == TQEX_PREPARED_MULTI_COUNT_CASE_INT64_EQ_AND;
    const auto batch_scalar = int64_predicate
        ? TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64
        : TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32;
    const auto expression_scalar = int64_predicate
        ? TQEX_EXPRESSION_SCALAR_INT64
        : TQEX_EXPRESSION_SCALAR_INT32;
    tqex_batch_state local(batch.row_count, batch.device_index, batch.device);
    local.selection = at::ones({batch.row_count}, batch.selection.options());
    for (auto slot : {c.left_slot, c.right_slot}) {
        auto source = Source(batch, {slot, batch_scalar, 0});
        s.case_metrics.predicate_retained_bytes = CheckedBytes(
            static_cast<__int128>(s.case_metrics.predicate_retained_bytes) +
            source.values.storage().nbytes() + source.validity.storage().nbytes());
        s.predicate_sources.push_back(std::move(source));
        local.columns.push_back(batch.columns[static_cast<size_t>(slot)]);
    }
    local.columns.push_back(batch.columns[static_cast<size_t>(c.source_slot)]);
    tqex_expression_instruction instructions[7] {};
    for (int i = 0; i < 2; ++i) {
        auto &column = instructions[i * 3];
        column.opcode = TQEX_EXPRESSION_OPCODE_COLUMN;
        column.result_type = expression_scalar; column.input_index = i;
        auto &constant = instructions[i * 3 + 1];
        constant.opcode = TQEX_EXPRESSION_OPCODE_CONSTANT;
        constant.result_type = expression_scalar;
        constant.int64_value = i ? c.right_constant : c.left_constant;
        instructions[i * 3 + 2].opcode = TQEX_EXPRESSION_OPCODE_EQUAL;
        instructions[i * 3 + 2].result_type = TQEX_EXPRESSION_SCALAR_BOOL;
    }
    instructions[6].opcode = TQEX_EXPRESSION_OPCODE_AND;
    instructions[6].result_type = TQEX_EXPRESSION_SCALAR_BOOL;
    const tqex_expression_output_spec output {0, 7, TQEX_EXPRESSION_SCALAR_BOOL, 0};
    std::array<char, 256> error {};
    tqex_expression_program *raw = nullptr;
    const auto created = tqex_expression_program_create(instructions, 7, &output, 1, &raw, error.data(), error.size());
    std::unique_ptr<tqex_expression_program, decltype(&tqex_expression_program_destroy)>
        program(raw, tqex_expression_program_destroy);
    Require(created == 0 && program, error.data());
    const int32_t inputs[] = {0, 1};
    int32_t condition = -1, result = -1;
    Require(tqex_expression_program_evaluate_batch(program.get(), &local, inputs, 2,
        &condition, 1, error.data(), error.size()) == 0, error.data());
    tqex_exact_code_domain *raw_domain = nullptr;
    const auto applied = tqex_string_case_dictionary_result_apply_codes_batch_with_domain(
        metadata, &local, condition, 2, &result, &raw_domain, error.data(), error.size());
    std::unique_ptr<tqex_exact_code_domain, decltype(&tqex_exact_code_domain_destroy)>
        authority(raw_domain, tqex_exact_code_domain_destroy);
    Require(applied == 0 && authority, error.data());
    tqex_string_case_dictionary_info info {};
    Require(tqex_string_case_dictionary_result_info(metadata, &info, error.data(), error.size()) == 0, error.data());
    s.case_domain = {info.derived_domain_id, info.derived_cardinality, info.derived_semantics};
    const auto &feature = local.columns.at(static_cast<size_t>(result));
    Layout(feature.values, s.n, at::kInt, batch.device);
    Layout(feature.validity, s.n, at::kBool, batch.device);
    return {feature.values, feature.validity};
}
void Prepare(tqex_prepared_multi_count_window_state &s, const tqex_batch_state &batch, uint64_t snapshot,
             const tqex_string_case_dictionary_result *case_metadata = nullptr) {
    s.n = batch.row_count;
    const auto &spec = s.spec.window;
    s.transform_metrics.producer_prepare_estimated_bytes = CheckedBytes(
        static_cast<__int128>(s.transform_metrics.transformed_key_count) *
        (static_cast<__int128>(s.n) * 64 + 65536));
    s.case_metrics.producer_prepare_estimated_bytes = s.has_case ? CheckedBytes(
        static_cast<__int128>(s.n) * 192 + 65536) : 0;
    s.estimate = CheckedBytes(static_cast<__int128>(s.n) * (64 + 48 * spec.key_count) + 1048576 +
        s.transform_metrics.producer_prepare_estimated_bytes + s.case_metrics.producer_prepare_estimated_bytes);
    Require(s.estimate <= s.spec.max_workspace_bytes, "multi COUNT prepare budget exceeded");
    std::vector<at::Tensor> components, normalized, effective_validity;
    const auto longs = at::TensorOptions().dtype(at::kLong).device(s.device);
    for (int32_t index = 0; index < spec.key_count; ++index) {
        auto source = Source(batch, spec.keys[index]);
        if (source.type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
            auto invalid = source.validity.logical_and(source.values.lt(0).logical_or(
                source.values.ge(source.domain.cardinality)));
            Require(!invalid.any().item<bool>(), "multi COUNT dictionary code outside domain");
        }
        at::Tensor feature_values, feature_validity;
        auto effective_values = source.values;
        auto valid = source.validity;
        if (s.has_case && index == s.case_spec.key_index) {
            auto feature = ProduceCaseFeature(s, batch, case_metadata);
            effective_values = std::move(feature.first);
            valid = std::move(feature.second);
        }
        if (s.key_transforms[index] == TQEX_PREPARED_MULTI_COUNT_KEY_EXTRACT_MINUTE_TIMESTAMP) {
            // Complete producer workspace was admitted before entering this
            // loop. The original batch/selection is never modified.
            auto feature = ProduceMinuteFeature(batch, source);
            feature_values = std::move(feature.first);
            feature_validity = std::move(feature.second);
            effective_values = feature_values;
            valid = feature_validity;
            s.transform_metrics.feature_payload_bytes = CheckedBytes(
                static_cast<__int128>(s.transform_metrics.feature_payload_bytes) +
                feature_values.storage().nbytes() + feature_validity.storage().nbytes());
            Require(s.transform_metrics.feature_payload_bytes <= s.transform_metrics.producer_prepare_estimated_bytes,
                    "multi COUNT feature payload exceeds producer estimate");
        }
        s.feature_values.push_back(std::move(feature_values));
        s.feature_validity.push_back(std::move(feature_validity));
        auto values = at::where(valid, effective_values.to(at::kLong), at::zeros({s.n}, longs));
        auto null_rank = (spec.keys[index].nulls_first ? valid : valid.logical_not()).to(at::kLong);
        components.push_back(std::move(null_rank));
        components.push_back(values);
        normalized.push_back(std::move(values));
        effective_validity.push_back(valid);
        s.sources.push_back(std::move(source));
    }
    auto groups = tqex_prepared_index::LexGroups(components);
    s.row_groups = std::move(groups.first);
    s.g = groups.second.numel();
    const auto lane_bound = s.g + s.n / 128;
    const auto layout_estimate = CheckedBytes(static_cast<__int128>(s.n) * 32 +
        static_cast<__int128>(s.g) * (16 * spec.key_count + 48) +
        static_cast<__int128>(lane_bound) * 24 + 1048576 + s.transform_metrics.feature_payload_bytes);
    s.estimate = std::max(s.estimate, layout_estimate);
    Require(s.estimate <= s.spec.max_workspace_bytes, "multi COUNT layout budget exceeded");
    for (int32_t index = 0; index < spec.key_count; ++index) {
        s.keys.push_back(normalized[index].index_select(0, groups.second));
        // +/-infinity becomes NULL for EXTRACT_MINUTE despite raw validity=1.
        s.validity.push_back(effective_validity[index].index_select(0, groups.second));
    }
    if (s.g) {
        auto stripes = at::ones({s.g}, longs);
        if (s.device.is_cuda()) {
            auto frequency = at::bincount(s.row_groups, std::nullopt, s.g);
            stripes = at::div(frequency + 127, 128, "floor").clamp(1, 256);
        }
        auto ends = stripes.cumsum(0);
        auto bases = ends - stripes;
        const auto lane_count = ends[-1].item<int64_t>();
        Require(lane_count <= lane_bound, "multi COUNT stripe bound exceeded");
        s.lanes = at::repeat_interleave(at::arange(s.g, longs), stripes, 0, lane_count);
        s.scatter = bases.index_select(0, s.row_groups) + at::arange(s.n, longs).remainder(
            stripes.index_select(0, s.row_groups));
    } else {
        s.lanes = at::empty({0}, longs);
        s.scatter = at::empty({0}, longs);
    }
    Require(static_cast<__int128>(s.n) * (s.g + 1) + s.g <= std::numeric_limits<int64_t>::max(),
        "multi COUNT exact output rank overflow");
    s.tie_rank = s.g - at::arange(s.g, longs);
    s.partials = at::zeros({s.lanes.numel()}, longs);
    s.counts = at::zeros({s.g}, longs);
    s.selection = at::zeros({s.n}, longs.dtype(at::kBool));
    s.k = std::min(s.g, spec.limit + spec.offset);
    s.start = std::min(s.k, spec.offset); s.width = s.k - s.start;
    s.top_scores = at::empty({s.k}, longs); s.top_ids = at::empty({s.k}, longs);
    s.output = at::zeros({17, s.width}, longs);
    s.host_output = at::empty({17, s.width}, at::TensorOptions().dtype(at::kLong)
        .device(at::kCPU).pinned_memory(s.device.is_cuda()));
    s.base_bytes = Retained(s);
    Require(s.base_bytes <= s.spec.max_workspace_bytes, "multi COUNT retained budget exceeded");
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (s.device.is_cuda()) {
        c10::cuda::CUDAGuard guard(s.device);
        c10::cuda::getCurrentCUDAStream(s.device.index()).synchronize();
        s.stream = c10::cuda::getStreamFromPool(false, s.device.index());
    }
#endif
    s.snapshot = snapshot; s.prepared = true;
}
void ReplayBody(tqex_prepared_multi_count_window_state &s) {
    if (!s.width) return;
    s.partials.zero_();
    s.partials.scatter_add_(0, s.scatter, s.selection.to(at::kLong));
    if (s.lanes.numel() == s.g) s.counts.copy_(s.partials);
    else { s.counts.zero_(); s.counts.scatter_add_(0, s.lanes, s.partials); }
    auto primary = s.spec.window.descending ? s.counts : s.n - s.counts;
    auto scores = at::where(s.counts.gt(0), primary * (s.g + 1) + s.tie_rank, at::zeros_like(primary));
    at::topk_out(s.top_scores, s.top_ids, scores, s.k, 0, true, true);
    auto window = s.top_ids.narrow(0, s.start, s.width);
    for (int32_t index = 0; index < s.spec.window.key_count; ++index) {
        auto out = s.output.select(0, index);
        at::index_select_out(out, s.keys[index], 0, window);
        s.output.select(0, index + 8).copy_(s.validity[index].index_select(0, window));
    }
    auto counts = s.output.select(0, 16);
    at::index_select_out(counts, s.counts, 0, window);
}
#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t PoolBytes(tqex_prepared_multi_count_window_state &s) {
    Require(c10::cuda::CUDACachingAllocator::name() == "native", "multi COUNT allocator accounting unavailable");
    const auto pool = s.graph->pool();
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    __int128 bytes = 0;
    for (const auto &segment : snapshot.segments)
        if (segment.device == s.device.index() && segment.owner_private_pool_id == pool) bytes += segment.total_size;
    return CheckedBytes(bytes);
}
#endif
} // namespace

extern "C" uint32_t tqex_prepared_multi_count_window_c_api_version(void) {
    return TQEX_PREPARED_MULTI_COUNT_WINDOW_C_API_VERSION;
}
extern "C" int32_t tqex_prepared_multi_count_window_create(
    const tqex_prepared_multi_count_window_spec *spec, int32_t device,
    tqex_prepared_multi_count_window_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Check(error, size, [&] {
        Require(spec && out && device >= -1 && device <= std::numeric_limits<c10::DeviceIndex>::max(),
            "invalid multi COUNT create arguments");
        const auto &window = spec->window;
        Require(window.key_count >= 2 && window.key_count <= 8 &&
            (window.descending == 0 || window.descending == 1) &&
            window.limit >= 0 && window.limit <= 10000 && window.offset >= 0 && window.offset <= 10000 &&
            spec->max_input_rows >= 0 && spec->max_input_rows <= TQEX_PREPARED_MULTI_COUNT_WINDOW_MAX_ROWS &&
            spec->max_workspace_bytes > 0, "invalid multi COUNT specification");
        for (int32_t i = 0; i < window.key_count; ++i)
            Require(window.keys[i].slot >= 0 && Supported(window.keys[i].scalar_type) &&
                (window.keys[i].nulls_first == 0 || window.keys[i].nulls_first == 1), "invalid multi COUNT key");
        if (at::get_num_threads() > 8) at::set_num_threads(8);
        TqexInitializeInteropThreadCapOnce();
        auto state = std::make_unique<tqex_prepared_multi_count_window_state>();
        state->transform_metrics.struct_size = sizeof(tqex_prepared_multi_count_key_transform_metrics);
        state->transform_metrics.abi_version = TQEX_PREPARED_MULTI_COUNT_KEY_TRANSFORM_METRICS_VERSION;
        state->spec = *spec;
        state->device = device < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device));
        *out = state.release();
    });
}
extern "C" int32_t tqex_prepared_multi_count_window_create_with_key_transforms(
    const tqex_prepared_multi_count_window_spec *spec, const int32_t *kinds, int64_t kind_count,
    int32_t device, tqex_prepared_multi_count_window_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Check(error, size, [&] {
        Require(spec && out && kinds && kind_count >= 2 && kind_count <= 8 &&
                kind_count == spec->window.key_count, "invalid multi COUNT key transform arity");
        std::array<int32_t, 8> copied {};
        int64_t transformed = 0;
        for (int64_t i = 0; i < kind_count; ++i) {
            Require(kinds[i] == TQEX_PREPARED_MULTI_COUNT_KEY_RAW ||
                    kinds[i] == TQEX_PREPARED_MULTI_COUNT_KEY_EXTRACT_MINUTE_TIMESTAMP,
                    "unsupported multi COUNT key transform");
            if (kinds[i] != TQEX_PREPARED_MULTI_COUNT_KEY_RAW) {
                Require(spec->window.keys[i].scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64,
                        "minute key transform requires raw INT64 TIMESTAMP carrier");
                ++transformed;
            }
            copied[static_cast<size_t>(i)] = kinds[i];
        }
        const auto status = tqex_prepared_multi_count_window_create(spec, device, out, error, size);
        if (status != 0) throw std::invalid_argument(error && size && error[0] ? error : "invalid multi COUNT create arguments");
        (*out)->key_transforms = copied;
        (*out)->transform_metrics.transformed_key_count = transformed;
    });
}
extern "C" int32_t tqex_prepared_multi_count_window_prepare(tqex_prepared_multi_count_window_state *s,
    const tqex_batch_state *batch, uint64_t snapshot, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && !s->has_case && !s->attempted_prepare && snapshot, "invalid multi COUNT prepare transition");
        s->attempted_prepare = true;
        Batch(*s, batch); Prepare(*s, *batch, snapshot);
    });
}
extern "C" int32_t tqex_prepared_multi_count_window_create_with_case_key(
    const tqex_prepared_multi_count_window_spec *spec, const tqex_prepared_multi_count_case_key_spec *c,
    int32_t device, tqex_prepared_multi_count_window_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Check(error, size, [&] {
        Require(spec && c && out && c->struct_size == sizeof(*c) &&
            c->abi_version == TQEX_PREPARED_MULTI_COUNT_CASE_KEY_VERSION && !c->reserved &&
            (c->predicate_kind == TQEX_PREPARED_MULTI_COUNT_CASE_INT32_EQ_AND ||
             c->predicate_kind == TQEX_PREPARED_MULTI_COUNT_CASE_INT64_EQ_AND) &&
            c->key_index >= 0 && c->key_index < spec->window.key_count && c->key_index < 8 &&
            c->left_slot >= 0 && c->right_slot >= 0 && c->source_slot >= 0 &&
            (c->predicate_kind == TQEX_PREPARED_MULTI_COUNT_CASE_INT64_EQ_AND ||
             (c->left_constant >= std::numeric_limits<int32_t>::min() &&
              c->left_constant <= std::numeric_limits<int32_t>::max() &&
              c->right_constant >= std::numeric_limits<int32_t>::min() &&
              c->right_constant <= std::numeric_limits<int32_t>::max())),
            "invalid multi COUNT CASE descriptor");
        const auto &key = spec->window.keys[c->key_index];
        Require(key.slot == c->source_slot && key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING,
            "multi COUNT CASE requires original authoritative source key");
        const auto status = tqex_prepared_multi_count_window_create(spec, device, out, error, size);
        if (status) throw std::invalid_argument(error && size && error[0] ? error : "invalid multi COUNT create arguments");
        (*out)->has_case = true; (*out)->case_spec = *c;
    });
}
extern "C" int32_t tqex_prepared_multi_count_window_prepare_with_case_dictionary(
    tqex_prepared_multi_count_window_state *s, const tqex_batch_state *batch, uint64_t snapshot,
    const tqex_string_case_dictionary_result *metadata, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && s->has_case && !s->attempted_prepare && snapshot && metadata,
            "invalid multi COUNT CASE prepare transition");
        s->attempted_prepare = true;
        Batch(*s, batch); Prepare(*s, *batch, snapshot, metadata);
    });
}
extern "C" int32_t tqex_prepared_multi_count_window_get_case_metrics(
    const tqex_prepared_multi_count_window_state *s, tqex_prepared_multi_count_case_metrics *metrics,
    size_t capacity, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && metrics && capacity >= sizeof(*metrics), "invalid multi COUNT CASE metrics capacity");
        *metrics = s->case_metrics;
    });
}
extern "C" int32_t tqex_prepared_multi_count_window_capture(tqex_prepared_multi_count_window_state *s,
    char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && s->prepared && !s->attempted_capture, "invalid multi COUNT capture transition");
        s->attempted_capture = true; s->fallback = true; s->ready = false;
#if defined(TQEX_HAS_CUDA_GRAPH)
        // An empty window (OFFSET at or past the group count) replays no work.
        // Skipping capture for it reported captured=0, which the dense-input
        // admission reads as a capture failure and refuses; capturing the empty
        // graph keeps the metric truthful (a graph exists and replay uses it).
        // If CUDA refuses an empty capture the catch below restores the eager
        // fallback, so this cannot make admission less safe than it is today.
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            bool capturing = false;
            try {
                ReplayBody(*s); s->stream->synchronize();
                s->graph = std::make_unique<at::cuda::CUDAGraph>();
                s->graph->capture_begin(); capturing = true;
                ReplayBody(*s);
                s->graph->capture_end(); capturing = false;
                const auto pool = PoolBytes(*s);
                Require(CheckedBytes(static_cast<__int128>(s->base_bytes) + pool) <= s->spec.max_workspace_bytes,
                    "multi COUNT private pool budget exceeded");
                s->pool_bytes = pool; s->captured = true; s->fallback = false;
            } catch (const std::exception &) {
                if (capturing) { try { s->graph->capture_end(); } catch (...) {} }
                if (s->graph) s->graph->reset();
                s->graph.reset(); s->pool_bytes = 0;
            }
        }
#endif
    });
}
extern "C" int32_t tqex_prepared_multi_count_window_replay(tqex_prepared_multi_count_window_state *s,
    const tqex_batch_state *batch, uint64_t snapshot, char *error, size_t size) {
    if (s) { s->ready = false; s->used_graph = false; }
    return Check(error, size, [&] {
        const bool phase_trace = PhaseTraceEnabled();
        const auto phase_start = std::chrono::steady_clock::now();
        auto phase_batch = phase_start;
        auto phase_selection = phase_start;
        auto phase_launch = phase_start;
        Require(s && s->prepared && snapshot && snapshot == s->snapshot, "multi COUNT snapshot mismatch");
        Batch(*s, batch); Require(batch->row_count == s->n, "multi COUNT row count mismatch");
        for (size_t i = 0; i < s->sources.size(); ++i) {
            const auto actual = Source(*batch, s->spec.window.keys[i]);
            const auto &expected = s->sources[i];
            Require(actual.domain.id == expected.domain.id && actual.domain.cardinality == expected.domain.cardinality &&
                actual.domain.semantics == expected.domain.semantics, "multi COUNT dictionary domain mismatch");
            Require(SameTensor(actual.values, expected.values) && SameTensor(actual.validity, expected.validity),
                "multi COUNT source storage mismatch");
        }
        const auto predicate_scalar =
            s->case_spec.predicate_kind == TQEX_PREPARED_MULTI_COUNT_CASE_INT64_EQ_AND
                ? TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64
                : TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32;
        for (const auto &expected : s->predicate_sources) {
            const auto actual = Source(*batch, {expected.slot, predicate_scalar, 0});
            Require(SameTensor(actual.values, expected.values) && SameTensor(actual.validity, expected.validity),
                "multi COUNT CASE predicate storage mismatch");
        }
        if (phase_trace) phase_batch = std::chrono::steady_clock::now();
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device);
            const auto caller = c10::cuda::getCurrentCUDAStream(s->device.index());
            at::cuda::CUDAEvent before;
            before.record(caller); before.block(*s->stream);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->selection.copy_(batch->selection);
            if (phase_trace) phase_selection = std::chrono::steady_clock::now();
            if (s->captured) s->graph->replay(); else ReplayBody(*s);
            if (phase_trace) phase_launch = std::chrono::steady_clock::now();
            at::cuda::CUDAEvent after;
            after.record(*s->stream); after.block(caller);
        } else
#endif
        {
            s->selection.copy_(batch->selection);
            if (phase_trace) phase_selection = std::chrono::steady_clock::now();
            ReplayBody(*s);
            if (phase_trace) phase_launch = std::chrono::steady_clock::now();
        }
        if (phase_trace) {
            const auto phase_end = std::chrono::steady_clock::now();
            std::fprintf(stderr,
                "TQEX_PREPARED_WINDOW_PHASE_TRACE phase=backend_replay rows=%lld "
                "graph=%d batch_us=%.1f selection_us=%.1f launch_us=%.1f "
                "tail_us=%.1f total_us=%.1f\n",
                static_cast<long long>(s->n), int(s->captured),
                PhaseMicros(phase_start, phase_batch),
                PhaseMicros(phase_batch, phase_selection),
                PhaseMicros(phase_selection, phase_launch),
                PhaseMicros(phase_launch, phase_end),
                PhaseMicros(phase_start, phase_end));
        }
        s->used_graph = s->captured; s->ready = true; ++s->replays;
    });
}
extern "C" int32_t tqex_prepared_multi_count_window_export(tqex_prepared_multi_count_window_state *s,
    tqex_multi_key_count_once_row *rows, int64_t capacity, tqex_multi_key_count_once_domain *domains,
    int64_t domain_capacity, int64_t *written, char *error, size_t size) {
    if (written) *written = 0;
    return Check(error, size, [&] {
        Require(s && s->ready && written && domains && domain_capacity >= s->spec.window.key_count &&
            capacity >= s->width && (s->width == 0 || rows), "multi COUNT output not ready or invalid buffer");
        const bool phase_trace = PhaseTraceEnabled();
        const auto phase_start = std::chrono::steady_clock::now();
        auto phase_copy = phase_start;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->host_output.copy_(s->output, true);
            if (phase_trace) phase_copy = std::chrono::steady_clock::now();
            s->stream->synchronize();
        } else
#endif
        {
            s->host_output.copy_(s->output);
            if (phase_trace) phase_copy = std::chrono::steady_clock::now();
        }
        if (phase_trace) {
            const auto phase_end = std::chrono::steady_clock::now();
            std::fprintf(stderr,
                "TQEX_PREPARED_WINDOW_PHASE_TRACE phase=backend_export width=%lld "
                "copy_us=%.1f sync_us=%.1f total_us=%.1f\n",
                static_cast<long long>(s->width), PhaseMicros(phase_start, phase_copy),
                PhaseMicros(phase_copy, phase_end), PhaseMicros(phase_start, phase_end));
        }
        const auto *data = s->host_output.data_ptr<int64_t>();
        for (int64_t i = 0; i < s->width; ++i) {
            const auto count = data[16 * s->width + i];
            if (!count) continue;
            auto &row = rows[(*written)++];
            row = {};
            for (int32_t key = 0; key < s->spec.window.key_count; ++key) {
                row.key_values[key] = data[key * s->width + i];
                row.key_validity[key] = data[(key + 8) * s->width + i];
            }
            row.count = count;
        }
        for (int32_t key = 0; key < s->spec.window.key_count; ++key) domains[key] = s->sources[key].domain;
        if (s->has_case) domains[s->case_spec.key_index] = s->case_domain;
    });
}
extern "C" int32_t tqex_prepared_multi_count_window_get_metrics(
    const tqex_prepared_multi_count_window_state *s, tqex_prepared_multi_count_window_metrics *m,
    char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && m, "invalid multi COUNT metrics output");
        *m = {s->prepared, s->attempted_capture, s->captured, s->fallback, s->ready, s->used_graph,
              s->n, s->g, s->lanes.defined() ? s->lanes.numel() : 0, s->width, s->replays,
              s->estimate, s->base_bytes, s->pool_bytes,
              CheckedBytes(static_cast<__int128>(s->base_bytes) + s->pool_bytes)};
    });
}
extern "C" void tqex_prepared_multi_count_window_destroy(tqex_prepared_multi_count_window_state *s) { delete s; }

extern "C" int32_t tqex_prepared_multi_count_window_get_key_transform_metrics(
    const tqex_prepared_multi_count_window_state *s, tqex_prepared_multi_count_key_transform_metrics *metrics,
    size_t metadata_capacity, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && metrics && metadata_capacity >= sizeof(*metrics), "invalid multi COUNT transform metrics output");
        *metrics = s->transform_metrics;
    });
}
