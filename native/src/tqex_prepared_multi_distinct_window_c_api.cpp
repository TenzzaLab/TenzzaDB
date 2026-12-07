// SPDX-License-Identifier: Apache-2.0
#include "tqex_prepared_multi_distinct_window_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_prepared_index_internal.hpp"
#include "tqex_thread_config_internal.hpp"
#if defined(TQEX_HAS_CUDA_GRAPH)
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>

static_assert(sizeof(tqex_multi_key_count_once_row) == 17 * sizeof(int64_t), "multi DISTINCT row ABI");
static_assert(sizeof(tqex_prepared_multi_distinct_window_metrics) == 128, "multi DISTINCT metrics ABI");
struct MultiDistinctSource {
    int32_t slot = -1, type = 0;
    at::Tensor values, validity;
    tqex_multi_key_count_once_domain domain {};
};
struct tqex_prepared_multi_distinct_window_state {
    tqex_prepared_multi_distinct_window_spec spec {};
    at::Device device {at::kCPU};
    uint64_t snapshot = 0;
    bool attempted_prepare = false, prepared = false, attempted_capture = false;
    bool captured = false, fallback = false, ready = false, used_graph = false;
    int64_t n = 0, g = 0, p = 0, k = 0, start = 0, width = 0, replays = 0;
    int64_t estimate = 0, base_bytes = 0, pool_bytes = 0;
    std::vector<MultiDistinctSource> sources;
    MultiDistinctSource distinct_source;
    std::vector<at::Tensor> keys, validity;
    at::Tensor row_groups, scatter, lanes, partials, counts, selection, tie_rank;
    at::Tensor valid_rows, row_pairs, pair_groups;
    at::Tensor pair_scatter, pair_lanes, pair_partials, pair_counts;
    at::Tensor distinct_scatter, distinct_lanes, distinct_partials, distinct_counts;
    at::Tensor top_scores, top_ids, output, host_output;
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::optional<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    ~tqex_prepared_multi_distinct_window_state() {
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
    catch (...) { Error(error, size, "unknown prepared multi DISTINCT error"); return 1; }
}
bool Supported(int32_t type) {
    return type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 ||
           type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 ||
           type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
}
void Layout(const at::Tensor &tensor, int64_t rows, at::ScalarType type, const at::Device &device) {
    Require(tensor.defined() && tensor.dim() == 1 && tensor.numel() == rows &&
        tensor.device() == device && tensor.scalar_type() == type, "invalid multi DISTINCT tensor layout");
}
void Batch(const tqex_prepared_multi_distinct_window_state &s, const tqex_batch_state *batch) {
    Require(batch && batch->device == s.device && batch->row_count >= 0 &&
        batch->row_count <= s.spec.max_input_rows, "invalid multi DISTINCT batch");
    Layout(batch->selection, batch->row_count, at::kBool, s.device);
}
MultiDistinctSource Source(const tqex_batch_state &batch, const tqex_multi_key_count_once_key &key) {
    Require(key.slot >= 0 && static_cast<size_t>(key.slot) < batch.columns.size(), "invalid key slot");
    const auto &column = batch.columns[key.slot];
    const bool string = key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
    const auto batch_type = string ? TQEX_BATCH_SCALAR_STRING :
        key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 ? TQEX_BATCH_SCALAR_INT32 : TQEX_BATCH_SCALAR_INT64;
    Require(column.scalar_type == batch_type, "multi DISTINCT source type mismatch");
    MultiDistinctSource result;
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
            "multi DISTINCT authoritative dictionary domain required");
        result.domain = {domain.id, domain.cardinality, domain.semantics};
    }
    return result;
}
int64_t Retained(const tqex_prepared_multi_distinct_window_state &s) {
    __int128 bytes = 0;
    for (const auto &source : s.sources) {
        bytes += source.values.storage().nbytes();
        bytes += source.validity.storage().nbytes();
    }
    if (s.distinct_source.values.defined()) bytes += s.distinct_source.values.storage().nbytes();
    if (s.distinct_source.validity.defined()) bytes += s.distinct_source.validity.storage().nbytes();
    for (const auto &values : {s.keys, s.validity})
        for (const auto &tensor : values) bytes += tensor.storage().nbytes();
    for (const auto &tensor : {s.row_groups, s.scatter, s.lanes, s.partials, s.counts,
                              s.selection, s.tie_rank, s.top_scores, s.top_ids, s.output, s.host_output,
                              s.valid_rows, s.row_pairs, s.pair_groups, s.pair_scatter, s.pair_lanes,
                              s.pair_partials, s.pair_counts, s.distinct_scatter, s.distinct_lanes,
                              s.distinct_partials, s.distinct_counts})
        if (tensor.defined()) bytes += tensor.storage().nbytes();
    return CheckedBytes(bytes);
}
void ClearPreparedStorage(tqex_prepared_multi_distinct_window_state &s) {
    s.sources.clear(); s.distinct_source = MultiDistinctSource{};
    s.keys.clear(); s.validity.clear();
    for (auto *tensor : {&s.row_groups, &s.scatter, &s.lanes, &s.partials, &s.counts,
                        &s.selection, &s.tie_rank, &s.top_scores, &s.top_ids, &s.output, &s.host_output,
                        &s.valid_rows, &s.row_pairs, &s.pair_groups, &s.pair_scatter, &s.pair_lanes,
                        &s.pair_partials, &s.pair_counts, &s.distinct_scatter, &s.distinct_lanes,
                        &s.distinct_partials, &s.distinct_counts}) *tensor = at::Tensor();
    s.base_bytes = 0; s.pool_bytes = 0; s.prepared = false; s.ready = false;
}
struct StripeLayout { at::Tensor scatter, lanes; };
StripeLayout Stripes(const at::Tensor &ids, int64_t groups) {
    if (groups == 0) {
        Require(ids.numel() == 0, "multi DISTINCT nonempty stripe input without groups");
        return {at::empty({0}, ids.options()), at::empty({0}, ids.options())};
    }
    auto stripes = at::ones({groups}, ids.options());
    if (ids.is_cuda()) {
        auto frequency = at::bincount(ids, std::nullopt, groups);
        stripes = at::div(frequency + 127, 128, "floor").clamp(1, 256);
    }
    auto ends = stripes.cumsum(0);
    auto bases = ends - stripes;
    const auto lane_count = ends[-1].item<int64_t>();
    Require(lane_count <= groups + ids.numel() / 128, "multi DISTINCT stripe bound exceeded");
    auto lanes = at::repeat_interleave(at::arange(groups, ids.options()), stripes, 0, lane_count);
    auto scatter = bases.index_select(0, ids) + at::arange(ids.numel(), ids.options()).remainder(
        stripes.index_select(0, ids));
    return {std::move(scatter), std::move(lanes)};
}
void Prepare(tqex_prepared_multi_distinct_window_state &s, const tqex_batch_state &batch, uint64_t snapshot) {
    s.n = batch.row_count;
    const auto &spec = s.spec.window;
    __int128 source_bytes = 0;
    // Resolve and pin descriptors before tensor allocation; their existing
    // storage is included in both admission and retained accounting.
    for (int32_t index = 0; index < spec.key_count; ++index) {
        auto source = Source(batch, spec.keys[index]);
        source_bytes += source.values.storage().nbytes();
        source_bytes += source.validity.storage().nbytes();
        s.sources.push_back(std::move(source));
    }
    s.distinct_source = Source(batch, {s.spec.distinct_slot, s.spec.distinct_scalar_type, 0});
    source_bytes += s.distinct_source.values.storage().nbytes();
    source_bytes += s.distinct_source.validity.storage().nbytes();
    s.estimate = CheckedBytes(source_bytes + static_cast<__int128>(s.n) * (192 + 48 * spec.key_count) + 1048576);
    Require(s.estimate <= s.spec.max_workspace_bytes, "multi DISTINCT prepare budget exceeded");
    std::vector<at::Tensor> components, normalized;
    const auto longs = at::TensorOptions().dtype(at::kLong).device(s.device);
    for (int32_t index = 0; index < spec.key_count; ++index) {
        const auto &source = s.sources[index];
        if (source.type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
            auto invalid = source.validity.logical_and(source.values.lt(0).logical_or(
                source.values.ge(source.domain.cardinality)));
            Require(!invalid.any().item<bool>(), "multi DISTINCT dictionary code outside domain");
        }
        auto values = at::where(source.validity, source.values.to(at::kLong), at::zeros({s.n}, longs));
        auto null_rank = (spec.keys[index].nulls_first ? source.validity : source.validity.logical_not()).to(at::kLong);
        components.push_back(std::move(null_rank));
        components.push_back(values);
        normalized.push_back(std::move(values));
    }
    auto groups = tqex_prepared_index::LexGroups(components);
    s.row_groups = std::move(groups.first);
    s.g = groups.second.numel();
    for (int32_t index = 0; index < spec.key_count; ++index) {
        s.keys.push_back(normalized[index].index_select(0, groups.second));
        s.validity.push_back(s.sources[index].validity.index_select(0, groups.second));
    }
    // Only valid DISTINCT positions have pair IDs. This avoids activating a
    // placeholder pair for NULL values, including the all-NULL (P=0) case.
    s.valid_rows = s.distinct_source.validity.nonzero().reshape({-1});
    {
        auto group_ids = s.row_groups.index_select(0, s.valid_rows);
        auto values = s.distinct_source.values.to(at::kLong).index_select(0, s.valid_rows);
        auto pairs = tqex_prepared_index::LexGroups({group_ids, values});
        s.row_pairs = std::move(pairs.first);
        s.p = pairs.second.numel();
        s.pair_groups = group_ids.index_select(0, pairs.second);
    }
    const auto group_bound = s.g + s.n / 128;
    const auto pair_bound = s.p ? s.p + s.valid_rows.numel() / 128 : 0;
    const auto distinct_bound = s.p ? s.g + s.p / 128 : 0;
    const auto output_bound = std::min(s.g, spec.limit + spec.offset);
    const auto layout_estimate = CheckedBytes(source_bytes + static_cast<__int128>(s.n) * 96 +
        static_cast<__int128>(s.g) * (16 * spec.key_count + 64) +
        static_cast<__int128>(s.p) * 48 +
        static_cast<__int128>(group_bound + pair_bound + distinct_bound) * 24 +
        static_cast<__int128>(output_bound) * 18 * 16 + 1048576);
    s.estimate = std::max(s.estimate, layout_estimate);
    Require(s.estimate <= s.spec.max_workspace_bytes, "multi DISTINCT layout budget exceeded");
    auto group_layout = Stripes(s.row_groups, s.g);
    s.scatter = std::move(group_layout.scatter); s.lanes = std::move(group_layout.lanes);
    s.partials = at::zeros({s.lanes.numel()}, longs);
    s.counts = at::zeros({s.g}, longs);
    if (s.p) {
        auto pair_layout = Stripes(s.row_pairs, s.p);
        s.pair_scatter = std::move(pair_layout.scatter); s.pair_lanes = std::move(pair_layout.lanes);
        auto distinct_layout = Stripes(s.pair_groups, s.g);
        s.distinct_scatter = std::move(distinct_layout.scatter); s.distinct_lanes = std::move(distinct_layout.lanes);
    } else {
        s.pair_scatter = s.pair_lanes = s.distinct_scatter = s.distinct_lanes = at::empty({0}, longs);
    }
    s.pair_partials = at::zeros({s.pair_lanes.numel()}, longs);
    s.pair_counts = at::zeros({s.p}, longs);
    s.distinct_partials = at::zeros({s.distinct_lanes.numel()}, longs);
    s.distinct_counts = at::zeros({s.g}, longs);
    Require(static_cast<__int128>(s.n) * (s.g + 1) + s.g <= std::numeric_limits<int64_t>::max(),
        "multi DISTINCT exact output rank overflow");
    s.tie_rank = s.g - at::arange(s.g, longs);
    s.selection = at::zeros({s.n}, longs.dtype(at::kBool));
    s.k = std::min(s.g, spec.limit + spec.offset);
    s.start = std::min(s.k, spec.offset); s.width = s.k - s.start;
    s.top_scores = at::empty({s.k}, longs); s.top_ids = at::empty({s.k}, longs);
    s.output = at::zeros({18, s.width}, longs);
    s.host_output = at::empty({18, s.width}, at::TensorOptions().dtype(at::kLong)
        .device(at::kCPU).pinned_memory(s.device.is_cuda()));
    // Drop prepare-only tensors before capture; no live references to them
    // are omitted from the retained inventory.
    components.clear(); normalized.clear(); groups.second = at::Tensor();
    s.base_bytes = Retained(s);
    Require(s.base_bytes <= s.spec.max_workspace_bytes, "multi DISTINCT retained budget exceeded");
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (s.device.is_cuda()) {
        c10::cuda::CUDAGuard guard(s.device);
        c10::cuda::getCurrentCUDAStream(s.device.index()).synchronize();
        s.stream = c10::cuda::getStreamFromPool(false, s.device.index());
    }
#endif
    s.snapshot = snapshot; s.prepared = true;
}
void Merge(at::Tensor &out, const at::Tensor &partials, const at::Tensor &lanes) {
    if (lanes.numel() == out.numel()) out.copy_(partials);
    else { out.zero_(); out.scatter_add_(0, lanes, partials); }
}
void ReplayBody(tqex_prepared_multi_distinct_window_state &s) {
    if (!s.width) return;
    s.partials.zero_();
    s.partials.scatter_add_(0, s.scatter, s.selection.to(at::kLong));
    Merge(s.counts, s.partials, s.lanes);
    if (s.p) {
        s.pair_partials.zero_();
        s.pair_partials.scatter_add_(0, s.pair_scatter,
            s.selection.index_select(0, s.valid_rows).to(at::kLong));
        Merge(s.pair_counts, s.pair_partials, s.pair_lanes);
        s.distinct_partials.zero_();
        s.distinct_partials.scatter_add_(0, s.distinct_scatter, s.pair_counts.gt(0).to(at::kLong));
        Merge(s.distinct_counts, s.distinct_partials, s.distinct_lanes);
    } else {
        s.distinct_counts.zero_();
    }
    // Active zero-DISTINCT groups must rank above inactive placeholders.
    auto primary = s.spec.window.descending ? s.distinct_counts : s.n - s.distinct_counts;
    auto scores = at::where(s.counts.gt(0), primary * (s.g + 1) + s.tie_rank, at::zeros_like(primary));
    at::topk_out(s.top_scores, s.top_ids, scores, s.k, 0, true, true);
    auto window = s.top_ids.narrow(0, s.start, s.width);
    for (int32_t index = 0; index < s.spec.window.key_count; ++index) {
        auto out = s.output.select(0, index);
        at::index_select_out(out, s.keys[index], 0, window);
        s.output.select(0, index + 8).copy_(s.validity[index].index_select(0, window));
    }
    auto distinct = s.output.select(0, 16);
    at::index_select_out(distinct, s.distinct_counts, 0, window);
    auto activity = s.output.select(0, 17);
    at::index_select_out(activity, s.counts, 0, window);
}
#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t PoolBytes(tqex_prepared_multi_distinct_window_state &s) {
    Require(c10::cuda::CUDACachingAllocator::name() == "native", "multi DISTINCT allocator accounting unavailable");
    const auto pool = s.graph->pool();
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    __int128 bytes = 0;
    for (const auto &segment : snapshot.segments)
        if (segment.device == s.device.index() && segment.owner_private_pool_id == pool) bytes += segment.total_size;
    return CheckedBytes(bytes);
}
#endif
} // namespace

extern "C" uint32_t tqex_prepared_multi_distinct_window_c_api_version(void) {
    return TQEX_PREPARED_MULTI_DISTINCT_WINDOW_C_API_VERSION;
}
extern "C" int32_t tqex_prepared_multi_distinct_window_create(
    const tqex_prepared_multi_distinct_window_spec *spec, int32_t device,
    tqex_prepared_multi_distinct_window_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Check(error, size, [&] {
        Require(spec && out && device >= -1 && device <= std::numeric_limits<c10::DeviceIndex>::max(),
            "invalid multi DISTINCT create arguments");
        const auto &window = spec->window;
        Require(window.key_count >= 2 && window.key_count <= 8 &&
            (window.descending == 0 || window.descending == 1) &&
            window.limit >= 0 && window.limit <= 10000 && window.offset >= 0 && window.offset <= 10000 &&
            spec->max_input_rows >= 0 && spec->max_input_rows <= TQEX_PREPARED_MULTI_DISTINCT_WINDOW_MAX_ROWS &&
            spec->max_workspace_bytes > 0, "invalid multi DISTINCT specification");
        for (int32_t i = 0; i < window.key_count; ++i)
            Require(window.keys[i].slot >= 0 && Supported(window.keys[i].scalar_type) &&
                (window.keys[i].nulls_first == 0 || window.keys[i].nulls_first == 1), "invalid multi DISTINCT key");
        Require(spec->distinct_slot >= 0 &&
            (spec->distinct_scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 ||
             spec->distinct_scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64), "invalid multi DISTINCT value");
        if (at::get_num_threads() > 8) at::set_num_threads(8);
        TqexInitializeInteropThreadCapOnce();
        auto state = std::make_unique<tqex_prepared_multi_distinct_window_state>();
        state->spec = *spec;
        state->device = device < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device));
        *out = state.release();
    });
}
extern "C" int32_t tqex_prepared_multi_distinct_window_prepare(tqex_prepared_multi_distinct_window_state *s,
    const tqex_batch_state *batch, uint64_t snapshot, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && !s->attempted_prepare && snapshot, "invalid multi DISTINCT prepare transition");
        s->attempted_prepare = true;
        try { Batch(*s, batch); Prepare(*s, *batch, snapshot); }
        catch (...) { ClearPreparedStorage(*s); throw; }
    });
}
extern "C" int32_t tqex_prepared_multi_distinct_window_capture(tqex_prepared_multi_distinct_window_state *s,
    char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && s->prepared && !s->attempted_capture, "invalid multi DISTINCT capture transition");
        s->attempted_capture = true; s->fallback = true; s->ready = false;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream && s->width) {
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
                    "multi DISTINCT private pool budget exceeded");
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
extern "C" int32_t tqex_prepared_multi_distinct_window_replay(tqex_prepared_multi_distinct_window_state *s,
    const tqex_batch_state *batch, uint64_t snapshot, char *error, size_t size) {
    if (s) { s->ready = false; s->used_graph = false; }
    return Check(error, size, [&] {
        Require(s && s->prepared && snapshot && snapshot == s->snapshot, "multi DISTINCT snapshot mismatch");
        Batch(*s, batch); Require(batch->row_count == s->n, "multi DISTINCT row count mismatch");
        for (size_t i = 0; i < s->sources.size(); ++i) {
            const auto actual = Source(*batch, s->spec.window.keys[i]);
            const auto &expected = s->sources[i];
            Require(actual.domain.id == expected.domain.id && actual.domain.cardinality == expected.domain.cardinality &&
                actual.domain.semantics == expected.domain.semantics, "multi DISTINCT dictionary domain mismatch");
            Require(SameTensor(actual.values, expected.values) && SameTensor(actual.validity, expected.validity),
                "multi DISTINCT source storage mismatch");
        }
        const auto distinct = Source(*batch, {s->spec.distinct_slot, s->spec.distinct_scalar_type, 0});
        Require(SameTensor(distinct.values, s->distinct_source.values) &&
            SameTensor(distinct.validity, s->distinct_source.validity), "multi DISTINCT value storage mismatch");
        Require(s->replays < std::numeric_limits<int64_t>::max(), "multi DISTINCT replay counter overflow");
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device);
            const auto caller = c10::cuda::getCurrentCUDAStream(s->device.index());
            at::cuda::CUDAEvent before;
            before.record(caller); before.block(*s->stream);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->selection.copy_(batch->selection);
            if (s->captured) s->graph->replay(); else ReplayBody(*s);
            at::cuda::CUDAEvent after;
            after.record(*s->stream); after.block(caller);
        } else
#endif
        { s->selection.copy_(batch->selection); ReplayBody(*s); }
        s->used_graph = s->captured; s->ready = true; ++s->replays;
    });
}
extern "C" int32_t tqex_prepared_multi_distinct_window_export(tqex_prepared_multi_distinct_window_state *s,
    tqex_multi_key_count_once_row *rows, int64_t capacity, int64_t *activity_counts,
    int64_t activity_capacity, tqex_multi_key_count_once_domain *domains,
    int64_t domain_capacity, int64_t *written, char *error, size_t size) {
    if (written) *written = 0;
    return Check(error, size, [&] {
        Require(s && s->ready && written && domains && domain_capacity >= s->spec.window.key_count &&
            capacity >= s->width && activity_capacity >= s->width &&
            (s->width == 0 || (rows && activity_counts)), "multi DISTINCT output not ready or invalid buffer");
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->host_output.copy_(s->output, true); s->stream->synchronize();
        } else
#endif
        s->host_output.copy_(s->output);
        const auto *data = s->host_output.data_ptr<int64_t>();
        for (int64_t i = 0; i < s->width; ++i) {
            const auto count = data[16 * s->width + i], activity = data[17 * s->width + i];
            Require(count >= 0 && activity >= 0 && count <= activity && activity <= s->n,
                    "multi DISTINCT invalid output counts");
        }
        for (int64_t i = 0; i < s->width; ++i) {
            const auto count = data[16 * s->width + i], activity = data[17 * s->width + i];
            if (!activity) continue;
            activity_counts[*written] = activity;
            auto &row = rows[(*written)++];
            row = {};
            for (int32_t key = 0; key < s->spec.window.key_count; ++key) {
                row.key_values[key] = data[key * s->width + i];
                row.key_validity[key] = data[(key + 8) * s->width + i];
            }
            row.count = count;
        }
        for (int32_t key = 0; key < s->spec.window.key_count; ++key) domains[key] = s->sources[key].domain;
    });
}
extern "C" int32_t tqex_prepared_multi_distinct_window_get_metrics(
    const tqex_prepared_multi_distinct_window_state *s, tqex_prepared_multi_distinct_window_metrics *m,
    size_t metadata_capacity, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && m && metadata_capacity >= sizeof(*m), "invalid multi DISTINCT metrics output");
        *m = {sizeof(*m), TQEX_PREPARED_MULTI_DISTINCT_WINDOW_C_API_VERSION,
              s->prepared, s->attempted_capture, s->captured, s->fallback, s->ready, s->used_graph,
              s->n, s->g, s->p, s->lanes.defined() ? s->lanes.numel() : 0,
              s->pair_lanes.defined() ? s->pair_lanes.numel() : 0,
              s->distinct_lanes.defined() ? s->distinct_lanes.numel() : 0, s->width, s->replays,
              s->estimate, s->base_bytes, s->pool_bytes,
              CheckedBytes(static_cast<__int128>(s->base_bytes) + s->pool_bytes)};
    });
}
extern "C" void tqex_prepared_multi_distinct_window_destroy(tqex_prepared_multi_distinct_window_state *s) { delete s; }
