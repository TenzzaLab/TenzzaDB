// SPDX-License-Identifier: Apache-2.0
#include "tqex_prepared_count_window_c_api.h"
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

static_assert(sizeof(tqex_prepared_count_window_row) == 32, "prepared count row ABI");

struct tqex_prepared_count_window_state {
    tqex_prepared_count_window_spec spec{};
    tqex_prepared_count_window_domain domain{};
    at::Device device{at::kCPU};
    uint64_t snapshot = 0;
    bool prepared = false, attempted = false, captured = false, fallback = false;
    bool ready = false, used_graph = false;
    int64_t n = 0, g = 0, p = 0;
    int64_t top_count = 0, start = 0, width = 0, replays = 0, bytes = 0, pool_bytes = 0;
    // These references pin the exact immutable data consumed by the index.
    // Raw string bytes are not used: authoritative code/domain/validity is the
    // source identity; the caller owns the corresponding host decode mirror.
    at::Tensor key_source, key_valid_source, distinct_source, distinct_valid_source;
    at::Tensor row_groups, row_pairs, pair_groups, keys, key_valid, tie_rank;
    at::Tensor group_scatter, pair_scatter, pair_group_scatter, selection;
    at::Tensor group_lanes, pair_lanes, distinct_lanes, pair_totals;
    at::Tensor group_partials, pair_partials, distinct_partials, activity, distinct_counts;
    // Full-input counts proved valid by tqex_batch_state::selection_pristine.
    // Computing them once at prepare avoids a selection conversion and scatter
    // over every source row on each replay of an unfiltered window.
    at::Tensor pristine_activity, pristine_distinct_counts;
    at::Tensor top_scores, top_ids, output, host_output;
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::optional<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    ~tqex_prepared_count_window_state() {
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
using tqex_prepared_index::LexGroups;
void Error(char *out, size_t size, const char *message) {
    if (!out || !size) return;
    const auto count = std::min(size - 1, std::strlen(message));
    std::memcpy(out, message, count);
    out[count] = 0;
}
template <class F> int32_t Check(char *error, size_t size, F &&fn) {
    Error(error, size, "");
    try { fn(); return 0; }
    catch (const std::exception &e) { Error(error, size, e.what()); return 1; }
}
bool Numeric(int32_t type) { return type == TQEX_BATCH_SCALAR_INT32 || type == TQEX_BATCH_SCALAR_INT64; }
void Layout(const at::Tensor &t, int64_t n, at::ScalarType type, const at::Device &device) {
    Require(t.defined() && t.dim() == 1 && t.numel() == n && t.scalar_type() == type && t.device() == device,
            "prepared count invalid tensor layout");
}
void Batch(const tqex_prepared_count_window_state &s, const tqex_batch_state *batch) {
    Require(batch && batch->device == s.device && batch->row_count >= 0 &&
            batch->row_count <= s.spec.max_input_rows, "prepared count invalid batch");
    Layout(batch->selection, batch->row_count, at::kBool, s.device);
}
const TqexBatchColumn &Column(const tqex_batch_state &batch, int32_t slot, int32_t type) {
    Require(slot >= 0 && static_cast<size_t>(slot) < batch.columns.size(), "prepared count invalid source slot");
    const auto &c = batch.columns[slot];
    Require(c.scalar_type == type, "prepared count source type mismatch");
    Layout(c.validity, batch.row_count, at::kBool, batch.device);
    Layout(type == TQEX_BATCH_SCALAR_STRING ? c.dictionary_codes : c.values,
           batch.row_count, type == TQEX_BATCH_SCALAR_INT64 ? at::kLong : at::kInt, batch.device);
    return c;
}
tqex_dictionary_domain Domain(const TqexBatchColumn &column) {
    const auto d = TqexQueryDictionaryDomain(column);
    Require(d.id != 0 && d.semantics == TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1 &&
            d.cardinality >= 0 && d.cardinality <= TQEX_PREPARED_COUNT_WINDOW_MAX_CARDINALITY,
            "prepared count requires authoritative exact-lex dictionary domain");
    return {d.id, d.cardinality, d.semantics};
}
struct StripeLayout {
    at::Tensor scatter;
    at::Tensor lanes;
};
StripeLayout PrepareStripes(const at::Tensor &ids, int64_t groups) {
    const auto rows = ids.numel();
    if (groups == 0) {
        Require(rows == 0, "prepared count nonempty stripe input has no groups");
        return {at::empty({0}, ids.options()), at::empty({0}, ids.options())};
    }
    auto stripes = at::ones({groups}, ids.options());
    if (ids.device().is_cuda()) {
        const auto frequencies = at::bincount(ids, std::nullopt, groups);
        // Full-input skew, independent of the current selection. In particular
        // filtered-out zero updates must not serialize on one hot group.
        stripes = at::div(frequencies + 127, 128, "floor").clamp(1, 256);
    }
    auto ends = stripes.cumsum(0);
    auto bases = ends - stripes;
    const auto lane_count = ends[-1].item<int64_t>();
    // ceil(freq/128)-1 <= floor(freq/128); empty groups reserve one lane.
    Require(lane_count <= groups + rows / 128, "prepared count stripe layout exceeds bound");
    auto lanes = at::repeat_interleave(at::arange(groups, ids.options()), stripes, 0, lane_count);
    auto scatter = bases.index_select(0, ids) +
        at::arange(rows, ids.options()).remainder(stripes.index_select(0, ids));
    return {std::move(scatter), std::move(lanes)};
}
int64_t Retained(const tqex_prepared_count_window_state &s) {
    __int128 bytes = 0;
    for (const auto &t : {s.key_source, s.key_valid_source, s.distinct_source, s.distinct_valid_source}) {
        if (t.defined()) bytes += t.storage().nbytes();
    }
    for (const auto &t : {s.row_groups, s.row_pairs, s.pair_groups, s.keys, s.key_valid, s.tie_rank,
                         s.group_scatter, s.pair_scatter, s.pair_group_scatter, s.selection,
                         s.group_lanes, s.pair_lanes, s.distinct_lanes, s.pair_totals,
                         s.group_partials, s.pair_partials, s.distinct_partials, s.activity, s.distinct_counts,
                         s.pristine_activity, s.pristine_distinct_counts,
                         s.top_scores, s.top_ids, s.output, s.host_output}) {
        if (t.defined()) bytes += static_cast<__int128>(t.numel()) * t.element_size();
    }
    return CheckedBytes(bytes);
}
void Prepare(tqex_prepared_count_window_state &s, const tqex_batch_state &batch, uint64_t snapshot) {
    s.n = batch.row_count;
    Require(CheckedBytes(static_cast<__int128>(s.n) * 192 + 1048576) <= s.spec.max_workspace_bytes,
            "prepared count prepare budget exceeded");
    const auto &key = Column(batch, s.spec.key_slot, s.spec.key_scalar_type);
    s.key_source = s.spec.key_scalar_type == TQEX_BATCH_SCALAR_STRING ? key.dictionary_codes : key.values;
    s.key_valid_source = key.validity;
    s.domain.key_scalar_type = s.spec.key_scalar_type;
    if (s.spec.key_scalar_type == TQEX_BATCH_SCALAR_STRING) {
        s.domain.dictionary = Domain(key);
        Require(key.validity.logical_not().logical_or(
                    key.dictionary_codes.ge(0).logical_and(key.dictionary_codes.lt(s.domain.dictionary.cardinality))).all().item<bool>(),
                "prepared count dictionary code outside domain");
    }
    auto values = at::where(key.validity, s.key_source.to(at::kLong), at::zeros({s.n}, s.key_source.options().dtype(at::kLong)));
    auto null_order = (s.spec.nulls_first ? key.validity : key.validity.logical_not()).to(at::kLong);
    auto groups = LexGroups({null_order, values});
    s.row_groups = std::move(groups.first);
    s.g = groups.second.numel();
    s.keys = values.index_select(0, groups.second);
    s.key_valid = key.validity.index_select(0, groups.second).to(at::kLong);
    const auto longs = s.row_groups.options();
    s.tie_rank = s.g - at::arange(s.g, longs);
    s.row_pairs = at::zeros({s.n}, longs);
    s.pair_groups = at::empty({0}, longs);
    if (s.spec.distinct_slot >= 0) {
        const auto &d = Column(batch, s.spec.distinct_slot, s.spec.distinct_scalar_type);
        s.distinct_source = d.values;
        s.distinct_valid_source = d.validity;
        auto rows = d.validity.nonzero().reshape({-1});
        auto pair_keys = s.row_groups.index_select(0, rows);
        auto pairs = LexGroups({pair_keys, d.values.to(at::kLong).index_select(0, rows)});
        s.row_pairs.index_copy_(0, rows, pairs.first);
        s.pair_groups = pair_keys.index_select(0, pairs.second);
    }
    s.p = s.pair_groups.numel();
    // Bound the variable layouts before allocating histogram/prefix/index
    // tensors. No all-groups x maximum-stripe expansion is admitted.
    const auto group_bound = s.g + s.n / 128;
    const auto pair_bound = s.p ? s.p + s.n / 128 : 0;
    const auto distinct_bound = s.p ? s.g + s.p / 128 : 0;
    Require(CheckedBytes(static_cast<__int128>(s.n) * 128 +
                         static_cast<__int128>(group_bound + pair_bound + distinct_bound) * 32 +
                         1048576) <= s.spec.max_workspace_bytes,
            "prepared count replay budget exceeded");
    // Safe unique lexicographic ranking for bounded nonnegative count metrics.
    Require(static_cast<__int128>(s.n) * (s.g + 1) + s.g <= std::numeric_limits<int64_t>::max(),
            "prepared count rank bound overflow");
    auto group_layout = PrepareStripes(s.row_groups, s.g);
    s.group_scatter = std::move(group_layout.scatter);
    s.group_lanes = std::move(group_layout.lanes);
    if (s.p) {
        auto pair_layout = PrepareStripes(s.row_pairs, s.p);
        s.pair_scatter = std::move(pair_layout.scatter);
        s.pair_lanes = std::move(pair_layout.lanes);
        auto distinct_layout = PrepareStripes(s.pair_groups, s.g);
        s.pair_group_scatter = std::move(distinct_layout.scatter);
        s.distinct_lanes = std::move(distinct_layout.lanes);
    }
    s.selection = at::zeros({s.n}, longs.dtype(at::kBool));
    s.group_partials = at::zeros({s.group_lanes.numel()}, longs);
    s.pair_partials = at::zeros({s.p ? s.pair_lanes.numel() : 0}, longs);
    s.pair_totals = at::zeros({s.p}, longs);
    s.distinct_partials = at::zeros({s.p ? s.distinct_lanes.numel() : 0}, longs);
    s.activity = at::zeros({s.g}, longs);
    s.distinct_counts = at::zeros({s.g}, longs);
    s.top_count = std::min(s.g, s.spec.offset + s.spec.limit);
    s.start = std::min(s.top_count, s.spec.offset);
    s.width = s.top_count - s.start;
    s.top_scores = at::empty({s.top_count}, longs);
    s.top_ids = at::empty({s.top_count}, longs);
    s.output = at::empty({4, s.width}, longs);
    s.host_output = at::empty({4, s.width}, at::TensorOptions().dtype(at::kLong).device(at::kCPU).pinned_memory(s.device.is_cuda()));
    if (batch.selection_pristine) {
        s.pristine_activity = at::bincount(s.row_groups, std::nullopt, s.g);
        s.pristine_distinct_counts = s.p ? at::bincount(s.pair_groups, std::nullopt, s.g)
                                         : at::zeros({s.g}, longs);
    }
    s.bytes = Retained(s);
    Require(s.bytes <= s.spec.max_workspace_bytes, "prepared count retained budget exceeded");
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (s.device.is_cuda()) {
        c10::cuda::CUDAGuard guard(s.device);
        c10::cuda::getCurrentCUDAStream(s.device.index()).synchronize();
        s.stream = c10::cuda::getStreamFromPool(false, s.device.index());
    }
#endif
    s.snapshot = snapshot;
    s.prepared = true;
}
void MergeStripePartials(at::Tensor &output, const at::Tensor &partials,
                         const at::Tensor &lanes) {
    // Every group reserves at least one lane. Equal lane/group counts imply
    // exactly one lane per group and therefore an identity lane-to-group map.
    // This shape-only proof is independent of selection and needs no sync.
    if (lanes.numel() == output.numel()) {
        output.copy_(partials);
    } else {
        output.zero_();
        output.scatter_add_(0, lanes, partials);
    }
}
// Fixed tensor shapes; all member storage is prepare-owned. Capture-created
// temporaries never replace state members, so reset releases private references.
void ReplayBody(tqex_prepared_count_window_state &s, bool pristine_selection) {
    if (!s.width) return;
    if (pristine_selection && s.pristine_activity.defined()) {
        s.activity.copy_(s.pristine_activity);
        s.distinct_counts.copy_(s.pristine_distinct_counts);
    } else {
        s.group_partials.zero_();
        s.group_partials.scatter_add_(0, s.group_scatter, s.selection.to(at::kLong));
        MergeStripePartials(s.activity, s.group_partials, s.group_lanes);
        if (s.p) {
            s.pair_partials.zero_();
            s.pair_partials.scatter_add_(0, s.pair_scatter,
                s.selection.logical_and(s.distinct_valid_source).to(at::kLong));
            MergeStripePartials(s.pair_totals, s.pair_partials, s.pair_lanes);
            auto present = s.pair_totals.gt(0).to(at::kLong);
            s.distinct_partials.zero_();
            s.distinct_partials.scatter_add_(0, s.pair_group_scatter, present);
            MergeStripePartials(s.distinct_counts, s.distinct_partials, s.distinct_lanes);
        } else {
            s.distinct_counts.zero_();
        }
    }
    const auto &metric = s.spec.order_kind == TQEX_PREPARED_COUNT_ORDER_COUNT ? s.activity : s.distinct_counts;
    auto primary = s.spec.descending ? metric : s.n - metric;
    auto rank = at::where(s.activity.gt(0), primary * (s.g + 1) + s.tie_rank, at::zeros_like(primary));
    at::topk_out(s.top_scores, s.top_ids, rank, s.top_count, 0, true, true);
    auto window = s.top_ids.narrow(0, s.start, s.width);
    int64_t field = 0;
    for (const auto &values : {s.keys, s.activity, s.distinct_counts, s.key_valid}) {
        auto out = s.output.select(0, field++);
        at::index_select_out(out, values, 0, window);
    }
}
#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t PrivatePoolBytes(tqex_prepared_count_window_state &s) {
    Require(c10::cuda::CUDACachingAllocator::name() == "native", "prepared count allocator accounting unavailable");
    __int128 bytes = 0;
    const auto pool = s.graph->pool();
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    for (const auto &segment : snapshot.segments) {
        if (segment.device == s.device.index() && segment.owner_private_pool_id == pool) bytes += segment.total_size;
    }
    return CheckedBytes(bytes);
}
#endif
} // namespace

extern "C" uint32_t tqex_prepared_count_window_c_api_version(void) { return TQEX_PREPARED_COUNT_WINDOW_C_API_VERSION; }
extern "C" int32_t tqex_prepared_count_window_create(const tqex_prepared_count_window_spec *spec, int32_t device,
    tqex_prepared_count_window_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Check(error, size, [&] {
        Require(spec && out && device >= -1 && device <= std::numeric_limits<c10::DeviceIndex>::max(), "invalid create arguments");
        Require(spec->key_slot >= 0 && (Numeric(spec->key_scalar_type) || spec->key_scalar_type == TQEX_BATCH_SCALAR_STRING) &&
                spec->distinct_slot >= -1 && (spec->distinct_slot < 0 || Numeric(spec->distinct_scalar_type)) &&
                (spec->order_kind == TQEX_PREPARED_COUNT_ORDER_COUNT ||
                 (spec->order_kind == TQEX_PREPARED_COUNT_ORDER_DISTINCT && spec->distinct_slot >= 0)) &&
                (spec->descending == 0 || spec->descending == 1) && (spec->nulls_first == 0 || spec->nulls_first == 1) &&
                spec->limit >= 0 && spec->limit <= TQEX_PREPARED_COUNT_WINDOW_MAX_LIMIT &&
                spec->offset >= 0 && spec->offset <= TQEX_PREPARED_COUNT_WINDOW_MAX_OFFSET &&
                spec->max_input_rows >= 0 && spec->max_input_rows <= TQEX_PREPARED_COUNT_WINDOW_MAX_ROWS &&
                spec->max_workspace_bytes > 0, "invalid prepared count specification");
        if (at::get_num_threads() > 8) at::set_num_threads(8);
        TqexInitializeInteropThreadCapOnce();
        auto s = std::make_unique<tqex_prepared_count_window_state>();
        s->spec = *spec;
        s->device = device < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device));
        *out = s.release();
    });
}
extern "C" int32_t tqex_prepared_count_window_prepare(tqex_prepared_count_window_state *s, const tqex_batch_state *batch,
    uint64_t snapshot, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && !s->prepared && !s->key_source.defined() && snapshot, "invalid prepare transition/snapshot");
        Batch(*s, batch);
        Prepare(*s, *batch, snapshot);
    });
}
extern "C" int32_t tqex_prepared_count_window_capture(tqex_prepared_count_window_state *s, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && s->prepared && !s->attempted, "invalid capture transition");
        s->attempted = true;
        s->fallback = true;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream && s->width) {
            c10::cuda::CUDAGuard guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            ReplayBody(*s, false);
            s->stream->synchronize();
            bool capturing = false;
            try {
                s->graph = std::make_unique<at::cuda::CUDAGraph>();
                s->graph->capture_begin(); capturing = true;
                ReplayBody(*s, false);
                s->graph->capture_end(); capturing = false;
                const auto pool = PrivatePoolBytes(*s);
                const auto retained = CheckedBytes(static_cast<__int128>(Retained(*s)) + pool);
                Require(retained <= s->spec.max_workspace_bytes, "captured retained budget exceeded");
                s->pool_bytes = pool; s->bytes = retained;
                s->captured = true; s->fallback = false;
            } catch (const std::exception &) {
                if (capturing) { try { s->graph->capture_end(); } catch (...) {} }
                if (s->graph) s->graph->reset();
                s->graph.reset();
                s->pool_bytes = 0; s->bytes = Retained(*s);
            }
        }
#endif
    });
}
extern "C" int32_t tqex_prepared_count_window_replay(tqex_prepared_count_window_state *s, const tqex_batch_state *batch,
    uint64_t snapshot, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && s->prepared && snapshot && snapshot == s->snapshot, "prepared count snapshot mismatch");
        Batch(*s, batch);
        Require(batch->row_count == s->n, "prepared count source row mismatch");
        const auto &key = Column(*batch, s->spec.key_slot, s->spec.key_scalar_type);
        if (s->spec.key_scalar_type == TQEX_BATCH_SCALAR_STRING) {
            const auto d = Domain(key);
            Require(d.id == s->domain.dictionary.id && d.cardinality == s->domain.dictionary.cardinality &&
                    d.semantics == s->domain.dictionary.semantics, "prepared count dictionary domain mismatch");
        }
        Require(SameTensor(s->key_source, s->spec.key_scalar_type == TQEX_BATCH_SCALAR_STRING ? key.dictionary_codes : key.values) &&
                SameTensor(s->key_valid_source, key.validity), "prepared count key storage identity mismatch");
        if (s->spec.distinct_slot >= 0) {
            const auto &d = Column(*batch, s->spec.distinct_slot, s->spec.distinct_scalar_type);
            Require(SameTensor(s->distinct_source, d.values) && SameTensor(s->distinct_valid_source, d.validity),
                    "prepared count DISTINCT storage identity mismatch");
        }
        // Identity/layout rejection preserves the last successful result.
        // Once execution can mutate buffers, an exception must leave export
        // unavailable rather than expose a partially recomputed window.
        s->ready = false;
        s->used_graph = false;
        // A pristine selection denotes every source row. Precomputed counts
        // avoid a scatter when no captured graph is available. Once captured,
        // the graph is still faster than copying group-sized count vectors,
        // so prefer it and treat pristine like any other selection.
        const bool pristine_counts = batch->selection_pristine &&
            s->pristine_activity.defined() && !s->captured;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device);
            const auto caller = c10::cuda::getCurrentCUDAStream(s->device.index());
            at::cuda::CUDAEvent before;
            before.record(caller); before.block(*s->stream);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            if (!pristine_counts) s->selection.copy_(batch->selection);
            if (!pristine_counts && s->captured) s->graph->replay();
            else ReplayBody(*s, pristine_counts);
            at::cuda::CUDAEvent after;
            after.record(*s->stream); after.block(caller);
        } else
#endif
        {
            if (!pristine_counts) s->selection.copy_(batch->selection);
            ReplayBody(*s, pristine_counts);
        }
        s->used_graph = s->captured && !pristine_counts;
        s->ready = true;
        ++s->replays;
    });
}
extern "C" int32_t tqex_prepared_count_window_export(tqex_prepared_count_window_state *s,
    tqex_prepared_count_window_row *rows, int64_t capacity, int64_t *written, char *error, size_t size) {
    if (written) *written = 0;
    return Check(error, size, [&] {
        Require(s && s->ready && written && capacity >= s->width && (s->width == 0 || rows), "invalid count export state/buffer");
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->host_output.copy_(s->output, true);
            s->stream->synchronize();
        } else
#endif
        s->host_output.copy_(s->output);
        const auto *data = s->host_output.data_ptr<int64_t>();
        for (int64_t i = 0; i < s->width; ++i) {
            const auto count = data[s->width + i];
            if (!count) continue;
            rows[(*written)++] = {data[i], count, data[2 * s->width + i], static_cast<int32_t>(data[3 * s->width + i]), 0};
        }
    });
}
extern "C" int32_t tqex_prepared_count_window_get_domain(const tqex_prepared_count_window_state *s,
    tqex_prepared_count_window_domain *domain, char *error, size_t size) {
    return Check(error, size, [&] { Require(s && s->prepared && domain, "invalid domain state/output"); *domain = s->domain; });
}
extern "C" int32_t tqex_prepared_count_window_get_metrics(const tqex_prepared_count_window_state *s,
    tqex_prepared_count_window_metrics *metrics, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && metrics, "invalid metrics state/output");
        *metrics = {s->prepared, s->captured, s->fallback, s->used_graph, s->n, s->g, s->p, s->replays, s->bytes, s->pool_bytes};
    });
}
extern "C" void tqex_prepared_count_window_destroy(tqex_prepared_count_window_state *s) { delete s; }
