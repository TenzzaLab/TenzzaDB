// SPDX-License-Identifier: Apache-2.0
#include "tqex_grouped_topn_v2_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"
#include <ATen/ATen.h>
#if defined(TQEX_HAS_CUDA_GRAPH)
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

struct tqex_grouped_topn_v2_state {
    tqex_grouped_topn_v2_spec spec{};
    at::Device device{at::kCPU};
    uint64_t snapshot = 0;
    bool prepared = false, attempted = false, captured = false;
    bool fallback = false, used_graph = false, output_ready = false;
    int64_t n = 0, g = 0, p = 0, factor = 1, k = 0;
    int64_t replays = 0, bytes = 0, pool_bytes = 0;
    std::vector<int32_t> source_slots;
    std::vector<TqexBatchColumn> sources;
    at::Tensor row_groups, row_pairs, pair_groups, keys;
    at::Tensor scatter_groups, scatter_pairs, lanes, distinct_valid;
    at::Tensor selection, partials, pair_presence, distinct_partials;
    at::Tensor top_ids, output, host_output;
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::optional<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    ~tqex_grouped_topn_v2_state() {
        // Replay never replaces tensor members with capture-created tensors.
        if (stream) { try { stream->synchronize(); } catch (...) {} }
        if (graph) { try { graph->reset(); } catch (...) {} }
        graph.reset();
    }
#endif
};

namespace {
void Error(char *out, size_t size, const char *message) {
    if (out && size) {
        const auto count = std::min(size - 1, std::strlen(message));
        std::memcpy(out, message, count);
        out[count] = 0;
    }
}
template <class F> int32_t Checked(char *error, size_t size, F &&fn) {
    Error(error, size, "");
    try { fn(); return 0; }
    catch (const std::exception &e) { Error(error, size, e.what()); return 1; }
}
void Require(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(message);
}
int64_t Bytes(__int128 value) {
    Require(value >= 0 && value <= std::numeric_limits<int64_t>::max(),
            "grouped Top-N v2 byte count overflow");
    return static_cast<int64_t>(value);
}
bool Integral(int32_t type) {
    return type == TQEX_BATCH_SCALAR_INT32 || type == TQEX_BATCH_SCALAR_INT64;
}
void CheckRange(int32_t type, int64_t low, int64_t high, int64_t rows) {
    Require(Integral(type) && low <= high, "invalid SUM/AVG scalar range");
    if (type == TQEX_BATCH_SCALAR_INT32) {
        Require(low >= std::numeric_limits<int32_t>::min() &&
                high <= std::numeric_limits<int32_t>::max(), "INT32 range overflow");
    }
    // Bound arbitrary selected subsets and any order of intermediate partials.
    Require(static_cast<__int128>(std::min<int64_t>(0, low)) * rows >=
                std::numeric_limits<int64_t>::min() &&
            static_cast<__int128>(std::max<int64_t>(0, high)) * rows <=
                std::numeric_limits<int64_t>::max(), "unsafe INT64 SUM/AVG bound");
}
const TqexBatchColumn &Column(const tqex_batch_state &batch, int32_t slot, int32_t type) {
    Require(slot >= 0 && static_cast<size_t>(slot) < batch.columns.size(), "input slot out of range");
    const auto &column = batch.columns[slot];
    Require(Integral(type) && column.scalar_type == type &&
            column.values.defined() && column.values.dim() == 1 &&
            column.values.numel() == batch.row_count && column.values.device() == batch.device &&
            column.values.scalar_type() == (type == TQEX_BATCH_SCALAR_INT32 ? at::kInt : at::kLong) &&
            column.validity.defined() && column.validity.dim() == 1 &&
            column.validity.numel() == batch.row_count && column.validity.device() == batch.device &&
            column.validity.scalar_type() == at::kBool, "invalid numeric input layout");
    return column;
}
void Batch(const tqex_grouped_topn_v2_state &s, const tqex_batch_state *batch) {
    Require(batch && batch->row_count >= 0 && batch->row_count <= s.spec.max_input_rows &&
            batch->device == s.device && batch->selection.defined() &&
            batch->selection.dim() == 1 && batch->selection.numel() == batch->row_count &&
            batch->selection.device() == s.device && batch->selection.scalar_type() == at::kBool,
            "invalid grouped Top-N v2 batch or selection");
}
bool SameTensor(const at::Tensor &a, const at::Tensor &b) {
    return a.defined() && b.defined() &&
           a.storage().unsafeGetStorageImpl() == b.storage().unsafeGetStorageImpl() &&
           a.storage_offset() == b.storage_offset() && a.sizes() == b.sizes() &&
           a.strides() == b.strides() && a.device() == b.device() &&
           a.scalar_type() == b.scalar_type();
}
int64_t Retained(const tqex_grouped_topn_v2_state &s) {
    __int128 bytes = 0;
    for (const auto &column : s.sources) {
        bytes += column.values.storage().nbytes();
        bytes += column.validity.storage().nbytes();
    }
    for (const auto &t : {s.row_groups, s.row_pairs, s.pair_groups, s.keys,
                         s.scatter_groups, s.scatter_pairs, s.lanes, s.distinct_valid,
                         s.selection, s.partials, s.pair_presence, s.distinct_partials,
                         s.top_ids, s.output, s.host_output}) {
        if (t.defined()) bytes += static_cast<__int128>(t.numel()) * t.element_size();
    }
    return Bytes(bytes);
}
// Return original-row group IDs and original-row representatives in exact
// lexicographic order. Only prepare is allowed dynamic output allocations.
std::pair<at::Tensor, at::Tensor> Encode(const std::vector<at::Tensor> &columns) {
    const auto n = columns.front().numel();
    auto order = at::arange(n, columns.front().options().dtype(at::kLong));
    for (auto it = columns.rbegin(); it != columns.rend(); ++it) {
        order = order.index_select(0, at::argsort(it->index_select(0, order), true, -1, false));
    }
    auto boundary = at::ones({n}, order.options().dtype(at::kBool));
    if (n > 1) {
        auto differ = at::zeros({n - 1}, boundary.options());
        for (const auto &column : columns) {
            auto sorted = column.index_select(0, order);
            differ.logical_or_(sorted.slice(0, 1).ne(sorted.slice(0, 0, n - 1)));
        }
        boundary.slice(0, 1).copy_(differ);
    }
    auto sorted_ids = boundary.to(at::kLong).cumsum(0) - 1;
    auto ids = at::empty_like(order);
    ids.index_copy_(0, order, sorted_ids);
    return {ids, order.index_select(0, boundary.nonzero().reshape({-1}))};
}
void Prepare(tqex_grouped_topn_v2_state &s, const tqex_batch_state &batch, uint64_t snapshot) {
    s.n = batch.row_count;
    // Conservative tensor/sort workspace admission, separate from post-capture
    // retained allocator charge. This is not a hard allocator peak guarantee.
    Require(Bytes(static_cast<__int128>(s.n) * 256 + 1048576) <= s.spec.max_workspace_bytes,
            "prepare workspace budget exceeded");
    auto add_source = [&](int32_t slot, int32_t type, bool nonnull) -> const TqexBatchColumn & {
        const auto &column = Column(batch, slot, type);
        if (nonnull) Require(column.validity.all().item<bool>(), "nullable key/SUM/AVG unsupported");
        s.source_slots.push_back(slot);
        s.sources.push_back(column);
        return column;
    };
    std::vector<at::Tensor> key_values;
    for (int32_t i = 0; i < s.spec.key_count; ++i) {
        key_values.push_back(add_source(s.spec.key_slots[i], s.spec.key_scalar_types[i], true).values.to(at::kLong));
    }
    auto sum_values = add_source(s.spec.sum_slot, s.spec.sum_scalar_type, true).values.to(at::kLong);
    auto avg_values = add_source(s.spec.avg_slot, s.spec.avg_scalar_type, true).values.to(at::kLong);
    if (s.n) {
        Require(sum_values.ge(s.spec.sum_min).logical_and(sum_values.le(s.spec.sum_max)).all().item<bool>() &&
                avg_values.ge(s.spec.avg_min).logical_and(avg_values.le(s.spec.avg_max)).all().item<bool>(),
                "SUM/AVG actual values violate declared range");
    }
    auto encoded = Encode(key_values);
    s.row_groups = std::move(encoded.first);
    s.g = encoded.second.numel();
    const auto longs = s.row_groups.options();
    s.keys = at::zeros({2, s.g}, longs);
    for (int32_t i = 0; i < s.spec.key_count; ++i) {
        s.keys.select(0, i).copy_(key_values[i].index_select(0, encoded.second));
    }
    s.row_pairs = at::zeros({s.n}, longs);
    s.pair_groups = at::empty({0}, longs);
    s.distinct_valid = at::zeros({s.n}, longs.dtype(at::kBool));
    if (s.spec.distinct_slot >= 0) {
        const auto &distinct = add_source(s.spec.distinct_slot, s.spec.distinct_scalar_type, false);
        s.distinct_valid = distinct.validity.clone();
        auto valid_rows = distinct.validity.nonzero().reshape({-1});
        auto groups = s.row_groups.index_select(0, valid_rows);
        auto pairs = Encode({groups, distinct.values.to(at::kLong).index_select(0, valid_rows)});
        s.row_pairs.index_copy_(0, valid_rows, pairs.first);
        s.pair_groups = groups.index_select(0, pairs.second);
    }
    s.p = s.pair_groups.numel();
    if (s.device.is_cuda() && s.g > 0 && s.n / s.g >= 128) {
        s.factor = std::min<int64_t>(256, std::max<int64_t>(2, s.n / s.g / 20));
        if (s.g > (4LL << 20) / s.factor) s.factor = 1;
    }
    const auto slots = s.g * s.factor;
    Require(Bytes(static_cast<__int128>(s.n) * 128 + static_cast<__int128>(slots) * 64 +
                  static_cast<__int128>(s.p) * 32 + 1048576) <= s.spec.max_workspace_bytes,
            "replay workspace budget exceeded");
    s.scatter_groups = s.row_groups * s.factor + at::arange(s.n, longs).remainder(s.factor);
    s.scatter_pairs = s.pair_groups * s.factor + at::arange(s.p, longs).remainder(s.factor);
    s.lanes = at::stack({at::ones({s.n}, longs), sum_values, avg_values});
    s.selection = at::zeros({s.n}, longs.dtype(at::kBool));
    s.partials = at::zeros({3, slots}, longs);
    s.pair_presence = at::zeros({std::max<int64_t>(s.p, 1)}, longs);
    s.distinct_partials = at::zeros({slots}, longs);
    s.k = std::min(s.spec.limit, s.g);
    s.top_ids = at::empty({s.k}, longs);
    s.output = at::empty({7, s.k}, longs);
    s.host_output = at::empty({7, s.k}, at::TensorOptions().dtype(at::kLong).device(at::kCPU).pinned_memory(s.device.is_cuda()));
    s.bytes = Retained(s);
    Require(s.bytes <= s.spec.max_workspace_bytes, "retained workspace budget exceeded");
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
// All allocations here have input-independent shapes. Members refer only to
// prepare-owned storage; graph-created temporary tensors never escape this body.
void ReplayBody(tqex_grouped_topn_v2_state &s) {
    if (!s.g) return;
    s.partials.zero_();
    s.partials.scatter_add_(1, s.scatter_groups.unsqueeze(0).expand({3, s.n}),
                            s.lanes * s.selection.unsqueeze(0));
    auto totals = s.partials.view({3, s.g, s.factor}).sum(2);
    // Stable COUNT DESC preserves the exact key-lex group ordinal for ties.
    s.top_ids.copy_(at::argsort(totals.select(0, 0), true, -1, true).narrow(0, 0, s.k));
    for (int64_t key = 0; key < 2; ++key) {
        auto out = s.output.select(0, key);
        at::index_select_out(out, s.keys.select(0, key), 0, s.top_ids);
    }
    for (int64_t lane = 0; lane < 3; ++lane) {
        auto out = s.output.select(0, lane + 2);
        at::index_select_out(out, totals.select(0, lane), 0, s.top_ids);
    }
    s.output.select(0, 5).copy_(s.output.select(0, 2));
    s.output.select(0, 6).zero_();
    if (s.spec.distinct_slot >= 0 && s.p) {
        s.pair_presence.zero_();
        s.pair_presence.scatter_add_(0, s.row_pairs, s.selection.logical_and(s.distinct_valid).to(at::kLong));
        s.distinct_partials.zero_();
        s.distinct_partials.scatter_add_(0, s.scatter_pairs, s.pair_presence.gt(0).to(at::kLong));
        auto counts = s.distinct_partials.view({s.g, s.factor}).sum(1);
        auto out = s.output.select(0, 6);
        at::index_select_out(out, counts, 0, s.top_ids);
    }
}
#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t PoolBytes(tqex_grouped_topn_v2_state &s) {
    Require(c10::cuda::CUDACachingAllocator::name() == "native", "allocator accounting unavailable");
    __int128 bytes = 0;
    const auto pool = s.graph->pool();
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    for (const auto &segment : snapshot.segments) {
        if (segment.device == s.device.index() && segment.owner_private_pool_id == pool) bytes += segment.total_size;
    }
    return Bytes(bytes);
}
#endif
} // namespace

extern "C" uint32_t tqex_grouped_topn_v2_c_api_version(void) { return TQEX_GROUPED_TOPN_V2_C_API_VERSION; }
extern "C" int32_t tqex_grouped_topn_v2_create(const tqex_grouped_topn_v2_spec *spec, int32_t device,
    tqex_grouped_topn_v2_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Checked(error, size, [&] {
        Require(spec && out && device >= -1, "invalid create arguments");
        Require(spec->key_count >= 1 && spec->key_count <= 2 && spec->sum_slot >= 0 && spec->avg_slot >= 0 &&
                spec->distinct_slot >= -1 && spec->max_input_rows >= 0 &&
                spec->max_input_rows <= TQEX_GROUPED_TOPN_V2_MAX_ROWS && spec->limit > 0 &&
                spec->limit <= TQEX_GROUPED_TOPN_V2_MAX_LIMIT && spec->max_workspace_bytes > 0,
                "invalid grouped Top-N v2 specification");
        for (int i = 0; i < spec->key_count; ++i) Require(spec->key_slots[i] >= 0 && Integral(spec->key_scalar_types[i]), "invalid key spec");
        if (spec->distinct_slot >= 0) Require(Integral(spec->distinct_scalar_type), "invalid DISTINCT type");
        CheckRange(spec->sum_scalar_type, spec->sum_min, spec->sum_max, spec->max_input_rows);
        CheckRange(spec->avg_scalar_type, spec->avg_min, spec->avg_max, spec->max_input_rows);
        if (at::get_num_threads() > 8) at::set_num_threads(8);
        TqexInitializeInteropThreadCapOnce();
        auto state = std::make_unique<tqex_grouped_topn_v2_state>();
        state->spec = *spec;
        state->device = device < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, device);
        *out = state.release();
    });
}
extern "C" int32_t tqex_grouped_topn_v2_prepare(tqex_grouped_topn_v2_state *s, const tqex_batch_state *batch,
    uint64_t snapshot, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && !s->prepared && snapshot, "invalid prepare state or snapshot");
        Batch(*s, batch);
        // A failed attempt is terminal: destroy the handle. Partial preparation
        // may own allocations, but cannot be captured or replayed.
        Require(s->sources.empty(), "failed prepare state must be destroyed");
        Prepare(*s, *batch, snapshot);
    });
}
extern "C" int32_t tqex_grouped_topn_v2_capture(tqex_grouped_topn_v2_state *s, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && s->prepared && !s->attempted, "invalid capture transition");
        s->attempted = true;
        s->fallback = true;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream && s->g) {
            c10::cuda::CUDAGuard device_guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            ReplayBody(*s);
            s->stream->synchronize();
            bool capturing = false;
            try {
                s->graph = std::make_unique<at::cuda::CUDAGraph>();
                s->graph->capture_begin();
                capturing = true;
                ReplayBody(*s);
                s->graph->capture_end();
                capturing = false;
                const auto private_bytes = PoolBytes(*s);
                const auto retained = Bytes(static_cast<__int128>(Retained(*s)) + private_bytes);
                Require(retained <= s->spec.max_workspace_bytes, "captured retained budget exceeded");
                s->pool_bytes = private_bytes;
                s->bytes = retained;
                s->captured = true;
                s->fallback = false;
            } catch (const std::exception &) {
                if (capturing) { try { s->graph->capture_end(); } catch (...) {} }
                if (s->graph) s->graph->reset();
                s->graph.reset();
                s->pool_bytes = 0;
                s->bytes = Retained(*s);
            }
        }
#endif
    });
}
extern "C" int32_t tqex_grouped_topn_v2_replay(tqex_grouped_topn_v2_state *s, const tqex_batch_state *batch,
    uint64_t snapshot, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && s->prepared && snapshot && snapshot == s->snapshot, "snapshot identity mismatch");
        Batch(*s, batch);
        Require(batch->row_count == s->n, "source row count mismatch");
        for (size_t i = 0; i < s->sources.size(); ++i) {
            const auto &column = Column(*batch, s->source_slots[i], s->sources[i].scalar_type);
            Require(SameTensor(column.values, s->sources[i].values) &&
                    SameTensor(column.validity, s->sources[i].validity), "source storage identity mismatch");
        }
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard device_guard(s->device);
            const auto caller_stream = c10::cuda::getCurrentCUDAStream(s->device.index());
            at::cuda::CUDAEvent ready;
            ready.record(caller_stream);
            ready.block(*s->stream);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->selection.copy_(batch->selection);
            if (s->captured) s->graph->replay(); else ReplayBody(*s);
            // Subsequent caller-stream mutations/destruction of the borrowed
            // batch must wait for this replay's selection copy and kernels.
            at::cuda::CUDAEvent finished;
            finished.record(*s->stream);
            finished.block(caller_stream);
        } else
#endif
        {
            s->selection.copy_(batch->selection);
            ReplayBody(*s);
        }
        s->used_graph = s->captured;
        ++s->replays;
        s->output_ready = true;
    });
}
extern "C" int32_t tqex_grouped_topn_v2_export(tqex_grouped_topn_v2_state *s, tqex_grouped_topn_v2_row *rows,
    int64_t capacity, int64_t *written, char *error, size_t size) {
    if (written) *written = 0;
    return Checked(error, size, [&] {
        Require(s && s->output_ready && written && capacity >= s->k && (s->k == 0 || rows), "invalid export buffer/state");
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard device_guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->host_output.copy_(s->output, false);
            s->stream->synchronize();
        } else
#endif
        s->host_output.copy_(s->output);
        const auto *data = s->host_output.data_ptr<int64_t>();
        for (int64_t i = 0; i < s->k; ++i) {
            const auto count = data[2 * s->k + i];
            if (!count) continue;
            auto &row = rows[(*written)++];
            row.keys[0] = data[i]; row.keys[1] = data[s->k + i];
            row.count = count; row.sum = data[3 * s->k + i];
            row.avg_sum = data[4 * s->k + i]; row.avg_count = count;
            row.distinct_count = data[6 * s->k + i];
            row.avg_value = static_cast<double>(static_cast<long double>(row.avg_sum) / count);
        }
    });
}
extern "C" int32_t tqex_grouped_topn_v2_get_metrics(const tqex_grouped_topn_v2_state *s,
    tqex_grouped_topn_v2_metrics *m, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && m, "invalid metrics arguments");
        *m = {s->prepared, s->captured, s->fallback, s->used_graph, s->n, s->g, s->p,
              s->replays, s->bytes, s->pool_bytes};
    });
}
extern "C" void tqex_grouped_topn_v2_destroy(tqex_grouped_topn_v2_state *s) { delete s; }
