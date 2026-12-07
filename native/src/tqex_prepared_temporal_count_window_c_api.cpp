// SPDX-License-Identifier: Apache-2.0
#include "tqex_prepared_temporal_count_window_c_api.h"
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

static_assert(sizeof(tqex_prepared_temporal_count_window_row) == 24,
              "prepared temporal row ABI must be 24 bytes");

struct tqex_prepared_temporal_count_window_state {
    tqex_prepared_temporal_count_window_spec spec {};
    at::Device device {at::kCPU};
    uint64_t snapshot = 0;
    bool prepare_attempted = false, prepared = false, capture_attempted = false;
    bool captured = false, fallback = false, ready = false, used_graph = false;
    int64_t n = 0, finite_buckets = 0, buckets = 0, factor = 1;
    int64_t top_count = 0, start = 0, width = 0, replays = 0, bytes = 0, pool_bytes = 0;
    at::Tensor source, validity;
    at::Tensor row_scatter, selection, partials, counts, bucket_values, bucket_validity;
    at::Tensor priority, top_scores, top_ids, output, host_output;
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::optional<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    ~tqex_prepared_temporal_count_window_state() {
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
constexpr int64_t Minute = 60000000;
constexpr int64_t Day = 86400000000;
constexpr int64_t Infinity = std::numeric_limits<int64_t>::max();

struct AdmissionMiss : std::runtime_error {
    using std::runtime_error::runtime_error;
};
void Admit(bool condition, const char *reason) {
    if (!condition) throw AdmissionMiss(reason);
}
void Error(char *out, size_t size, const char *message) {
    if (!out || !size) return;
    const auto count = std::min(size - 1, std::strlen(message));
    std::memcpy(out, message, count);
    out[count] = 0;
}
template <class F> int32_t Checked(char *error, size_t size, F &&fn) {
    Error(error, size, "");
    try { fn(); return 0; }
    catch (const AdmissionMiss &e) { Error(error, size, e.what()); return TQEX_PREPARED_TEMPORAL_COUNT_ADMISSION_MISS; }
    catch (const std::exception &e) { Error(error, size, e.what()); return 1; }
    catch (...) { Error(error, size, "TEMPORAL_UNKNOWN_ERROR"); return 1; }
}
__int128 Floor(__int128 value, int64_t divisor) {
    auto quotient = value / divisor;
    if (value % divisor < 0) --quotient;
    return quotient;
}
void Layout(const at::Tensor &tensor, int64_t n, at::ScalarType type, const at::Device &device) {
    Require(tensor.defined() && tensor.layout() == at::kStrided && tensor.dim() == 1 &&
        tensor.numel() == n && tensor.scalar_type() == type && tensor.device() == device &&
        tensor.is_contiguous(), "TEMPORAL_INVALID_LAYOUT");
}
const TqexBatchColumn &Source(const tqex_prepared_temporal_count_window_state &s,
                              const tqex_batch_state *batch) {
    Require(batch && batch->row_count >= 0 && batch->device == s.device,
            "TEMPORAL_INVALID_BATCH");
    Layout(batch->selection, batch->row_count, at::kBool, s.device);
    Require(s.spec.timestamp_slot >= 0 &&
        static_cast<size_t>(s.spec.timestamp_slot) < batch->columns.size(), "TEMPORAL_INVALID_SLOT");
    const auto &column = batch->columns[s.spec.timestamp_slot];
    Require(column.scalar_type == TQEX_BATCH_SCALAR_INT64, "TEMPORAL_TIMESTAMP_TYPE_REQUIRED");
    Layout(column.values, batch->row_count, at::kLong, s.device);
    Layout(column.validity, batch->row_count, at::kBool, s.device);
    return column;
}
int64_t Retained(const tqex_prepared_temporal_count_window_state &s) {
    __int128 bytes = 0;
    for (const auto &tensor : {s.source, s.validity, s.row_scatter, s.selection,
             s.partials, s.counts, s.bucket_values, s.bucket_validity,
             s.priority, s.top_scores, s.top_ids, s.output, s.host_output}) {
        if (tensor.defined()) bytes += tensor.storage().nbytes();
    }
    return CheckedBytes(bytes);
}
void Prepare(tqex_prepared_temporal_count_window_state &s,
             const tqex_batch_state &batch, const TqexBatchColumn &column, uint64_t snapshot) {
    s.n = batch.row_count;
    Admit(s.n <= s.spec.max_input_rows, "TEMPORAL_ROW_LIMIT");
    s.source = column.values;
    s.validity = column.validity;
    const auto source_bytes = CheckedBytes(static_cast<__int128>(s.source.storage().nbytes()) +
                                           s.validity.storage().nbytes());
    // Admission estimates logical ATen tensor/workspace, not allocator peak.
    Admit(CheckedBytes(static_cast<__int128>(source_bytes) + s.n * 128 + 1048576) <=
          s.spec.max_workspace_bytes, "TEMPORAL_PREPARE_BUDGET");
    auto finite = s.validity.logical_and(s.source.ne(Infinity)).logical_and(s.source.ne(-Infinity));
    auto finite_values = s.source.masked_select(finite);
    int64_t first_minute = 0;
    if (finite_values.numel()) {
        const auto extrema = at::aminmax(finite_values);
        const auto minimum = std::get<0>(extrema).item<int64_t>();
        const auto maximum = std::get<1>(extrema).item<int64_t>();
        const auto first = Floor(static_cast<__int128>(minimum), Minute);
        const auto last = Floor(static_cast<__int128>(maximum), Minute);
        // DuckDB 1.3 DateTrunc::MinuteOperator reconstructs the result through
        // checked day*MICROS_PER_DAY + time. The lowest partial INT64 day is
        // therefore rejected even if the individual minute would fit INT64.
        const auto day_base = Floor(static_cast<__int128>(minimum), Day) * Day;
        Admit(day_base >= std::numeric_limits<int64_t>::min() &&
              first * Minute >= std::numeric_limits<int64_t>::min() &&
              last * Minute <= Infinity, "TEMPORAL_UNSAFE_FINITE_DOMAIN");
        const auto extent = last - first + 1;
        Admit(extent > 0 && extent <= s.spec.max_finite_buckets,
              "TEMPORAL_DOMAIN_TOO_WIDE");
        first_minute = static_cast<int64_t>(first);
        s.finite_buckets = static_cast<int64_t>(extent);
    }
    s.buckets = s.finite_buckets + 3;
    if (s.device.is_cuda() && s.n / s.buckets >= 128) {
        s.factor = std::min<int64_t>(256, std::max<int64_t>(2, s.n / s.buckets / 20));
        if (s.buckets > (4LL << 20) / s.factor) s.factor = 1;
    }
    // At most N distinct active groups can exist, even in a sparse domain.
    s.top_count = std::min({s.n, s.buckets, s.spec.offset + s.spec.limit});
    s.start = std::min(s.top_count, s.spec.offset);
    s.width = s.top_count - s.start;
    const auto histogram_slots = s.buckets * s.factor;
    Admit(CheckedBytes(static_cast<__int128>(source_bytes) + s.n * 128 +
            static_cast<__int128>(histogram_slots) * 24 + s.buckets * 64 +
            s.top_count * 128 + 1048576) <= s.spec.max_workspace_bytes,
          "TEMPORAL_REPLAY_BUDGET");
    const auto longs = s.source.options().dtype(at::kLong);
    auto safe_micros = at::where(finite, s.source, at::zeros_like(s.source));
    // Subtract bounded minute quotients, never microseconds or INT64 extrema.
    auto finite_indices = at::div(safe_micros, Minute, "floor") - first_minute;
    auto indices = at::where(s.validity,
        at::where(s.source.eq(-Infinity), at::full_like(finite_indices, s.finite_buckets),
            at::where(s.source.eq(Infinity), at::full_like(finite_indices, s.finite_buckets + 1),
                      finite_indices)),
        at::full_like(finite_indices, s.finite_buckets + 2));
    s.row_scatter = indices * s.factor + at::arange(s.n, longs).remainder(s.factor);
    s.selection = at::zeros({s.n}, longs.dtype(at::kBool));
    s.partials = at::zeros({histogram_slots}, longs);
    s.counts = at::zeros({s.buckets}, longs);
    // Checked endpoints above prove every generated finite minute fits INT64.
    auto finite_payload = (at::arange(s.finite_buckets, longs) + first_minute) * Minute;
    s.bucket_values = at::cat({finite_payload,
        at::full({1}, -Infinity, longs), at::full({1}, Infinity, longs), at::zeros({1}, longs)});
    s.bucket_validity = at::cat({at::ones({s.buckets - 1}, longs), at::zeros({1}, longs)});
    auto ordered = at::cat({at::full({1}, s.finite_buckets, longs),
        at::arange(s.finite_buckets, longs), at::full({1}, s.finite_buckets + 1, longs)});
    if (s.spec.descending) ordered = ordered.flip({0});
    auto null_id = at::full({1}, s.finite_buckets + 2, longs);
    ordered = s.spec.nulls_first ? at::cat({null_id, ordered}) : at::cat({ordered, null_id});
    s.priority = at::empty({s.buckets}, longs);
    s.priority.index_copy_(0, ordered, s.buckets - at::arange(s.buckets, longs));
    s.top_scores = at::empty({s.top_count}, longs);
    s.top_ids = at::empty({s.top_count}, longs);
    s.output = at::empty({3, s.width}, longs);
    s.host_output = at::empty({3, s.width}, at::TensorOptions().dtype(at::kLong)
        .device(at::kCPU).pinned_memory(s.device.is_cuda()));
    s.bytes = Retained(s);
    Admit(s.bytes <= s.spec.max_workspace_bytes, "TEMPORAL_RETAINED_BUDGET");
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
void ReplayBody(tqex_prepared_temporal_count_window_state &s) {
    if (!s.width) return;
    s.partials.zero_();
    s.partials.scatter_add_(0, s.row_scatter, s.selection.to(at::kLong));
    s.counts.copy_(s.partials.view({s.buckets, s.factor}).sum(1));
    auto score = at::where(s.counts.gt(0), s.priority, at::zeros_like(s.priority));
    at::topk_out(s.top_scores, s.top_ids, score, s.top_count, 0, true, true);
    auto selected = s.top_ids.narrow(0, s.start, s.width);
    int64_t field = 0;
    for (const auto &values : {s.bucket_values, s.counts, s.bucket_validity}) {
        auto destination = s.output.select(0, field++);
        at::index_select_out(destination, values, 0, selected);
    }
}
#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t PoolBytes(tqex_prepared_temporal_count_window_state &s) {
    Require(c10::cuda::CUDACachingAllocator::name() == "native", "TEMPORAL_POOL_ACCOUNTING_UNAVAILABLE");
    __int128 bytes = 0;
    const auto pool = s.graph->pool();
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    for (const auto &segment : snapshot.segments) {
        if (segment.device == s.device.index() && segment.owner_private_pool_id == pool)
            bytes += segment.total_size;
    }
    return CheckedBytes(bytes);
}
#endif
} // namespace

extern "C" uint32_t tqex_prepared_temporal_count_window_c_api_version(void) {
    return TQEX_PREPARED_TEMPORAL_COUNT_WINDOW_C_API_VERSION;
}
extern "C" int32_t tqex_prepared_temporal_count_window_create(
    const tqex_prepared_temporal_count_window_spec *spec, int32_t device,
    tqex_prepared_temporal_count_window_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Checked(error, size, [&] {
        Require(spec && out && device >= -1 && device <= std::numeric_limits<c10::DeviceIndex>::max(),
                "TEMPORAL_INVALID_CREATE_ARGUMENT");
        Require(spec->timestamp_slot >= 0 && spec->reserved == 0 &&
            (spec->descending == 0 || spec->descending == 1) &&
            (spec->nulls_first == 0 || spec->nulls_first == 1) &&
            spec->limit >= 0 && spec->limit <= TQEX_PREPARED_TEMPORAL_COUNT_MAX_LIMIT &&
            spec->offset >= 0 && spec->offset <= TQEX_PREPARED_TEMPORAL_COUNT_MAX_OFFSET &&
            spec->max_input_rows >= 0 && spec->max_input_rows <= TQEX_PREPARED_TEMPORAL_COUNT_MAX_ROWS &&
            spec->max_finite_buckets >= 0 && spec->max_finite_buckets <= TQEX_PREPARED_TEMPORAL_COUNT_MAX_FINITE_BUCKETS &&
            spec->max_workspace_bytes > 0, "TEMPORAL_INVALID_SPEC");
        if (at::get_num_threads() > 8) at::set_num_threads(8);
        TqexInitializeInteropThreadCapOnce();
        auto created = std::make_unique<tqex_prepared_temporal_count_window_state>();
        created->spec = *spec;
        created->device = device < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device));
        *out = created.release();
    });
}
extern "C" int32_t tqex_prepared_temporal_count_window_prepare(
    tqex_prepared_temporal_count_window_state *s, const tqex_batch_state *batch,
    uint64_t snapshot, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && !s->prepare_attempted && snapshot, "TEMPORAL_INVALID_PREPARE_TRANSITION");
        s->prepare_attempted = true;
        const auto &column = Source(*s, batch);
        Prepare(*s, *batch, column, snapshot);
    });
}
extern "C" int32_t tqex_prepared_temporal_count_window_capture(
    tqex_prepared_temporal_count_window_state *s, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && s->prepared && !s->capture_attempted, "TEMPORAL_INVALID_CAPTURE_TRANSITION");
        s->capture_attempted = true;
        s->fallback = true;
        s->ready = false;
        s->used_graph = false;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream && s->n && s->width) {
            c10::cuda::CUDAGuard guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            bool capturing = false;
            try {
                ReplayBody(*s);
                s->stream->synchronize();
                s->graph = std::make_unique<at::cuda::CUDAGraph>();
                s->graph->capture_begin(); capturing = true;
                ReplayBody(*s);
                s->graph->capture_end(); capturing = false;
                const auto pool = PoolBytes(*s);
                const auto retained = CheckedBytes(static_cast<__int128>(Retained(*s)) + pool);
                Require(retained <= s->spec.max_workspace_bytes, "TEMPORAL_CAPTURE_BUDGET");
                s->pool_bytes = pool;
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
extern "C" int32_t tqex_prepared_temporal_count_window_replay(
    tqex_prepared_temporal_count_window_state *s, const tqex_batch_state *batch,
    uint64_t snapshot, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && s->prepared && snapshot && snapshot == s->snapshot, "TEMPORAL_SNAPSHOT_MISMATCH");
        const auto &column = Source(*s, batch);
        Require(batch->row_count == s->n && SameTensor(s->source, column.values) &&
                SameTensor(s->validity, column.validity), "TEMPORAL_SOURCE_IDENTITY_MISMATCH");
        s->ready = false;
        s->used_graph = false;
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
        {
            s->selection.copy_(batch->selection);
            ReplayBody(*s);
        }
        s->used_graph = s->captured;
        s->ready = true;
        ++s->replays;
    });
}
extern "C" int32_t tqex_prepared_temporal_count_window_export(
    tqex_prepared_temporal_count_window_state *s,
    tqex_prepared_temporal_count_window_row *rows, int64_t capacity,
    int64_t *written, char *error, size_t size) {
    if (written) *written = 0;
    return Checked(error, size, [&] {
        Require(s && s->ready && written && capacity >= s->width && (s->width == 0 || rows),
                "TEMPORAL_INVALID_EXPORT_ARGUMENT");
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->host_output.copy_(s->output, true);
            s->stream->synchronize();
        } else
#endif
        s->host_output.copy_(s->output);
        const auto *data = s->host_output.const_data_ptr<int64_t>();
        for (int64_t i = 0; i < s->width; ++i) {
            const auto count = data[s->width + i];
            if (!count) continue;
            rows[(*written)++] = {data[i], count, static_cast<int32_t>(data[2 * s->width + i]), 0};
        }
    });
}
extern "C" int32_t tqex_prepared_temporal_count_window_get_metrics(
    const tqex_prepared_temporal_count_window_state *s,
    tqex_prepared_temporal_count_window_metrics *metrics, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && metrics, "TEMPORAL_INVALID_METRICS_ARGUMENT");
        *metrics = {s->prepared, s->captured, s->fallback, s->used_graph, s->n,
                    s->finite_buckets, s->replays, s->bytes, s->pool_bytes};
    });
}
extern "C" void tqex_prepared_temporal_count_window_destroy(
    tqex_prepared_temporal_count_window_state *s) { delete s; }
