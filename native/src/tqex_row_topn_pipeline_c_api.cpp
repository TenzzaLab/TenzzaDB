// SPDX-License-Identifier: Apache-2.0
#include "tqex_row_topn_pipeline_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_numeric_order_rank_internal.hpp"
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
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

struct RowTopNSource {
    int32_t slot = -1, type = 0;
    at::Tensor values, validity;
    tqex_dictionary_domain domain {};
};
struct tqex_row_topn_pipeline_state {
    tqex_row_topn_pipeline_spec spec {};
    at::Device device {at::kCPU};
    bool prepare_attempted = false, prepared = false, capture_attempted = false;
    bool captured = false, fallback = false, ready = false, used_graph = false;
    uint64_t snapshot = 0;
    int64_t n = 0, k = 0, replays = 0, estimate = 0, base_bytes = 0, pool_bytes = 0;
    std::vector<RowTopNSource> sources;
    std::array<at::Tensor, 2> rank_aliases;
    at::Tensor scores, selection, masked, sentinel, top_values, top_indices;
    at::Tensor output, host_output;
    // Prepared prefix strategy, frozen at prepare; no public ABI change.
    bool prefix_enabled = false, prefix_pending = false, prefix_trace = false;
    bool prefix_replay_disabled = false;
    int64_t prefix_rows_count = 0;
    at::Tensor prefix_rows, prefix_scores, prefix_selection, prefix_masked;
    size_t payload_source = 0;
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::optional<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    std::unique_ptr<at::cuda::CUDAGraph> prefix_graph;
    ~tqex_row_topn_pipeline_state() {
        if (stream) { try { stream->synchronize(); } catch (...) {} }
        if (graph) { try { graph->reset(); } catch (...) {} }
        if (prefix_graph) { try { prefix_graph->reset(); } catch (...) {} }
        prefix_graph.reset();
        graph.reset();
    }
#endif
};

namespace {
constexpr int64_t Sentinel = std::numeric_limits<int64_t>::max();
void Require(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(message);
}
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
    catch (...) { Error(error, size, "unknown row Top-N pipeline error"); return 1; }
}
int64_t Bytes(__int128 value) {
    Require(value >= 0 && value <= Sentinel, "row Top-N byte count overflow");
    return static_cast<int64_t>(value);
}
bool Supported(int32_t type) {
    return type == TQEX_BATCH_SCALAR_INT32 || type == TQEX_BATCH_SCALAR_INT64 ||
           type == TQEX_BATCH_SCALAR_STRING;
}
bool SameDomain(const tqex_dictionary_domain &a, const tqex_dictionary_domain &b) {
    return a.id == b.id && a.cardinality == b.cardinality && a.semantics == b.semantics;
}
bool SameTensor(const at::Tensor &a, const at::Tensor &b) {
    return a.defined() && b.defined() &&
        a.storage().unsafeGetStorageImpl() == b.storage().unsafeGetStorageImpl() &&
        a.storage_offset() == b.storage_offset() && a.sizes() == b.sizes() &&
        a.strides() == b.strides() && a.device() == b.device() &&
        a.scalar_type() == b.scalar_type();
}
void Batch(const tqex_row_topn_pipeline_state &s, const tqex_batch_state *batch) {
    Require(batch && batch->row_count >= 0 && batch->row_count <= s.spec.max_input_rows &&
        batch->device == s.device && batch->selection.defined() &&
        batch->selection.dim() == 1 && batch->selection.numel() == batch->row_count &&
        batch->selection.scalar_type() == at::kBool && batch->selection.device() == s.device,
        "invalid row Top-N batch or selection");
}
RowTopNSource Source(const tqex_batch_state &batch, int32_t slot, int32_t type) {
    Require(slot >= 0 && static_cast<size_t>(slot) < batch.columns.size(), "source slot out of range");
    const auto &column = batch.columns[slot];
    Require(Supported(type) && column.scalar_type == type, "source scalar type mismatch");
    RowTopNSource result;
    result.slot = slot;
    result.type = type;
    result.values = type == TQEX_BATCH_SCALAR_STRING ? column.dictionary_codes : column.values;
    result.validity = column.validity;
    Require(result.values.defined() && result.values.dim() == 1 &&
        result.values.numel() == batch.row_count && result.values.device() == batch.device &&
        result.values.scalar_type() == (type == TQEX_BATCH_SCALAR_INT64 ? at::kLong : at::kInt) &&
        result.validity.defined() && result.validity.dim() == 1 &&
        result.validity.numel() == batch.row_count && result.validity.device() == batch.device &&
        result.validity.scalar_type() == at::kBool, "invalid source tensor layout");
    if (type == TQEX_BATCH_SCALAR_STRING) {
        const auto &domain = column.dictionary_domain;
        Require(domain.id && domain.cardinality >= 0 &&
            domain.cardinality <= std::numeric_limits<int32_t>::max() &&
            domain.semantics == TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1,
            "authoritative dictionary domain required");
        result.domain = {domain.id, domain.cardinality, domain.semantics};
    }
    return result;
}
void ValidateCodes(const RowTopNSource &source) {
    if (source.type != TQEX_BATCH_SCALAR_STRING) return;
    auto invalid = source.validity.logical_and(source.values.lt(0).logical_or(
        source.values.ge(source.domain.cardinality)));
    invalid.logical_or_(source.validity.logical_not().logical_and(source.values.ne(0)));
    Require(!invalid.any().item<bool>(), "dictionary code outside its domain");
}
int64_t SourceBytes(const tqex_row_topn_pipeline_state &s) {
    __int128 bytes = 0;
    for (const auto &source : s.sources) {
        bytes += source.values.storage().nbytes();
        bytes += source.validity.storage().nbytes();
    }
    for (const auto &rank : s.rank_aliases) {
        if (rank.defined()) bytes += rank.storage().nbytes();
    }
    return Bytes(bytes);
}
int64_t Retained(const tqex_row_topn_pipeline_state &s) {
    __int128 bytes = SourceBytes(s);
    for (const auto &tensor : {s.scores, s.selection, s.masked, s.sentinel,
                              s.top_values, s.top_indices, s.output, s.host_output,
                              s.prefix_rows, s.prefix_scores, s.prefix_selection, s.prefix_masked}) {
        if (tensor.defined()) bytes += tensor.storage().nbytes();
    }
    return Bytes(bytes);
}
void DropPrefix(tqex_row_topn_pipeline_state &s) {
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (s.prefix_graph) s.prefix_graph->reset();
    s.prefix_graph.reset();
#endif
    s.prefix_rows = at::Tensor(); s.prefix_scores = at::Tensor();
    s.prefix_selection = at::Tensor(); s.prefix_masked = at::Tensor();
    s.prefix_enabled = false; s.prefix_pending = false; s.prefix_rows_count = 0;
}
void TryPreparePrefix(tqex_row_topn_pipeline_state &s) {
    const auto *setting = std::getenv("TQEX_ROW_TOPN_PREFIX");
    const auto *trace = std::getenv("TQEX_ROW_TOPN_PREFIX_TRACE");
    s.prefix_trace = trace && std::strcmp(trace, "1") == 0;
    // CUDA is qualified by same-library isolated A/B. CPU defaults to the full
    // program; explicit "1" still permits diagnostics. Unknown values fail off.
    const bool enabled = setting ? std::strcmp(setting, "1") == 0 : s.device.is_cuda();
    // LIMIT 0 and T=N require no prefix attempt.
    const auto take = std::max<int64_t>(4096, s.k);
    if (!enabled || s.spec.limit == 0 || !s.k || take >= s.n) return;
    const auto estimate_wide = static_cast<__int128>(s.base_bytes) +
        static_cast<__int128>(s.n) * 48 + static_cast<__int128>(take) * 25 + 1048576;
    const auto retained_wide = static_cast<__int128>(s.base_bytes) + static_cast<__int128>(take) * 25;
    if (estimate_wide > s.spec.max_prepare_estimated_bytes || retained_wide > s.spec.max_retained_bytes) return;
    const auto estimate = static_cast<int64_t>(estimate_wide);
    try {
        // Clone only the bounded prefix: do not pin the N-row sorting output.
        s.prefix_rows = at::argsort(s.scores).narrow(0, 0, take).clone();
        s.prefix_scores = at::arange(take, s.scores.options());
        s.prefix_selection = at::empty({take}, s.selection.options());
        s.prefix_masked = at::empty({take}, s.scores.options());
        Require(Retained(s) <= s.spec.max_retained_bytes, "prefix retained budget exceeded");
        s.prefix_rows_count = take; s.prefix_enabled = true;
        s.base_bytes = Retained(s);
        s.estimate = std::max(s.estimate, estimate);
    } catch (const std::exception &) {
        DropPrefix(s);
    }
}
void Prepare(tqex_row_topn_pipeline_state &s, const tqex_batch_state &batch,
             const tqex_numeric_order_rank *const *ranks, uint64_t snapshot) {
    s.n = batch.row_count;
    s.k = std::min(s.n, s.spec.limit + s.spec.offset);
    auto add = [&](int32_t slot, int32_t type) {
        for (size_t i = 0; i < s.sources.size(); ++i) {
            if (s.sources[i].slot == slot) {
                Require(s.sources[i].type == type, "conflicting source scalar types");
                return i;
            }
        }
        s.sources.push_back(Source(batch, slot, type));
        return s.sources.size() - 1;
    };
    std::array<size_t, 2> key_sources {};
    std::array<int64_t, 2> cardinalities {};
    for (int32_t i = 0; i < s.spec.key_count; ++i) {
        const auto &key = s.spec.keys[i];
        key_sources[i] = add(key.slot, key.scalar_type);
        if (key.scalar_type == TQEX_BATCH_SCALAR_STRING) {
            Require(!ranks[i], "STRING key must not supply a numeric rank");
            cardinalities[i] = s.sources[key_sources[i]].domain.cardinality;
        } else {
            Require(ranks[i], "numeric key requires an exact order rank");
            // Copy the tensor handle to own its storage. Never retain the
            // borrowed numeric-rank handle beyond this prepare call.
            s.rank_aliases[i] = TqexNumericOrderRankTensor(
                ranks[i], &batch, key.slot, cardinalities[i]);
        }
    }
    s.payload_source = add(s.spec.payload_slot, s.spec.payload_scalar_type);
    s.estimate = Bytes(static_cast<__int128>(SourceBytes(s)) +
        static_cast<__int128>(s.n) * (96 + 48 * s.spec.key_count) +
        static_cast<__int128>(s.k) * 128 + 1048576);
    Require(s.estimate <= s.spec.max_prepare_estimated_bytes, "prepare estimate budget exceeded");
    int64_t product = 1;
    for (int32_t i = 0; i < s.spec.key_count; ++i) {
        Require(cardinalities[i] >= 0 && cardinalities[i] < Sentinel,
                "invalid rank cardinality");
        const auto radix = cardinalities[i] + 1;
        Require(product <= Sentinel / radix, "exact tuple rank cannot be packed");
        product *= radix;
    }
    Require(product <= Sentinel / (s.n + 1), "stable tuple rank cannot be packed");
    for (const auto &source : s.sources) ValidateCodes(source);
    const auto longs = at::TensorOptions().dtype(at::kLong).device(s.device);
    auto tuple = at::zeros({s.n}, longs);
    for (int32_t i = 0; i < s.spec.key_count; ++i) {
        const auto &key = s.spec.keys[i];
        const auto &source = s.sources[key_sources[i]];
        const auto cardinality = cardinalities[i];
        auto code = (key.scalar_type == TQEX_BATCH_SCALAR_STRING
                         ? source.values : s.rank_aliases[i]).to(at::kLong);
        auto value = key.descending ? cardinality - 1 - code : code;
        auto rank = key.nulls_first
            ? at::where(source.validity, value + 1, at::zeros_like(value))
            : at::where(source.validity, value, at::full_like(value, cardinality));
        tuple = tuple * (cardinality + 1) + rank;
    }
    // Max valid score <= product*(N+1)-2. Sentinel is strictly greater,
    // while the original input ordinal makes all valid scores unique/stable.
    s.scores = tuple * (s.n + 1) + at::arange(s.n, longs);
    s.selection = at::zeros({s.n}, longs.dtype(at::kBool));
    s.masked = at::empty({s.n}, longs);
    s.sentinel = at::full({1}, Sentinel, longs);
    s.top_values = at::empty({s.k}, longs);
    s.top_indices = at::empty({s.k}, longs);
    s.output = at::empty({4, s.k}, longs);
    s.host_output = at::empty({4, s.k}, at::TensorOptions().dtype(at::kLong)
        .device(at::kCPU).pinned_memory(s.device.is_cuda()));
    s.base_bytes = Retained(s);
    Require(s.base_bytes <= s.spec.max_retained_bytes, "retained input budget exceeded");
    TryPreparePrefix(s);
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
void ReplayBody(tqex_row_topn_pipeline_state &s) {
    if (!s.k) return;
    at::where_out(s.masked, s.selection, s.scores, s.sentinel);
    at::topk_out(s.top_values, s.top_indices, s.masked, s.k, 0, false, true);
    const auto &payload = s.sources[s.payload_source];
    s.output.select(0, 0).copy_(s.top_values.ne(Sentinel));
    s.output.select(0, 1).copy_(s.top_indices);
    s.output.select(0, 2).copy_(payload.values.index_select(0, s.top_indices));
    s.output.select(0, 3).copy_(payload.validity.index_select(0, s.top_indices));
}
void ReplayPrefixBody(tqex_row_topn_pipeline_state &s) {
    at::index_select_out(s.prefix_selection, s.selection, 0, s.prefix_rows);
    at::where_out(s.prefix_masked, s.prefix_selection, s.prefix_scores, s.sentinel);
    at::topk_out(s.top_values, s.top_indices, s.prefix_masked, s.k, 0, false, true);
    const auto original_rows = s.prefix_rows.index_select(0, s.top_indices);
    const auto &payload = s.sources[s.payload_source];
    s.output.select(0, 0).copy_(s.top_values.ne(Sentinel));
    s.output.select(0, 1).copy_(original_rows);
    s.output.select(0, 2).copy_(payload.values.index_select(0, original_rows));
    s.output.select(0, 3).copy_(payload.validity.index_select(0, original_rows));
}
void CopyOutputToHost(tqex_row_topn_pipeline_state &s) {
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (s.stream) {
        c10::cuda::CUDAGuard device_guard(s.device);
        c10::cuda::CUDAStreamGuard stream_guard(*s.stream);
        s.host_output.copy_(s.output, true);
        s.stream->synchronize();
        return;
    }
#endif
    s.host_output.copy_(s.output);
}
void CompletePrefixOutput(tqex_row_topn_pipeline_state &s) {
    try {
        CopyOutputToHost(s);
        if (!s.prefix_pending) return;
        // K includes OFFSET. All valid scores precede masked sentinels, so the
        // last selection flag proves that all K earliest selected input rows
        // occur in this prefix. Checking only LIMIT would be insufficient.
        const bool complete = s.host_output.const_data_ptr<int64_t>()[s.k - 1] != 0;
        s.prefix_pending = false; // repeated export must never retry again
        if (!complete) {
            // A failed prefix is an admission observation, not a result cache.
            // Future selections still run the complete algorithm. Keep owners
            // and private pools pinned so the published memory charge is stable.
            s.prefix_replay_disabled = true;
            s.ready = false;
#if defined(TQEX_HAS_CUDA_GRAPH)
            if (s.stream) {
                c10::cuda::CUDAGuard device_guard(s.device);
                c10::cuda::CUDAStreamGuard stream_guard(*s.stream);
                if (s.captured) s.graph->replay(); else ReplayBody(s);
            } else
#endif
            ReplayBody(s);
            CopyOutputToHost(s);
            s.ready = true;
        }
        if (s.prefix_trace) {
            std::fprintf(stderr, "TQEX_ROW_TOPN_PREFIX replay=%lld prefix=%lld k=%lld complete=%d retry=%d disabled=%d\n",
                static_cast<long long>(s.replays), static_cast<long long>(s.prefix_rows_count),
                static_cast<long long>(s.k), int(complete), int(!complete), int(s.prefix_replay_disabled));
        }
    } catch (...) {
        s.ready = false;
        throw;
    }
}
#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t PoolBytes(tqex_row_topn_pipeline_state &s) {
    Require(c10::cuda::CUDACachingAllocator::name() == "native", "allocator accounting unavailable");
    const auto pool = s.graph->pool();
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    __int128 bytes = 0;
    for (const auto &segment : snapshot.segments) {
        if (segment.device == s.device.index() &&
            (segment.owner_private_pool_id == pool ||
             (s.prefix_graph && segment.owner_private_pool_id == s.prefix_graph->pool())))
            bytes += segment.total_size;
    }
    return Bytes(bytes);
}
#endif
} // namespace

extern "C" uint32_t tqex_row_topn_pipeline_c_api_version(void) {
    return TQEX_ROW_TOPN_PIPELINE_C_API_VERSION;
}
extern "C" int32_t tqex_row_topn_pipeline_create(const tqex_row_topn_pipeline_spec *spec,
    int32_t device, tqex_row_topn_pipeline_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Checked(error, size, [&] {
        Require(spec && out && device >= -1 &&
            device <= std::numeric_limits<c10::DeviceIndex>::max(), "invalid create arguments");
        Require(spec->key_count >= 1 && spec->key_count <= 2 &&
            spec->payload_slot >= 0 && Supported(spec->payload_scalar_type) &&
            spec->max_input_rows >= 0 && spec->max_input_rows <= TQEX_ROW_TOPN_PIPELINE_MAX_ROWS &&
            spec->limit >= 0 && spec->offset >= 0 &&
            spec->offset <= TQEX_ROW_TOPN_PIPELINE_MAX_WINDOW &&
            spec->limit <= TQEX_ROW_TOPN_PIPELINE_MAX_WINDOW - spec->offset &&
            spec->max_prepare_estimated_bytes > 0 && spec->max_retained_bytes > 0,
            "invalid row Top-N specification");
        for (int32_t i = 0; i < spec->key_count; ++i) {
            const auto &key = spec->keys[i];
            Require(key.slot >= 0 && Supported(key.scalar_type) &&
                (key.descending == 0 || key.descending == 1) &&
                (key.nulls_first == 0 || key.nulls_first == 1), "invalid sort key");
        }
        if (at::get_num_threads() > 8) at::set_num_threads(8);
        TqexInitializeInteropThreadCapOnce();
        auto state = std::make_unique<tqex_row_topn_pipeline_state>();
        state->spec = *spec;
        state->device = device < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, device);
        *out = state.release();
    });
}
extern "C" int32_t tqex_row_topn_pipeline_prepare(tqex_row_topn_pipeline_state *s,
    const tqex_batch_state *batch, const tqex_numeric_order_rank *const ranks[2],
    uint64_t snapshot, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && !s->prepare_attempted && ranks && snapshot, "invalid prepare transition");
        s->prepare_attempted = true;
        Batch(*s, batch);
        Prepare(*s, *batch, ranks, snapshot);
    });
}
extern "C" int32_t tqex_row_topn_pipeline_capture(tqex_row_topn_pipeline_state *s,
    char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && s->prepared && !s->capture_attempted, "invalid capture transition");
        s->capture_attempted = true;
        s->fallback = true;
        s->ready = false;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream && s->k) {
            c10::cuda::CUDAGuard device_guard(s->device);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            bool capturing = false;
            try {
                ReplayBody(*s);
                s->stream->synchronize();
                s->graph = std::make_unique<at::cuda::CUDAGraph>();
                s->graph->capture_begin();
                capturing = true;
                ReplayBody(*s);
                s->graph->capture_end();
                capturing = false;
                const auto pool = PoolBytes(*s);
                if (s->prefix_enabled && Bytes(static_cast<__int128>(s->base_bytes) + pool) >
                    s->spec.max_retained_bytes) {
                    DropPrefix(*s);
                    s->base_bytes = Retained(*s);
                }
                Require(Bytes(static_cast<__int128>(s->base_bytes) + pool) <=
                    s->spec.max_retained_bytes, "captured retained budget exceeded");
                s->pool_bytes = pool;
                s->captured = true;
                s->fallback = false;
            } catch (const std::exception &) {
                if (capturing) { try { s->graph->capture_end(); } catch (...) {} }
                if (s->graph) s->graph->reset();
                s->graph.reset();
                s->pool_bytes = 0;
                DropPrefix(*s);
                s->base_bytes = Retained(*s);
            }
            // Optional second graph. Failure must not invalidate the already
            // admitted complete graph or retain its additional owners/pool.
            if (s->captured && s->prefix_enabled) {
                bool prefix_capturing = false;
                try {
                    ReplayPrefixBody(*s);
                    s->stream->synchronize();
                    s->prefix_graph = std::make_unique<at::cuda::CUDAGraph>();
                    s->prefix_graph->capture_begin(); prefix_capturing = true;
                    ReplayPrefixBody(*s);
                    s->prefix_graph->capture_end(); prefix_capturing = false;
                    const auto pools = PoolBytes(*s);
                    Require(Bytes(static_cast<__int128>(s->base_bytes) + pools) <=
                        s->spec.max_retained_bytes, "prefix private pool budget exceeded");
                    s->pool_bytes = pools;
                } catch (const std::exception &) {
                    if (prefix_capturing) { try { s->prefix_graph->capture_end(); } catch (...) {} }
                    DropPrefix(*s);
                    s->base_bytes = Retained(*s);
                    s->pool_bytes = PoolBytes(*s);
                }
            }
        }
#endif
    });
}
extern "C" int32_t tqex_row_topn_pipeline_replay(tqex_row_topn_pipeline_state *s,
    const tqex_batch_state *batch, uint64_t snapshot, char *error, size_t size) {
    if (s) { s->ready = false; s->used_graph = false; s->prefix_pending = false; }
    return Checked(error, size, [&] {
        Require(s && s->prepared && snapshot && snapshot == s->snapshot, "snapshot identity mismatch");
        Batch(*s, batch);
        Require(batch->row_count == s->n, "source row count mismatch");
        for (const auto &expected : s->sources) {
            const auto actual = Source(*batch, expected.slot, expected.type);
            Require(SameDomain(actual.domain, expected.domain), "dictionary domain mismatch");
            Require(SameTensor(actual.values, expected.values) &&
                SameTensor(actual.validity, expected.validity), "source storage identity mismatch");
        }
        const bool use_prefix = s->prefix_enabled && !s->prefix_replay_disabled;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard device_guard(s->device);
            const auto caller = c10::cuda::getCurrentCUDAStream(s->device.index());
            at::cuda::CUDAEvent ready;
            ready.record(caller);
            ready.block(*s->stream);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->selection.copy_(batch->selection);
            if (use_prefix) {
                if (s->captured) s->prefix_graph->replay(); else ReplayPrefixBody(*s);
            } else if (s->captured) s->graph->replay(); else ReplayBody(*s);
            at::cuda::CUDAEvent finished;
            finished.record(*s->stream);
            finished.block(caller);
        } else
#endif
        {
            s->selection.copy_(batch->selection);
            if (use_prefix) ReplayPrefixBody(*s); else ReplayBody(*s);
        }
        s->prefix_pending = use_prefix;
        s->used_graph = s->captured;
        ++s->replays;
        s->ready = true;
    });
}
extern "C" int32_t tqex_row_topn_pipeline_export(tqex_row_topn_pipeline_state *s,
    tqex_row_topn_pipeline_row *rows, int64_t capacity, int64_t *written,
    tqex_dictionary_domain *domain, char *error, size_t size) {
    if (written) *written = 0;
    if (domain) *domain = {};
    return Checked(error, size, [&] {
        Require(s && s->ready && written && domain, "row Top-N output is not ready");
        const auto bound = std::max<int64_t>(0, s->k - s->spec.offset);
        Require(capacity >= bound && (bound == 0 || rows), "output capacity is too small");
        CompletePrefixOutput(*s);
        const auto *data = s->host_output.data_ptr<int64_t>();
        for (int64_t i = s->spec.offset; i < s->k; ++i) {
            if (!data[i]) break;
            const auto valid = data[3 * s->k + i] != 0;
            rows[(*written)++] = {data[s->k + i], valid ? data[2 * s->k + i] : 0,
                                  valid ? 1 : 0, 0};
        }
        *domain = s->sources[s->payload_source].domain;
    });
}
extern "C" int32_t tqex_row_topn_pipeline_get_metrics(const tqex_row_topn_pipeline_state *s,
    tqex_row_topn_pipeline_metrics *m, char *error, size_t size) {
    return Checked(error, size, [&] {
        Require(s && m, "invalid metrics arguments");
        *m = {s->prepared, s->capture_attempted, s->captured, s->fallback, s->ready, s->used_graph,
              s->n, s->k, s->replays, s->estimate, s->base_bytes, s->pool_bytes,
              Bytes(static_cast<__int128>(s->base_bytes) + s->pool_bytes)};
    });
}
extern "C" void tqex_row_topn_pipeline_destroy(tqex_row_topn_pipeline_state *s) { delete s; }
