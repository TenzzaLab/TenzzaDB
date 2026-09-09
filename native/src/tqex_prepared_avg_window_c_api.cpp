// SPDX-License-Identifier: Apache-2.0
#include "tqex_prepared_avg_window_c_api.h"
#include "tqex_prepared_index_internal.hpp"
#include "tqex_string_dictionary_internal.hpp"
#include "tqex_string_transform_c_api.h"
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

static_assert(sizeof(tqex_prepared_avg_window_row) == 48, "AVG window row ABI");
static_assert(sizeof(tqex_prepared_avg_window_metrics) == 112, "AVG window metrics ABI");
struct tqex_prepared_avg_window_state {
    tqex_prepared_avg_window_spec spec{};
    tqex_prepared_avg_window_metrics metrics{};
    tqex_dictionary_domain domain{};
    at::Device device{at::kCPU};
    uint64_t snapshot = 0;
    bool prepare_attempted = false, capture_attempted = false, ready = false;
    int64_t factor = 1, width = 0, start = 0;
    at::Tensor key_source, key_valid_source, value_source, value_valid_source;
    at::Tensor producer_lut, feature, groups, keys, key_valid, scatter_ids, lanes, selection;
    at::Tensor partials, candidate_ids, candidate_scores, output, host_output;
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::optional<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    ~tqex_prepared_avg_window_state() {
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
void Error(char *out, size_t capacity, const char *message) {
    if (out && capacity) {
        auto size = std::min(capacity - 1, std::strlen(message));
        std::memcpy(out, message, size); out[size] = 0;
    }
}
template <class F> int32_t Check(char *error, size_t capacity, F &&fn) {
    Error(error, capacity, "");
    try { fn(); return 0; }
    catch (const std::exception &e) { Error(error, capacity, e.what()); return 1; }
}
bool Numeric(int32_t type) { return type == TQEX_BATCH_SCALAR_INT32 || type == TQEX_BATCH_SCALAR_INT64; }
void Layout(const at::Tensor &t, int64_t n, at::ScalarType type, const at::Device &device) {
    Require(t.defined() && t.dim() == 1 && t.numel() == n && t.scalar_type() == type && t.device() == device,
            "prepared AVG invalid tensor layout");
}
void Batch(const tqex_prepared_avg_window_state &s, const tqex_batch_state *b) {
    Require(b && b->device == s.device && b->row_count >= 0 && b->row_count <= s.spec.max_input_rows,
            "prepared AVG invalid batch");
    Layout(b->selection, b->row_count, at::kBool, s.device);
}
const TqexBatchColumn &Column(const tqex_batch_state &b, int32_t slot, int32_t type) {
    Require(slot >= 0 && static_cast<size_t>(slot) < b.columns.size(), "prepared AVG invalid source slot");
    const auto &c = b.columns[slot];
    Require(c.scalar_type == type, "prepared AVG source type mismatch");
    Layout(c.validity, b.row_count, at::kBool, b.device);
    Layout(type == TQEX_BATCH_SCALAR_STRING ? c.dictionary_codes : c.values, b.row_count,
           type == TQEX_BATCH_SCALAR_INT64 ? at::kLong : at::kInt, b.device);
    return c;
}
int64_t Retained(const tqex_prepared_avg_window_state &s) {
    __int128 bytes = s.metrics.producer_lut_bytes;
    for (const auto &t : {s.key_source, s.key_valid_source, s.value_source, s.value_valid_source})
        if (t.defined()) bytes += t.storage().nbytes();
    for (const auto &t : {s.feature, s.groups, s.keys, s.key_valid, s.scatter_ids, s.lanes, s.selection,
                         s.partials, s.candidate_ids, s.candidate_scores, s.output, s.host_output})
        if (t.defined()) bytes += static_cast<__int128>(t.numel()) * t.element_size();
    return CheckedBytes(bytes);
}
void PrepareFeature(tqex_prepared_avg_window_state &s, const tqex_batch_state &batch,
                    const TqexBatchColumn &value, tqex_string_dictionary_state *dictionary) {
    const auto n = batch.row_count;
    if (s.spec.value_kind == TQEX_PREPARED_AVG_RAW_INTEGER) {
        Require(!dictionary, "RAW_INTEGER must not receive a dictionary");
        s.feature = value.values.to(at::kLong).clone();
        return;
    }
    const auto domain = TqexQueryDictionaryDomain(value);
    Require(dictionary && domain.id && domain.cardinality >= 0 &&
            domain.semantics == TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1,
            "prepared AVG length requires authoritative dictionary");
    TqexStringDictionaryCategorySnapshot categories;
    Require(TqexStringDictionarySnapshotCategories(dictionary, domain, s.device, &categories),
            "prepared AVG dictionary source/domain mismatch");
    Require(value.validity.logical_not().logical_or(value.dictionary_codes.ge(0).logical_and(
                value.dictionary_codes.lt(domain.cardinality))).all().item<bool>(), "prepared AVG invalid dictionary code");
    s.domain = {domain.id, domain.cardinality, domain.semantics};
    s.metrics.producer_lut_bytes = CheckedBytes(static_cast<__int128>(domain.cardinality) * 8);
    Require(s.metrics.producer_lut_bytes <= s.spec.max_transform_lut_cache_bytes,
            "prepared AVG producer LUT budget exceeded");
    // Existing CHAR_LENGTH producer scans at most 1 MiB of bytes per chunk.
    // Include category state, its LUT, chunk intermediates, row feature/index
    // workspace and borrowed category storage before invoking that producer.
    s.metrics.prepare_workspace_bytes = CheckedBytes(
        static_cast<__int128>(n) * 256 + 1048576 +
        static_cast<__int128>(domain.cardinality) * 64 + s.metrics.producer_lut_bytes +
        static_cast<__int128>(std::min<int64_t>(categories.bytes.numel(), 1LL << 20)) * 64 +
        categories.bytes.storage().nbytes() + categories.offsets.storage().nbytes());
    Require(s.metrics.prepare_workspace_bytes <= s.spec.max_workspace_bytes,
            "prepared AVG producer workspace budget exceeded");
    // Reuse only: dictionary cache growth needs its own registry-owned lease,
    // which must outlive this AVG program. A zero cache budget rejects a miss
    // before any builder runs; the throwing builder is an additional guard.
    auto lut = TqexStringDictionaryAcquireTransformLut(dictionary, domain, s.device,
        "transform:utf8-codepoint-length:v1", at::kLong, 8, 0,
        [](const at::Tensor &, const at::Tensor &) -> at::Tensor {
            throw std::runtime_error("prepared AVG must not build dictionary LUTs");
        });
    Require(lut.values.defined(), "prepared AVG requires prewarmed UTF8 length LUT");
    s.producer_lut = std::move(lut.values);
    s.metrics.producer_lut_bytes = CheckedBytes(s.producer_lut.storage().nbytes());
    tqex_batch_state local(n, batch.device_index, batch.device);
    local.selection = at::ones({n}, batch.selection.options());
    local.columns.push_back(value);
    // Keep the producer's validated TCR layout but prohibit its raw fallback:
    // a rejected category LUT must not silently change this feature contract.
    local.columns[0].string_raw_payload_complete = false;
    tqex_string_transform_spec transform{};
    transform.kind = TQEX_STRING_TRANSFORM_UTF8_CODEPOINT_LENGTH;
    tqex_string_transform_state *raw = nullptr;
    char error[256]{};
    auto status = tqex_string_transform_state_create(&transform, batch.device_index, &raw, error, sizeof(error));
    std::unique_ptr<tqex_string_transform_state, decltype(&tqex_string_transform_state_destroy)>
        owner(raw, tqex_string_transform_state_destroy);
    if (status || !raw) throw std::runtime_error(error[0] ? error : "length producer create failed");
    int32_t slot = -1, used_lut = 0;
    status = tqex_string_transform_state_evaluate_dictionary_batch(raw, dictionary, &local, 0,
        0, &slot, &used_lut, error, sizeof(error));
    if (status) throw std::runtime_error(error[0] ? error : "length producer failed");
    Require(used_lut == 1 && slot >= 0 && static_cast<size_t>(slot) < local.columns.size(),
            "prepared AVG length producer did not use authoritative LUT");
    const auto &feature = local.columns[slot];
    Layout(feature.values, n, at::kLong, s.device);
    Require(SameTensor(feature.validity, value.validity), "length producer validity mismatch");
    s.feature = feature.values;
}
void Prepare(tqex_prepared_avg_window_state &s, const tqex_batch_state &batch,
             tqex_string_dictionary_state *dictionary, uint64_t snapshot) {
    const auto n = batch.row_count;
    s.metrics.row_count = n;
    s.metrics.prepare_workspace_bytes = CheckedBytes(static_cast<__int128>(n) * 256 + 1048576);
    Require(s.metrics.prepare_workspace_bytes <= s.spec.max_workspace_bytes, "prepared AVG prepare budget exceeded");
    const auto &key = Column(batch, s.spec.key_slot, s.spec.key_scalar_type);
    const auto &value = Column(batch, s.spec.value_slot, s.spec.value_scalar_type);
    s.key_source = key.values; s.key_valid_source = key.validity;
    s.value_source = s.spec.value_kind == TQEX_PREPARED_AVG_RAW_INTEGER ? value.values : value.dictionary_codes;
    s.value_valid_source = value.validity;
    PrepareFeature(s, batch, value, dictionary);
    auto valid = s.feature.masked_select(value.validity);
    if (valid.numel()) {
        s.metrics.observed_min = valid.min().item<int64_t>();
        s.metrics.observed_max = valid.max().item<int64_t>();
    }
    const auto max_abs = std::max(-static_cast<__int128>(s.metrics.observed_min),
                                 static_cast<__int128>(s.metrics.observed_max));
    Require(max_abs <= (static_cast<__int128>(1) << 53) &&
            max_abs * n <= (static_cast<__int128>(1) << 53), "prepared AVG actual magnitude exceeds exact 2^53 bound");
    s.metrics.max_abs_value = static_cast<int64_t>(max_abs);
    const auto longs = key.values.options().dtype(at::kLong);
    auto key_values = at::where(key.validity, key.values.to(at::kLong), at::zeros({n}, longs));
    auto grouped = LexGroups({key.validity.logical_not().to(at::kLong), key_values});
    s.groups = std::move(grouped.first);
    const auto g = grouped.second.numel();
    const auto capacity = std::min(g, n / s.spec.min_activity_count);
    Require(capacity <= s.spec.max_candidates, "prepared AVG complete candidate bound exceeds cap");
    s.metrics.group_count = g; s.metrics.candidate_capacity = capacity;
    s.keys = key_values.index_select(0, grouped.second);
    s.key_valid = key.validity.index_select(0, grouped.second).to(at::kLong);
    if (s.device.is_cuda() && g && n / g >= 128) {
        s.factor = std::min<int64_t>(256, std::max<int64_t>(2, n / g / 20));
        if (g > (4LL << 20) / s.factor) s.factor = 1;
    }
    const auto replay_estimate = CheckedBytes(static_cast<__int128>(n) * 128 +
        static_cast<__int128>(g * s.factor) * 64 + static_cast<__int128>(capacity) * 256 +
        s.metrics.producer_lut_bytes + 1048576);
    s.metrics.prepare_workspace_bytes = std::max(s.metrics.prepare_workspace_bytes, replay_estimate);
    Require(s.metrics.prepare_workspace_bytes <= s.spec.max_workspace_bytes, "prepared AVG replay workspace budget exceeded");
    s.scatter_ids = s.groups * s.factor + at::arange(n, longs).remainder(s.factor);
    s.lanes = at::stack({at::ones({n}, longs), value.validity.to(at::kLong),
                        at::where(value.validity, s.feature, at::zeros_like(s.feature))});
    s.selection = at::zeros({n}, longs.dtype(at::kBool));
    s.partials = at::zeros({3, g * s.factor}, longs);
    s.candidate_ids = at::empty({capacity}, longs);
    s.candidate_scores = at::empty({capacity}, longs);
    s.start = std::min(s.spec.offset, capacity);
    s.width = std::min(s.spec.limit, capacity - s.start);
    // Export all complete candidates before rounding/ordering AVG. INT64 SQL
    // AVG uses long-double division on the host, unlike device double divide.
    s.output = at::empty({5, capacity}, longs);
    s.host_output = at::empty({5, capacity}, at::TensorOptions().dtype(at::kLong).device(at::kCPU).pinned_memory(s.device.is_cuda()));
    s.metrics.resident_payload_bytes = Retained(s);
    Require(s.metrics.resident_payload_bytes <= s.spec.max_workspace_bytes, "prepared AVG retained budget exceeded");
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (s.device.is_cuda()) {
        c10::cuda::CUDAGuard guard(s.device);
        c10::cuda::getCurrentCUDAStream(s.device.index()).synchronize();
        s.stream = c10::cuda::getStreamFromPool(false, s.device.index());
    }
#endif
    s.snapshot = snapshot; s.metrics.prepared = 1;
}
// Preallocated members only: temporaries have fixed shapes and never escape.
void ReplayBody(tqex_prepared_avg_window_state &s) {
    if (!s.width) return;
    const auto n = s.metrics.row_count, g = s.metrics.group_count;
    s.partials.zero_();
    s.partials.scatter_add_(1, s.scatter_ids.unsqueeze(0).expand({3, n}), s.lanes * s.selection.unsqueeze(0));
    auto totals = s.partials.view({3, g, s.factor}).sum(2);
    auto eligible = totals.select(0, 0).ge(s.spec.min_activity_count);
    auto rank = at::where(eligible, g - at::arange(g, s.groups.options()), at::zeros({g}, s.groups.options()));
    at::topk_out(s.candidate_scores, s.candidate_ids, rank, s.metrics.candidate_capacity, 0, true, true);
    // Positive unique ranks leave all eligible candidates in original exact
    // key order (NULL key last). The bounded host stable sort retains ties.
    const auto &ids = s.candidate_ids;
    auto key_out = s.output.select(0, 0);
    at::index_select_out(key_out, s.keys, 0, ids);
    for (int64_t lane = 0; lane < 3; ++lane) {
        auto out = s.output.select(0, lane + 1);
        at::index_select_out(out, totals.select(0, lane), 0, ids);
    }
    auto validity_out = s.output.select(0, 4);
    at::index_select_out(validity_out, s.key_valid, 0, ids);
}
#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t PoolBytes(tqex_prepared_avg_window_state &s) {
    Require(c10::cuda::CUDACachingAllocator::name() == "native", "prepared AVG allocator accounting unavailable");
    __int128 bytes = 0;
    const auto pool = s.graph->pool();
    for (const auto &segment : c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false).segments)
        if (segment.device == s.device.index() && segment.owner_private_pool_id == pool) bytes += segment.total_size;
    return CheckedBytes(bytes);
}
#endif
} // namespace

extern "C" uint32_t tqex_prepared_avg_window_c_api_version(void) { return TQEX_PREPARED_AVG_WINDOW_C_API_VERSION; }
extern "C" int32_t tqex_prepared_avg_window_create(const tqex_prepared_avg_window_spec *spec, int32_t device,
    tqex_prepared_avg_window_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Check(error, size, [&] {
        Require(spec && out && device >= -1 && device <= std::numeric_limits<c10::DeviceIndex>::max(), "invalid AVG create arguments");
        Require(spec->key_slot >= 0 && Numeric(spec->key_scalar_type) && spec->value_slot >= 0 &&
            ((spec->value_kind == TQEX_PREPARED_AVG_RAW_INTEGER && Numeric(spec->value_scalar_type)) ||
             (spec->value_kind == TQEX_PREPARED_AVG_DICTIONARY_UTF8_LENGTH && spec->value_scalar_type == TQEX_BATCH_SCALAR_STRING)) &&
            (spec->descending == 0 || spec->descending == 1) && (spec->nulls_first == 0 || spec->nulls_first == 1) &&
            spec->max_input_rows >= 0 && spec->max_input_rows <= TQEX_PREPARED_AVG_WINDOW_MAX_ROWS &&
            spec->min_activity_count >= 1 && spec->max_candidates >= 1 && spec->max_candidates <= TQEX_PREPARED_AVG_WINDOW_MAX_CANDIDATES &&
            spec->limit >= 0 && spec->limit <= TQEX_PREPARED_AVG_WINDOW_MAX_WINDOW &&
            spec->offset >= 0 && spec->offset <= TQEX_PREPARED_AVG_WINDOW_MAX_WINDOW &&
            spec->max_workspace_bytes > 0 && spec->max_transform_lut_cache_bytes >= 0 &&
            spec->max_transform_lut_cache_bytes <= spec->max_workspace_bytes, "invalid prepared AVG specification");
        if (at::get_num_threads() > 8) at::set_num_threads(8);
        TqexInitializeInteropThreadCapOnce();
        auto s = std::make_unique<tqex_prepared_avg_window_state>();
        s->metrics.struct_size = sizeof(tqex_prepared_avg_window_metrics);
        s->metrics.abi_version = TQEX_PREPARED_AVG_WINDOW_C_API_VERSION;
        s->spec = *spec; s->device = device < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device));
        *out = s.release();
    });
}
extern "C" int32_t tqex_prepared_avg_window_prepare(tqex_prepared_avg_window_state *s, const tqex_batch_state *batch,
    tqex_string_dictionary_state *dictionary, uint64_t snapshot, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && !s->prepare_attempted && snapshot, "invalid AVG prepare transition/snapshot");
        s->prepare_attempted = true; Batch(*s, batch); Prepare(*s, *batch, dictionary, snapshot);
    });
}
extern "C" int32_t tqex_prepared_avg_window_capture(tqex_prepared_avg_window_state *s, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && s->metrics.prepared && !s->capture_attempted, "invalid AVG capture transition");
        s->capture_attempted = true; s->metrics.capture_fallback = 1;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream && s->width) {
            c10::cuda::CUDAGuard guard(s->device); c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            ReplayBody(*s); s->stream->synchronize(); bool capturing = false;
            try {
                s->graph = std::make_unique<at::cuda::CUDAGraph>();
                s->graph->capture_begin(); capturing = true; ReplayBody(*s);
                s->graph->capture_end(); capturing = false;
                const auto pool = PoolBytes(*s), retained = CheckedBytes(static_cast<__int128>(Retained(*s)) + pool);
                Require(retained <= s->spec.max_workspace_bytes, "captured AVG retained budget exceeded");
                s->metrics.private_pool_bytes = pool; s->metrics.resident_payload_bytes = retained;
                s->metrics.captured = 1; s->metrics.capture_fallback = 0;
            } catch (const std::exception &) {
                if (capturing) { try { s->graph->capture_end(); } catch (...) {} }
                if (s->graph) s->graph->reset();
                s->graph.reset();
                s->metrics.private_pool_bytes = 0; s->metrics.resident_payload_bytes = Retained(*s);
            }
        }
#endif
    });
}
extern "C" int32_t tqex_prepared_avg_window_replay(tqex_prepared_avg_window_state *s, const tqex_batch_state *batch,
    uint64_t snapshot, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && s->metrics.prepared && snapshot && snapshot == s->snapshot, "prepared AVG snapshot mismatch");
        Batch(*s, batch); Require(batch->row_count == s->metrics.row_count, "prepared AVG source row mismatch");
        const auto &key = Column(*batch, s->spec.key_slot, s->spec.key_scalar_type);
        const auto &value = Column(*batch, s->spec.value_slot, s->spec.value_scalar_type);
        if (s->spec.value_kind == TQEX_PREPARED_AVG_DICTIONARY_UTF8_LENGTH) {
            const auto domain = TqexQueryDictionaryDomain(value);
            Require(domain.id == s->domain.id && domain.cardinality == s->domain.cardinality && domain.semantics == s->domain.semantics,
                    "prepared AVG dictionary domain mismatch");
        }
        Require(SameTensor(s->key_source, key.values) && SameTensor(s->key_valid_source, key.validity) &&
            SameTensor(s->value_source, s->spec.value_kind == TQEX_PREPARED_AVG_RAW_INTEGER ? value.values : value.dictionary_codes) &&
            SameTensor(s->value_valid_source, value.validity), "prepared AVG source storage identity mismatch");
        // Identity rejection preserves prior output. Once execution begins,
        // any allocation/kernel failure must invalidate that prior output.
        s->ready = false;
        s->metrics.last_replay_used_graph = 0;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device); const auto caller = c10::cuda::getCurrentCUDAStream(s->device.index());
            at::cuda::CUDAEvent before; before.record(caller); before.block(*s->stream);
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream); s->selection.copy_(batch->selection);
            if (s->metrics.captured) s->graph->replay(); else ReplayBody(*s);
            at::cuda::CUDAEvent after; after.record(*s->stream); after.block(caller);
        } else
#endif
        { s->selection.copy_(batch->selection); ReplayBody(*s); }
        s->metrics.last_replay_used_graph = s->metrics.captured; ++s->metrics.replay_count; s->ready = true;
    });
}
extern "C" int32_t tqex_prepared_avg_window_export(tqex_prepared_avg_window_state *s, tqex_prepared_avg_window_row *rows,
    int64_t capacity, int64_t *written, char *error, size_t size) {
    if (written) *written = 0;
    return Check(error, size, [&] {
        Require(s && s->ready && written && capacity >= s->width && (!s->width || rows), "invalid AVG export state/buffer");
        if (!s->width) return;
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device); c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            s->host_output.copy_(s->output, true); s->stream->synchronize();
        } else
#endif
        s->host_output.copy_(s->output);
        const auto *v = s->host_output.data_ptr<int64_t>();
        const auto candidates = s->metrics.candidate_capacity;
        std::vector<tqex_prepared_avg_window_row> selected;
        selected.reserve(static_cast<size_t>(candidates));
        for (int64_t i = 0; i < candidates; ++i) {
            const auto activity = v[candidates + i], count = v[2 * candidates + i], sum = v[3 * candidates + i];
            if (activity < s->spec.min_activity_count) continue;
            // DuckDB registers both INTEGER and BIGINT with its hugeint AVG
            // operation. SMALLINT has different finalization and is not an
            // independent logical value type represented by this raw ABI.
            const auto avg = !count ? 0.0 :
                static_cast<double>(static_cast<long double>(sum) / static_cast<long double>(count));
            selected.push_back({v[i], activity, count, sum, avg,
                static_cast<int32_t>(v[4 * candidates + i]), count > 0 ? 1 : 0});
        }
        std::stable_sort(selected.begin(), selected.end(), [&](const tqex_prepared_avg_window_row &a,
                                                              const tqex_prepared_avg_window_row &b) {
            if (a.avg_validity != b.avg_validity) return s->spec.nulls_first ? !a.avg_validity : bool(a.avg_validity);
            if (!a.avg_validity) return false;
            return s->spec.descending ? a.avg_value > b.avg_value : a.avg_value < b.avg_value;
        });
        const auto selected_count = static_cast<int64_t>(selected.size());
        const auto start = std::min(s->spec.offset, selected_count);
        const auto count = std::min(s->spec.limit, selected_count - start);
        for (int64_t i = 0; i < count; ++i) rows[i] = selected[static_cast<size_t>(start + i)];
        *written = count;
    });
}
extern "C" int32_t tqex_prepared_avg_window_get_value_domain(const tqex_prepared_avg_window_state *s,
    tqex_dictionary_domain *out, char *error, size_t size) {
    return Check(error, size, [&] { Require(s && s->metrics.prepared && out, "invalid AVG domain arguments"); *out = s->domain; });
}
extern "C" int32_t tqex_prepared_avg_window_get_metrics(const tqex_prepared_avg_window_state *s,
    tqex_prepared_avg_window_metrics *out, size_t metadata_capacity, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && out && metadata_capacity >= sizeof(*out), "invalid AVG metrics metadata capacity");
        *out = s->metrics;
    });
}
extern "C" void tqex_prepared_avg_window_destroy(tqex_prepared_avg_window_state *s) { delete s; }
