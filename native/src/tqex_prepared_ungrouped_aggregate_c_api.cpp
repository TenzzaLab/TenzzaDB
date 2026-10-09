// SPDX-License-Identifier: Apache-2.0
#include "tqex_prepared_ungrouped_aggregate_c_api.h"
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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>

static_assert(sizeof(tqex_prepared_ungrouped_aggregate_spec) == 16, "ungrouped spec ABI");
static_assert(sizeof(tqex_prepared_ungrouped_aggregate_metrics) == 112, "ungrouped metrics ABI");
static_assert(sizeof(tqex_prepared_ungrouped_aggregate_spec_v2) == 24, "ungrouped v2 spec ABI");
static_assert(sizeof(tqex_prepared_ungrouped_aggregate_sum_metrics) == 64, "ungrouped sum metrics ABI");

struct UngroupedSource {
    int32_t slot = -1, type = 0;
    bool all_valid = false, need_min = false, need_max = false, aminmax = false;
    bool need_sum = false, fast_sum = false, need_distinct = false;
    int32_t logical_bits = 64; // Tightest valid-value bound of all v2 specs.
    at::Tensor values, validity, mask, count, minimum, maximum, min_lane, max_lane;
    at::Tensor sum_low, sum_high, sum_values, sum_scratch, distinct_count;
};
struct tqex_prepared_ungrouped_aggregate_state {
    std::vector<tqex_prepared_ungrouped_aggregate_spec> specs;
    std::vector<tqex_prepared_ungrouped_aggregate_spec_v2> specs_v2;
    std::vector<int64_t> source_for_spec;
    std::vector<UngroupedSource> sources;
    at::Device device{at::kCPU};
    int64_t max_rows = 0, budget = 0, n = 0, replays = 0, estimate = 0, base = 0, pool = 0;
    int32_t mode = 0;
    uint64_t snapshot = 0;
    bool prepare_attempted = false, prepared = false, attempted = false, captured = false;
    bool fallback = false, ready = false, used_graph = false;
    at::Tensor selection, selected_count, output, host_output;
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::optional<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    ~tqex_prepared_ungrouped_aggregate_state() {
        if (stream) { try { stream->synchronize(); } catch (...) {} }
        if (graph) { try { graph->reset(); } catch (...) {} }
        graph.reset();
    }
#endif
};
namespace {
using tqex_prepared_index::Require;
using tqex_prepared_index::SameTensor;
using tqex_prepared_index::CheckedBytes;
void Error(char *out, size_t size, const char *message) {
    if (!out || !size) return;
    const auto n = std::min(size - 1, std::strlen(message));
    std::memcpy(out, message, n); out[n] = 0;
}
template <class F> int32_t Check(char *error, size_t size, F &&fn) {
    Error(error, size, "");
    try { fn(); return 0; }
    catch (const std::exception &e) { Error(error, size, e.what()); return 1; }
}
void Layout(const at::Tensor &t, int64_t n, at::ScalarType type, const at::Device &device) {
    Require(t.defined() && t.dim() == 1 && t.numel() == n && t.is_contiguous() &&
            t.scalar_type() == type && t.device() == device, "ungrouped invalid tensor layout");
}
void Batch(const tqex_prepared_ungrouped_aggregate_state &s, const tqex_batch_state *b) {
    Require(b && b->device == s.device && b->row_count >= 0 && b->row_count <= s.max_rows,
            "ungrouped invalid batch");
    Layout(b->selection, b->row_count, at::kBool, s.device);
}
const TqexBatchColumn &Column(const tqex_batch_state &b, int32_t slot, int32_t type) {
    Require(slot >= 0 && static_cast<size_t>(slot) < b.columns.size(), "ungrouped invalid source slot");
    const auto &c = b.columns[slot];
    Require(c.scalar_type == type, "ungrouped source type mismatch");
    Layout(c.values, b.row_count, type == TQEX_BATCH_SCALAR_INT32 ? at::kInt : at::kLong, b.device);
    Layout(c.validity, b.row_count, at::kBool, b.device);
    return c;
}
int64_t Retained(const tqex_prepared_ungrouped_aggregate_state &s) {
    __int128 bytes = 0;
    for (const auto &t : {s.selection, s.selected_count, s.output, s.host_output})
        if (t.defined()) bytes += t.storage().nbytes();
    for (const auto &c : s.sources)
        for (const auto &t : {c.values, c.validity, c.mask, c.count, c.minimum, c.maximum, c.min_lane, c.max_lane,
                              c.sum_low, c.sum_high, c.sum_values, c.sum_scratch, c.distinct_count})
            if (t.defined()) bytes += t.storage().nbytes();
    return CheckedBytes(bytes);
}
void ReleasePrepared(tqex_prepared_ungrouped_aggregate_state &s) {
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (s.stream) { try { s.stream->synchronize(); } catch (...) {} }
    if (s.graph) { try { s.graph->reset(); } catch (...) {} }
    s.graph.reset(); s.stream.reset();
#endif
    s.sources.clear(); s.source_for_spec.clear();
    s.selection = at::Tensor(); s.selected_count = at::Tensor();
    s.output = at::Tensor(); s.host_output = at::Tensor();
    s.prepared = false; s.ready = false; s.captured = false; s.used_graph = false;
    s.base = 0; s.pool = 0;
}
void Prepare(tqex_prepared_ungrouped_aggregate_state &s, const tqex_batch_state &b, uint64_t snapshot) {
    s.n = b.row_count;
    // Before measuring validity or allocating working lanes, include full alias
    // storage, worst-case masks/lanes and conservative reduction scratch.
    __int128 source_bytes = 0;
    for (size_t spec_index = 0; spec_index < s.specs.size(); ++spec_index) {
        const auto &spec = s.specs[spec_index];
        int64_t index = -1;
        if (spec.kind != TQEX_AGGREGATE_KIND_COUNT_STAR) {
            for (size_t j = 0; j < s.sources.size(); ++j)
                if (s.sources[j].slot == spec.input_slot) index = static_cast<int64_t>(j);
            if (index < 0) {
                const auto &column = Column(b, spec.input_slot, spec.scalar_type);
                UngroupedSource c;
                c.slot = spec.input_slot; c.type = spec.scalar_type;
                c.values = column.values; c.validity = column.validity;
                source_bytes += c.values.storage().nbytes() + c.validity.storage().nbytes();
                index = static_cast<int64_t>(s.sources.size());
                s.sources.push_back(std::move(c));
            }
            auto &c = s.sources[index];
            Require(c.type == spec.scalar_type, "ungrouped conflicting source type");
            c.need_min |= spec.kind == TQEX_AGGREGATE_KIND_MIN;
            c.need_max |= spec.kind == TQEX_AGGREGATE_KIND_MAX;
            c.need_sum |= spec.kind == TQEX_AGGREGATE_KIND_SUM || spec.kind == TQEX_AGGREGATE_KIND_AVG;
            c.need_distinct |= spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT;
            if (!s.specs_v2.empty())
                c.logical_bits = std::min(c.logical_bits, s.specs_v2[spec_index].logical_input_type);
        }
        s.source_for_spec.push_back(index);
    }
    int64_t distinct_sources = 0;
    for (const auto &spec : s.specs)
        distinct_sources += spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT ? 1 : 0;
    s.estimate = CheckedBytes(source_bytes + static_cast<__int128>(s.n) *
        (1 + (s.specs_v2.empty() ? 48 : 96) * s.sources.size()) +
        static_cast<__int128>(s.n) * 24 * distinct_sources + 1048576 +
        (s.specs_v2.empty() ? 64 : 96) * s.specs.size());
    Require(s.estimate <= s.budget, "ungrouped prepare budget exceeded");
    auto longs = at::TensorOptions().device(s.device).dtype(at::kLong);
    s.selected_count = at::zeros({}, longs);
    if (s.mode == TQEX_PREPARED_UNGROUPED_CURRENT_SELECTION)
        s.selection = at::ones({s.n}, longs.dtype(at::kBool));
    for (auto &c : s.sources) {
        c.all_valid = c.validity.all().item<bool>();
        if (c.need_distinct) {
            // COUNT(DISTINCT) is a prepare-time reduction: a unique/sort output
            // shape is data dependent, so it can never live in the captured
            // replay body. Pristine mode pins the immutable input for the life
            // of the program, so the frozen count stays exact across replays.
            c.distinct_count = at::zeros({}, longs);
            if (s.n > 0) {
                auto selected = c.all_valid ? c.values : c.values.masked_select(c.validity);
                if (selected.numel() > 0) {
                    auto unique = std::get<0>(at::_unique2(selected.to(at::kLong), true, false, false));
                    c.distinct_count.fill_(unique.numel());
                }
            }
        }
        if (!s.specs_v2.empty()) {
            // Full immutable valid-value bounds, independent of selection.
            // Never abs(INT64_MIN) in an INT64 tensor. Widen on host first.
            int64_t low = 0, high = 0;
            if (s.n && (c.logical_bits < 32 || (c.need_sum && c.type == TQEX_BATCH_SCALAR_INT64))) {
                auto valid_values = c.all_valid ? c.values : c.values.masked_fill(c.validity.logical_not(), 0);
                auto extrema = at::aminmax(valid_values, std::nullopt, false);
                low = std::get<0>(extrema).item<int64_t>();
                high = std::get<1>(extrema).item<int64_t>();
            }
            if (c.logical_bits < 32) {
                const auto bound = int64_t(1) << (c.logical_bits - 1);
                Require(low >= -bound && high < bound, "ungrouped logical input range mismatch");
            }
            const auto low_wide = static_cast<__int128>(low);
            const auto high_wide = static_cast<__int128>(high);
            const auto magnitude = std::max(low_wide < 0 ? -low_wide : low_wide,
                                            high_wide < 0 ? -high_wide : high_wide);
            c.fast_sum = c.need_sum && (c.type == TQEX_BATCH_SCALAR_INT32 ||
                magnitude * s.n <= std::numeric_limits<int64_t>::max());
            if (c.need_sum) {
                c.sum_low = at::zeros({}, longs);
                c.sum_high = at::zeros({}, longs);
                if (!(s.mode == TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY && c.all_valid))
                    c.sum_values = at::empty_like(c.values);
                if (!c.fast_sum) c.sum_scratch = at::empty({s.n}, longs);
            }
        }
        c.aminmax = s.n > 0 && s.mode == TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY &&
                    c.all_valid && c.need_min && c.need_max;
        c.count = at::zeros({}, longs);
        if (c.need_min) c.minimum = at::zeros({}, c.values.options());
        if (c.need_max) c.maximum = at::zeros({}, c.values.options());
        if (!c.all_valid && s.mode == TQEX_PREPARED_UNGROUPED_CURRENT_SELECTION)
            c.mask = at::empty({s.n}, longs.dtype(at::kBool));
        if (!(s.mode == TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY && c.all_valid)) {
            if (c.need_min) c.min_lane = at::empty_like(c.values);
            if (c.need_max) c.max_lane = at::empty_like(c.values);
        }
    }
    s.output = at::zeros({s.specs_v2.empty() ? 2 : 3, static_cast<int64_t>(s.specs.size())}, longs);
    s.host_output = at::empty(s.output.sizes(), longs.device(at::kCPU).pinned_memory(s.device.is_cuda()));
    s.base = Retained(s);
    Require(s.base <= s.budget, "ungrouped retained budget exceeded");
#if defined(TQEX_HAS_CUDA_GRAPH)
    if (s.device.is_cuda()) {
        c10::cuda::CUDAGuard guard(s.device);
        s.stream = c10::cuda::getStreamFromPool(false, s.device.index());
        at::cuda::CUDAEvent event;
        event.record(c10::cuda::getCurrentCUDAStream(s.device.index()));
        event.block(*s.stream);
    }
#endif
    s.snapshot = snapshot; s.prepared = true;
}
void ReplayBody(tqex_prepared_ungrouped_aggregate_state &s) {
    const bool pristine = s.mode == TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY;
    if (pristine) s.selected_count.fill_(s.n);
    else at::sum_out(s.selected_count, s.selection, at::kLong);
    for (auto &c : s.sources) {
        const at::Tensor *mask = nullptr;
        if (pristine && c.all_valid) c.count.fill_(s.n);
        else if (c.all_valid) { c.count.copy_(s.selected_count); mask = &s.selection; }
        else {
            if (pristine) mask = &c.validity;
            else { at::logical_and_out(c.mask, s.selection, c.validity); mask = &c.mask; }
            at::sum_out(c.count, *mask, at::kLong);
        }
        if (c.need_sum) {
            const at::Tensor *values = &c.values;
            if (mask) {
                c.sum_values.copy_(c.values);
                c.sum_values.masked_fill_(mask->logical_not(), 0);
                values = &c.sum_values;
            }
            if (c.fast_sum) {
                at::sum_out(c.sum_low, *values, at::kLong);
                c.sum_high.zero_();
            } else {
                // N<=2^21: signed high32 sum is within +/-2^52; unsigned
                // low32 sum is <2^53. Reuse one fixed scratch lane, no host
                // extraction or cached transformed values in replay/capture.
                at::bitwise_right_shift_out(c.sum_scratch, *values, at::Scalar(int64_t(32)));
                at::sum_out(c.sum_high, c.sum_scratch, at::kLong);
                at::bitwise_and_out(c.sum_scratch, *values, at::Scalar(int64_t(0xFFFFFFFFULL)));
                at::sum_out(c.sum_low, c.sum_scratch, at::kLong);
            }
        }
        if (!s.n) {
            if (c.need_min) c.minimum.zero_();
            if (c.need_max) c.maximum.zero_();
        } else if (c.aminmax) {
            at::aminmax_out(c.minimum, c.maximum, c.values, std::nullopt, false);
        } else {
            if (c.need_min) {
                if (mask) {
                    const auto sentinel = c.type == TQEX_BATCH_SCALAR_INT32 ?
                        int64_t(std::numeric_limits<int32_t>::max()) : std::numeric_limits<int64_t>::max();
                    c.min_lane.copy_(c.values);
                    // Scalar masked_fill avoids constructing a device scalar tensor.
                    c.min_lane.masked_fill_(mask->logical_not(), sentinel);
                    at::amin_out(c.minimum, c.min_lane, {}, false);
                } else at::amin_out(c.minimum, c.values, {}, false);
            }
            if (c.need_max) {
                if (mask) {
                    const auto sentinel = c.type == TQEX_BATCH_SCALAR_INT32 ?
                        int64_t(std::numeric_limits<int32_t>::min()) : std::numeric_limits<int64_t>::min();
                    c.max_lane.copy_(c.values);
                    c.max_lane.masked_fill_(mask->logical_not(), sentinel);
                    at::amax_out(c.maximum, c.max_lane, {}, false);
                } else at::amax_out(c.maximum, c.values, {}, false);
            }
        }
    }
    for (size_t i = 0; i < s.specs.size(); ++i) {
        const auto &spec = s.specs[i];
        auto value = s.output[0][i];
        auto validity_count = s.output[1][i];
        if (spec.kind == TQEX_AGGREGATE_KIND_COUNT_STAR) {
            value.copy_(s.selected_count); validity_count.copy_(s.selected_count);
        } else {
            const auto &c = s.sources[s.source_for_spec[i]];
            value.copy_(spec.kind == TQEX_AGGREGATE_KIND_MIN ? c.minimum :
                        spec.kind == TQEX_AGGREGATE_KIND_MAX ? c.maximum :
                        (spec.kind == TQEX_AGGREGATE_KIND_SUM || spec.kind == TQEX_AGGREGATE_KIND_AVG) ?
                        c.sum_low :
                        spec.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT ? c.distinct_count : c.count);
            validity_count.copy_(c.count);
        }
        if (!s.specs_v2.empty()) {
            auto high = s.output[2][i];
            if (spec.kind == TQEX_AGGREGATE_KIND_SUM || spec.kind == TQEX_AGGREGATE_KIND_AVG)
                high.copy_(s.sources[s.source_for_spec[i]].sum_high);
            else high.zero_();
        }
    }
}
void PackWide(__int128 value, uint64_t &lower, int64_t &upper) {
    const auto bits = static_cast<unsigned __int128>(value);
    lower = static_cast<uint64_t>(bits);
    const auto high_bits = static_cast<uint64_t>(bits >> 64);
    std::memcpy(&upper, &high_bits, sizeof(upper));
}
long double DuckDBHugeintToLongDouble(uint64_t lower, int64_t upper) {
    // Match DuckDB Hugeint::Cast<long double>, including its small-negative
    // special case. A generic __int128 cast need not use the same rounding.
    if (upper == -1)
        return -static_cast<long double>(std::numeric_limits<uint64_t>::max() - lower) - 1;
    return static_cast<long double>(lower) + static_cast<long double>(upper) *
        (static_cast<long double>(std::numeric_limits<uint64_t>::max()) + 1);
}
int64_t SumWorkspace(const tqex_prepared_ungrouped_aggregate_state &s) {
    __int128 bytes = 0;
    for (const auto &c : s.sources)
        for (const auto &t : {c.sum_low, c.sum_high, c.sum_values, c.sum_scratch})
            if (t.defined()) bytes += t.storage().nbytes();
    return CheckedBytes(bytes);
}
// Opt-in phase trace for warm prepared replay. A captured replay reports a
// single aggregated compute time, which cannot distinguish "the recorded graph
// really costs this much GPU time" from "the host spends it in per-replay
// setup, metrics checks and the synchronous export". The trace is off unless
// TQEX_PREPARED_UNGROUPED_TRACE=1 and never changes execution or accounting.
bool UngroupedTraceEnabled() {
    static const bool enabled = [] {
        const auto *setting = std::getenv("TQEX_PREPARED_UNGROUPED_TRACE");
        return setting && std::strcmp(setting, "1") == 0;
    }();
    return enabled;
}
double MicrosBetween(const std::chrono::steady_clock::time_point &start,
                     const std::chrono::steady_clock::time_point &end) {
    return std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(end - start).count();
}
#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t PoolBytes(const tqex_prepared_ungrouped_aggregate_state &s) {
    Require(c10::cuda::CUDACachingAllocator::name() == "native", "ungrouped allocator accounting unavailable");
    __int128 bytes = 0;
    const auto pool = s.graph->pool();
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    for (const auto &segment : snapshot.segments)
        if (segment.device == s.device.index() && segment.owner_private_pool_id == pool)
            bytes += segment.total_size;
    return CheckedBytes(bytes);
}
#endif
} // namespace
extern "C" uint32_t tqex_prepared_ungrouped_aggregate_c_api_version(void) {
    return TQEX_PREPARED_UNGROUPED_AGGREGATE_C_API_VERSION;
}
extern "C" uint32_t tqex_prepared_ungrouped_aggregate_v2_c_api_version(void) {
    return TQEX_PREPARED_UNGROUPED_AGGREGATE_V2_C_API_VERSION;
}
extern "C" int32_t tqex_prepared_ungrouped_aggregate_create(
    const tqex_prepared_ungrouped_aggregate_spec *specs, int64_t count, int32_t device,
    int64_t max_rows, int64_t budget, int32_t mode,
    tqex_prepared_ungrouped_aggregate_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Check(error, size, [&] {
        Require(out && specs && count > 0 && count <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_SPECS &&
                device >= -1 && device <= std::numeric_limits<c10::DeviceIndex>::max() &&
                max_rows >= 0 && max_rows <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_ROWS &&
                budget > 0 && (mode == 0 || mode == 1), "ungrouped invalid create arguments");
        bool has_distinct = false;
        for (int64_t i = 0; i < count; ++i) {
            const auto &p = specs[i];
            Require(!p.reserved && (p.kind == TQEX_AGGREGATE_KIND_COUNT_STAR ?
                p.input_slot == -1 : ((p.kind == TQEX_AGGREGATE_KIND_COUNT_VALUE ||
                p.kind == TQEX_AGGREGATE_KIND_MIN || p.kind == TQEX_AGGREGATE_KIND_MAX ||
                p.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT) &&
                p.input_slot >= 0 && (p.scalar_type == TQEX_BATCH_SCALAR_INT32 ||
                p.scalar_type == TQEX_BATCH_SCALAR_INT64))), "ungrouped invalid aggregate specification");
            has_distinct |= p.kind == TQEX_AGGREGATE_KIND_COUNT_DISTINCT;
        }
        // The count is frozen at prepare, so the input must be guaranteed
        // immutable: only the whole-table pristine resident batch qualifies.
        Require(!has_distinct || mode == TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY,
                "ungrouped COUNT(DISTINCT) requires pristine immutable input");
        if (at::get_num_threads() > 8) at::set_num_threads(8);
        TqexInitializeInteropThreadCapOnce();
        auto s = std::make_unique<tqex_prepared_ungrouped_aggregate_state>();
        s->specs.assign(specs, specs + count); s->mode = mode;
        s->max_rows = max_rows; s->budget = budget;
        s->device = device < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device));
        *out = s.release();
    });
}
extern "C" int32_t tqex_prepared_ungrouped_aggregate_create_v2(
    const tqex_prepared_ungrouped_aggregate_spec_v2 *specs, int64_t count, int32_t device,
    int64_t max_rows, int64_t budget, int32_t mode,
    tqex_prepared_ungrouped_aggregate_state **out, char *error, size_t size) {
    if (out) *out = nullptr;
    return Check(error, size, [&] {
        Require(out && specs && count > 0 && count <= TQEX_PREPARED_UNGROUPED_AGGREGATE_MAX_SPECS,
                "ungrouped invalid v2 create arguments");
        std::vector<tqex_prepared_ungrouped_aggregate_spec> compatible;
        compatible.reserve(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) {
            const auto &p = specs[i];
            const bool star = p.kind == TQEX_AGGREGATE_KIND_COUNT_STAR;
            const bool average = p.kind == TQEX_AGGREGATE_KIND_AVG;
            Require(!p.reserved && (star ? p.input_slot == -1 && p.logical_input_type == 0 :
                p.input_slot >= 0 && ((p.scalar_type == TQEX_BATCH_SCALAR_INT32 &&
                    (p.logical_input_type == 8 || p.logical_input_type == 16 || p.logical_input_type == 32)) ||
                    (p.scalar_type == TQEX_BATCH_SCALAR_INT64 && p.logical_input_type == 64))),
                "ungrouped invalid v2 logical/physical input specification");
            Require(average ? ((p.logical_input_type == 16 &&
                        p.avg_finalize == TQEX_PREPARED_UNGROUPED_AVG_DOUBLE_DIVIDE) ||
                    ((p.logical_input_type == 32 || p.logical_input_type == 64) &&
                        p.avg_finalize == TQEX_PREPARED_UNGROUPED_AVG_HUGEINT_LONG_DOUBLE_DIVIDE)) :
                    p.avg_finalize == TQEX_PREPARED_UNGROUPED_AVG_NONE,
                    "ungrouped invalid bound AVG convention");
            const auto kind = p.kind == TQEX_AGGREGATE_KIND_SUM || average ?
                TQEX_AGGREGATE_KIND_COUNT_VALUE : p.kind;
            compatible.push_back({kind, p.scalar_type, p.input_slot, 0});
        }
        tqex_prepared_ungrouped_aggregate_state *raw = nullptr;
        char diagnostic[512] = {};
        const auto status = tqex_prepared_ungrouped_aggregate_create(compatible.data(), count, device,
            max_rows, budget, mode, &raw, diagnostic, sizeof(diagnostic));
        Require(status == 0, diagnostic);
        std::unique_ptr<tqex_prepared_ungrouped_aggregate_state> s(raw);
        s->specs_v2.assign(specs, specs + count);
        for (int64_t i = 0; i < count; ++i) s->specs[i].kind = specs[i].kind;
        *out = s.release();
    });
}
extern "C" int32_t tqex_prepared_ungrouped_aggregate_prepare(
    tqex_prepared_ungrouped_aggregate_state *s, const tqex_batch_state *b,
    uint64_t snapshot, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && !s->prepare_attempted, "ungrouped invalid prepare transition");
        s->prepare_attempted = true;
        try {
            Require(snapshot != 0, "ungrouped snapshot must be nonzero");
            Batch(*s, b); Prepare(*s, *b, snapshot);
        } catch (...) { ReleasePrepared(*s); throw; }
    });
}
extern "C" int32_t tqex_prepared_ungrouped_aggregate_capture(
    tqex_prepared_ungrouped_aggregate_state *s, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && s->prepared && !s->attempted, "ungrouped invalid capture transition");
        s->attempted = true; s->fallback = true; s->ready = false; s->used_graph = false;
        Error(error, size, "UNGROUPED_CAPTURE_UNAVAILABLE");
#if defined(TQEX_HAS_CUDA_GRAPH)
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
                Require(CheckedBytes(static_cast<__int128>(s->base) + pool) <= s->budget,
                        "ungrouped capture budget exceeded");
                s->pool = pool; s->captured = true; s->fallback = false;
                Error(error, size, "");
            } catch (const std::exception &e) {
                Error(error, size, e.what());
                if (capturing) { try { s->graph->capture_end(); } catch (...) {} }
                if (s->graph) { try { s->graph->reset(); } catch (...) {} }
                s->graph.reset(); s->pool = 0;
                // No temporary captured tensor is stored in persistent fields.
                // Reset therefore releases every graph-owned allocation.
            }
        }
#endif
    });
}
extern "C" int32_t tqex_prepared_ungrouped_aggregate_replay(
    tqex_prepared_ungrouped_aggregate_state *s, const tqex_batch_state *b,
    uint64_t snapshot, char *error, size_t size) {
    if (s) { s->ready = false; s->used_graph = false; }
    const bool trace = UngroupedTraceEnabled();
    auto t_begin = std::chrono::steady_clock::now();
    auto t_wait = t_begin, t_copy = t_begin, t_replay = t_begin, t_publish = t_begin;
    bool policy_miss = false;
    const auto status = Check(error, size, [&] {
        Require(s && s->prepared && snapshot && snapshot == s->snapshot, "ungrouped snapshot/state mismatch");
        Batch(*s, b);
        Require(b->row_count == s->n, "ungrouped row count mismatch");
        for (const auto &c : s->sources) {
            const auto &column = Column(*b, c.slot, c.type);
            Require(SameTensor(c.values, column.values) && SameTensor(c.validity, column.validity),
                    "ungrouped source storage identity mismatch");
        }
        if (s->mode == TQEX_PREPARED_UNGROUPED_PRISTINE_ONLY && !b->selection_pristine) {
            policy_miss = true;
            Require(false, "UNGROUPED_SELECTION_NOT_PRISTINE");
        }
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (s->stream) {
            c10::cuda::CUDAGuard guard(s->device);
            const auto caller = c10::cuda::getCurrentCUDAStream(s->device.index());
            at::cuda::CUDAEvent before;
            before.record(caller); before.block(*s->stream);
            if (trace) t_wait = std::chrono::steady_clock::now();
            c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
            if (s->selection.defined()) s->selection.copy_(b->selection);
            if (trace) t_copy = std::chrono::steady_clock::now();
            if (s->captured) s->graph->replay(); else ReplayBody(*s);
            if (trace) t_replay = std::chrono::steady_clock::now();
            at::cuda::CUDAEvent after;
            after.record(*s->stream); after.block(caller);
            if (trace) t_publish = std::chrono::steady_clock::now();
        } else
#endif
        {
            if (s->selection.defined()) s->selection.copy_(b->selection);
            if (trace) t_copy = std::chrono::steady_clock::now();
            ReplayBody(*s);
            if (trace) { t_replay = t_publish = std::chrono::steady_clock::now(); }
        }
        s->used_graph = s->captured; s->ready = true; ++s->replays;
    });
    if (trace) {
        const auto t_end = std::chrono::steady_clock::now();
        std::fprintf(stderr,
            "TQEX_PREPARED_UNGROUPED_TRACE phase=replay replay=%lld mode=%d graph=%d rows=%lld "
            "specs=%zu status=%d event_wait_us=%.1f selection_copy_us=%.1f replay_us=%.1f "
            "publish_us=%.1f host_total_us=%.1f\n",
            static_cast<long long>(s ? s->replays : -1), s ? s->mode : -1,
            s ? int(s->captured) : 0, s ? static_cast<long long>(s->n) : -1,
            s ? s->specs.size() : 0u, status,
            MicrosBetween(t_begin, t_wait), MicrosBetween(t_wait, t_copy),
            MicrosBetween(t_copy, t_replay), MicrosBetween(t_replay, t_publish),
            MicrosBetween(t_begin, t_end));
    }
    return policy_miss ? 2 : status;
}
extern "C" int32_t tqex_prepared_ungrouped_aggregate_export(
    tqex_prepared_ungrouped_aggregate_state *s, tqex_aggregate_result *results,
    int64_t count, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && s->ready && results && count == static_cast<int64_t>(s->specs.size()),
                "ungrouped invalid export state/buffer");
        const bool trace = UngroupedTraceEnabled();
        auto t_begin = std::chrono::steady_clock::now();
        auto t_copy = t_begin, t_sync = t_begin, t_end = t_begin;
        try {
#if defined(TQEX_HAS_CUDA_GRAPH)
            if (s->stream) {
                c10::cuda::CUDAGuard guard(s->device);
                c10::cuda::CUDAStreamGuard stream_guard(*s->stream);
                s->host_output.copy_(s->output, true);
                if (trace) t_copy = std::chrono::steady_clock::now();
                s->stream->synchronize();
                if (trace) t_sync = std::chrono::steady_clock::now();
            } else
#endif
            {
                s->host_output.copy_(s->output);
                if (trace) { t_copy = t_sync = std::chrono::steady_clock::now(); }
            }
            const auto *data = s->host_output.data_ptr<int64_t>();
            std::vector<tqex_aggregate_result> temporary(static_cast<size_t>(count));
            for (int64_t i = 0; i < count; ++i) {
                const auto valid_count = data[count + i];
                Require(valid_count >= 0 && valid_count <= s->n, "ungrouped invalid result count");
                auto &r = temporary[i];
                r.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT64;
                const auto kind = s->specs[i].kind;
                if (kind == TQEX_AGGREGATE_KIND_SUM || kind == TQEX_AGGREGATE_KIND_AVG) {
                    Require(!s->specs_v2.empty(), "ungrouped additive result requires v2");
                    const auto &c = s->sources[s->source_for_spec[i]];
                    const auto low = data[i], high = data[2 * count + i];
                    __int128 sum = low;
                    if (c.fast_sum) {
                        Require(high == 0, "ungrouped invalid fast sum high lane");
                    } else {
                        const auto count_wide = static_cast<__int128>(valid_count);
                        Require(low >= 0 && static_cast<__int128>(low) <= count_wide * 0xFFFFFFFFULL &&
                            static_cast<__int128>(high) >= count_wide * std::numeric_limits<int32_t>::min() &&
                            static_cast<__int128>(high) <= count_wide * std::numeric_limits<int32_t>::max(),
                            "ungrouped invalid wide sum limbs");
                        // Shift positive one, never a negative signed coefficient.
                        sum = static_cast<__int128>(high) * (static_cast<__int128>(1) << 32) + low;
                    }
                    Require(valid_count || sum == 0, "ungrouped nonzero empty sum");
                    uint64_t lower = 0;
                    int64_t upper = 0;
                    PackWide(sum, lower, upper);
                    r.is_null = valid_count == 0;
                    if (kind == TQEX_AGGREGATE_KIND_SUM) {
                        r.value_kind = TQEX_AGGREGATE_VALUE_KIND_INT128;
                        if (valid_count) { r.int128_lower = lower; r.int128_upper = upper; }
                    } else {
                        r.value_kind = TQEX_AGGREGATE_VALUE_KIND_FLOAT64;
                        if (valid_count) {
                            r.double_value = s->specs_v2[i].avg_finalize == TQEX_PREPARED_UNGROUPED_AVG_DOUBLE_DIVIDE ?
                                static_cast<double>(sum) / static_cast<double>(valid_count) :
                                static_cast<double>(DuckDBHugeintToLongDouble(lower, upper) /
                                                    static_cast<long double>(valid_count));
                        }
                    }
                    continue;
                }
                r.is_null = !valid_count && (kind == TQEX_AGGREGATE_KIND_MIN || kind == TQEX_AGGREGATE_KIND_MAX);
                r.int64_value = r.is_null ? 0 : data[i];
                if (kind == TQEX_AGGREGATE_KIND_COUNT_STAR || kind == TQEX_AGGREGATE_KIND_COUNT_VALUE)
                    Require(r.int64_value == valid_count, "ungrouped inconsistent count result");
            }
            std::memcpy(results, temporary.data(), temporary.size() * sizeof(tqex_aggregate_result));
            if (trace) t_end = std::chrono::steady_clock::now();
        } catch (...) { s->ready = false; s->used_graph = false; throw; }
        if (trace) {
            std::fprintf(stderr,
                "TQEX_PREPARED_UNGROUPED_TRACE phase=export replay=%lld graph=%d d2h_enqueue_us=%.1f "
                "device_sync_us=%.1f host_validate_us=%.1f host_total_us=%.1f\n",
                static_cast<long long>(s->replays), int(s->captured),
                MicrosBetween(t_begin, t_copy), MicrosBetween(t_copy, t_sync),
                MicrosBetween(t_sync, t_end), MicrosBetween(t_begin, t_end));
        }
    });
}
extern "C" int32_t tqex_prepared_ungrouped_aggregate_get_metrics(
    const tqex_prepared_ungrouped_aggregate_state *s, tqex_prepared_ungrouped_aggregate_metrics *m,
    size_t capacity, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && m && capacity >= sizeof(*m), "ungrouped invalid metrics capacity/state");
        int64_t all_valid = 0, aminmax = 0;
        for (const auto &c : s->sources) { all_valid += c.all_valid; aminmax += c.aminmax; }
        *m = {sizeof(*m), TQEX_PREPARED_UNGROUPED_AGGREGATE_C_API_VERSION,
              s->prepared, s->attempted, s->captured, s->fallback, s->used_graph, s->mode,
              s->n, static_cast<int64_t>(s->sources.size()), static_cast<int64_t>(s->specs.size()),
              all_valid, aminmax, s->replays, s->estimate, s->base, s->pool,
              CheckedBytes(static_cast<__int128>(s->base) + s->pool)};
    });
}
extern "C" int32_t tqex_prepared_ungrouped_aggregate_get_sum_metrics(
    const tqex_prepared_ungrouped_aggregate_state *s, tqex_prepared_ungrouped_aggregate_sum_metrics *m,
    size_t capacity, char *error, size_t size) {
    return Check(error, size, [&] {
        Require(s && !s->specs_v2.empty() && m && capacity >= sizeof(*m),
                "ungrouped invalid sum metrics capacity/state");
        int64_t sources = 0, int32_fast = 0, int64_fast = 0, wide = 0, averages = 0;
        for (const auto &c : s->sources) {
            if (!c.need_sum) continue;
            ++sources;
            if (!c.fast_sum) ++wide;
            else if (c.type == TQEX_BATCH_SCALAR_INT32) ++int32_fast;
            else ++int64_fast;
        }
        for (const auto &p : s->specs_v2) averages += p.kind == TQEX_AGGREGATE_KIND_AVG;
        const auto export_bytes = s->output.defined() ?
            CheckedBytes(static_cast<__int128>(s->output.numel()) * s->output.element_size()) : 0;
        *m = {sizeof(*m), TQEX_PREPARED_UNGROUPED_AGGREGATE_V2_C_API_VERSION,
              sources, int32_fast, int64_fast, wide, averages, SumWorkspace(*s), export_bytes};
    });
}
extern "C" void tqex_prepared_ungrouped_aggregate_destroy(tqex_prepared_ungrouped_aggregate_state *s) { delete s; }
