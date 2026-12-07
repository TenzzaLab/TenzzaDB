// SPDX-License-Identifier: Apache-2.0
#include "tqex_small_grouped_window_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_thread_config_internal.hpp"

#include <ATen/ATen.h>
#if defined(TQEX_HAS_CUDA_GRAPH)
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

struct tqex_small_grouped_window_state {
    tqex_multi_key_count_once_spec grouping{};
    std::vector<tqex_grouped_window_aggregate> aggregates;
    int32_t order = 0;
    int32_t capacity = 0;
    int64_t reserved_bytes = 0;
    at::Device device{at::kCPU};
    at::Tensor keys, key_valid, values, value_valid, selection, output;
    std::mutex mutex;
#if defined(TQEX_HAS_CUDA_GRAPH)
    std::unique_ptr<at::cuda::CUDAGraph> graph;
#endif
};

namespace {
#if defined(TQEX_HAS_CUDA_GRAPH)
int64_t GraphResidentBytes(tqex_small_grouped_window_state &state) {
    // Account private segments (including unused blocks) and the actual rounded
    // allocations backing persistent inputs. Do not charge unrelated default-pool
    // allocations or confuse live output bytes with graph-pool reservation.
    std::unordered_set<size_t> inputs;
    for (const auto &tensor :
         {state.keys, state.key_valid, state.values, state.value_valid, state.selection}) {
        inputs.insert(reinterpret_cast<size_t>(tensor.data_ptr()));
    }
    const auto pool = state.graph->pool();
    int64_t bytes = 0;
    bool found_pool = false;
    const auto add = [&](size_t size) {
        if (size > static_cast<size_t>(std::numeric_limits<int64_t>::max() - bytes))
            throw std::overflow_error("small grouped window memory accounting overflow");
        bytes += static_cast<int64_t>(size);
    };
    const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    for (const auto &segment : snapshot.segments) {
        if (segment.device != state.device.index())
            continue;
        const bool private_pool = segment.owner_private_pool_id == pool;
        if (private_pool) {
            found_pool = true;
            add(segment.total_size);
        }
        auto address = segment.address;
        for (const auto &block : segment.blocks) {
            if (block.allocated && inputs.erase(address) && !private_pool)
                add(block.size);
            address += block.size;
        }
    }
    if (!found_pool || !inputs.empty())
        throw std::runtime_error("small grouped window allocator accounting unavailable");
    return bytes;
}
#endif

void Error(char *out, size_t size, const char *message) {
    if (out && size) {
        const auto count = std::min(size - 1, std::strlen(message));
        std::memcpy(out, message, count);
        out[count] = 0;
    }
}

at::Tensor Evaluate(tqex_small_grouped_window_state &s) {
    const auto n = s.capacity;
    const auto longs = s.keys.options();
    auto positions = at::arange(n, longs);
    auto prior = positions.unsqueeze(0).lt(positions.unsqueeze(1));
    auto same = at::ones({n, n}, longs.dtype(at::kBool));
    auto less = at::zeros_like(same);
    for (int32_t key = 0; key < s.grouping.key_count; ++key) {
        auto values = s.keys.select(1, key);
        auto valid = s.key_valid.select(1, key);
        auto lv = valid.unsqueeze(1), rv = valid.unsqueeze(0);
        auto equal = lv.eq(rv).logical_and(
            lv.logical_not().logical_or(values.unsqueeze(1).eq(values.unsqueeze(0))));
        auto smaller = lv.logical_and(rv).logical_and(values.unsqueeze(1).lt(values.unsqueeze(0)));
        smaller |= s.grouping.keys[key].nulls_first ? lv.logical_not().logical_and(rv)
                                                    : lv.logical_and(rv.logical_not());
        less |= same.logical_and(smaller);
        same &= equal;
    }
    auto members = same.logical_and(s.selection.unsqueeze(0));
    auto representatives = s.selection.logical_and(members.logical_and(prior).any(1).logical_not());
    auto rank = less.logical_and(representatives.unsqueeze(1)).sum(0, false, at::kLong);
    auto counts = members.sum(1, false, at::kLong);
    std::vector<at::Tensor> values, validity;
    for (size_t index = 0; index < s.aggregates.size(); ++index) {
        const auto kind = s.aggregates[index].kind;
        auto value = s.values.select(1, index);
        auto valid = s.value_valid.select(1, index);
        auto present = members.logical_and(valid.unsqueeze(0));
        at::Tensor result, result_valid;
        if (kind == TQEX_GROUPED_WINDOW_COUNT_STAR) {
            result = counts;
            result_valid = at::ones_like(s.selection);
        } else if (kind == TQEX_GROUPED_WINDOW_COUNT_DISTINCT) {
            auto equal = value.unsqueeze(1).eq(value.unsqueeze(0));
            auto first = s.selection.logical_and(valid).logical_and(
                present.logical_and(equal).logical_and(prior).any(1).logical_not());
            result = same.logical_and(first.unsqueeze(0)).sum(1, false, at::kLong);
            result_valid = at::ones_like(s.selection);
        } else {
            const bool minimum = kind == TQEX_GROUPED_WINDOW_MIN;
            const auto sentinel =
                minimum ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min();
            auto candidates = at::where(present, value.unsqueeze(0), sentinel);
            result = minimum ? candidates.amin(1) : candidates.amax(1);
            result_valid = present.any(1);
            result = at::where(result_valid, result, 0);
        }
        values.push_back(result);
        validity.push_back(result_valid);
    }
    auto scores = values[s.order] * (n + 1) + (s.grouping.descending ? n - rank : rank);
    scores = at::where(representatives, scores,
                       s.grouping.descending ? std::numeric_limits<int64_t>::min()
                                             : std::numeric_limits<int64_t>::max());
    const auto retained = std::min<int64_t>(n, s.grouping.limit + s.grouping.offset);
    auto selected = std::get<1>(at::topk(scores, retained, 0, s.grouping.descending != 0, true));
    const auto offset = std::min<int64_t>(retained, s.grouping.offset);
    selected = selected.narrow(0, offset, retained - offset);
    std::vector<at::Tensor> columns;
    auto zeros = at::zeros({selected.numel()}, longs);
    for (int32_t key = 0; key < TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS; ++key) {
        columns.push_back(key < s.grouping.key_count
                              ? at::where(s.key_valid.select(1, key).index_select(0, selected),
                                          s.keys.select(1, key).index_select(0, selected), zeros)
                              : zeros);
    }
    for (int32_t key = 0; key < TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS; ++key) {
        columns.push_back(key < s.grouping.key_count
                              ? s.key_valid.select(1, key).index_select(0, selected).to(at::kLong)
                              : zeros);
    }
    for (size_t index = 0; index < TQEX_GROUPED_WINDOW_MAX_AGGREGATES; ++index) {
        columns.push_back(index < values.size() ? values[index].index_select(0, selected) : zeros);
    }
    for (size_t index = 0; index < TQEX_GROUPED_WINDOW_MAX_AGGREGATES; ++index) {
        columns.push_back(index < values.size()
                              ? validity[index].index_select(0, selected).to(at::kLong)
                              : zeros);
    }
    columns.push_back(representatives.index_select(0, selected).to(at::kLong));
    return at::stack(columns, 1).contiguous();
}

void ValidateDescriptor(const tqex_multi_key_count_once_key &key) {
    if (key.slot < 0 || (key.nulls_first != 0 && key.nulls_first != 1) ||
        (key.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 &&
         key.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 &&
         key.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING)) {
        throw std::invalid_argument("small grouped window descriptor is invalid");
    }
}
} // namespace

extern "C" uint32_t tqex_small_grouped_window_c_api_version(void) {
    return TQEX_SMALL_GROUPED_WINDOW_C_API_VERSION;
}

extern "C" int32_t
tqex_small_grouped_window_graph_enabled(const tqex_small_grouped_window_state *state) {
#if defined(TQEX_HAS_CUDA_GRAPH)
    return state && state->graph ? 1 : 0;
#else
    return 0;
#endif
}

extern "C" int32_t tqex_small_grouped_window_create(const tqex_multi_key_count_once_spec *grouping,
                                                    const tqex_grouped_window_aggregate *aggregates,
                                                    int32_t aggregate_count, int32_t order,
                                                    int32_t capacity, int32_t device_index,
                                                    int32_t use_graph, int64_t max_workspace_bytes,
                                                    tqex_small_grouped_window_state **state,
                                                    char *error, size_t error_capacity) {
    Error(error, error_capacity, "");
    if (state)
        *state = nullptr;
    try {
        TqexInitializeInteropThreadCapOnce();
        if (at::get_num_threads() > 8)
            at::set_num_threads(8);
        if (!state || !grouping || !aggregates || capacity < 1 || capacity > 512 ||
            grouping->key_count < 1 || grouping->key_count > 8 || aggregate_count < 1 ||
            aggregate_count > 8 || order < 0 || order >= aggregate_count || grouping->limit < 0 ||
            grouping->limit > TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT || grouping->offset < 0 ||
            grouping->offset > TQEX_MULTI_KEY_COUNT_ONCE_MAX_OFFSET ||
            (grouping->descending != 0 && grouping->descending != 1) ||
            (use_graph != 0 && use_graph != 1) || device_index < -1) {
            throw std::invalid_argument("small grouped window shape is invalid");
        }
        for (int32_t key = 0; key < grouping->key_count; ++key)
            ValidateDescriptor(grouping->keys[key]);
        for (int32_t index = 0; index < aggregate_count; ++index) {
            if (aggregates[index].kind < 1 || aggregates[index].kind > 4)
                throw std::invalid_argument("small grouped window aggregate is invalid");
            if (aggregates[index].kind != TQEX_GROUPED_WINDOW_COUNT_STAR)
                ValidateDescriptor(aggregates[index].value);
        }
        if (aggregates[order].kind != TQEX_GROUPED_WINDOW_COUNT_STAR &&
            aggregates[order].kind != TQEX_GROUPED_WINDOW_COUNT_DISTINCT)
            throw std::invalid_argument("small grouped window must order by COUNT");
        const int64_t reservation =
            int64_t(capacity) * capacity * (64 + 32 * (grouping->key_count + aggregate_count)) +
            int64_t(capacity) * (grouping->key_count + aggregate_count) * 32 +
            int64_t(capacity) * 33 * 8 + (1 << 20);
        if (max_workspace_bytes < reservation)
            throw std::invalid_argument("small grouped window workspace budget exceeded");
        auto created = std::make_unique<tqex_small_grouped_window_state>();
        created->grouping = *grouping;
        created->aggregates.assign(aggregates, aggregates + aggregate_count);
        created->order = order;
        created->capacity = capacity;
        created->reserved_bytes = reservation;
        created->device =
            device_index < 0 ? at::Device(at::kCPU) : at::Device(at::kCUDA, device_index);
        auto options = at::TensorOptions().dtype(at::kLong).device(created->device);
        created->keys = at::zeros({capacity, grouping->key_count}, options);
        created->values = at::zeros({capacity, aggregate_count}, options);
        created->key_valid = at::zeros({capacity, grouping->key_count}, options.dtype(at::kBool));
        created->value_valid = at::zeros({capacity, aggregate_count}, options.dtype(at::kBool));
        created->selection = at::zeros({capacity}, options.dtype(at::kBool));
        if (use_graph) {
#if defined(TQEX_HAS_CUDA_GRAPH)
            if (!created->device.is_cuda())
                throw std::invalid_argument("CUDA Graph requires CUDA");
            c10::cuda::CUDAGuard guard(device_index);
            c10::cuda::getCurrentCUDAStream(device_index).synchronize();
            auto stream = c10::cuda::getStreamFromPool(false, device_index);
            c10::cuda::CUDAStreamGuard stream_guard(stream);
            created->output = Evaluate(*created);
            stream.synchronize();
            created->graph = std::make_unique<at::cuda::CUDAGraph>();
            created->graph->capture_begin();
            try {
                created->output = Evaluate(*created);
            } catch (...) {
                // Preserve the evaluation error if aborting capture also fails.
                try {
                    created->graph->capture_end();
                } catch (...) {
                }
                throw;
            }
            created->graph->capture_end();
            created->reserved_bytes = std::max(reservation, GraphResidentBytes(*created));
            if (created->reserved_bytes > max_workspace_bytes)
                throw std::invalid_argument(
                    "small grouped window workspace budget exceeded after capture");
#else
            throw std::runtime_error("CUDA Graph support is unavailable");
#endif
        }
        *state = created.release();
        return 0;
    } catch (const std::exception &exception) {
        Error(error, error_capacity, exception.what());
        return 1;
    } catch (...) {
        Error(error, error_capacity, "unknown small grouped window creation error");
        return 1;
    }
}

extern "C" int64_t
tqex_small_grouped_window_reserved_bytes(const tqex_small_grouped_window_state *state) {
    return state ? state->reserved_bytes : -1;
}

extern "C" int32_t tqex_small_grouped_window_execute(
    tqex_small_grouped_window_state *state, const tqex_batch_state *batch,
    tqex_grouped_window_row *rows, int64_t row_capacity,
    tqex_multi_key_count_once_domain *key_domains, int64_t key_domain_capacity,
    tqex_multi_key_count_once_domain *aggregate_domains, int64_t aggregate_domain_capacity,
    int64_t *written, char *error, size_t error_capacity) {
    Error(error, error_capacity, "");
    if (written)
        *written = 0;
    try {
        if (!state || !batch || !written || !key_domains || !aggregate_domains ||
            batch->device != state->device || row_capacity < 0 ||
            key_domain_capacity < state->grouping.key_count ||
            aggregate_domain_capacity < static_cast<int64_t>(state->aggregates.size()) ||
            !batch->selection.defined() || batch->selection.scalar_type() != at::kBool ||
            batch->selection.device() != state->device || batch->selection.dim() != 1 ||
            batch->selection.numel() != batch->row_count) {
            throw std::invalid_argument("small grouped window execution input is invalid");
        }
        std::lock_guard<std::mutex> lock(state->mutex);
#if defined(TQEX_HAS_CUDA_GRAPH)
        std::optional<c10::cuda::CUDAGuard> device_guard;
        if (state->device.is_cuda())
            device_guard.emplace(state->device.index());
#endif
        auto selected = batch->selection.nonzero().reshape({-1});
        const auto count = selected.numel();
        if (count > state->capacity) {
            Error(error, error_capacity, "small grouped window selected rows exceed capacity");
            return 2;
        }
        // Validate all descriptors before modifying graph inputs.
        const auto column_for =
            [&](const tqex_multi_key_count_once_key &descriptor) -> const TqexBatchColumn & {
            if (static_cast<size_t>(descriptor.slot) >= batch->columns.size())
                throw std::invalid_argument("small grouped window slot is out of range");
            const auto &column = batch->columns[descriptor.slot];
            if (!column.validity.defined() || column.validity.scalar_type() != at::kBool ||
                column.validity.device() != state->device || column.validity.dim() != 1 ||
                column.validity.numel() != batch->row_count)
                throw std::invalid_argument("small grouped window validity is invalid");
            const bool string =
                descriptor.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
            const auto &data = string ? column.dictionary_codes : column.values;
            const auto expected = descriptor.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64
                                      ? at::kLong
                                      : at::kInt;
            const auto domain = TqexQueryDictionaryDomain(column);
            if (!data.defined() || data.device() != state->device || data.dim() != 1 ||
                data.numel() != batch->row_count || data.scalar_type() != expected ||
                (!string &&
                 column.scalar_type !=
                     (expected == at::kLong ? TQEX_BATCH_SCALAR_INT64 : TQEX_BATCH_SCALAR_INT32)) ||
                (string &&
                 (column.scalar_type != TQEX_BATCH_SCALAR_STRING || domain.id == 0 ||
                  domain.cardinality < 0 ||
                  domain.semantics != TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1)))
                throw std::invalid_argument("small grouped window column layout is invalid");
            return column;
        };
        for (int32_t key = 0; key < state->grouping.key_count; ++key)
            column_for(state->grouping.keys[key]);
        for (const auto &aggregate : state->aggregates)
            if (aggregate.kind != TQEX_GROUPED_WINDOW_COUNT_STAR)
                column_for(aggregate.value);
        state->selection.zero_();
        state->selection.narrow(0, 0, count).fill_(true);
        const auto load = [&](const tqex_multi_key_count_once_key &descriptor, at::Tensor &data,
                              at::Tensor &valid, int32_t index,
                              tqex_multi_key_count_once_domain &domain_out) {
            const auto &column = column_for(descriptor);
            const bool string =
                descriptor.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
            const auto &source = string ? column.dictionary_codes : column.values;
            data.select(1, index).narrow(0, 0, count).copy_(source.index_select(0, selected));
            valid.select(1, index)
                .narrow(0, 0, count)
                .copy_(column.validity.index_select(0, selected));
            const auto domain = string ? TqexQueryDictionaryDomain(column) : TqexDictionaryDomain{};
            domain_out = {domain.id, domain.cardinality, domain.semantics};
        };
        for (int32_t key = 0; key < state->grouping.key_count; ++key)
            load(state->grouping.keys[key], state->keys, state->key_valid, key, key_domains[key]);
        for (size_t index = 0; index < state->aggregates.size(); ++index) {
            aggregate_domains[index] = {};
            if (state->aggregates[index].kind != TQEX_GROUPED_WINDOW_COUNT_STAR) {
                load(state->aggregates[index].value, state->values, state->value_valid, index,
                     aggregate_domains[index]);
                if (state->aggregates[index].kind == TQEX_GROUPED_WINDOW_COUNT_DISTINCT)
                    aggregate_domains[index] = {};
            }
        }
#if defined(TQEX_HAS_CUDA_GRAPH)
        if (state->graph)
            state->graph->replay();
        else
#endif
            state->output = Evaluate(*state);
        auto host = state->output.to(at::kCPU).contiguous();
        const auto *data = host.data_ptr<int64_t>();
        int64_t real_rows = 0;
        for (int64_t index = 0; index < host.size(0); ++index)
            real_rows += data[index * 33 + 32] != 0;
        if (row_capacity < real_rows || (real_rows > 0 && !rows))
            throw std::invalid_argument("small grouped window output capacity is too small");
        for (int64_t index = 0; index < host.size(0); ++index) {
            if (data[index * 33 + 32]) {
                std::memcpy(rows + *written, data + index * 33, sizeof(*rows));
                ++*written;
            }
        }
        return 0;
    } catch (const std::exception &exception) {
        Error(error, error_capacity, exception.what());
        return 1;
    } catch (...) {
        Error(error, error_capacity, "unknown small grouped window execution error");
        return 1;
    }
}

extern "C" void tqex_small_grouped_window_destroy(tqex_small_grouped_window_state *state) {
    delete state;
}
