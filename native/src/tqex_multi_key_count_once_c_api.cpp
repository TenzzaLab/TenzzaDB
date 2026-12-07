// SPDX-License-Identifier: Apache-2.0
#include "tqex_multi_key_count_once_c_api.h"
#include "tqex_grouped_window_c_api.h"
#include "tqex_batch_internal.hpp"
#include "tqex_numeric_order_rank_internal.hpp"
#include "tqex_exact_code_domain_internal.hpp"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kMinKeys = TQEX_MULTI_KEY_COUNT_ONCE_MIN_KEYS;
constexpr int64_t kMaxKeys = TQEX_MULTI_KEY_COUNT_ONCE_MAX_KEYS;
constexpr int64_t kMaxRows = TQEX_MULTI_KEY_COUNT_ONCE_MAX_ROWS;
constexpr int64_t kMaxLimit = TQEX_MULTI_KEY_COUNT_ONCE_MAX_LIMIT;
constexpr int64_t kMaxOffset = TQEX_MULTI_KEY_COUNT_ONCE_MAX_OFFSET;
constexpr int64_t kOutputColumns = kMaxKeys * 2 + 1;

// Opt-in one-line host-only diagnostics for ordered COUNT entry points.
// No tensor contents, reductions, synchronizations or device copies are used.
struct MultiKeyTrace {
    const char *api = "";
    int32_t status = 1;
    int32_t device_index = -1;
    int64_t input_rows = 0;
    int64_t selected_rows = -1;
    int64_t group_count = -1;
    int64_t output_rows = 0;
    int64_t limit = 0;
    int64_t offset = 0;
    bool full_packed = false;
    bool deferred_values = false;
    int64_t unpacked_keys = 0;
    struct Key {
        int32_t slot;
        int32_t scalar;
        bool numeric_rank;
        bool code_domain;
        uint64_t dictionary_id;
        int64_t dictionary_cardinality;
        int64_t order_cardinality;
        int64_t radix;
        const char *range_source = "not_requested";
        int64_t range_min = 0;
        int64_t range_max = 0;
    };
    std::vector<Key> keys;
    std::vector<int64_t> segment_products;

    ~MultiKeyTrace() noexcept {
        try {
            std::ostringstream out;
            out << "{\"tqex_multi_key_trace\":1,\"api\":\"" << api
                << "\",\"status\":" << status << ",\"device_index\":" << device_index
                << ",\"input_rows\":" << input_rows << ",\"selected_rows\":" << selected_rows
                << ",\"group_count\":" << group_count << ",\"output_rows\":" << output_rows
                << ",\"limit\":" << limit << ",\"offset\":" << offset
                << ",\"full_packed\":" << (full_packed ? "true" : "false")
                << ",\"deferred_values\":" << (deferred_values ? "true" : "false")
                << ",\"unpacked_keys\":" << unpacked_keys << ",\"keys\":[";
            for (size_t index = 0; index < keys.size(); ++index) {
                const auto &key = keys[index];
                if (index) out << ',';
                out << "{\"index\":" << index << ",\"slot\":" << key.slot
                    << ",\"scalar\":" << key.scalar
                    << ",\"numeric_rank\":" << (key.numeric_rank ? "true" : "false")
                    << ",\"code_domain\":" << (key.code_domain ? "true" : "false")
                    << ",\"dictionary_id\":" << key.dictionary_id
                    << ",\"dictionary_cardinality\":" << key.dictionary_cardinality
                    << ",\"order_cardinality\":" << key.order_cardinality
                    << ",\"radix\":" << key.radix
                    << ",\"range_source\":\"" << key.range_source << '"'
                    << ",\"range_min\":" << key.range_min
                    << ",\"range_max\":" << key.range_max << '}';
            }
            out << "],\"segment_products\":[";
            for (size_t index = 0; index < segment_products.size(); ++index) {
                if (index) out << ',';
                out << segment_products[index];
            }
            out << "]}\n";
            const auto line = out.str();
            (void)std::fwrite(line.data(), 1, line.size(), stderr);
        } catch (...) {
            // Diagnostic allocation/formatting failures must not change SQL.
        }
    }
};

static_assert(sizeof(tqex_multi_key_count_once_row) ==
                  static_cast<size_t>(kOutputColumns) * sizeof(int64_t),
              "multi-key COUNT output row must be tightly packed");

void CopyError(char *destination, size_t capacity, const std::string &message) {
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

bool SupportedScalarType(int32_t scalar_type) {
    return scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 ||
           scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 ||
           scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING;
}

void ValidateBatch(const tqex_batch_state *batch) {
    if (!batch || batch->row_count < 0 || batch->row_count > kMaxRows ||
        !batch->selection.defined() ||
        batch->selection.scalar_type() != at::kBool ||
        batch->selection.device() != batch->device ||
        batch->selection.dim() != 1 ||
        batch->selection.numel() != batch->row_count) {
        throw std::invalid_argument(
            "multi-key COUNT resident batch shape or selection is invalid");
    }
}

void ValidateSpec(const tqex_batch_state &batch,
                  const tqex_multi_key_count_once_spec &spec, int64_t minimum_keys = kMinKeys) {
    if (spec.key_count < minimum_keys || spec.key_count > kMaxKeys ||
        (spec.descending != 0 && spec.descending != 1) ||
        spec.limit < 0 || spec.limit > kMaxLimit || spec.offset < 0 ||
        spec.offset > kMaxOffset) {
        throw std::invalid_argument(
            "multi-key COUNT spec is outside its bounded contract");
    }
    for (int32_t key = 0; key < spec.key_count; ++key) {
        const auto &descriptor = spec.keys[key];
        if (descriptor.slot < 0 ||
            static_cast<size_t>(descriptor.slot) >= batch.columns.size() ||
            !SupportedScalarType(descriptor.scalar_type) ||
            (descriptor.nulls_first != 0 && descriptor.nulls_first != 1)) {
            throw std::invalid_argument(
                "multi-key COUNT key descriptor is invalid");
        }
    }
}

struct SelectedKey {
    at::Tensor values;
    at::Tensor validity;
    TqexDictionaryDomain domain;
    int32_t scalar_type = 0;
    at::Tensor order_ranks;
    int64_t rank_cardinality = 0;
    bool range_measured = false;
    bool dynamic_range = false;
    int64_t range_min = 0;
    int64_t range_max = 0;
};

SelectedKey LoadSelectedKey(
    const tqex_batch_state &batch,
    const tqex_multi_key_count_once_key &descriptor,
    const at::Tensor &selected_rows, bool preserve_width = false,
    const tqex_numeric_order_rank *numeric_rank = nullptr,
    bool defer_original_values = false,
    const tqex_exact_code_domain *code_domain = nullptr) {
    const auto &column = batch.columns[static_cast<size_t>(descriptor.slot)];
    if (!column.validity.defined() ||
        column.validity.device() != batch.device ||
        column.validity.scalar_type() != at::kBool ||
        column.validity.dim() != 1 ||
        column.validity.numel() != batch.row_count) {
        throw std::invalid_argument(
            "multi-key COUNT key validity is not row-aligned resident BOOL");
    }
    SelectedKey result;
    result.scalar_type = descriptor.scalar_type;
    result.validity = selected_rows.defined()
        ? column.validity.index_select(0, selected_rows).contiguous()
        : column.validity;
    if (descriptor.scalar_type ==
        TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING) {
        const auto domain = TqexQueryDictionaryDomain(column);
        if (column.scalar_type != TQEX_BATCH_SCALAR_STRING ||
            !column.dictionary_codes.defined() ||
            column.dictionary_codes.device() != batch.device ||
            column.dictionary_codes.scalar_type() != at::kInt ||
            column.dictionary_codes.dim() != 1 ||
            column.dictionary_codes.numel() != batch.row_count ||
            domain.id == 0 || domain.cardinality < 0 ||
            domain.semantics !=
                TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1) {
            throw std::invalid_argument(
                "multi-key COUNT string key requires authoritative exact-lex resident codes");
        }
        result.values = selected_rows.defined()
            ? column.dictionary_codes.index_select(0, selected_rows).contiguous()
            : column.dictionary_codes;
        result.domain = domain;
    } else {
        const auto expected_batch_type =
            descriptor.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32
                ? TQEX_BATCH_SCALAR_INT32
                : TQEX_BATCH_SCALAR_INT64;
        const auto expected_tensor_type =
            descriptor.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32
                ? at::kInt
                : at::kLong;
        if (column.scalar_type != expected_batch_type ||
            !column.values.defined() ||
            column.values.device() != batch.device ||
            column.values.scalar_type() != expected_tensor_type ||
            column.values.dim() != 1 ||
            column.values.numel() != batch.row_count) {
            throw std::invalid_argument(
                "multi-key COUNT numeric key resident layout is invalid");
        }
        result.values = selected_rows.defined()
            ? column.values.index_select(0, selected_rows).contiguous()
            : column.values;
    }
    if (!preserve_width && !defer_original_values) {
        result.values = result.values.to(at::kLong);
    }
    if (numeric_rank && code_domain) {
        throw std::invalid_argument("ORDER_DOMAIN_AUTHORITIES_CONFLICT");
    }
    if (code_domain) {
        if (descriptor.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32) {
            throw std::invalid_argument("EXACT_CODE_DOMAIN_UNSUPPORTED_TYPE");
        }
        const auto &codes = TqexExactCodeDomainTensor(
            code_domain, &batch, descriptor.slot, result.rank_cardinality);
        result.order_ranks = selected_rows.defined()
            ? codes.index_select(0, selected_rows) : codes;
    }
    if (numeric_rank) {
        if (descriptor.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32 &&
            descriptor.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64) {
            throw std::invalid_argument("NUMERIC_RANK_UNSUPPORTED_TYPE");
        }
        const auto &ranks = TqexNumericOrderRankTensor(
            numeric_rank, &batch, descriptor.slot, result.rank_cardinality);
        result.order_ranks = selected_rows.defined()
            ? ranks.index_select(0, selected_rows) : ranks;
    }
    if (!defer_original_values) {
        result.values = at::where(result.validity, result.values,
                                  at::zeros_like(result.values));
    }
    return result;
}

at::Tensor StableArgsort(const at::Tensor &values, const at::Tensor &order) {
    if (order.numel() <= 1) {
        return order;
    }
    auto permutation = at::argsort(values.index_select(0, order), true, -1, false);
    return order.index_select(0, permutation);
}

// Prefer declared/authoritative ranks. The bounded dynamic-range admission
// below supplies a separately checked order rank for otherwise unpacked INT64.
int64_t KeyRadix(const SelectedKey &key) {
    if (key.order_ranks.defined()) {
        return key.rank_cardinality + 1;
    }
    if (key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32) {
        return (int64_t {1} << 32) + 1;
    }
    if (key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_AUTHORITATIVE_STRING &&
        key.domain.cardinality < std::numeric_limits<int64_t>::max()) {
        return key.domain.cardinality + 1;
    }
    return 0;
}

bool CanPackCompleteKeys(const std::vector<SelectedKey> &keys) {
    int64_t product = 1;
    for (const auto &key : keys) {
        const auto radix = KeyRadix(key);
        if (radix == 0 || product > std::numeric_limits<int64_t>::max() / radix) {
            return false;
        }
        product *= radix;
    }
    return true;
}

void TryDynamicInt64Ranges(std::vector<SelectedKey> &keys) {
    if (keys.empty() || keys[0].values.numel() == 0 || CanPackCompleteKeys(keys)) return;
    std::vector<size_t> candidates;
    std::vector<at::Tensor> extrema;
    for (size_t index = 0; index < keys.size(); ++index) {
        const auto &key = keys[index];
        if (key.scalar_type != TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT64 ||
            key.order_ranks.defined()) continue;
        candidates.push_back(index);
        // Opposite NULL sentinels give min>max exactly for an all-NULL key.
        // No selected-row compaction or per-key device synchronization is used.
        extrema.push_back(std::get<0>(at::aminmax(at::where(
            key.validity, key.values, std::numeric_limits<int64_t>::max()))));
        extrema.push_back(std::get<1>(at::aminmax(at::where(
            key.validity, key.values, std::numeric_limits<int64_t>::min()))));
    }
    if (candidates.empty()) return;
    const auto host = at::stack(extrema).to(at::kCPU).contiguous();
    const auto *bounds = host.data_ptr<int64_t>();
    std::vector<int64_t> cardinalities(keys.size(), -1);
    bool representable = true;
    for (size_t index = 0; index < candidates.size(); ++index) {
        auto &key = keys[candidates[index]];
        key.range_measured = true;
        key.range_min = bounds[2 * index];
        key.range_max = bounds[2 * index + 1];
        const __int128 count = key.range_min > key.range_max ? 0 :
            static_cast<__int128>(key.range_max) - key.range_min + 1;
        if (count + 1 > std::numeric_limits<int64_t>::max()) {
            representable = false;
        } else {
            cardinalities[candidates[index]] = static_cast<int64_t>(count);
        }
    }
    // Publish only if the complete tuple can be packed, avoiding extra ranking
    // tensors when a wide key or the product still requires the original path.
    int64_t product = 1;
    for (size_t index = 0; representable && index < keys.size(); ++index) {
        const auto radix = cardinalities[index] >= 0
            ? cardinalities[index] + 1 : KeyRadix(keys[index]);
        if (radix == 0 || product > std::numeric_limits<int64_t>::max() / radix)
            representable = false;
        else product *= radix;
    }
    if (!representable) return;
    for (auto index : candidates) {
        auto &key = keys[index];
        const auto minimum = cardinalities[index] == 0 ? int64_t(0) : key.range_min;
        // Replace NULL carriers BEFORE subtraction. The host proof bounds all
        // remaining differences in [0, INT64_MAX-2], including near MIN/MAX.
        key.order_ranks = at::where(key.validity, key.values, minimum) - minimum;
        key.rank_cardinality = cardinalities[index];
        key.dynamic_range = true;
    }
}

at::Tensor KeyRank(const SelectedKey &key, bool nulls_first, int64_t radix) {
    auto rank = (key.order_ranks.defined() ? key.order_ranks : key.values).to(at::kLong);
    if (!key.order_ranks.defined() &&
        key.scalar_type == TQEX_MULTI_KEY_COUNT_ONCE_SCALAR_INT32) {
        rank = rank + (int64_t {1} << 31);
    }
    if (nulls_first) {
        rank = rank + 1;
    }
    return at::where(key.validity, rank, nulls_first ? 0 : radix - 1);
}

struct PackedOrdering {
    at::Tensor order;
    at::Tensor sorted_packed;
};

PackedOrdering PackedLexOrder(const std::vector<SelectedKey> &keys,
                          const tqex_multi_key_count_once_spec &spec,
                          at::Tensor order, MultiKeyTrace *trace = nullptr) {
    if (!order.defined()) {
        order = at::arange(keys[0].values.numel(),
                          keys[0].values.options().dtype(at::kLong));
    }
    at::Tensor packed;
    at::Tensor sorted_packed;
    int64_t product = 1;
    bool single_segment = true;
    auto flush = [&](bool final_segment = false) {
        if (packed.defined()) {
            if (trace) trace->segment_products.push_back(product);
            // Small dictionary tuples also benefit from narrow radix sorting.
            auto score = product <= std::numeric_limits<int32_t>::max()
                ? packed.to(at::kInt) : packed;
            if (final_segment && single_segment) {
                // Keep the sorted exact key as well as its permutation so
                // grouping can consume runs without gathering every key.
                auto sorted = at::sort(score.index_select(0, order), true, -1, false);
                sorted_packed = std::get<0>(sorted);
                order = order.index_select(0, std::get<1>(sorted));
            } else {
                order = StableArgsort(score, order);
            }
            packed = at::Tensor();
            product = 1;
        }
    };
    for (int64_t index = spec.key_count - 1; index >= 0; --index) {
        const auto &key = keys[static_cast<size_t>(index)];
        const auto radix = KeyRadix(key);
        if (radix == 0) {
            if (trace) ++trace->unpacked_keys;
            single_segment = false;
            flush();
            order = StableArgsort(key.values, order);
            auto null_rank = spec.keys[index].nulls_first
                ? key.validity.to(at::kByte)
                : key.validity.logical_not().to(at::kByte);
            order = StableArgsort(null_rank, order);
            continue;
        }
        if (product > std::numeric_limits<int64_t>::max() / radix) {
            single_segment = false;
            flush();
        }
        auto rank = KeyRank(key, spec.keys[index].nulls_first != 0, radix);
        packed = packed.defined() ? rank * product + packed : rank;
        product *= radix;
    }
    flush(true);
    if (trace) trace->full_packed = sorted_packed.defined();
    return {order, sorted_packed};
}

at::Tensor StableLexOrder(const std::vector<SelectedKey> &keys,
                          const tqex_multi_key_count_once_spec &spec,
                          at::Tensor order = {}, bool narrow_null_rank = false) {
    if (!order.defined()) {
        order = at::arange(keys[0].values.numel(),
                          keys[0].values.options().dtype(at::kLong));
    }
    for (int64_t key = spec.key_count - 1; key >= 0; --key) {
        const auto &component = keys[static_cast<size_t>(key)];
        order = StableArgsort(component.values, order);
        const auto rank_type = narrow_null_rank ? at::kByte : at::kLong;
        auto null_rank = spec.keys[key].nulls_first != 0
                             ? component.validity.to(rank_type)
                             : component.validity.logical_not().to(rank_type);
        order = StableArgsort(null_rank, order);
    }
    return order;
}

struct GroupedRuns {
    std::vector<at::Tensor> values;
    std::vector<at::Tensor> validity;
    at::Tensor counts;
    at::Tensor row_counts;
    at::Tensor ordered_rows;
    at::Tensor group_ids;
    // Set only by the complete packed-key path. Keep source keys and the
    // permutation alive until window selection, then gather only output rows.
    at::Tensor representative_order;
    at::Tensor group_starts;
    bool deferred_original_values = false;
};

GroupedRuns BuildGroupedRuns(
    const tqex_batch_state &batch,
    const tqex_multi_key_count_once_spec &spec,
    tqex_multi_key_count_once_domain *domains,
    const tqex_multi_key_count_once_key *distinct_value = nullptr,
    bool retain_group_map = false,
    const tqex_numeric_order_rank *const *numeric_ranks = nullptr,
    const tqex_exact_code_domain *const *code_domains = nullptr,
    MultiKeyTrace *trace = nullptr) {
    const auto long_options = at::TensorOptions().dtype(at::kLong).device(batch.device);
    const auto bool_options = at::TensorOptions().dtype(at::kBool).device(batch.device);
    // A pristine batch already denotes all rows; nonzero would synchronize CUDA
    // and materialize an identity gather for every input column.
    auto selected_rows = batch.selection_pristine && !retain_group_map
        ? at::Tensor() : batch.selection.nonzero().reshape({-1}).to(at::kLong);
    const auto selected_count = selected_rows.defined()
        ? selected_rows.numel() : batch.row_count;
    if (trace) trace->selected_rows = selected_count;
    std::vector<SelectedKey> selected_keys;
    bool defer_original_values = !retain_group_map && !distinct_value;
    selected_keys.reserve(static_cast<size_t>(spec.key_count));
    for (int32_t key = 0; key < spec.key_count; ++key) {
        auto selected = LoadSelectedKey(batch, spec.keys[key], selected_rows,
            distinct_value != nullptr, numeric_ranks ? numeric_ranks[key] : nullptr,
            defer_original_values, code_domains ? code_domains[key] : nullptr);
        domains[key] = {selected.domain.id, selected.domain.cardinality,
                        selected.domain.semantics};
        if (trace) {
            trace->keys.push_back({spec.keys[key].slot, spec.keys[key].scalar_type,
                numeric_ranks && numeric_ranks[key], code_domains && code_domains[key],
                selected.domain.id, selected.domain.cardinality, selected.rank_cardinality,
                KeyRadix(selected)});
        }
        selected_keys.push_back(std::move(selected));
    }
    if (!retain_group_map) TryDynamicInt64Ranges(selected_keys);
    if (trace) {
        for (size_t index = 0; index < selected_keys.size(); ++index) {
            const auto &key = selected_keys[index];
            auto &description = trace->keys[index];
            description.radix = KeyRadix(key);
            description.order_cardinality = key.rank_cardinality;
            if (key.range_measured) {
                description.range_source = key.dynamic_range ? "dynamic_int64" : "dynamic_rejected";
                description.range_min = key.range_min;
                description.range_max = key.range_max;
            }
        }
    }
    if (defer_original_values && !CanPackCompleteKeys(selected_keys)) {
        // Multi-segment sorting/boundary reconstruction retains its original
        // canonical INT64 inputs; raw NULL payloads must never affect ordering.
        for (auto &key : selected_keys) {
            auto wide = key.values.to(at::kLong);
            key.values = at::where(key.validity, wide, at::zeros_like(wide));
        }
        defer_original_values = false;
    }
    if (trace) trace->deferred_values = defer_original_values;
    GroupedRuns grouped;
    SelectedKey selected_value;
    if (distinct_value) {
        selected_value = LoadSelectedKey(batch, *distinct_value, selected_rows, true);
    }
    grouped.values.resize(static_cast<size_t>(spec.key_count));
    grouped.validity.resize(static_cast<size_t>(spec.key_count));
    if (selected_count == 0) {
        for (int32_t key = 0; key < spec.key_count; ++key) {
            grouped.values[key] = at::empty({0}, long_options);
            grouped.validity[key] = at::empty({0}, bool_options);
        }
        grouped.counts = at::empty({0}, long_options);
        grouped.row_counts = grouped.counts;
        grouped.ordered_rows = grouped.counts;
        grouped.group_ids = grouped.counts;
        return grouped;
    }
    at::Tensor value_order;
    if (distinct_value) {
        value_order = at::arange(selected_count, long_options);
        const auto radix = KeyRadix(selected_value);
        if (!retain_group_map && radix != 0) {
            value_order = StableArgsort(KeyRank(selected_value, false, radix), value_order);
        } else {
            value_order = StableArgsort(selected_value.values, value_order);
            value_order = StableArgsort(selected_value.validity.logical_not().to(at::kByte), value_order);
        }
    }
    // The shared grouped-window implementation retains its qualified sorting
    // path; one-shot COUNT/DISTINCT use exact packed lexicographic ranks.
    auto ordering = retain_group_map
        ? PackedOrdering{StableLexOrder(selected_keys, spec, value_order,
                                       distinct_value != nullptr), {}}
        : PackedLexOrder(selected_keys, spec, value_order, trace);
    const auto &order = ordering.order;
    if (ordering.sorted_packed.defined()) {
        // A single exact rank has the same equality and lexicographic order as
        // the complete nullable tuple. Defer key recovery until window selection.
        grouped.counts = std::get<2>(
            at::unique_consecutive(ordering.sorted_packed, false, true));
        grouped.row_counts = grouped.counts;
        auto ends = at::cumsum(grouped.row_counts, 0);
        auto starts = ends - grouped.row_counts;
        grouped.representative_order = order;
        grouped.group_starts = starts;
        grouped.deferred_original_values = defer_original_values;
        for (int32_t key = 0; key < spec.key_count; ++key) {
            grouped.validity[key] = selected_keys[key].validity;
            grouped.values[key] = selected_keys[key].values;
        }
        if (distinct_value) {
            auto values = selected_value.values.index_select(0, order);
            auto validity = selected_value.validity.index_select(0, order);
            auto first_value = at::zeros({selected_count}, bool_options);
            first_value.index_fill_(0, starts, true);
            if (selected_count > 1) {
                first_value.narrow(0, 1, selected_count - 1).logical_or_(
                    values.narrow(0, 1, selected_count - 1).ne(
                        values.narrow(0, 0, selected_count - 1))
                        .logical_or(validity.narrow(0, 1, selected_count - 1).ne(
                            validity.narrow(0, 0, selected_count - 1))));
            }
            auto prefix = at::cat({at::zeros({1}, long_options),
                at::cumsum(first_value.logical_and(validity).to(at::kLong), 0)});
            grouped.counts = prefix.index_select(0, ends) - prefix.index_select(0, starts);
        }
        return grouped;
    }
    std::vector<at::Tensor> ordered_values;
    std::vector<at::Tensor> ordered_validity;
    ordered_values.reserve(static_cast<size_t>(spec.key_count));
    ordered_validity.reserve(static_cast<size_t>(spec.key_count));
    for (int32_t key = 0; key < spec.key_count; ++key) {
        ordered_values.push_back(selected_keys[key].values.index_select(0, order));
        ordered_validity.push_back(selected_keys[key].validity.index_select(0, order));
    }
    auto boundary = at::ones({selected_count}, bool_options);
    if (selected_count > 1) {
        auto adjacent_differ = at::zeros({selected_count - 1}, bool_options);
        for (int32_t key = 0; key < spec.key_count; ++key) {
            auto left_valid = ordered_validity[key].narrow(0, 0, selected_count - 1);
            auto right_valid = ordered_validity[key].narrow(0, 1, selected_count - 1);
            adjacent_differ |= left_valid.ne(right_valid).logical_or(
                left_valid.logical_and(right_valid).logical_and(
                    ordered_values[key].narrow(0, 0, selected_count - 1).ne(
                        ordered_values[key].narrow(0, 1, selected_count - 1))));
        }
        boundary.narrow(0, 1, selected_count - 1).copy_(adjacent_differ);
    }
    auto starts = boundary.nonzero().reshape({-1}).to(at::kLong);
    auto ends = at::cat(
        {starts.narrow(0, 1, std::max<int64_t>(starts.numel() - 1, 0)),
         at::full({1}, selected_count, long_options)}, 0);
    grouped.counts = (ends - starts).contiguous();
    grouped.row_counts = grouped.counts;
    if (retain_group_map) {
        grouped.ordered_rows = selected_rows.index_select(0, order);
        grouped.group_ids = at::cumsum(boundary.to(at::kLong), 0) - 1;
    }
    if (distinct_value) {
        auto values = selected_value.values.index_select(0, order);
        auto validity = selected_value.validity.index_select(0, order);
        auto first_value = boundary.clone();
        if (selected_count > 1) {
            first_value.narrow(0, 1, selected_count - 1).logical_or_(
                values.narrow(0, 1, selected_count - 1).ne(
                    values.narrow(0, 0, selected_count - 1))
                    .logical_or(validity.narrow(0, 1, selected_count - 1).ne(
                        validity.narrow(0, 0, selected_count - 1))));
        }
        if (retain_group_map) {
            grouped.counts = at::zeros({starts.numel()}, long_options);
            grouped.counts.scatter_add_(0, grouped.group_ids,
                first_value.logical_and(validity).to(at::kLong));
        } else {
            // Segmented counts from a prefix sum avoid atomic contention in
            // large groups and do not require a per-row group-id tensor.
            auto prefix = at::cat({at::zeros({1}, long_options),
                at::cumsum(first_value.logical_and(validity).to(at::kLong), 0)});
            grouped.counts = prefix.index_select(0, ends) - prefix.index_select(0, starts);
        }
    }
    for (int32_t key = 0; key < spec.key_count; ++key) {
        grouped.validity[key] = ordered_validity[key].index_select(0, starts).contiguous();
        grouped.values[key] = at::where(
            grouped.validity[key], ordered_values[key].index_select(0, starts),
            at::zeros({starts.numel()}, long_options)).contiguous();
    }
    return grouped;
}

at::Tensor SelectGroupIndices(const GroupedRuns &groups,
                              const tqex_multi_key_count_once_spec &spec) {
    const auto group_count = groups.counts.numel();
    const auto long_options = groups.counts.options().dtype(at::kLong);
    const auto retained_count = std::min<int64_t>(group_count, spec.limit + spec.offset);
    const auto selected_count = spec.offset >= retained_count
                                    ? int64_t {0}
                                    : std::min<int64_t>(spec.limit, retained_count - spec.offset);
    if (selected_count == 0) {
        return at::empty({0}, long_options);
    }
    const auto maximum_score =
        static_cast<unsigned __int128>(kMaxRows) *
            static_cast<unsigned __int128>(group_count + 1) +
        static_cast<unsigned __int128>(group_count);
    if (maximum_score > static_cast<unsigned __int128>(
                            std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error("multi-key COUNT ordering score exceeds INT64_MAX");
    }
    auto lex_rank = at::arange(group_count, long_options);
    const auto score_base = group_count + 1;
    auto scores = spec.descending != 0
                      ? groups.counts * score_base + (group_count - lex_rank)
                      : groups.counts * score_base + lex_rank;
    auto retained = std::get<1>(
        at::topk(scores, retained_count, 0, spec.descending != 0, true));
    return retained.narrow(0, spec.offset, selected_count);
}

at::Tensor SelectPackedOutput(const GroupedRuns &groups,
                              const tqex_multi_key_count_once_spec &spec) {
    const auto selected = SelectGroupIndices(groups, spec);
    const auto selected_count = selected.numel();
    const auto long_options = groups.counts.options().dtype(at::kLong);
    if (selected_count == 0) {
        return at::empty({0, kOutputColumns}, long_options);
    }
    // Packed groups retain original selected input values; group ordinals are
    // lexicographic ranks used by TopN, not row indices into those inputs.
    const auto key_rows = groups.representative_order.defined()
        ? groups.representative_order.index_select(
              0, groups.group_starts.index_select(0, selected))
        : selected;
    std::vector<at::Tensor> columns;
    columns.reserve(static_cast<size_t>(kOutputColumns));
    const auto zeros = at::zeros({selected_count}, long_options);
    for (int64_t key = 0; key < kMaxKeys; ++key) {
        auto value = key < spec.key_count
            ? groups.values[static_cast<size_t>(key)].index_select(0, key_rows).to(at::kLong)
            : zeros;
        if (key < spec.key_count && groups.deferred_original_values) {
            value = at::where(groups.validity[static_cast<size_t>(key)]
                                  .index_select(0, key_rows), value, zeros);
        }
        columns.push_back(value);
    }
    for (int64_t key = 0; key < kMaxKeys; ++key) {
        columns.push_back(key < spec.key_count
                              ? groups.validity[static_cast<size_t>(key)]
                                    .index_select(0, key_rows).to(at::kLong)
                              : zeros);
    }
    columns.push_back(groups.counts.index_select(0, selected));
    return at::stack(columns, 1).contiguous();
}

} // namespace

extern "C" uint32_t tqex_multi_key_count_once_c_api_version(void) {
    return TQEX_MULTI_KEY_COUNT_ONCE_C_API_VERSION;
}

extern "C" int32_t tqex_multi_key_count_once_backend_available(
    int32_t device_index, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    try {
        auto device = ResolveDevice(device_index);
        auto probe = at::ones({1}, at::TensorOptions().dtype(at::kLong).device(device));
        (void)probe.sum().item<int64_t>();
        return 1;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 0;
    } catch (...) {
        CopyError(error, error_capacity, "unknown multi-key COUNT backend error");
        return 0;
    }
}

static int32_t ExportCounts(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *spec,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity,
    const tqex_multi_key_count_once_key *distinct_value,
    const tqex_numeric_order_rank *const *numeric_ranks = nullptr,
    int64_t numeric_rank_count = 0, bool ranked_api = false,
    const tqex_exact_code_domain *const *code_domains = nullptr,
    bool order_domain_api = false) {
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    std::unique_ptr<MultiKeyTrace> trace;
    try {
        const auto *trace_setting = std::getenv("TQEX_MULTI_KEY_TRACE");
        if (trace_setting && std::strcmp(trace_setting, "1") == 0) {
            try {
                trace = std::make_unique<MultiKeyTrace>();
                trace->keys.reserve(kMaxKeys);
                trace->segment_products.reserve(kMaxKeys);
                trace->api = order_domain_api ? "ordered_with_order_domains"
                    : ranked_api ? "ordered_with_numeric_ranks"
                    : distinct_value ? "ordered_distinct" : "ordered";
            } catch (...) {
                trace.reset();
            }
        }
        if (!spec || !written || !domains) {
            throw std::invalid_argument(
                "multi-key COUNT spec, domains, and written output must not be null");
        }
        if (output_capacity < 0 || domain_capacity < spec->key_count) {
            throw std::invalid_argument("multi-key COUNT output capacity is too small");
        }
        ValidateBatch(batch);
        ValidateSpec(*batch, *spec);
        if (trace) {
            trace->device_index = batch->device_index;
            trace->input_rows = batch->row_count;
            trace->limit = spec->limit;
            trace->offset = spec->offset;
        }
        if (ranked_api && (!numeric_ranks || numeric_rank_count != spec->key_count)) {
            throw std::invalid_argument("NUMERIC_RANK_ARRAY_INVALID");
        }
        if (order_domain_api && ((!numeric_ranks && !code_domains) ||
                                numeric_rank_count != spec->key_count)) {
            throw std::invalid_argument("ORDER_DOMAIN_ARRAY_INVALID");
        }
        if (distinct_value &&
            (distinct_value->slot < 0 ||
             static_cast<size_t>(distinct_value->slot) >= batch->columns.size() ||
             !SupportedScalarType(distinct_value->scalar_type) ||
             (distinct_value->nulls_first != 0 && distinct_value->nulls_first != 1))) {
            throw std::invalid_argument("multi-key DISTINCT value descriptor is invalid");
        }
        for (int32_t key = 0; key < spec->key_count; ++key) {
            domains[key] = {};
        }
        auto grouped = BuildGroupedRuns(*batch, *spec, domains, distinct_value, false,
                                        numeric_ranks, code_domains, trace.get());
        if (trace) trace->group_count = grouped.counts.numel();
        auto selected = SelectPackedOutput(grouped, *spec);
        const auto selected_count = selected.size(0);
        if (output_capacity < selected_count || (selected_count > 0 && !rows)) {
            throw std::invalid_argument("multi-key COUNT row capacity is too small");
        }
        if (selected_count > 0) {
            auto host = selected.to(at::kCPU).contiguous();
            std::memcpy(rows, host.data_ptr<int64_t>(),
                        static_cast<size_t>(selected_count) *
                            sizeof(tqex_multi_key_count_once_row));
        }
        *written = selected_count;
        if (trace) {
            trace->status = 0;
            trace->output_rows = selected_count;
        }
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native multi-key COUNT error");
        return 1;
    }
}

extern "C" int32_t tqex_multi_key_count_once_export_ordered(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *spec,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity) {
    return ExportCounts(batch, spec, rows, output_capacity, domains,
                        domain_capacity, written, error, error_capacity, nullptr);
}

extern "C" int32_t tqex_multi_key_count_once_export_ordered_with_numeric_ranks(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *spec,
    const tqex_numeric_order_rank *const *numeric_ranks, int64_t numeric_rank_count,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity) {
    return ExportCounts(batch, spec, rows, output_capacity, domains,
                        domain_capacity, written, error, error_capacity, nullptr,
                        numeric_ranks, numeric_rank_count, true);
}

extern "C" int32_t tqex_multi_key_count_once_export_ordered_with_order_domains(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *spec,
    const tqex_numeric_order_rank *const *numeric_ranks,
    const tqex_exact_code_domain *const *code_domains, int64_t order_domain_count,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity) {
    return ExportCounts(batch, spec, rows, output_capacity, domains, domain_capacity,
                        written, error, error_capacity, nullptr, numeric_ranks,
                        order_domain_count, false, code_domains, true);
}

extern "C" int32_t tqex_multi_key_count_once_export_unordered_bounded(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *spec,
    const tqex_numeric_order_rank *const *numeric_ranks, int64_t numeric_rank_count,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity) {
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    auto miss = [&](const char *reason) {
        CopyError(error, error_capacity, reason);
        return int32_t {2};
    };
    try {
        if (!spec || !written || !domains || output_capacity < 0 ||
            domain_capacity < spec->key_count) {
            throw std::invalid_argument("unordered COUNT outputs or spec are invalid");
        }
        ValidateBatch(batch);
        ValidateSpec(*batch, *spec);
        if ((numeric_ranks && numeric_rank_count != spec->key_count) ||
            (!numeric_ranks && numeric_rank_count != 0)) {
            throw std::invalid_argument("NUMERIC_RANK_ARRAY_INVALID");
        }
        if (!batch->selection_pristine) {
            return miss("UNORDERED_COUNT_SELECTION_NOT_PRISTINE");
        }
        const auto requested_count = spec->limit + spec->offset;
        if (requested_count > 64) {
            return miss("UNORDERED_COUNT_WINDOW_TOO_LARGE");
        }
        std::vector<SelectedKey> keys;
        const auto validation_rows = spec->limit == 0
            ? at::empty({0}, at::TensorOptions().dtype(at::kLong).device(batch->device))
            : at::Tensor();
        for (int32_t key = 0; key < spec->key_count; ++key) {
            keys.push_back(LoadSelectedKey(*batch, spec->keys[key], validation_rows, true,
                numeric_ranks ? numeric_ranks[key] : nullptr, true));
            const auto &domain = keys.back().domain;
            domains[key] = {domain.id, domain.cardinality, domain.semantics};
        }
        if (spec->limit == 0 || batch->row_count == 0) {
            return 0;
        }
        int64_t product = 1;
        for (const auto &key : keys) {
            const auto radix = KeyRadix(key);
            if (radix == 0 || product > std::numeric_limits<int64_t>::max() / radix) {
                return miss("UNORDERED_COUNT_KEY_NOT_FULLY_PACKABLE");
            }
            product *= radix;
        }
        at::Tensor packed;
        for (int32_t key = 0; key < spec->key_count; ++key) {
            const auto radix = KeyRadix(keys[key]);
            auto rank = KeyRank(keys[key], spec->keys[key].nulls_first != 0, radix);
            packed = packed.defined() ? packed * radix + rank : rank;
        }
        // Prefix candidates only identify keys; all counts below read the
        // complete input. Exhausted prefix without enough candidates is a miss.
        at::Tensor candidates;
        at::Tensor representatives;
        for (const int64_t requested_prefix : {64, 256, 1024, 4096}) {
            const auto prefix_count = std::min<int64_t>(batch->row_count, requested_prefix);
            auto sorted = at::sort(packed.narrow(0, 0, prefix_count), true, -1, false);
            auto runs = at::unique_consecutive(std::get<0>(sorted), false, true);
            auto unique = std::get<0>(runs);
            const auto group_count = unique.numel();
            if (group_count >= requested_count || prefix_count == batch->row_count) {
                const auto output_count = std::min<int64_t>(spec->limit,
                    std::max<int64_t>(0, group_count - spec->offset));
                if (output_count == 0) {
                    return 0;
                }
                candidates = unique.narrow(0, spec->offset, output_count);
                auto counts = std::get<2>(runs);
                auto starts = at::cumsum(counts, 0) - counts;
                representatives = std::get<1>(sorted).index_select(
                    0, starts.narrow(0, spec->offset, output_count));
                break;
            }
        }
        if (!candidates.defined()) {
            return miss("UNORDERED_COUNT_PREFIX_INSUFFICIENT");
        }
        const auto output_count = candidates.numel();
        if (output_capacity < output_count || !rows) {
            throw std::invalid_argument("unordered COUNT row capacity is too small");
        }
        // Bound the equality and ATen's promoted reduction input together:
        // each block uses <=8*N BOOL + <=8*N INT32 logical elements. N is
        // bounded far below INT32_MAX; only the small count output needs INT64.
        std::vector<at::Tensor> count_parts;
        for (int64_t first = 0; first < output_count; first += 8) {
            const auto size = std::min<int64_t>(8, output_count - first);
            count_parts.push_back(packed.unsqueeze(0)
                .eq(candidates.narrow(0, first, size).unsqueeze(1))
                .sum(at::IntArrayRef {1}, false, at::kInt).to(at::kLong));
        }
        auto counts = at::cat(count_parts);
        const auto zeros = at::zeros({output_count}, packed.options().dtype(at::kLong));
        std::vector<at::Tensor> columns;
        for (int64_t key = 0; key < kMaxKeys; ++key) {
            columns.push_back(key < spec->key_count
                ? at::where(keys[key].validity.index_select(0, representatives),
                            keys[key].values.index_select(0, representatives).to(at::kLong), zeros)
                : zeros);
        }
        for (int64_t key = 0; key < kMaxKeys; ++key) {
            columns.push_back(key < spec->key_count
                ? keys[key].validity.index_select(0, representatives).to(at::kLong) : zeros);
        }
        columns.push_back(counts);
        auto host = at::stack(columns, 1).to(at::kCPU).contiguous();
        std::memcpy(rows, host.data_ptr<int64_t>(),
                    static_cast<size_t>(output_count) * sizeof(tqex_multi_key_count_once_row));
        *written = output_count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown native unordered COUNT error");
        return 1;
    }
}

extern "C" int32_t tqex_multi_key_count_distinct_once_export_ordered(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *spec,
    const tqex_multi_key_count_once_key *value,
    tqex_multi_key_count_once_row *rows, int64_t output_capacity,
    tqex_multi_key_count_once_domain *domains, int64_t domain_capacity,
    int64_t *written, char *error, size_t error_capacity) {
    if (!value) {
        if (written) {
            *written = 0;
        }
        CopyError(error, error_capacity, "multi-key DISTINCT value descriptor is null");
        return 1;
    }
    return ExportCounts(batch, spec, rows, output_capacity, domains,
                        domain_capacity, written, error, error_capacity, value);
}

extern "C" uint32_t tqex_grouped_window_c_api_version(void) {
    return TQEX_GROUPED_WINDOW_C_API_VERSION;
}

extern "C" int32_t tqex_grouped_window_export(
    const tqex_batch_state *batch, const tqex_multi_key_count_once_spec *grouping,
    const tqex_grouped_window_aggregate *aggregates, int32_t aggregate_count,
    int32_t order_aggregate, tqex_grouped_window_row *rows, int64_t row_capacity,
    tqex_multi_key_count_once_domain *key_domains, int64_t key_domain_capacity,
    tqex_multi_key_count_once_domain *aggregate_domains, int64_t aggregate_domain_capacity,
    int64_t *written, char *error, size_t error_capacity) {
    static_assert(sizeof(tqex_grouped_window_row) ==
        (2 * kMaxKeys + 2 * TQEX_GROUPED_WINDOW_MAX_AGGREGATES) * sizeof(int64_t),
        "grouped window output must be tightly packed");
    CopyError(error, error_capacity, "");
    if (written) {
        *written = 0;
    }
    try {
        if (!grouping || !aggregates || !written || !key_domains || !aggregate_domains ||
            aggregate_count < 1 || aggregate_count > TQEX_GROUPED_WINDOW_MAX_AGGREGATES ||
            order_aggregate < 0 || order_aggregate >= aggregate_count || row_capacity < 0 ||
            key_domain_capacity < grouping->key_count || aggregate_domain_capacity < aggregate_count) {
            throw std::invalid_argument("grouped window descriptors or capacities are invalid");
        }
        ValidateBatch(batch);
        ValidateSpec(*batch, *grouping, 1);
        const tqex_multi_key_count_once_key *distinct = nullptr;
        for (int32_t index = 0; index < aggregate_count; ++index) {
            const auto &aggregate = aggregates[index];
            aggregate_domains[index] = {};
            if (aggregate.kind == TQEX_GROUPED_WINDOW_COUNT_STAR) {
                continue;
            }
            if (aggregate.kind < TQEX_GROUPED_WINDOW_COUNT_DISTINCT ||
                aggregate.kind > TQEX_GROUPED_WINDOW_MAX || aggregate.value.slot < 0 ||
                static_cast<size_t>(aggregate.value.slot) >= batch->columns.size() ||
                !SupportedScalarType(aggregate.value.scalar_type) ||
                (aggregate.value.nulls_first != 0 && aggregate.value.nulls_first != 1)) {
                throw std::invalid_argument("grouped window aggregate is unsupported");
            }
            if (aggregate.kind == TQEX_GROUPED_WINDOW_COUNT_DISTINCT) {
                if (distinct) {
                    throw std::invalid_argument("grouped window supports one DISTINCT value");
                }
                distinct = &aggregate.value;
            }
        }
        const auto order_kind = aggregates[order_aggregate].kind;
        if (order_kind != TQEX_GROUPED_WINDOW_COUNT_STAR &&
            order_kind != TQEX_GROUPED_WINDOW_COUNT_DISTINCT) {
            throw std::invalid_argument("grouped window ordering requires a COUNT aggregate");
        }
        auto groups = BuildGroupedRuns(*batch, *grouping, key_domains, distinct, true);
        const auto group_count = groups.row_counts.numel();
        const auto long_options = groups.counts.options().dtype(at::kLong);
        const auto bool_options = groups.counts.options().dtype(at::kBool);
        std::vector<at::Tensor> values;
        std::vector<at::Tensor> validity;
        for (int32_t index = 0; index < aggregate_count; ++index) {
            const auto &aggregate = aggregates[index];
            if (aggregate.kind == TQEX_GROUPED_WINDOW_COUNT_STAR ||
                aggregate.kind == TQEX_GROUPED_WINDOW_COUNT_DISTINCT) {
                values.push_back(aggregate.kind == TQEX_GROUPED_WINDOW_COUNT_STAR
                                     ? groups.row_counts : groups.counts);
                validity.push_back(at::ones({group_count}, bool_options));
                continue;
            }
            auto input = LoadSelectedKey(*batch, aggregate.value, groups.ordered_rows, true);
            aggregate_domains[index] = {input.domain.id, input.domain.cardinality, input.domain.semantics};
            const bool minimum = aggregate.kind == TQEX_GROUPED_WINDOW_MIN;
            const bool narrow = input.values.scalar_type() == at::kInt;
            const int64_t sentinel = minimum
                ? (narrow ? int64_t(std::numeric_limits<int32_t>::max()) : std::numeric_limits<int64_t>::max())
                : (narrow ? int64_t(std::numeric_limits<int32_t>::min()) : std::numeric_limits<int64_t>::min());
            auto reduced = at::full({group_count}, sentinel, input.values.options());
            reduced.scatter_reduce_(0, groups.group_ids,
                at::where(input.validity, input.values, at::full_like(input.values, sentinel)),
                minimum ? "amin" : "amax", true);
            auto present = at::zeros({group_count}, long_options.dtype(at::kInt));
            present.scatter_reduce_(0, groups.group_ids, input.validity.to(at::kInt), "amax", true);
            auto valid = present.ne(0);
            values.push_back(at::where(valid, reduced, at::zeros_like(reduced)).to(at::kLong));
            validity.push_back(valid);
        }
        groups.counts = values[order_aggregate];
        const auto selected = SelectGroupIndices(groups, *grouping);
        const auto count = selected.numel();
        if (row_capacity < count || (count > 0 && !rows)) {
            throw std::invalid_argument("grouped window row capacity is too small");
        }
        if (count > 0) {
            std::vector<at::Tensor> columns;
            const auto zeros = at::zeros({count}, long_options);
            for (int32_t key = 0; key < kMaxKeys; ++key) {
                columns.push_back(key < grouping->key_count ? groups.values[key].index_select(0, selected) : zeros);
            }
            for (int32_t key = 0; key < kMaxKeys; ++key) {
                columns.push_back(key < grouping->key_count ? groups.validity[key].index_select(0, selected).to(at::kLong) : zeros);
            }
            for (int32_t index = 0; index < TQEX_GROUPED_WINDOW_MAX_AGGREGATES; ++index) {
                columns.push_back(index < aggregate_count ? values[index].index_select(0, selected) : zeros);
            }
            for (int32_t index = 0; index < TQEX_GROUPED_WINDOW_MAX_AGGREGATES; ++index) {
                columns.push_back(index < aggregate_count ? validity[index].index_select(0, selected).to(at::kLong) : zeros);
            }
            auto host = at::stack(columns, 1).to(at::kCPU).contiguous();
            std::memcpy(rows, host.data_ptr<int64_t>(), static_cast<size_t>(count) * sizeof(*rows));
        }
        *written = count;
        return 0;
    } catch (const std::exception &exception) {
        CopyError(error, error_capacity, ExceptionMessage(exception));
        return 1;
    } catch (...) {
        CopyError(error, error_capacity, "unknown grouped window error");
        return 1;
    }
}
