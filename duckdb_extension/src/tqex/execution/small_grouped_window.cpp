// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/small_grouped_window.hpp"
#include "duckdb/common/dl.hpp"
#include "tqex/native_aggregate_backend.hpp"

#include <array>
#include <memory>
#include <utility>

namespace duckdb {
namespace tqex {

bool TryExecuteCachedSmallGroupedWindow(NativeAggregateBackend &backend,
                                        const tqex_multi_key_count_once_spec &grouping,
                                        const vector<tqex_grouped_window_aggregate> &aggregates,
                                        int32_t order, const tqex_batch_state *batch,
                                        ResidentCacheLedger &ledger,
                                        shared_ptr<NativeSmallGroupedWindowCache> &cache,
                                        NativeGroupedWindowView &result) {
    // No result caching: every replay refreshes selected inputs. Binding identity
    // covers the operator, not query text, table names or benchmark identifiers.
    string signature;
    const auto append = [&](int64_t value) { signature += std::to_string(value) + ":"; };
    append(backend.DeviceIndex());
    append(grouping.key_count);
    append(grouping.descending);
    append(grouping.limit);
    append(grouping.offset);
    append(order);
    const auto key = [&](const tqex_multi_key_count_once_key &value) {
        append(value.slot);
        append(value.scalar_type);
        append(value.nulls_first);
    };
    for (int32_t index = 0; index < grouping.key_count; ++index)
        key(grouping.keys[index]);
    append(aggregates.size());
    for (const auto &aggregate : aggregates) {
        append(aggregate.kind);
        key(aggregate.value);
    }
    if (!cache || cache->signature != signature) {
        cache.reset();
        cache = make_shared_ptr<NativeSmallGroupedWindowCache>();
        cache->signature = std::move(signature);
        constexpr idx_t budget = 64 * 1024 * 1024;
        auto reservation = ledger.TryReserve(ResidentCacheClass::GROUPED_TOPN_PIPELINE, budget);
        if (!reservation.Valid()) {
            cache->reason = "SMALL_GROUPED_WINDOW_LEDGER_REJECTED";
        } else {
            auto program = backend.TryCreateSmallGroupedWindow(grouping, aggregates, order, 256,
                                                               true, budget, cache->reason);
            if (program && reservation.Shrink(NumericCast<idx_t>(program->ReservedBytes())) &&
                reservation.Commit()) {
                cache->reservation = std::move(reservation);
                cache->program = std::move(program);
            }
        }
    }
    if (!cache->program)
        return false;
    if (!cache->program->TryExecute(batch, result)) {
        cache->reason = "SMALL_GROUPED_WINDOW_CAPACITY";
        return false;
    }
    ++cache->replay_count;
    cache->reason = "SMALL_GROUPED_WINDOW_REPLAY";
    return true;
}

NativeSmallGroupedWindowProgram::NativeSmallGroupedWindowProgram(
    shared_ptr<NativeAggregateBackend> backend_p, tqex_small_grouped_window_state *state_p,
    decltype(&tqex_small_grouped_window_execute) execute_p,
    decltype(&tqex_small_grouped_window_destroy) destroy_p, int64_t reserved_bytes_p,
    int64_t limit_p, int32_t key_count_p, int32_t aggregate_count_p)
    : backend(std::move(backend_p)), state(state_p), execute(execute_p), destroy(destroy_p),
      reserved_bytes(reserved_bytes_p), limit(limit_p), key_count(key_count_p),
      aggregate_count(aggregate_count_p) {}

NativeSmallGroupedWindowProgram::~NativeSmallGroupedWindowProgram() {
    destroy(state);
}

int64_t NativeSmallGroupedWindowProgram::ReservedBytes() const {
    return reserved_bytes;
}

bool NativeSmallGroupedWindowProgram::TryExecute(const tqex_batch_state *batch,
                                                 NativeGroupedWindowView &result) const {
    result.rows.resize(NumericCast<idx_t>(limit));
    result.key_domains.resize(key_count);
    result.aggregate_domains.resize(aggregate_count);
    std::array<char, 256> error{};
    int64_t written = 0;
    const auto status =
        execute(state, batch, result.rows.empty() ? nullptr : result.rows.data(), limit,
                result.key_domains.data(), key_count, result.aggregate_domains.data(),
                aggregate_count, &written, error.data(), error.size());
    if (status == 2) {
        result = NativeGroupedWindowView{};
        return false;
    }
    if (status != 0 || written < 0 || written > limit)
        throw ExecutorException("native small grouped window failed: " + string(error.data()));
    result.rows.resize(NumericCast<idx_t>(written));
    return true;
}

shared_ptr<NativeSmallGroupedWindowProgram> NativeAggregateBackend::TryCreateSmallGroupedWindow(
    const tqex_multi_key_count_once_spec &grouping,
    const vector<tqex_grouped_window_aggregate> &aggregates, int32_t order_aggregate,
    int32_t capacity, bool use_graph, int64_t budget, string &error) {
    error.clear();
    const auto version = reinterpret_cast<decltype(&tqex_small_grouped_window_c_api_version)>(
        dlsym(handle, "tqex_small_grouped_window_c_api_version"));
    const auto create = reinterpret_cast<decltype(&tqex_small_grouped_window_create)>(
        dlsym(handle, "tqex_small_grouped_window_create"));
    const auto execute = reinterpret_cast<decltype(&tqex_small_grouped_window_execute)>(
        dlsym(handle, "tqex_small_grouped_window_execute"));
    const auto destroy = reinterpret_cast<decltype(&tqex_small_grouped_window_destroy)>(
        dlsym(handle, "tqex_small_grouped_window_destroy"));
    const auto reserved = reinterpret_cast<decltype(&tqex_small_grouped_window_reserved_bytes)>(
        dlsym(handle, "tqex_small_grouped_window_reserved_bytes"));
    if (!version || version() != TQEX_SMALL_GROUPED_WINDOW_C_API_VERSION || !create || !execute ||
        !destroy || !reserved) {
        error = "native small grouped window capability is unavailable";
        return nullptr;
    }
    std::array<char, 256> message{};
    tqex_small_grouped_window_state *raw = nullptr;
    const auto status = create(
        &grouping, aggregates.data(), NumericCast<int32_t>(aggregates.size()), order_aggregate,
        capacity, device_index, use_graph ? 1 : 0, budget, &raw, message.data(), message.size());
    std::unique_ptr<tqex_small_grouped_window_state, decltype(destroy)> guard(raw, destroy);
    if (status != 0 || !raw) {
        error = message.data();
        return nullptr;
    }
    const auto bytes = reserved(raw);
    if (bytes < 0 || bytes > budget) {
        error = "native small grouped window returned an invalid reservation";
        return nullptr;
    }
    auto program = make_shared_ptr<NativeSmallGroupedWindowProgram>(
        shared_from_this(), raw, execute, destroy, bytes, grouping.limit, grouping.key_count,
        NumericCast<int32_t>(aggregates.size()));
    guard.release();
    return program;
}

} // namespace tqex
} // namespace duckdb
