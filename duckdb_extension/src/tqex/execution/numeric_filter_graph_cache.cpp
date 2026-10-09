// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/numeric_filter_graph_cache.hpp"

#include "duckdb/common/numeric_utils.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace duckdb {
namespace tqex {
namespace {

template <class T> void Append(string &key, const T &value) {
    key.append(reinterpret_cast<const char *>(&value), sizeof(value));
}

bool AppendLiteral(string &key, const Value &value, int32_t type) {
    if (value.IsNull()) return false;
    switch (type) {
    case TQEX_FILTER_SCALAR_INT32:
        Append(key, value.DefaultCastAs(LogicalType::INTEGER).GetValue<int32_t>());
        return true;
    case TQEX_FILTER_SCALAR_DATE:
        Append(key, value.GetValue<date_t>().days);
        return true;
    case TQEX_FILTER_SCALAR_INT64:
        // Match the existing compiled-filter conversion, including scaled
        // decimal payloads that already lower to an INT64 filter lane.
        if (value.type().id() == LogicalTypeId::DECIMAL &&
            value.type().InternalType() == PhysicalType::INT64) {
            Append(key, value.GetValueUnsafe<int64_t>());
        } else {
            Append(key, value.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>());
        }
        return true;
    case TQEX_FILTER_SCALAR_TIMESTAMP:
        Append(key, value.GetValue<timestamp_t>().value);
        return true;
    case TQEX_FILTER_SCALAR_FLOAT32:
        Append(key, value.DefaultCastAs(LogicalType::FLOAT).GetValue<float>());
        return true;
    case TQEX_FILTER_SCALAR_FLOAT64:
        Append(key, value.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>());
        return true;
    default:
        return false;
    }
}

bool AppendPredicate(string &key, const NativePlan &plan, int64_t &literal_bytes) {
    literal_bytes = 0;
    Append(key, NumericCast<int64_t>(plan.filter_clauses.size()));
    Append(key, plan.filter_root_index);
    for (const auto &clause : plan.filter_clauses) {
        Append(key, clause.kind);
        Append(key, clause.column_index);
        Append(key, clause.scalar_type);
        Append(key, clause.compare_kind);
        Append(key, clause.left_index);
        Append(key, clause.right_index);
        if (clause.kind == TQEX_FILTER_CLAUSE_COMPARE) {
            const auto before = key.size();
            if (!AppendLiteral(key, clause.scalar_value, clause.scalar_type)) return false;
            literal_bytes += NumericCast<int64_t>(key.size() - before);
        } else if (clause.kind == TQEX_FILTER_CLAUSE_IN) {
            if (clause.in_values.size() > TQEX_FILTER_GRAPH_MAX_IN_VALUES) return false;
            Append(key, NumericCast<int64_t>(clause.in_values.size()));
            for (const auto &value : clause.in_values) {
                const auto before = key.size();
                if (!AppendLiteral(key, value, clause.scalar_type)) return false;
                literal_bytes += NumericCast<int64_t>(key.size() - before);
            }
        } else if (clause.kind != TQEX_FILTER_CLAUSE_AND &&
                   clause.kind != TQEX_FILTER_CLAUSE_OR &&
                   clause.kind != TQEX_FILTER_CLAUSE_IS_NULL &&
                   clause.kind != TQEX_FILTER_CLAUSE_IS_NOT_NULL) {
            return false;
        }
    }
    return true;
}

} // namespace

idx_t NativeNumericFilterGraphCache::Bytes() const {
    return reservation.Bytes();
}

string NativeFilterPredicateSignature(const NativePlan &plan,
                                      const vector<int32_t> &filter_slots) {
    string signature;
    Append(signature, NumericCast<int64_t>(filter_slots.size()));
    for (auto slot : filter_slots) Append(signature, slot);
    int64_t literal_bytes = 0;
    if (!AppendPredicate(signature, plan, literal_bytes)) return string();
    return signature;
}

bool TryApplyCachedNumericFilterGraph(
    const NativePlan &plan, tqex_batch_state *batch,
    const vector<int32_t> &resident_slots, int32_t raw_column_count,
    int64_t row_count, uint64_t snapshot_id, idx_t source_storage_budget,
    ResidentCacheLedger &ledger, shared_ptr<NativeNumericFilterGraphCache> &cache,
    int64_t max_workspace_bytes) {
    if (cache) cache->last_hit = false;
    if (!plan.aggregate_backend || !plan.filter_program || plan.fused_expression_program ||
        !batch || !snapshot_id || row_count <= 0 || row_count > TQEX_FILTER_GRAPH_MAX_ROWS ||
        raw_column_count <= 0 || plan.aggregate_backend->DeviceIndex() < 0 ||
        plan.filter_clauses.empty() || plan.filter_clauses.size() > TQEX_FILTER_GRAPH_MAX_CLAUSES ||
        max_workspace_bytes <= 0) {
        return false;
    }
    vector<int32_t> filter_slots;
    filter_slots.reserve(plan.filter_input_indices.size());
    for (auto source : plan.filter_input_indices) {
        if (source >= resident_slots.size() || resident_slots[source] < 0 ||
            resident_slots[source] >= raw_column_count) {
            return false;
        }
        filter_slots.push_back(resident_slots[source]);
    }
    if (filter_slots.empty()) return false;

    auto &backend = *plan.aggregate_backend;
    string signature;
    Append(signature, backend.ModuleIdentity());
    Append(signature, backend.DeviceIndex());
    Append(signature, snapshot_id);
    Append(signature, row_count);
    Append(signature, raw_column_count);
    Append(signature, source_storage_budget);
    Append(signature, max_workspace_bytes);
    Append(signature, NumericCast<int64_t>(filter_slots.size()));
    for (auto slot : filter_slots) Append(signature, slot);
    int64_t literal_bytes = 0;
    if (!AppendPredicate(signature, plan, literal_bytes)) return false;

    if (!cache || cache->signature != signature) {
        cache.reset();
        cache = make_shared_ptr<NativeNumericFilterGraphCache>();
        cache->signature = std::move(signature);
    }
    if (!cache->attempted) {
        cache->attempted = true;
        int64_t fixed_masks = 0, build_estimate = 0;
        if (!backend.TryEstimateNumericFilterGraph(
                *plan.filter_program, row_count, fixed_masks, build_estimate, cache->reason)) {
            return false;
        }
        const auto source_bound = static_cast<__int128>(source_storage_budget) + literal_bytes;
        // Allow a small graph pool even when the logical estimate is below
        // allocator segment granularity. This headroom is fully ledger-charged.
        constexpr int64_t capture_pool_headroom = 8LL * 1024LL * 1024LL;
        const auto requested = source_bound + std::max<__int128>(
            build_estimate, static_cast<__int128>(fixed_masks) + capture_pool_headroom);
        if (requested > max_workspace_bytes || requested > std::numeric_limits<int64_t>::max()) {
            cache->reason = "FILTER_GRAPH_CACHE_WORKSPACE_LIMIT";
            return false;
        }
        const auto budget = static_cast<int64_t>(requested);
        auto reservation = ledger.TryReserve(
            ResidentCacheClass::GROUPED_TOPN_PIPELINE, NumericCast<idx_t>(budget));
        if (!reservation.Valid()) {
            cache->reason = "FILTER_GRAPH_CACHE_LEDGER_REJECTED";
            return false;
        }
        auto program = backend.TryCreateNumericFilterGraph(
            *plan.filter_program, batch, filter_slots, snapshot_id, budget, cache->reason);
        if (!program) return false;
        if (!reservation.Shrink(NumericCast<idx_t>(program->ReservedBytes())) ||
            !reservation.Commit()) {
            cache->reason = "FILTER_GRAPH_CACHE_LEDGER_COMMIT_REJECTED";
            return false;
        }
        cache->reservation = std::move(reservation);
        cache->program = std::move(program);
    }
    if (!cache->program) return false;

    if (!backend.TryApplyNumericFilterGraph(*cache->program, *plan.filter_program, batch,
                                           filter_slots, snapshot_id, cache->reason)) {
        // An unchanged key with changed source identity is not permission to
        // keep re-capturing. Drop the program, retain the miss for this key,
        // and let the caller execute its normal native predicate this query.
        cache->program.reset();
        cache->reservation = ResidentCacheReservation();
        return false;
    }
    cache->last_hit = true;
    ++cache->replay_count;
    return true;
}

} // namespace tqex
} // namespace duckdb
