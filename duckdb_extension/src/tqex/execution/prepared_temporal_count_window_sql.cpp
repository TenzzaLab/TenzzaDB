// SPDX-License-Identifier: Apache-2.0
#include "tqex/execution/prepared_temporal_count_window_sql.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex/native_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/storage/data_table.hpp"

namespace duckdb {
namespace tqex {
namespace {
constexpr int64_t TEMPORAL_WINDOW_BUDGET = 512LL << 20;
bool AdmissionMiss(const string &reason) {
    return reason == "PREPARED_TEMPORAL_CAPABILITY_UNAVAILABLE" ||
           reason == "PREPARED_TEMPORAL_CAPTURE_UNAVAILABLE" ||
           reason == "TEMPORAL_ROW_LIMIT" || reason == "TEMPORAL_DOMAIN_TOO_WIDE" ||
           reason == "TEMPORAL_UNSAFE_FINITE_DOMAIN" ||
           reason == "TEMPORAL_PREPARE_BUDGET" || reason == "TEMPORAL_REPLAY_BUDGET" ||
           reason == "TEMPORAL_RETAINED_BUDGET";
}
} // namespace

bool TryExecutePreparedTemporalCountWindowSQL(
    const NativePlan &plan, const NativeTemporalMinuteCountShape &qualified_shape,
    const tqex_batch_state *batch, const vector<int32_t> &slots,
    int32_t raw_column_count, int64_t row_count, uint64_t snapshot_id,
    bool warm_resident, ResidentCacheLedger &ledger,
    shared_ptr<NativePreparedTemporalCountWindowCache> &cache,
    NativeTemporalCountOnceView &output, string &reason) {
    reason.clear();
    if (!warm_resident || !plan.temporal_minute_count_capable || !plan.aggregate_backend ||
        plan.aggregate_backend.Metadata()->DeviceIndex() < 0 || plan.cuda_graph_policy != TqexFusionPolicy::AUTO ||
        !batch || !snapshot_id || row_count <= 0 || row_count > TQEX_PREPARED_TEMPORAL_COUNT_MAX_ROWS) {
        reason = "PREPARED_TEMPORAL_NOT_ELIGIBLE";
        return false;
    }
    NativeTemporalMinuteCountShape shape;
    if (!TryGetNativeTemporalMinuteCountShape(plan, shape, reason)) return false;
    if (shape.timestamp_source != qualified_shape.timestamp_source ||
        shape.group_key_source != qualified_shape.group_key_source ||
        shape.count_aggregate_index != qualified_shape.count_aggregate_index)
        throw InternalException("prepared temporal qualification changed before execution");
    auto &bind = plan.scan->bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable() || bind.table.deleted ||
        !bind.table.ParentCatalog().GetAttached().IsReadOnly() ||
        !bind.table.Cast<DuckTableEntry>().GetStorage().IsRoot() ||
        row_count != NumericCast<int64_t>(TqexGetTableTotalRows(bind.table))) {
        reason = "PREPARED_TEMPORAL_SNAPSHOT_UNAVAILABLE";
        return false;
    }
    if (shape.timestamp_source >= slots.size() || slots[shape.timestamp_source] < 0 ||
        slots[shape.timestamp_source] >= raw_column_count)
        throw InternalException("prepared temporal raw timestamp slot is unavailable");
    tqex_prepared_temporal_count_window_spec spec {};
    spec.timestamp_slot = slots[shape.timestamp_source];
    spec.descending = plan.grouped_order_descending[0];
    spec.nulls_first = plan.grouped_order_nulls_first[0];
    spec.limit = plan.grouped_limit;
    spec.offset = plan.grouped_offset;
    spec.max_input_rows = row_count;
    spec.max_finite_buckets = TQEX_PREPARED_TEMPORAL_COUNT_MAX_FINITE_BUCKETS;
    spec.max_workspace_bytes = TEMPORAL_WINDOW_BUDGET;
    string signature = "prepared-temporal-minute:v1:" + std::to_string(snapshot_id);
    signature += ":backend=" + std::to_string(plan.aggregate_backend->ModuleIdentity());
    signature += ":device=" + std::to_string(plan.aggregate_backend->DeviceIndex());
    signature += ":batch=" + std::to_string(reinterpret_cast<uintptr_t>(batch));
    signature += ":source=" + std::to_string(shape.timestamp_source);
    for (int64_t value : {int64_t(spec.timestamp_slot), int64_t(raw_column_count),
                         int64_t(spec.descending), int64_t(spec.nulls_first), spec.limit, spec.offset,
                         spec.max_input_rows, spec.max_finite_buckets, spec.max_workspace_bytes}) {
        signature += ":" + std::to_string(value);
    }
    if (!cache || cache->signature != signature) {
        auto lease = ledger.TryReserve(ResidentCacheClass::GROUPED_TOPN_PIPELINE, TEMPORAL_WINDOW_BUDGET);
        if (!lease.Valid()) {
            // Ledger pressure can change. Do not memoize this transient miss.
            reason = "PREPARED_TEMPORAL_LEASE_UNAVAILABLE";
            return false;
        }
        string preparation_reason;
        auto program = plan.aggregate_backend->TryCreatePreparedTemporalCountWindow(
            spec, batch, snapshot_id, preparation_reason);
        if (!program && !AdmissionMiss(preparation_reason))
            throw ExecutorException("PREPARED_TEMPORAL_PREPARATION_FAILED: " + preparation_reason);
        auto next = make_shared_ptr<NativePreparedTemporalCountWindowCache>();
        next->signature = std::move(signature);
        next->snapshot_id = snapshot_id;
        if (program) {
            if (program->ReservedBytes() <= 0 || program->ReservedBytes() > TEMPORAL_WINDOW_BUDGET)
                throw ExecutorException("PREPARED_TEMPORAL_INVALID_RESERVATION");
            if (!lease.Shrink(NumericCast<idx_t>(program->ReservedBytes())) || !lease.Commit()) {
                reason = "PREPARED_TEMPORAL_LEASE_COMMIT_FAILED";
                return false;
            }
            next->reservation = std::move(lease);
            next->program = std::move(program);
        } else {
            // Structural/native bounded admission misses are stable for this
            // immutable input/signature. No result or selection is retained.
            next->admission_reason = std::move(preparation_reason);
        }
        cache = std::move(next);
    }
    if (!cache->program) {
        reason = cache->admission_reason;
        return false;
    }
    if (!cache->reservation.Valid() || cache->reservation.Bytes() !=
        NumericCast<idx_t>(cache->program->ReservedBytes()))
        throw InternalException("prepared temporal cache lost its matching lease");
    // No catch/fallback here: an actual replay/export failure is an error.
    const auto rows = plan.aggregate_backend->ExecutePreparedTemporalCountWindow(
        *cache->program, batch, cache->snapshot_id);
    NativeTemporalCountOnceView result;
    result.minute_buckets.reserve(rows.size());
    result.counts.reserve(rows.size());
    result.key_validity.reserve(rows.size());
    for (const auto &row : rows) {
        result.minute_buckets.push_back(row.minute_bucket);
        result.counts.push_back(row.count);
        result.key_validity.push_back(NumericCast<uint8_t>(row.key_validity));
    }
    output = std::move(result);
    reason = "PREPARED_TEMPORAL_COUNT_WINDOW_REPLAY";
    return true;
}
} // namespace tqex
} // namespace duckdb
