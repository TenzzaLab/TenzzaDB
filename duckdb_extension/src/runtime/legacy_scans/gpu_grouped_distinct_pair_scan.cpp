// SPDX-License-Identifier: Apache-2.0
// Resident GPU Grouped Distinct & Pair Heavy-Hitter TCR Executors (strict -std=c++11).
#include "runtime/legacy_scans/gpu_grouped_distinct_pair_scan_internal.hpp"
#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

namespace {

static Value TqexResHugeintFromSplit128(int64_t hi, int64_t lo) {
    const __int128 sum128 =
        (static_cast<__int128>(hi) << 32) + static_cast<__int128>(lo);
    const int64_t upper = static_cast<int64_t>(sum128 >> 64);
    const uint64_t lower = static_cast<uint64_t>(sum128);
    return Value::HUGEINT(hugeint_t(upper, lower));
}

static Value TqexResAvgFromSplit128(int64_t hi, int64_t lo, uint64_t n) {
    const __int128 sum128 =
        (static_cast<__int128>(hi) << 32) + static_cast<__int128>(lo);
    return Value::DOUBLE(static_cast<double>(sum128) / static_cast<double>(n));
}

} // namespace

bool TryResIntDistinctScan(ExecutionContext &ctx, const NativePlan &p,
                                  const TqexExecutionSourceStateShared &state,
                                  idx_t key, const LogicalType &key_type,
                                  idx_t dis,
                                  idx_t sum, const LogicalType &sum_type,
                                  idx_t avg, const LogicalType &avg_type,
                                  bool order_by_count_star, DataChunk &out) {
    if (!p.scan || !p.scan->bind_data || !p.aggregate_backend ||
        state.resident_cache_hit || p.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        GroupedAggregateSourceOffset(p) != 1 ||
        p.grouped_limit < 1 || p.grouped_offset < 0) {
        return false;
    }
    const int64_t win64 = p.grouped_limit + p.grouped_offset;
    if (win64 < 1 || win64 > 1024) {
        return false;
    }
    for (idx_t j = 0; j < p.grouped_output_sources.size(); ++j) {
        if (p.grouped_output_sources[j] > p.grouped_aggregates.size()) {
            return false;
        }
    }

    if (!TqexGpuStoreEnabled()) {
        return false;
    }
    const tqex_gpu_store::GpuColumnStoreAPI *store =
        NativeAggregateBackend::IsFastScanReadyNow()
            ? p.aggregate_backend.Metadata()->GpuColumnStoreAPI()
            : nullptr;
    if (store && !store->res_fixed_grouped_distinct_i64) {
        return false;
    }

    const auto &scan = *p.scan;
    if (!scan.projection_ids.empty() || scan.column_ids.size() != scan.output_types.size()) {
        return false;
    }
    TableScanBindData &bind = scan.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) {
        return false;
    }
    DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
        return false;
    }
    const uint64_t total_rows = TqexGetTableTotalRows(ctx.client, dt);
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    if (key >= scan.column_ids.size() || dis >= scan.column_ids.size() ||
        scan.column_ids[key].IsVirtualColumn() || scan.column_ids[dis].IsVirtualColumn()) {
        return false;
    }
    const StorageIndex key_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[key]);
    const StorageIndex dis_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[dis]);
    const LogicalType &dis_type = scan.output_types[dis];

    const bool has_sum = (sum != DConstants::INVALID_INDEX);
    const bool has_avg = (avg != DConstants::INVALID_INDEX);
    StorageIndex sum_si;
    StorageIndex avg_si;
    if (has_sum) {
        if (sum >= scan.column_ids.size() || scan.column_ids[sum].IsVirtualColumn()) {
            return false;
        }
        sum_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[sum]);
    }
    if (has_avg) {
        if (avg >= scan.column_ids.size() || scan.column_ids[avg].IsVirtualColumn()) {
            return false;
        }
        avg_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[avg]);
    }

    const uint64_t th = TqexGpuTableHash(dt);

    std::vector<GpuFixedCompColSpec> fixed_cols;
    fixed_cols.reserve(4u);
    fixed_cols.push_back(GpuFixedCompColSpec(key_si, key_type));
    fixed_cols.push_back(GpuFixedCompColSpec(dis_si, dis_type));
    if (has_sum) {
        fixed_cols.push_back(GpuFixedCompColSpec(sum_si, sum_type));
    }
    if (has_avg) {
        fixed_cols.push_back(GpuFixedCompColSpec(avg_si, avg_type));
    }
    if (!EnsureGpuFixedCompColumns(ctx.client, dt, th, total_rows, fixed_cols, store)) {
        return false;
    }
    p.aggregate_backend.Wait();
    if (!store) {
        store = p.aggregate_backend.Metadata()->GpuColumnStoreAPI();
        if (!store || !store->res_fixed_grouped_distinct_i64) {
            return false;
        }
    }

    const uint32_t key_col = static_cast<uint32_t>(key_si.GetPrimaryIndex());
    const uint32_t dis_col = static_cast<uint32_t>(dis_si.GetPrimaryIndex());
    const uint32_t sum_col =
        has_sum ? static_cast<uint32_t>(sum_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;
    const uint32_t avg_col =
        has_avg ? static_cast<uint32_t>(avg_si.GetPrimaryIndex()) : tqex_gpu_store::kNoCol;

    const unsigned window = static_cast<unsigned>(win64);
    std::vector<tqex_gpu_store::ResIntDistinctRow> groups(static_cast<size_t>(window));
    unsigned n = 0;
    const int rc = store->res_fixed_grouped_distinct_i64(
        th, total_rows, key_col, dis_col, sum_col, avg_col,
        order_by_count_star ? 1 : 0, window, groups.data(), &n);
    if (rc != 0) {
        return false;
    }

    const unsigned offset = std::min<unsigned>(static_cast<unsigned>(p.grouped_offset), n);
    const unsigned count =
        std::min<unsigned>(n - offset, static_cast<unsigned>(p.grouped_limit));
    out.SetCardinality(count);
    for (unsigned i = 0; i < count; ++i) {
        const tqex_gpu_store::ResIntDistinctRow &g = groups[offset + i];
        for (idx_t j = 0; j < p.grouped_output_sources.size(); ++j) {
            const idx_t s = p.grouped_output_sources[j];
            Value value;
            if (s == 0) {
                value = g.key_is_null ? Value(key_type) : GroupedKeyValue(key_type, g.key);
            } else {
                switch (p.grouped_aggregates[s - 1].backend_spec.kind) {
                case TQEX_GROUPED_AGGREGATE_KIND_COUNT_STAR:
                    value = Value::BIGINT(static_cast<int64_t>(g.rows));
                    break;
                case TQEX_GROUPED_AGGREGATE_KIND_COUNT_DISTINCT:
                    value = Value::BIGINT(static_cast<int64_t>(g.distinct));
                    break;
                case TQEX_GROUPED_AGGREGATE_KIND_SUM:
                    value = g.sum_n ? TqexResHugeintFromSplit128(g.sum_hi, g.sum_lo)
                                    : Value(LogicalType::HUGEINT);
                    break;
                default:
                    value = g.avg_n
                                ? TqexResAvgFromSplit128(g.avg_sum_hi, g.avg_sum_lo, g.avg_n)
                                : Value(LogicalType::DOUBLE);
                    break;
                }
            }
            out.SetValue(j, i, value);
        }
    }
    if (std::getenv("TQEX_INT_DISTINCT_TRACE")) {
        std::fprintf(stderr, "TQEX_RES_INT_DISTINCT complete groups_returned=%u\n", count);
    }
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "grouped_fixed_distinct_topn");
    }
    return true;
}

bool TryResPairHeavyScan(ExecutionContext &ctx, const NativePlan &p,
                                const TqexExecutionSourceStateShared &state,
                                const TlPairHeavyLayout &layout, DataChunk &out) {
    if (!p.scan || !p.scan->bind_data || !p.aggregate_backend ||
        state.resident_cache_hit || p.cuda_graph_policy == TqexFusionPolicy::REQUIRED ||
        !p.scan->projection_ids.empty() ||
        p.grouped_limit < 1 || p.grouped_offset < 0) {
        return false;
    }
    const int64_t win64 = p.grouped_limit + p.grouped_offset;
    if (win64 < 1 || win64 > 1024) {
        return false;
    }
    for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
        if (p.grouped_output_sources[col] >= 5) {
            return false;
        }
    }

    if (!TqexGpuStoreEnabled()) {
        return false;
    }
    const tqex_gpu_store::GpuColumnStoreAPI *store =
        NativeAggregateBackend::IsFastScanReadyNow()
            ? p.aggregate_backend.Metadata()->GpuColumnStoreAPI()
            : nullptr;
    if (store && !store->res_pair_heavy_agg) {
        return false;
    }

    const auto &scan = *p.scan;
    TableScanBindData &bind = scan.bind_data->Cast<TableScanBindData>();
    if (!bind.table.IsDuckTable()) {
        return false;
    }
    DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
    if (!TqexIsReadOnlyCheckpointedTable(ctx.client, dt)) {
        return false;
    }
    const uint64_t total_rows = TqexGetTableTotalRows(ctx.client, dt);
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    if (layout.key0 >= scan.column_ids.size() || layout.key1 >= scan.column_ids.size() ||
        layout.sum >= scan.column_ids.size() || layout.avg >= scan.column_ids.size() ||
        scan.column_ids[layout.key0].IsVirtualColumn() ||
        scan.column_ids[layout.key1].IsVirtualColumn() ||
        scan.column_ids[layout.sum].IsVirtualColumn() ||
        scan.column_ids[layout.avg].IsVirtualColumn()) {
        return false;
    }

    const StorageIndex k0_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[layout.key0]);
    const StorageIndex k1_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[layout.key1]);
    const StorageIndex sum_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[layout.sum]);
    const StorageIndex avg_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[layout.avg]);

    bool has_str_filter = false;
    StorageIndex filter_si;
    if (ScanFiltersPushed(p) || !p.string_filters.empty()) {
        if (p.string_filters.size() != 1) {
            return false;
        }
        const NativeStringFilterSpec &sf = p.string_filters[0];
        if (sf.negate || sf.kind != TQEX_STRING_PREDICATE_NE || !sf.literal.empty()) {
            return false;
        }
        const idx_t fidx = sf.input_index;
        if (fidx >= scan.column_ids.size() || scan.column_ids[fidx].IsVirtualColumn()) {
            return false;
        }
        if (dt.GetColumn(scan.column_ids[fidx].ToLogical()).GetType() != LogicalType::VARCHAR) {
            return false;
        }
        filter_si = ResolveLateFetchStorageIndex(dt, scan.column_ids[fidx]);
        has_str_filter = true;
    }

    const uint64_t th = TqexGpuTableHash(dt);

    std::vector<GpuFixedCompColSpec> fixed_cols;
    fixed_cols.reserve(4u);
    fixed_cols.push_back(GpuFixedCompColSpec(k0_si, layout.key0_type));
    fixed_cols.push_back(GpuFixedCompColSpec(k1_si, layout.key1_type));
    fixed_cols.push_back(GpuFixedCompColSpec(sum_si, layout.sum_type));
    fixed_cols.push_back(GpuFixedCompColSpec(avg_si, layout.avg_type));

    uint32_t filter_col = tqex_gpu_store::kNoCol;
    if (has_str_filter) {
        filter_col = static_cast<uint32_t>(filter_si.GetPrimaryIndex());
        std::vector<StorageIndex> str_cols;
        str_cols.push_back(filter_si);
        if (!EnsureGpuMixedCompColumns(ctx.client, dt, th, total_rows, fixed_cols, str_cols,
                                       store)) {
            return false;
        }
    } else {
        if (!EnsureGpuFixedCompColumns(ctx.client, dt, th, total_rows, fixed_cols, store)) {
            return false;
        }
    }
    p.aggregate_backend.Wait();
    if (!store) {
        store = p.aggregate_backend.Metadata()->GpuColumnStoreAPI();
        if (!store || !store->res_pair_heavy_agg) {
            return false;
        }
    }

    const unsigned window = static_cast<unsigned>(win64);
    std::vector<tqex_gpu_store::ResPairAggRow> results(static_cast<size_t>(window));
    unsigned count = 0;
    const int rc = store->res_pair_heavy_agg(
        th, total_rows,
        static_cast<uint32_t>(k0_si.GetPrimaryIndex()),
        static_cast<uint32_t>(k1_si.GetPrimaryIndex()),
        static_cast<uint32_t>(sum_si.GetPrimaryIndex()),
        static_cast<uint32_t>(avg_si.GetPrimaryIndex()),
        filter_col, window, results.data(), &count);
    if (rc != 0) {
        return false;
    }

    const unsigned offset = std::min<unsigned>(count, static_cast<unsigned>(p.grouped_offset));
    const unsigned out_n =
        std::min<unsigned>(count - offset, static_cast<unsigned>(p.grouped_limit));
    for (unsigned i = 0; i < out_n; ++i) {
        const tqex_gpu_store::ResPairAggRow &r = results[offset + i];
        Value values[5] = {
            !(r.key_valid_mask & 1u) ? Value(layout.key0_type)
                                     : GroupedKeyValue(layout.key0_type, r.key0),
            !(r.key_valid_mask & 2u) ? Value(layout.key1_type)
                                     : GroupedKeyValue(layout.key1_type, r.key1),
            Value::BIGINT(static_cast<int64_t>(r.count)),
            r.sum_n ? TqexResHugeintFromSplit128(r.sum_hi, r.sum_lo)
                    : Value(LogicalType::HUGEINT),
            r.avg_n ? TqexResAvgFromSplit128(r.avg_sum_hi, r.avg_sum_lo, r.avg_n)
                    : Value(LogicalType::DOUBLE),
        };
        for (idx_t col = 0; col < p.grouped_output_sources.size(); ++col) {
            out.SetValue(col, i, values[p.grouped_output_sources[col]]);
        }
    }
    out.SetCardinality(out_n);
    if (std::getenv("TQEX_PAIR_STATS_TRACE")) {
        std::fprintf(stderr, "TQEX_RES_PAIR_HEAVY rows_out=%u\n", out_n);
    }
    if (state.hook_state_ref) {
        state.hook_state_ref->RecordExecutionPath("fused", "grouped_pair_heavy_agg");
    }
    return true;
}

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
