// SPDX-License-Identifier: Apache-2.0
// Temporary Batch-1 compilation shim isolating the 11 Batch-1 legacy .inc files
// from physical_tqex_execution.cpp until decomposed into standalone .cpp TUs.
#include "runtime/exec_shared_types.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"
#include "runtime/legacy_scans/segmented_text_cursor.hpp"
#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/common/bitpacking.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/execution/partition_info.hpp"
#include "duckdb/function/compression_function.hpp"
#include "duckdb/function/scalar/string_common.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/column_data.hpp"
#include "duckdb/storage/table/column_segment.hpp"
#include "duckdb/storage/table/column_segment_tree.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace duckdb {
namespace tqex {

namespace batch1_shim {

using TqexExecutionSourceState = duckdb::tqex::TqexExecutionSourceStateShared;
inline Value GroupedKeyValue(const LogicalType &type, int64_t group_id) {
    return duckdb::tqex::GroupedKeyValue(type, group_id);
}

// Thin adapter bridging sparse_filtered_scan.inc to ExecFlushSparseScanChunks.
class NativeScanMorsel {
public:
    NativeScanMorsel(const NativePlan &plan_p, TqexExecutionSourceState & /*state_p*/)
        : plan_(plan_p) {}
    void Append(DataChunk &chunk) { chunks_.push_back(&chunk); }
    void Flush(TqexExecutionSourceState &state) {
        ExecFlushSparseScanChunks(plan_, state, chunks_);
    }

private:
    const NativePlan &plan_;
    vector<DataChunk *> chunks_;
};

#include "tqex/execution/gpu_column_store_loader.inc"
#include "tqex/execution/numeric_count_scan.inc"
#include "tqex/execution/fixed_scan_reduce.inc"
#include "tqex/execution/gpu_grouped_distinct_pair_scan.inc"
#include "tqex/execution/int_distinct_scan.inc"
#include "tqex/execution/pair_stats_scan.inc"
#include "tqex/execution/tl_fused_scan.inc"
#include "tqex/execution/sparse_fixed_count_scan.inc"
#include "tqex/execution/sparse_filtered_scan.inc"
#include "tqex/execution/gpu_string_grouped_scan.inc"
#include "tqex/execution/gpu_filtered_topn_grouped_scan.inc"

} // namespace batch1_shim

} // namespace tqex
} // namespace duckdb

#include "runtime/legacy_scans/legacy_scan_decl.hpp"

namespace duckdb {
namespace tqex {

namespace {
std::vector<batch1_shim::GpuFixedCompColSpec> ToShimColSpecs(
    const std::vector<GpuFixedCompColSpec> &cols) {
    std::vector<batch1_shim::GpuFixedCompColSpec> out;
    out.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        out.push_back(batch1_shim::GpuFixedCompColSpec(cols[i].col_idx, cols[i].col_type));
    }
    return out;
}
} // namespace

bool TqexGpuStoreEnabled() { return batch1_shim::TqexGpuStoreEnabled(); }
uint64_t TqexGpuTableHash(DuckTableEntry &dt) { return batch1_shim::TqexGpuTableHash(dt); }
unsigned TqexGpuStoreWorkers(ClientContext &ctx, uint64_t total_rows) {
    return batch1_shim::TqexGpuStoreWorkers(ctx, total_rows);
}

bool EnsureGpuFixedColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                          const LogicalType &col_type, unsigned workers,
                          const tqex_gpu_store::GpuColumnStoreAPI *store) {
    return batch1_shim::EnsureGpuFixedColumn(ctx, dt, col_idx, col_type, workers, store);
}
bool EnsureGpuVarcharColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                            unsigned workers, const tqex_gpu_store::GpuColumnStoreAPI *store) {
    return batch1_shim::EnsureGpuVarcharColumn(ctx, dt, col_idx, workers, store);
}
bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                              uint64_t total_rows, StorageIndex col_idx,
                              const LogicalType &col_type,
                              const tqex_gpu_store::GpuColumnStoreAPI *store,
                              bool allow_fallback) {
    return batch1_shim::EnsureGpuFixedCompColumn(ctx, dt, table_hash, total_rows, col_idx, col_type,
                                                 store, allow_fallback);
}
bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                              const LogicalType &col_type,
                              const tqex_gpu_store::GpuColumnStoreAPI *store,
                              bool allow_fallback) {
    return batch1_shim::EnsureGpuFixedCompColumn(ctx, dt, col_idx, col_type, store, allow_fallback);
}
bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                               uint64_t total_rows, const std::vector<GpuFixedCompColSpec> &cols,
                               const tqex_gpu_store::GpuColumnStoreAPI *store,
                               bool allow_fallback) {
    return batch1_shim::EnsureGpuFixedCompColumns(ctx, dt, table_hash, total_rows,
                                                  ToShimColSpecs(cols), store, allow_fallback);
}
bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                               const std::vector<GpuFixedCompColSpec> &cols,
                               const tqex_gpu_store::GpuColumnStoreAPI *store,
                               bool allow_fallback) {
    return batch1_shim::EnsureGpuFixedCompColumns(ctx, dt, ToShimColSpecs(cols), store,
                                                  allow_fallback);
}
bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows, StorageIndex col_idx,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback) {
    return batch1_shim::EnsureGpuVarcharNativeCompColumn(ctx, dt, table_hash, total_rows, col_idx,
                                                         store, allow_fallback);
}
bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback) {
    return batch1_shim::EnsureGpuVarcharNativeCompColumn(ctx, dt, col_idx, store, allow_fallback);
}
bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                       uint64_t total_rows, const std::vector<StorageIndex> &cols,
                                       const tqex_gpu_store::GpuColumnStoreAPI *store,
                                       bool allow_fallback) {
    return batch1_shim::EnsureGpuVarcharNativeCompColumns(ctx, dt, table_hash, total_rows, cols,
                                                          store, allow_fallback);
}
bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                       const std::vector<StorageIndex> &cols,
                                       const tqex_gpu_store::GpuColumnStoreAPI *store,
                                       bool allow_fallback) {
    return batch1_shim::EnsureGpuVarcharNativeCompColumns(ctx, dt, cols, store, allow_fallback);
}
bool EnsureGpuMixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                               uint64_t total_rows,
                               const std::vector<GpuFixedCompColSpec> &fixed_cols,
                               const std::vector<StorageIndex> &str_cols,
                               const tqex_gpu_store::GpuColumnStoreAPI *store,
                               bool allow_fallback) {
    return batch1_shim::EnsureGpuMixedCompColumns(ctx, dt, table_hash, total_rows,
                                                  ToShimColSpecs(fixed_cols), str_cols, store,
                                                  allow_fallback);
}
bool EnsureGpuSparseRgFixed(ClientContext &ctx, RowGroupCollection &coll, uint64_t table_hash,
                            uint64_t total_rows, StorageIndex col_idx, const LogicalType &col_type,
                            const std::vector<tqex::RowGroupInfo> &surviving,
                            const tqex_gpu_store::GpuColumnStoreAPI *store) {
    return batch1_shim::EnsureGpuSparseRgFixed(ctx, coll, table_hash, total_rows, col_idx, col_type,
                                               surviving, store);
}
bool EnsureGpuSparseRgVarchar(ClientContext &ctx, RowGroupCollection &coll, uint64_t table_hash,
                              uint64_t total_rows, StorageIndex col_idx,
                              const std::vector<tqex::RowGroupInfo> &surviving,
                              const tqex_gpu_store::GpuColumnStoreAPI *store) {
    return batch1_shim::EnsureGpuSparseRgVarchar(ctx, coll, table_hash, total_rows, col_idx,
                                                 surviving, store);
}

bool TryNumericStream(ExecutionContext &ctx, const NativePlan &p,
                      TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryNumericStream(ctx, p, state, out);
}
bool TryFixedIntegerSum(ExecutionContext &ctx, const NativePlan &plan,
                        const TqexExecutionSourceStateShared &state,
                        vector<tqex_aggregate_result> &results) {
    return batch1_shim::TryFixedIntegerSum(ctx, plan, state, results);
}
bool TryFixedTemporalCount(ExecutionContext &ctx, const NativePlan &plan,
                           const TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryFixedTemporalCount(ctx, plan, state, out);
}
bool TryIntDistinctStream(ExecutionContext &ctx, const NativePlan &p,
                          TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryIntDistinctStream(ctx, p, state, out);
}
bool TryPairStatsScan(ExecutionContext &ctx, const NativePlan &p,
                      TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryPairStatsScan(ctx, p, state, out);
}
bool TryTlFixedScanReduce(ExecutionContext &ctx, const NativePlan &plan,
                          const TqexExecutionSourceStateShared &state,
                          vector<tqex_aggregate_result> &results) {
    return batch1_shim::TryTlFixedScanReduce(ctx, plan, state, results);
}
bool TryTlDistinctI64Scan(ExecutionContext &ctx, const NativePlan &plan,
                          const TqexExecutionSourceStateShared &state,
                          vector<tqex_aggregate_result> &results) {
    return batch1_shim::TryTlDistinctI64Scan(ctx, plan, state, results);
}
bool TryTlPairHeavyScan(ExecutionContext &ctx, const NativePlan &p,
                        TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryTlPairHeavyScan(ctx, p, state, out);
}
bool TryTlStringDistinctScan(ExecutionContext &ctx, const NativePlan &plan,
                             const TqexExecutionSourceStateShared &state,
                             vector<tqex_aggregate_result> &results) {
    return batch1_shim::TryTlStringDistinctScan(ctx, plan, state, results);
}
bool TryTlStringKeyAggScan(ExecutionContext &ctx, const NativePlan &p,
                           TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryTlStringKeyAggScan(ctx, p, state, out);
}
bool TryTlStringContainsCountScan(ExecutionContext &ctx, const NativePlan &plan,
                                  const TqexExecutionSourceStateShared &state,
                                  vector<tqex_aggregate_result> &results) {
    return batch1_shim::TryTlStringContainsCountScan(ctx, plan, state, results);
}
bool TryTlStreamedTextGroupedScan(ExecutionContext &ctx, const NativePlan &p,
                                  TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryTlStreamedTextGroupedScan(ctx, p, state, out);
}
bool TryTlStringCountTopNScan(ExecutionContext &ctx, const NativePlan &p,
                              TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryTlStringCountTopNScan(ctx, p, state, out);
}
bool TrySparseFixedKeyCount(ExecutionContext &context, const NativePlan &plan,
                            const TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TrySparseFixedKeyCount(context, plan, state, out);
}
bool TrySparseParallelScan(ExecutionContext &ctx, const NativePlan &plan,
                           TqexExecutionSourceStateShared &state) {
    return batch1_shim::TrySparseParallelScan(ctx, plan, state);
}
bool TryGpuStringGroupedScan(ExecutionContext &ctx, const NativePlan &p,
                             TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryGpuStringGroupedScan(ctx, p, state, out);
}
bool TryGpuPointSelect(ExecutionContext &ctx, const NativePlan &plan,
                       TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryGpuPointSelect(ctx, plan, state, out);
}
bool TryGpuFilteredTopN(ExecutionContext &ctx, const NativePlan &plan,
                        TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryGpuFilteredTopN(ctx, plan, state, out);
}
bool TryGpuSelectiveGrouped(ExecutionContext &ctx, const NativePlan &plan,
                            TqexExecutionSourceStateShared &state, DataChunk &out) {
    return batch1_shim::TryGpuSelectiveGrouped(ctx, plan, state, out);
}

} // namespace tqex
} // namespace duckdb
