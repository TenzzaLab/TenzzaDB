// SPDX-License-Identifier: Apache-2.0
// Frozen declarations for standalone legacy scan TUs (strict -std=c++11).
// Eliminates direct #include "*.inc" coupling inside physical_tqex_execution.cpp.
#pragma once

#include "runtime/exec_shared_types.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"
#include "tqex_gpu_column_store_c_api.h"

#include <cstdint>
#include <vector>

namespace duckdb {
namespace tqex {

// --- GPU Column Store Loader (Batch 1) ---
bool TqexGpuStoreEnabled();
uint64_t TqexGpuTableHash(DuckTableEntry &dt);
unsigned TqexGpuStoreWorkers(ClientContext &ctx, uint64_t total_rows);

bool EnsureGpuFixedColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                          const LogicalType &col_type, unsigned workers,
                          const tqex_gpu_store::GpuColumnStoreAPI *store);
bool EnsureGpuVarcharColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                            unsigned workers, const tqex_gpu_store::GpuColumnStoreAPI *store);
bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                              uint64_t total_rows, StorageIndex col_idx,
                              const LogicalType &col_type,
                              const tqex_gpu_store::GpuColumnStoreAPI *store,
                              bool allow_fallback = true);
bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                              const LogicalType &col_type,
                              const tqex_gpu_store::GpuColumnStoreAPI *store,
                              bool allow_fallback = true);
bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                               uint64_t total_rows, const std::vector<GpuFixedCompColSpec> &cols,
                               const tqex_gpu_store::GpuColumnStoreAPI *store,
                               bool allow_fallback = true);
bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                               const std::vector<GpuFixedCompColSpec> &cols,
                               const tqex_gpu_store::GpuColumnStoreAPI *store,
                               bool allow_fallback = true);
bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows, StorageIndex col_idx,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback = true);
bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback = true);
bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                       uint64_t total_rows, const std::vector<StorageIndex> &cols,
                                       const tqex_gpu_store::GpuColumnStoreAPI *store,
                                       bool allow_fallback = true);
bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                       const std::vector<StorageIndex> &cols,
                                       const tqex_gpu_store::GpuColumnStoreAPI *store,
                                       bool allow_fallback = true);
bool EnsureGpuMixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                               uint64_t total_rows,
                               const std::vector<GpuFixedCompColSpec> &fixed_cols,
                               const std::vector<StorageIndex> &str_cols,
                               const tqex_gpu_store::GpuColumnStoreAPI *store,
                               bool allow_fallback = true);
bool EnsureGpuSparseRgFixed(ClientContext &ctx, RowGroupCollection &coll, uint64_t table_hash,
                            uint64_t total_rows, StorageIndex col_idx, const LogicalType &col_type,
                            const std::vector<tqex::RowGroupInfo> &surviving,
                            const tqex_gpu_store::GpuColumnStoreAPI *store);
bool EnsureGpuSparseRgFixed(ClientContext &ctx, const tqex::RowGroupCollectionView &rg_view,
                            uint64_t table_hash, uint64_t total_rows, StorageIndex col_idx,
                            const LogicalType &col_type,
                            const std::vector<tqex::RowGroupInfo> &surviving,
                            const tqex_gpu_store::GpuColumnStoreAPI *store);
bool EnsureGpuSparseRgVarchar(ClientContext &ctx, RowGroupCollection &coll, uint64_t table_hash,
                              uint64_t total_rows, StorageIndex col_idx,
                              const std::vector<tqex::RowGroupInfo> &surviving,
                              const tqex_gpu_store::GpuColumnStoreAPI *store);
bool EnsureGpuSparseRgVarchar(ClientContext &ctx, const tqex::RowGroupCollectionView &rg_view,
                              uint64_t table_hash, uint64_t total_rows, StorageIndex col_idx,
                              const std::vector<tqex::RowGroupInfo> &surviving,
                              const tqex_gpu_store::GpuColumnStoreAPI *store);

// --- Batch 1 Scan Dispatchers ---
bool TryNumericStream(ExecutionContext &ctx, const NativePlan &p,
                      TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryFixedIntegerSum(ExecutionContext &ctx, const NativePlan &plan,
                        const TqexExecutionSourceStateShared &state,
                        vector<tqex_aggregate_result> &results);
bool TryFixedTemporalCount(ExecutionContext &ctx, const NativePlan &plan,
                           const TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryIntDistinctStream(ExecutionContext &ctx, const NativePlan &p,
                          TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryPairStatsScan(ExecutionContext &ctx, const NativePlan &p,
                      TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryTlFixedScanReduce(ExecutionContext &ctx, const NativePlan &plan,
                          const TqexExecutionSourceStateShared &state,
                          vector<tqex_aggregate_result> &results);
bool TryTlDistinctI64Scan(ExecutionContext &ctx, const NativePlan &plan,
                          const TqexExecutionSourceStateShared &state,
                          vector<tqex_aggregate_result> &results);
bool TryTlPairHeavyScan(ExecutionContext &ctx, const NativePlan &p,
                        TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryTlStringDistinctScan(ExecutionContext &ctx, const NativePlan &plan,
                             const TqexExecutionSourceStateShared &state,
                             vector<tqex_aggregate_result> &results);
bool TryTlStringKeyAggScan(ExecutionContext &ctx, const NativePlan &p,
                           TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryTlStringContainsCountScan(ExecutionContext &ctx, const NativePlan &plan,
                                  const TqexExecutionSourceStateShared &state,
                                  vector<tqex_aggregate_result> &results);
bool TryTlStreamedTextGroupedScan(ExecutionContext &ctx, const NativePlan &p,
                                  TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryTlStringCountTopNScan(ExecutionContext &ctx, const NativePlan &p,
                              TqexExecutionSourceStateShared &state, DataChunk &out);
bool TrySparseFixedKeyCount(ExecutionContext &context, const NativePlan &plan,
                            const TqexExecutionSourceStateShared &state, DataChunk &out);
bool TrySparseParallelScan(ExecutionContext &ctx, const NativePlan &plan,
                           TqexExecutionSourceStateShared &state);
bool TryGpuStringGroupedScan(ExecutionContext &ctx, const NativePlan &p,
                             TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryGpuPointSelect(ExecutionContext &ctx, const NativePlan &plan,
                       TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryGpuFilteredTopN(ExecutionContext &ctx, const NativePlan &plan,
                        TqexExecutionSourceStateShared &state, DataChunk &out);
bool TryGpuSelectiveGrouped(ExecutionContext &ctx, const NativePlan &plan,
                            TqexExecutionSourceStateShared &state, DataChunk &out);

// --- Batch 2 Scan Dispatchers ---
bool CanPreferOwnedTextCount(const NativePlan &plan);
bool CompactCountAdmitted(const NativePlan &plan, const TqexExecutionSourceStateShared &state,
                          CompactKeyLayout &layout);
bool RunCompactCount(ExecutionContext &ctx, const NativePlan &p, DataChunk &output,
                     const CompactKeyLayout &layout);
bool TryStreamedTextMinScan(ExecutionContext &ctx, const NativePlan &plan,
                            TqexExecutionSourceStateShared &state, DataChunk &output);
bool TryFusedLengths(ExecutionContext &ctx, const NativePlan &p,
                     TqexExecutionSourceStateShared &state, DataChunk &out);
uintptr_t TqexSegmentReaderPrunerCompileCheck();

} // namespace tqex
} // namespace duckdb
