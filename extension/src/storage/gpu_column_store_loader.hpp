// SPDX-License-Identifier: Apache-2.0
// Public declarations for the parallel DuckDB/.tzdb -> GPU Resident Column Store loader.
// Strict -std=c++11; pure native / legacy scan dependencies.
#pragma once

#include "abi/engine_loader.hpp"
#include "storage/packed_varchar_reader.hpp"
#include "storage/duckdb_segment_reader.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/gpu_upload_lock.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "duckdb/storage/storage_index.hpp"

#include <cstdint>
#include <vector>

namespace duckdb {
namespace tenzza {

struct GpuFixedCompColSpec {
    StorageIndex col_idx;
    LogicalType col_type;

    GpuFixedCompColSpec() : col_idx(), col_type(LogicalType::INVALID) {}
    GpuFixedCompColSpec(StorageIndex idx, const LogicalType &type)
        : col_idx(idx), col_type(type) {}
};

bool TenzzaGpuStoreEnabled();
uint64_t TenzzaGpuTableHash(DuckTableEntry &dt);
unsigned TenzzaGpuStoreWorkers(ClientContext &ctx, uint64_t total_rows);

bool EnsureGpuFixedColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                          const LogicalType &col_type, unsigned workers,
                          const TenzzaColumnStoreAPI *store);
bool EnsureGpuVarcharColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                            unsigned workers, const TenzzaColumnStoreAPI *store);
bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                              uint64_t total_rows, StorageIndex col_idx,
                              const LogicalType &col_type,
                              const TenzzaColumnStoreAPI *store,
                              bool allow_fallback = true);
bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                              const LogicalType &col_type,
                              const TenzzaColumnStoreAPI *store,
                              bool allow_fallback = true);
bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                               uint64_t total_rows, const std::vector<GpuFixedCompColSpec> &cols,
                               const TenzzaColumnStoreAPI *store,
                               bool allow_fallback = true);
bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                               const std::vector<GpuFixedCompColSpec> &cols,
                               const TenzzaColumnStoreAPI *store,
                               bool allow_fallback = true);
bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows, StorageIndex col_idx,
                                      const TenzzaColumnStoreAPI *store,
                                      bool allow_fallback = true);
bool EnsureGpuVarcharNativeCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                      const TenzzaColumnStoreAPI *store,
                                      bool allow_fallback = true);
bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                       uint64_t total_rows, const std::vector<StorageIndex> &cols,
                                       const TenzzaColumnStoreAPI *store,
                                       bool allow_fallback = true);
bool EnsureGpuVarcharNativeCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                       const std::vector<StorageIndex> &cols,
                                       const TenzzaColumnStoreAPI *store,
                                       bool allow_fallback = true);
bool EnsureGpuMixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                               uint64_t total_rows,
                               const std::vector<GpuFixedCompColSpec> &fixed_cols,
                               const std::vector<StorageIndex> &str_cols,
                               const TenzzaColumnStoreAPI *store,
                               bool allow_fallback = true);

} // namespace tenzza
} // namespace duckdb
