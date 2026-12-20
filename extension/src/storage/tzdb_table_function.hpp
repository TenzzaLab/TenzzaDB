// SPDX-License-Identifier: Apache-2.0
// SQL table & copy functions for `.tzdb` columnar storage:
//   - tenzza_scan_tzdb(path VARCHAR)
//   - tenzza_write_tzdb(tzdb_path VARCHAR, table_name VARCHAR, source_sql VARCHAR [, outer_codec VARCHAR])
//   - tenzza_append_tzdb(tzdb_path VARCHAR, source_sql VARCHAR [, outer_codec VARCHAR])
//   - tenzza_tzdb_info(tzdb_path VARCHAR)
//   - tenzza_tzdb_substream_stats(tzdb_path VARCHAR, col_name VARCHAR)
//   - COPY (...) TO '...' (FORMAT TENZZA [, CODEC, APPEND, TABLE_NAME, RG_SIZE, AGG_STATS])
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "duckdb/function/copy_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"

#include <memory>

namespace duckdb {
namespace tenzza {

class TzdbTableHandle;

void RegisterTzdbTableFunctions(const Connection &connection);
void RegisterTzdbTableFunctions(DatabaseInstance &db);

// Helpers for in-place LogicalGet CPU fallback rewriting (`seq_scan` -> `tenzza_scan_tzdb`).
TableFunction MakeTzdbScanTableFunction(bool filter_prune = false);
unique_ptr<FunctionData> MakeTzdbScanBindData(std::shared_ptr<TzdbTableHandle> handle);
bool IsCompanionFallbackTzdbBindData(const FunctionData *bind_data);
std::shared_ptr<TzdbTableHandle> GetTzdbHandleFromBindData(const FunctionData *bind_data);
CopyFunction MakeTzdbCopyFunction();

} // namespace tenzza
} // namespace duckdb
