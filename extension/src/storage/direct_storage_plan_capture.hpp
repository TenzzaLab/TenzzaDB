// SPDX-License-Identifier: Apache-2.0
// Plan-time direct external storage (Parquet / Vortex / Iceberg) scan capture,
// openability probing, bind descriptor cloning, and filter pushdown ([OWNER:STORAGE_IO]).
// Strict -std=c++11; ZERO executor/ includes (SC-12).
#pragma once

#include "plan/exec_ir.hpp"
#include "storage/compressed_storage_source.hpp"

#include "duckdb/common/optional_idx.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/operator/logical_get.hpp"

#include <string>

namespace duckdb {

class ClientContext;

namespace tenzza {

struct CapturedDirectStorageBindData : public TableFunctionData {
    StorageBackendKind backend;
    std::string function_name;
    unique_ptr<FunctionData> inner_bind_data;
    vector<Value> parameters;
    named_parameter_map_t named_parameters;
    virtual_column_map_t virtual_columns;
    optional_idx total_files;
    std::string local_path_hint;

    CapturedDirectStorageBindData() : backend(StorageBackendKind::DUCKDB) {}

    unique_ptr<FunctionData> Copy() const override {
        auto res = make_uniq<CapturedDirectStorageBindData>();
        res->backend = backend;
        res->function_name = function_name;
        if (inner_bind_data) { res->inner_bind_data = inner_bind_data->Copy(); }
        res->parameters = parameters;
        res->named_parameters = named_parameters;
        res->virtual_columns = virtual_columns;
        res->total_files = total_files;
        res->local_path_hint = local_path_hint;
        return unique_ptr<FunctionData>(res.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto *o = dynamic_cast<const CapturedDirectStorageBindData *>(&other_p);
        return o && backend == o->backend && function_name == o->function_name &&
               local_path_hint == o->local_path_hint;
    }
};

// Maps supported external scan function names (`parquet_scan`, `read_parquet`,
// `vortex_scan`, `read_vortex`, `read_iceberg`, `iceberg_scan`) to StorageBackendKind.
bool ClassifyExternalStorageFunctionName(const std::string &name, StorageBackendKind &out);

// Returns true iff `get` is a supported local Parquet, Vortex, or Iceberg scan function
// (`parquet_scan`, `read_parquet`, `read_vortex`, `vortex_scan`, `read_iceberg`, `iceberg_scan`).
bool IsDirectExternalStorageGet(const LogicalGet &get);

// Clones the minimal scan descriptor from a LogicalGet so execution can run after
// the LogicalOperator tree is released by DuckDB.
bool CaptureDirectStorageScanSpec(const LogicalGet &get, DirectStorageScanSpec &out,
                                  std::string &fail_reason);

// Probes whether the external Parquet/Vortex/Iceberg source is directly openable by
// StorageSourceFactory (fail-closed on remote FS, encrypted Parquet, Iceberg deletes, nested types).
bool CanOpenDirectExternalStorage(ClientContext &context, const LogicalGet &get,
                                  StorageBackendKind &backend_out, std::string &fail_reason);

// Extracts sound column-level TableFilters from a parent FILTER node's expressions and merges
// them into `scan_node.direct_storage.table_filters` for ZoneMap/Bloom/Filter-First pruning
// (particularly for table functions without filter_pushdown such as read_vortex / read_iceberg).
void PushFilterExpressionsToDirectStorageScan(ExecNode &scan_node,
                                              const vector<unique_ptr<Expression>> &expressions);

} // namespace tenzza
} // namespace duckdb
