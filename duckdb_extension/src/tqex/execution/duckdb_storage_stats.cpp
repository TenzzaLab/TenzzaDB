// SPDX-License-Identifier: Apache-2.0
#include "duckdb_storage_stats.hpp"

#include "storage/tzdb_store.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex_gpu_column_store_c_api.h"
#include "tqex_optimizer_hook.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/parsed_data/create_scalar_function_info.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"

#include <atomic>
#include <mutex>

namespace duckdb {
namespace tqex {

namespace {

TqexStorageStatsState &DefaultStorageStatsState() {
    static TqexStorageStatsState state;
    return state;
}

TqexStorageStatsState &ActiveOrDefaultStorageStatsState() {
    TqexStorageStatsState *cur = CurrentStorageStatsState();
    return cur ? *cur : DefaultStorageStatsState();
}

struct TqexStorageStatsBindData : public TableFunctionData {};

struct TqexStorageStatsGlobalState : public GlobalTableFunctionState {
    bool finished = false;
};

unique_ptr<FunctionData> TqexStorageStatsBind(ClientContext & /*context*/,
                                              TableFunctionBindInput & /*input*/,
                                              vector<LogicalType> &return_types,
                                              vector<string> &names) {
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("rg_pruned");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("rg_loaded");
    return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("col_layout");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("compressed_segs_loaded");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("rg_scan_fallback_count");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("eviction_count");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("resident_bytes");
    return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("storage_backend");
    return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("io_transport");
    return make_uniq<TqexStorageStatsBindData>();
}

unique_ptr<GlobalTableFunctionState> TqexStorageStatsInit(ClientContext & /*context*/,
                                                          TableFunctionInitInput & /*input*/) {
    return make_uniq<TqexStorageStatsGlobalState>();
}

void TqexStorageStatsFunction(ClientContext &context, TableFunctionInput &input,
                              DataChunk &output) {
    auto &state = input.global_state->Cast<TqexStorageStatsGlobalState>();
    if (state.finished) {
        return;
    }
    const auto hook_state = GetOrCreateTqexState(context);
    const auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                        : shared_ptr<TqexStorageStatsState>();
    const StorageStatsSnapshot snap = GetStorageStatsSnapshotForState(stats_state.get());
    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BIGINT(snap.rg_pruned));
    output.SetValue(1, 0, Value::BIGINT(snap.rg_loaded));
    output.SetValue(2, 0, Value(snap.col_layout));
    output.SetValue(3, 0, Value::BIGINT(snap.compressed_segs_loaded));
    output.SetValue(4, 0, Value::BIGINT(snap.rg_scan_fallback_count));
    output.SetValue(5, 0, Value::BIGINT(snap.eviction_count));
    output.SetValue(6, 0, Value::BIGINT(snap.resident_bytes));
    output.SetValue(7, 0, Value(snap.storage_backend));
    output.SetValue(8, 0, Value(snap.io_transport));
    state.finished = true;
}

void TqexWarmupRuntimeFunction(DataChunk & /*args*/, ExpressionState &state, Vector &result) {
    bool warmed = false;
    if (const auto *api = NativeAggregateBackend::FastGpuColumnStoreAPI()) {
        if (api->warmup_runtime && api->warmup_runtime() == 0) {
            warmed = true;
        }
    }
    // Pre-open companion `.tzdb` superblock + footer metadata & warm persistent I/O/decomp pools
    // during catalog open (strictly metadata-only: 0 rows read, 0 RGs loaded, 0 VRAM allocated).
    (void)PreopenCompanionTzdbMetadata(state.GetContext());
    result.Reference(Value::BOOLEAN(warmed));
}

} // namespace

const char *ColLayoutToName(int32_t col_layout_enum) {
    switch (col_layout_enum) {
    case tqex_gpu_store::COL_FIXED:
        return "COL_FIXED";
    case tqex_gpu_store::COL_VARCHAR_FLAT:
        return "COL_VARCHAR_FLAT";
    case tqex_gpu_store::COL_VARCHAR_COMP:
        return "COL_VARCHAR_COMP";
    case tqex_gpu_store::COL_VARCHAR_DICT:
        return "COL_VARCHAR_DICT";
    case tqex_gpu_store::COL_VARCHAR_NATIVE_COMP:
        return "COL_VARCHAR_NATIVE_COMP";
    case tqex_gpu_store::COL_FIXED_COMP:
        return "COL_FIXED_COMP";
    case tqex_gpu_store::COL_FIXED_128:
        return "COL_FIXED_128";
    case tqex_gpu_store::COL_ABSENT:
    default:
        return "COL_ABSENT";
    }
}

void ResetStorageStats() { ActiveOrDefaultStorageStatsState().ResetPerQuery(); }

void AddStorageRgPruned(int64_t delta) {
    if (delta != 0) {
        ActiveOrDefaultStorageStatsState().rg_pruned.fetch_add(delta, std::memory_order_relaxed);
    }
}

void AddStorageRgLoaded(int64_t delta) {
    if (delta != 0) {
        ActiveOrDefaultStorageStatsState().rg_loaded.fetch_add(delta, std::memory_order_relaxed);
    }
}

void SetStorageColLayout(int32_t col_layout_enum) {
    SetStorageColLayoutName(ColLayoutToName(col_layout_enum));
}

void SetStorageColLayoutName(const char *layout_name) {
    auto &s = ActiveOrDefaultStorageStatsState();
    std::lock_guard<std::mutex> lk(s.text_mu);
    s.col_layout = layout_name ? std::string(layout_name) : std::string();
}

void AddStorageCompressedSegsLoaded(int64_t delta) {
    if (delta != 0) {
        ActiveOrDefaultStorageStatsState().compressed_segs_loaded.fetch_add(
            delta, std::memory_order_relaxed);
    }
}

void AddStorageRgScanFallback(int64_t delta) {
    if (delta != 0) {
        ActiveOrDefaultStorageStatsState().rg_scan_fallback_count.fetch_add(
            delta, std::memory_order_relaxed);
    }
}

void SetStorageBackend(const char *backend_name) {
    auto &s = ActiveOrDefaultStorageStatsState();
    std::lock_guard<std::mutex> lk(s.text_mu);
    s.storage_backend =
        (backend_name && backend_name[0] != '\0') ? std::string(backend_name) : std::string("duckdb");
}

void SetStorageIoTransport(const char *transport_name) {
    auto &s = ActiveOrDefaultStorageStatsState();
    std::lock_guard<std::mutex> lk(s.text_mu);
    s.io_transport =
        (transport_name && transport_name[0] != '\0') ? std::string(transport_name) : std::string("pread");
}

StorageStatsSnapshot GetStorageStatsSnapshotForState(const TqexStorageStatsState *state) {
    StorageStatsSnapshot snap;
    const TqexStorageStatsState &s = state ? *state : ActiveOrDefaultStorageStatsState();
    snap.rg_pruned = s.rg_pruned.load(std::memory_order_relaxed);
    snap.rg_loaded = s.rg_loaded.load(std::memory_order_relaxed);
    snap.compressed_segs_loaded = s.compressed_segs_loaded.load(std::memory_order_relaxed);
    snap.rg_scan_fallback_count = s.rg_scan_fallback_count.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(s.text_mu);
        snap.col_layout = s.col_layout;
        snap.storage_backend = s.storage_backend;
        snap.io_transport = s.io_transport;
    }

    if (const auto *api = NativeAggregateBackend::FastGpuColumnStoreAPI()) {
        if (api->get_storage_stats) {
            tqex_gpu_store::TqexGpuStorageStats gpu_stats;
            gpu_stats.eviction_count = 0;
            gpu_stats.resident_bytes = 0;
            gpu_stats.last_col_layout = tqex_gpu_store::COL_ABSENT;
            gpu_stats._pad = 0;
            gpu_stats.compressed_segs_loaded = 0;
            if (api->get_storage_stats(&gpu_stats) == 0) {
                snap.eviction_count = static_cast<int64_t>(gpu_stats.eviction_count);
                snap.resident_bytes = static_cast<int64_t>(gpu_stats.resident_bytes);
                const bool allow_gpu_backfill =
                    (state == nullptr) ||
                    (snap.storage_backend == "duckdb" &&
                     (snap.rg_loaded > 0 || !snap.col_layout.empty()));
                if (allow_gpu_backfill && snap.rg_scan_fallback_count == 0) {
                    if (snap.col_layout.empty() &&
                        gpu_stats.last_col_layout != tqex_gpu_store::COL_ABSENT) {
                        snap.col_layout = ColLayoutToName(gpu_stats.last_col_layout);
                    }
                    if (snap.compressed_segs_loaded == 0 && gpu_stats.compressed_segs_loaded > 0u) {
                        snap.compressed_segs_loaded =
                            static_cast<int64_t>(gpu_stats.compressed_segs_loaded);
                    }
                }
            }
        } else if (api->resident_bytes) {
            snap.resident_bytes = static_cast<int64_t>(api->resident_bytes());
        }
    }
    if (snap.col_layout.empty()) {
        snap.col_layout = "COL_ABSENT";
    }
    if (snap.storage_backend.empty()) {
        snap.storage_backend = "duckdb";
    }
    if (snap.io_transport.empty()) {
        snap.io_transport = "pread";
    }
    return snap;
}

StorageStatsSnapshot GetStorageStatsSnapshot() {
    return GetStorageStatsSnapshotForState(CurrentStorageStatsState());
}

void RegisterTqexWarmupRuntimeFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    ScalarFunction warmup_fn("tqex_warmup_runtime", {}, LogicalType::BOOLEAN,
                             TqexWarmupRuntimeFunction);
    warmup_fn.stability = FunctionStability::VOLATILE;
    CreateScalarFunctionInfo info(warmup_fn);
    catalog.CreateFunction(*connection.context, info);
}

void RegisterTqexStorageStatsFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    TableFunction function("tqex_storage_stats", {}, TqexStorageStatsFunction,
                           TqexStorageStatsBind, TqexStorageStatsInit);
    CreateTableFunctionInfo info(function);
    catalog.CreateTableFunction(*connection.context, info);
    RegisterTqexWarmupRuntimeFunction(connection);
}

} // namespace tqex
} // namespace duckdb
