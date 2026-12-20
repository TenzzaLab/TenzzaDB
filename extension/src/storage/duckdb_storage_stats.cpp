// SPDX-License-Identifier: Apache-2.0
#include "storage/duckdb_storage_stats.hpp"

#include "abi/native_backend.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_optimizer_hook.hpp"
#include "tenzza_storage_api.h"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/parsed_data/create_scalar_function_info.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"

#include <atomic>
#include <mutex>

namespace duckdb {
namespace tenzza {

namespace {

TenzzaStorageStatsState &DefaultStorageStatsState() {
    static TenzzaStorageStatsState state;
    return state;
}

TenzzaStorageStatsState &ActiveOrDefaultStorageStatsState() {
    TenzzaStorageStatsState *cur = CurrentStorageStatsState();
    return cur ? *cur : DefaultStorageStatsState();
}

struct TenzzaStorageStatsBindData : public TableFunctionData {};

struct TenzzaStorageStatsGlobalState : public GlobalTableFunctionState {
    bool finished = false;
};

unique_ptr<FunctionData> TenzzaStorageStatsBind(ClientContext & /*context*/,
                                                TableFunctionBindInput & /*input*/,
                                                vector<LogicalType> &return_types,
                                                vector<string> &names) {
    // Exact 9-column tenzza_storage_stats() schema.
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
    return make_uniq<TenzzaStorageStatsBindData>();
}

unique_ptr<GlobalTableFunctionState> TenzzaStorageStatsInit(ClientContext & /*context*/,
                                                            TableFunctionInitInput & /*input*/) {
    return make_uniq<TenzzaStorageStatsGlobalState>();
}

void TenzzaStorageStatsFunction(ClientContext &context, TableFunctionInput &input,
                                DataChunk &output) {
    auto &state = input.global_state->Cast<TenzzaStorageStatsGlobalState>();
    if (state.finished) {
        return;
    }
    const auto hook_state = GetOrCreateTenzzaState(context);
    const auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                        : shared_ptr<TenzzaStorageStatsState>();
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

void TenzzaWarmupFunction(DataChunk & /*args*/, ExpressionState &state, Vector &result) {
    const bool warmed = NativeEngineBackend::WarmupRuntime();
    // Pre-open companion `.tzdb` superblock + footer metadata & warm persistent I/O/decomp pools
    // during catalog open (strictly metadata-only: 0 rows read, 0 RGs loaded, 0 VRAM allocated).
    (void)PreopenCompanionTzdbMetadata(state.GetContext());
    result.Reference(Value::BOOLEAN(warmed));
}

} // namespace

const char *ColLayoutToName(int32_t col_layout_enum) {
    switch (col_layout_enum) {
    case TENZZA_COL_FIXED:
        return "COL_FIXED";
    case TENZZA_COL_VARCHAR_FLAT:
        return "COL_VARCHAR_FLAT";
    case TENZZA_COL_VARCHAR_COMP:
        return "COL_VARCHAR_COMP";
    case TENZZA_COL_VARCHAR_DICT:
        return "COL_VARCHAR_DICT";
    case TENZZA_COL_VARCHAR_NATIVE_COMP:
        return "COL_VARCHAR_NATIVE_COMP";
    case TENZZA_COL_FIXED_COMP:
        return "COL_FIXED_COMP";
    case TENZZA_COL_FIXED_128:
        return "COL_FIXED_128";
    case TENZZA_COL_ABSENT:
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

StorageStatsSnapshot GetStorageStatsSnapshotForState(const TenzzaStorageStatsState *state) {
    StorageStatsSnapshot snap;
    const TenzzaStorageStatsState &s = state ? *state : ActiveOrDefaultStorageStatsState();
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

    // Read GPU column store counters ONLY if the engine is already loaded (preserve strict
    // lazy initialization so cold metadata / CPU .tzdb queries never dlopen the GPU engine).
    if (NativeEngineBackend::IsFastScanReadyNow()) {
        if (const auto *api = NativeEngineBackend::FastGpuColumnStoreAPI()) {
            if (api->get_storage_stats) {
                TenzzaStorageStats gpu_stats;
                gpu_stats.eviction_count = 0;
                gpu_stats.resident_bytes = 0;
                gpu_stats.last_col_layout = TENZZA_COL_ABSENT;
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
                            gpu_stats.last_col_layout != TENZZA_COL_ABSENT) {
                            snap.col_layout = ColLayoutToName(gpu_stats.last_col_layout);
                        }
                        if (snap.compressed_segs_loaded == 0 &&
                            gpu_stats.compressed_segs_loaded > 0u) {
                            snap.compressed_segs_loaded =
                                static_cast<int64_t>(gpu_stats.compressed_segs_loaded);
                        }
                    }
                }
            } else if (api->resident_bytes) {
                snap.resident_bytes = static_cast<int64_t>(api->resident_bytes());
            }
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

void RegisterTenzzaWarmupFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    ScalarFunction warmup_fn("tenzza_warmup", {}, LogicalType::BOOLEAN, TenzzaWarmupFunction);
    warmup_fn.stability = FunctionStability::VOLATILE;
    CreateScalarFunctionInfo info(warmup_fn);
    catalog.CreateFunction(*connection.context, info);
}

void RegisterTenzzaStorageStatsFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    TableFunction function("tenzza_storage_stats", {}, TenzzaStorageStatsFunction,
                           TenzzaStorageStatsBind, TenzzaStorageStatsInit);
    CreateTableFunctionInfo info(function);
    catalog.CreateTableFunction(*connection.context, info);
    RegisterTenzzaWarmupFunction(connection);
}

} // namespace tenzza
} // namespace duckdb
