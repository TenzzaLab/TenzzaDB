// SPDX-License-Identifier: Apache-2.0
#include "duckdb_storage_stats.hpp"

#include "tqex/native_aggregate_backend.hpp"
#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"

#include <atomic>
#include <mutex>

namespace duckdb {
namespace tqex {

namespace {

struct QueryStorageStatsCounters {
    std::atomic<int64_t> rg_pruned {0};
    std::atomic<int64_t> rg_loaded {0};
    std::atomic<int64_t> compressed_segs_loaded {0};
    std::atomic<int64_t> rg_scan_fallback_count {0};
    std::mutex layout_mu;
    std::string col_layout;
};

QueryStorageStatsCounters &StatsCounters() {
    static QueryStorageStatsCounters counters;
    return counters;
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
    return make_uniq<TqexStorageStatsBindData>();
}

unique_ptr<GlobalTableFunctionState> TqexStorageStatsInit(ClientContext & /*context*/,
                                                          TableFunctionInitInput & /*input*/) {
    return make_uniq<TqexStorageStatsGlobalState>();
}

void TqexStorageStatsFunction(ClientContext & /*context*/, TableFunctionInput &input,
                              DataChunk &output) {
    auto &state = input.global_state->Cast<TqexStorageStatsGlobalState>();
    if (state.finished) {
        return;
    }
    const StorageStatsSnapshot snap = GetStorageStatsSnapshot();
    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BIGINT(snap.rg_pruned));
    output.SetValue(1, 0, Value::BIGINT(snap.rg_loaded));
    output.SetValue(2, 0, Value(snap.col_layout));
    output.SetValue(3, 0, Value::BIGINT(snap.compressed_segs_loaded));
    output.SetValue(4, 0, Value::BIGINT(snap.rg_scan_fallback_count));
    output.SetValue(5, 0, Value::BIGINT(snap.eviction_count));
    output.SetValue(6, 0, Value::BIGINT(snap.resident_bytes));
    state.finished = true;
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
    case tqex_gpu_store::COL_ABSENT:
    default:
        return "COL_ABSENT";
    }
}

void ResetStorageStats() {
    auto &c = StatsCounters();
    c.rg_pruned.store(0, std::memory_order_relaxed);
    c.rg_loaded.store(0, std::memory_order_relaxed);
    c.compressed_segs_loaded.store(0, std::memory_order_relaxed);
    c.rg_scan_fallback_count.store(0, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(c.layout_mu);
    c.col_layout.clear();
}

void AddStorageRgPruned(int64_t delta) {
    if (delta != 0) {
        StatsCounters().rg_pruned.fetch_add(delta, std::memory_order_relaxed);
    }
}

void AddStorageRgLoaded(int64_t delta) {
    if (delta != 0) {
        StatsCounters().rg_loaded.fetch_add(delta, std::memory_order_relaxed);
    }
}

void SetStorageColLayout(int32_t col_layout_enum) {
    SetStorageColLayoutName(ColLayoutToName(col_layout_enum));
}

void SetStorageColLayoutName(const char *layout_name) {
    auto &c = StatsCounters();
    std::lock_guard<std::mutex> lk(c.layout_mu);
    c.col_layout = layout_name ? std::string(layout_name) : std::string();
}

void AddStorageCompressedSegsLoaded(int64_t delta) {
    if (delta != 0) {
        StatsCounters().compressed_segs_loaded.fetch_add(delta, std::memory_order_relaxed);
    }
}

void AddStorageRgScanFallback(int64_t delta) {
    if (delta != 0) {
        StatsCounters().rg_scan_fallback_count.fetch_add(delta, std::memory_order_relaxed);
    }
}

StorageStatsSnapshot GetStorageStatsSnapshot() {
    StorageStatsSnapshot snap;
    auto &c = StatsCounters();
    snap.rg_pruned = c.rg_pruned.load(std::memory_order_relaxed);
    snap.rg_loaded = c.rg_loaded.load(std::memory_order_relaxed);
    snap.compressed_segs_loaded = c.compressed_segs_loaded.load(std::memory_order_relaxed);
    snap.rg_scan_fallback_count = c.rg_scan_fallback_count.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(c.layout_mu);
        snap.col_layout = c.col_layout;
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
                if (snap.rg_scan_fallback_count == 0) {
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
    return snap;
}

void RegisterTqexStorageStatsFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    TableFunction function("tqex_storage_stats", {}, TqexStorageStatsFunction,
                           TqexStorageStatsBind, TqexStorageStatsInit);
    CreateTableFunctionInfo info(function);
    catalog.CreateTableFunction(*connection.context, info);
}

} // namespace tqex
} // namespace duckdb
