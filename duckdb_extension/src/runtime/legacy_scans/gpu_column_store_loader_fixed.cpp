// SPDX-License-Identifier: Apache-2.0
// Parallel DuckDB -> GPU Resident Column Store loader (fixed-width, mixed, and sparse RG paths).
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "runtime/legacy_scans/packed_varchar_reader.hpp"

#include "duckdb/main/attached_database.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

#ifdef TQEX_PACKED_VARCHAR_130

namespace {

template <class T>
static void TqexCopyFixedChunkTyped(const UnifiedVectorFormat &f, idx_t n, idx_t abs_row,
                                    bool all_valid, uint8_t *raw_data, std::vector<uint8_t> &valid) {
    const T *src = UnifiedVectorFormat::GetData<T>(f);
    T *dst = reinterpret_cast<T *>(raw_data) + abs_row;
    if (all_valid && !f.sel->IsSet()) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(T));
    } else {
        for (idx_t i = 0; i < n; ++i) {
            const auto j = f.sel->get_index(i);
            const bool ok = all_valid || f.validity.RowIsValid(j);
            dst[i] = ok ? src[j] : T(0);
            if (!ok) valid[abs_row + i] = 0u;
        }
    }
}

} // namespace

bool TqexGpuStoreEnabled() {
    const char *env = std::getenv("TQEX_GPU_COLUMN_STORE");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    return true;
}

uint64_t TqexGpuTableHash(DuckTableEntry &dt) {
    uint64_t h = 0xCBF29CE484222325ULL;
    auto mix_str = [&](const std::string &s) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 0x100000001B3ULL;
        }
        h ^= 0xFFu;
        h *= 0x100000001B3ULL;
    };
    mix_str(dt.ParentCatalog().GetAttached().GetStorageManager().GetDBPath());
    mix_str(dt.schema.name);
    mix_str(dt.name);
    const uint64_t ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&dt.GetStorage()));
    h ^= ptr;
    h *= 0xBF58476D1CE4E5B9ULL;
    return h ^ (h >> 31);
}

unsigned TqexGpuStoreWorkers(ClientContext &ctx, uint64_t total_rows) {
    const idx_t hw = idx_t(TaskScheduler::GetScheduler(ctx).NumberOfThreads());
    return static_cast<unsigned>(
        std::max<idx_t>(1, std::min<idx_t>({8, hw, total_rows / 131072 + 1})));
}

bool EnsureGpuFixedColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt, uint64_t th,
                                         uint64_t total_rows, StorageIndex col_idx,
                                         const LogicalType &col_type, unsigned workers,
                                         const tqex_gpu_store::GpuColumnStoreAPI *store) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED || cur == tqex_gpu_store::COL_FIXED_COMP) {
        tqex::SetStorageColLayout(cur);
        return true;
    }

    int32_t src_w = 0;
    switch (col_type.id()) {
    case LogicalTypeId::TINYINT: src_w = 1; break;
    case LogicalTypeId::SMALLINT: src_w = 2; break;
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::DATE: src_w = 4; break;
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: src_w = 8; break;
    default: return false;
    }

    std::vector<uint8_t> raw(size_t(total_rows) * src_w);
    std::vector<uint8_t> valid;
    std::atomic<bool> has_null{false};
    std::atomic<bool> failed{false};
    std::mutex valid_mu;

    ParallelTableScanState parallel;
    dt.GetStorage().InitializeParallelScan(ctx, parallel);
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);

    auto worker_fn = [&](unsigned) {
        try {
            TableScanState st;
            st.Initialize({col_idx}, ctx, nullptr);
            DataChunk chunk;
            chunk.Initialize(ctx, {col_type});
            while (!failed.load(std::memory_order_relaxed)) {
                if (!dt.GetStorage().NextParallelScan(ctx, parallel, st)) break;
                auto &ts = st.table_state;
                RowGroup *rg = ts.row_group;
                if (!rg || rg->GetCommittedRowCount() != rg->count) {
                    failed.store(true);
                    return;
                }
                idx_t abs_row = rg->start + ts.vector_index * STANDARD_VECTOR_SIZE;
                for (;;) {
                    chunk.Reset();
                    rg->Scan(tx, ts, chunk);
                    const idx_t n = chunk.size();
                    if (!n) break;
                    if (abs_row + n > total_rows) {
                        failed.store(true);
                        return;
                    }
                    UnifiedVectorFormat f;
                    chunk.data[0].ToUnifiedFormat(n, f);
                    const bool all_valid = f.validity.AllValid();
                    if (!all_valid) {
                        std::lock_guard<std::mutex> lk(valid_mu);
                        if (valid.empty()) valid.assign(size_t(total_rows), 1u);
                        has_null.store(true, std::memory_order_release);
                    }
                    if (src_w == 1) TqexCopyFixedChunkTyped<int8_t>(f, n, abs_row, all_valid, raw.data(), valid);
                    else if (src_w == 2) TqexCopyFixedChunkTyped<int16_t>(f, n, abs_row, all_valid, raw.data(), valid);
                    else if (src_w == 4) TqexCopyFixedChunkTyped<int32_t>(f, n, abs_row, all_valid, raw.data(), valid);
                    else TqexCopyFixedChunkTyped<int64_t>(f, n, abs_row, all_valid, raw.data(), valid);
                    abs_row += n;
                }
            }
        } catch (...) {
            failed.store(true);
        }
    };

    const unsigned nw = std::max(1u, std::min(workers, 8u));
    vector<std::thread> threads;
    for (unsigned w = 1; w < nw; ++w) threads.emplace_back(worker_fn, w);
    worker_fn(0);
    for (auto &t : threads) t.join();
    if (failed.load()) return false;

    const bool hn = has_null.load(std::memory_order_acquire);
    if (store->upload_fixed(key, raw.data(), src_w, hn ? valid.data() : nullptr,
                            total_rows, hn ? 1 : 0) != 0) {
        return false;
    }
    tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED);
    return true;
}

bool EnsureGpuFixedColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                 const LogicalType &col_type, unsigned workers,
                                 const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) return false;
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (!total_rows || total_rows > (1ULL << 30)) return false;

    const uint64_t th = TqexGpuTableHash(dt);
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{th, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED || cur == tqex_gpu_store::COL_FIXED_COMP) {
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(th, cidx);
    return EnsureGpuFixedColumnUnlocked(ctx, dt, th, total_rows, col_idx, col_type, workers, store);
}

bool EnsureGpuFixedCompColumnUnlocked(ClientContext &ctx, DuckTableEntry &dt,
                                             uint64_t table_hash, uint64_t total_rows,
                                             StorageIndex col_idx, const LogicalType &col_type,
                                             const tqex_gpu_store::GpuColumnStoreAPI *store,
                                             bool allow_fallback, unsigned fallback_workers,
                                             size_t read_threads) {
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
        tqex::SetStorageColLayout(cur);
        return true;
    }

    if (store->upload_fixed_comp) {
        tqex::FixedCompSegmentBatch batch;
        if (tqex::ReadPersistentFixedColumnSegmentsParallel(ctx, dt, col_idx, col_type, batch,
                                                            read_threads) &&
            !batch.segs.empty() && batch.total_rows == total_rows) {
            if (store->upload_fixed_comp(
                    key, batch.segs.data(), static_cast<uint32_t>(batch.segs.size()), total_rows,
                    static_cast<int32_t>(batch.src_width), static_cast<int32_t>(batch.is_signed),
                    batch.has_null ? 1 : 0) == 0) {
                tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
                tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
                return true;
            }
        }
    }

    tqex::AddStorageRgScanFallback(1);
    if (!allow_fallback) {
        return false;
    }
    return EnsureGpuFixedColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, col_type,
                                        fallback_workers, store);
}

bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                     uint64_t total_rows, StorageIndex col_idx,
                                     const LogicalType &col_type,
                                     const tqex_gpu_store::GpuColumnStoreAPI *store,
                                     bool allow_fallback) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
    const int32_t cur = store->has_col(key);
    if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
        tqex::SetStorageColLayout(cur);
        return true;
    }
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    const unsigned fb_workers = TqexGpuStoreWorkers(ctx, total_rows);
    return EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows, col_idx, col_type,
                                            store, allow_fallback, fb_workers);
}

bool EnsureGpuFixedCompColumn(ClientContext &ctx, DuckTableEntry &dt, StorageIndex col_idx,
                                     const LogicalType &col_type,
                                     const tqex_gpu_store::GpuColumnStoreAPI *store,
                                     bool allow_fallback) {
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuFixedCompColumn(ctx, dt, TqexGpuTableHash(dt), total_rows, col_idx, col_type,
                                    store, allow_fallback);
}

bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows,
                                      const std::vector<GpuFixedCompColSpec> &cols,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback) {
    if (cols.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    std::vector<GpuFixedCompColSpec> missing;
    std::vector<uint32_t> missing_cidxs;
    std::unordered_set<uint32_t> seen;
    missing.reserve(cols.size());
    missing_cidxs.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(cols[i].col_idx.GetPrimaryIndex());
        if (!seen.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing.push_back(cols[i]);
        missing_cidxs.push_back(cidx);
    }
    if (missing.empty()) {
        return true;
    }
    if (missing.size() == 1u) {
        return EnsureGpuFixedCompColumn(ctx, dt, table_hash, total_rows, missing[0].col_idx,
                                        missing[0].col_type, store, allow_fallback);
    }

    // Acquire all required stripes once in ascending global order, then upload up to 4 columns
    // concurrently (bounded by the 4 PinnedRingPool slots to avoid contention).
    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, missing_cidxs);
    const size_t num_workers = std::min<size_t>(4u, missing.size());
    const size_t read_threads =
        (num_workers <= 1u) ? 12u : std::max<size_t>(3u, (12u + num_workers - 1u) / num_workers);
    const unsigned fb_workers = std::max<unsigned>(
        1u, TqexGpuStoreWorkers(ctx, total_rows) / static_cast<unsigned>(num_workers));

    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing.size()) {
                    return;
                }
                if (!EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                      missing[idx].col_idx, missing[idx].col_type,
                                                      store, allow_fallback, fb_workers,
                                                      read_threads)) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    return !failed.load(std::memory_order_acquire);
}

bool EnsureGpuFixedCompColumns(ClientContext &ctx, DuckTableEntry &dt,
                                      const std::vector<GpuFixedCompColSpec> &cols,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback) {
    if (cols.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    const uint64_t total_rows = dt.GetStorage().GetTotalRows();
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    return EnsureGpuFixedCompColumns(ctx, dt, TqexGpuTableHash(dt), total_rows, cols, store,
                                     allow_fallback);
}

// Concurrently loads missing fixed and VARCHAR native compressed columns under one ascending-order
// ScopedGpuUploadStripes acquisition (bounded by PinnedRingPool slots and BufferManager memory).
bool EnsureGpuMixedCompColumns(ClientContext &ctx, DuckTableEntry &dt, uint64_t table_hash,
                                      uint64_t total_rows,
                                      const std::vector<GpuFixedCompColSpec> &fixed_cols,
                                      const std::vector<StorageIndex> &str_cols,
                                      const tqex_gpu_store::GpuColumnStoreAPI *store,
                                      bool allow_fallback) {
    if (fixed_cols.empty() && str_cols.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !TqexIsReadOnlyCheckpointedTable(ctx, dt)) {
        return false;
    }
    if (total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }

    std::vector<GpuFixedCompColSpec> missing_fixed;
    std::vector<StorageIndex> missing_str;
    std::vector<uint32_t> all_cidxs;
    std::unordered_set<uint32_t> seen_fixed;
    std::unordered_set<uint32_t> seen_str;

    for (size_t i = 0; i < fixed_cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(fixed_cols[i].col_idx.GetPrimaryIndex());
        if (!seen_fixed.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing_fixed.push_back(fixed_cols[i]);
        all_cidxs.push_back(cidx);
    }
    for (size_t i = 0; i < str_cols.size(); ++i) {
        const uint32_t cidx = static_cast<uint32_t>(str_cols[i].GetPrimaryIndex());
        if (!seen_str.insert(cidx).second) {
            continue;
        }
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0};
        const int32_t cur = store->has_col(key);
        if (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        if (allow_fallback && (cur == tqex_gpu_store::COL_VARCHAR_DICT ||
                               cur == tqex_gpu_store::COL_VARCHAR_FLAT ||
                               cur == tqex_gpu_store::COL_VARCHAR_COMP)) {
            tqex::SetStorageColLayout(cur);
            continue;
        }
        missing_str.push_back(str_cols[i]);
        all_cidxs.push_back(cidx);
    }

    if (missing_str.empty() && missing_fixed.empty()) {
        return true;
    }
    if (missing_str.empty()) {
        const bool ok = EnsureGpuFixedCompColumns(ctx, dt, table_hash, total_rows, missing_fixed,
                                                  store, allow_fallback);
        if (ok && !str_cols.empty()) {
            const uint32_t last_scidx = static_cast<uint32_t>(str_cols.back().GetPrimaryIndex());
            const tqex_gpu_store::ColKey skey{table_hash, total_rows, last_scidx, 0};
            const int32_t slayout = store->has_col(skey);
            if (slayout != tqex_gpu_store::COL_ABSENT) {
                tqex::SetStorageColLayout(slayout);
            }
        }
        return ok;
    }
    if (missing_fixed.empty()) {
        return EnsureGpuVarcharNativeCompColumns(ctx, dt, table_hash, total_rows, missing_str,
                                                 store, allow_fallback);
    }

    struct MixedColTask {
        bool is_str;
        StorageIndex col_idx;
        LogicalType col_type;
    };
    std::vector<MixedColTask> tasks;
    tasks.reserve(missing_str.size() + missing_fixed.size());
    for (size_t i = 0; i < missing_str.size(); ++i) {
        MixedColTask t;
        t.is_str = true;
        t.col_idx = missing_str[i];
        t.col_type = LogicalType::VARCHAR;
        tasks.push_back(t);
    }
    for (size_t i = 0; i < missing_fixed.size(); ++i) {
        MixedColTask t;
        t.is_str = false;
        t.col_idx = missing_fixed[i].col_idx;
        t.col_type = missing_fixed[i].col_type;
        tasks.push_back(t);
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, all_cidxs);
    const size_t num_workers = std::min<size_t>(4u, tasks.size());
    const size_t str_mem_cap = GpuVarcharConcurrentMemCap(ctx, dt, total_rows, missing_str.size());
    const bool serialize_str = (missing_str.size() > 1u && str_mem_cap <= 1u);
    const unsigned fb_workers = std::max<unsigned>(
        1u, TqexGpuStoreWorkers(ctx, total_rows) / static_cast<unsigned>(num_workers));
    const size_t read_threads =
        (num_workers <= 1u) ? 12u : std::max<size_t>(4u, (16u + num_workers - 1u) / num_workers);

    std::mutex str_serial_mu;
    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= tasks.size()) {
                    return;
                }
                const MixedColTask &task = tasks[idx];
                bool ok = false;
                if (task.is_str) {
                    if (serialize_str) {
                        std::lock_guard<std::mutex> slk(str_serial_mu);
                        ok = EnsureGpuVarcharNativeCompColumnUnlocked(
                            ctx, dt, table_hash, total_rows, task.col_idx, store, allow_fallback,
                            fb_workers, read_threads);
                    } else {
                        ok = EnsureGpuVarcharNativeCompColumnUnlocked(
                            ctx, dt, table_hash, total_rows, task.col_idx, store, allow_fallback,
                            fb_workers, read_threads);
                    }
                } else {
                    ok = EnsureGpuFixedCompColumnUnlocked(ctx, dt, table_hash, total_rows,
                                                          task.col_idx, task.col_type, store,
                                                          allow_fallback, fb_workers, read_threads);
                }
                if (!ok) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        return false;
    }
    if (!missing_str.empty()) {
        const uint32_t last_scidx = static_cast<uint32_t>(missing_str.back().GetPrimaryIndex());
        const tqex_gpu_store::ColKey skey{table_hash, total_rows, last_scidx, 0};
        const int32_t slayout = store->has_col(skey);
        if (slayout != tqex_gpu_store::COL_ABSENT) {
            tqex::SetStorageColLayout(slayout);
        }
    }
    return true;
}

bool EnsureGpuSparseRgFixed(ClientContext &ctx, RowGroupCollection &coll,
                                   uint64_t table_hash, uint64_t total_rows, StorageIndex col_idx,
                                   const LogicalType &col_type,
                                   const std::vector<tqex::RowGroupInfo> &surviving,
                                   const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (surviving.empty()) {
        return true;
    }
    if (!store || !TqexGpuStoreEnabled() || !store->has_sparse_rg ||
        !store->upload_sparse_rg_fixed || total_rows == 0 || total_rows > (1ULL << 30)) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(col_idx.GetPrimaryIndex());
    bool any_missing = false;
    for (size_t i = 0; i < surviving.size(); ++i) {
        if (surviving[i].row_count == 0u) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, surviving[i].rg_idx) !=
            tqex_gpu_store::COL_FIXED_COMP) {
            any_missing = true;
            break;
        }
    }
    if (!any_missing) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    tqex::ScopedGpuUploadStripes stripe_lock(table_hash, cidx);
    std::vector<tqex::RowGroupInfo> missing_rgs;
    std::unordered_set<uint32_t> seen_rgs;
    missing_rgs.reserve(surviving.size());
    for (size_t i = 0; i < surviving.size(); ++i) {
        const tqex::RowGroupInfo &rg = surviving[i];
        if (rg.row_count == 0u || !seen_rgs.insert(rg.rg_idx).second) {
            continue;
        }
        if (store->has_sparse_rg(table_hash, total_rows, cidx, rg.rg_idx) ==
            tqex_gpu_store::COL_FIXED_COMP) {
            continue;
        }
        missing_rgs.push_back(rg);
    }
    if (missing_rgs.empty()) {
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    if (missing_rgs.size() < 8u) {
        tqex::FixedCompSegmentBatch batch;
        for (size_t i = 0; i < missing_rgs.size(); ++i) {
            const tqex::RowGroupInfo &rg = missing_rgs[i];
            if (!tqex::ReadPersistentFixedRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, col_type,
                                                        true, batch) ||
                batch.segs.empty() || batch.total_rows != rg.row_count) {
                tqex::AddStorageRgScanFallback(1);
                return false;
            }
            if (store->upload_sparse_rg_fixed(
                    table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                    batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                    static_cast<int32_t>(batch.src_width), static_cast<int32_t>(batch.is_signed),
                    batch.has_null ? 1 : 0) != 0) {
                return false;
            }
            tqex::AddStorageRgLoaded(1);
            tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
        }
        tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
        return true;
    }

    const size_t num_workers = std::min<size_t>(4u, missing_rgs.size());
    std::atomic<size_t> next_idx(0u);
    std::atomic<bool> failed(false);
    tqex::TqexStorageStatsState *parent_stats = tqex::CurrentStorageStatsState();
    auto worker_fn = [&]() {
        tqex::ScopedStorageStatsContext worker_stats_guard(parent_stats);
        try {
            tqex::FixedCompSegmentBatch batch;
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) {
                    return;
                }
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= missing_rgs.size()) {
                    return;
                }
                const tqex::RowGroupInfo &rg = missing_rgs[idx];
                if (!tqex::ReadPersistentFixedRowGroupByIdx(ctx, coll, rg.rg_idx, col_idx, col_type,
                                                            true, batch) ||
                    batch.segs.empty() || batch.total_rows != rg.row_count) {
                    tqex::AddStorageRgScanFallback(1);
                    failed.store(true, std::memory_order_release);
                    return;
                }
                if (store->upload_sparse_rg_fixed(
                        table_hash, total_rows, cidx, rg.rg_idx, rg.row_start, rg.row_count,
                        batch.segs.data(), static_cast<uint32_t>(batch.segs.size()),
                        static_cast<int32_t>(batch.src_width),
                        static_cast<int32_t>(batch.is_signed), batch.has_null ? 1 : 0) != 0) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
                tqex::AddStorageRgLoaded(1);
                tqex::AddStorageCompressedSegsLoaded(static_cast<int64_t>(batch.segs.size()));
                batch.Clear();
            }
        } catch (...) {
            failed.store(true, std::memory_order_release);
        }
    };

    vector<std::thread> threads;
    try {
        for (size_t w = 1u; w < num_workers; ++w) {
            threads.emplace_back(worker_fn);
        }
    } catch (...) {
        failed.store(true, std::memory_order_release);
        for (size_t w = 0u; w < threads.size(); ++w) {
            if (threads[w].joinable()) {
                threads[w].join();
            }
        }
        return false;
    }
    worker_fn();
    for (size_t w = 0u; w < threads.size(); ++w) {
        if (threads[w].joinable()) {
            threads[w].join();
        }
    }
    if (failed.load(std::memory_order_acquire)) {
        return false;
    }
    tqex::SetStorageColLayout(tqex_gpu_store::COL_FIXED_COMP);
    return true;
}

bool TqexExtractIntConstant(const Value &v, int64_t &out) {
    if (v.IsNull()) return false;
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT: out = v.GetValue<int8_t>(); return true;
    case LogicalTypeId::SMALLINT: out = v.GetValue<int16_t>(); return true;
    case LogicalTypeId::INTEGER: out = v.GetValue<int32_t>(); return true;
    case LogicalTypeId::BIGINT: out = v.GetValue<int64_t>(); return true;
    case LogicalTypeId::DATE: out = v.GetValue<date_t>().days; return true;
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ: out = v.GetValue<timestamp_t>().value; return true;
    default: return false;
    }
}

bool TqexExtractSingleIntFilter(const TableFilter &tf, int32_t &pred_op_out, int64_t &val_out) {
    using namespace tqex_tcr_fused;
    if (tf.filter_type == TableFilterType::OPTIONAL_FILTER) {
        const auto &opt = tf.Cast<OptionalFilter>();
        return opt.child_filter && TqexExtractSingleIntFilter(*opt.child_filter, pred_op_out, val_out);
    }
    if (tf.filter_type == TableFilterType::CONJUNCTION_AND) {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        const TableFilter *found = nullptr;
        for (const auto &ch : conj.child_filters) {
            if (!ch) continue;
            if (ch->filter_type == TableFilterType::IS_NOT_NULL) continue;
            if (found) return false;
            found = ch.get();
        }
        return found && TqexExtractSingleIntFilter(*found, pred_op_out, val_out);
    }
    if (tf.filter_type != TableFilterType::CONSTANT_COMPARISON) return false;
    const auto &cmp = tf.Cast<ConstantFilter>();
    int64_t c = 0;
    if (!TqexExtractIntConstant(cmp.constant, c)) return false;
    switch (cmp.comparison_type) {
    case ExpressionType::COMPARE_NOTEQUAL:
        pred_op_out = PRED_NE;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_EQUAL:
        pred_op_out = PRED_EQ;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        pred_op_out = PRED_GT;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        pred_op_out = PRED_LT;
        val_out = c;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        if (c == std::numeric_limits<int64_t>::min()) return false;
        pred_op_out = PRED_GT;
        val_out = c - 1LL;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        if (c == std::numeric_limits<int64_t>::max()) return false;
        pred_op_out = PRED_LT;
        val_out = c + 1LL;
        return true;
    default:
        return false;
    }
}

#else

bool TqexGpuStoreEnabled() { return false; }
uint64_t TqexGpuTableHash(DuckTableEntry &) { return 0ULL; }
unsigned TqexGpuStoreWorkers(ClientContext &, uint64_t) { return 1u; }
bool EnsureGpuFixedColumn(ClientContext &, DuckTableEntry &, StorageIndex,
                          const LogicalType &, unsigned,
                          const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}
bool EnsureGpuFixedCompColumn(ClientContext &, DuckTableEntry &, uint64_t, uint64_t, StorageIndex,
                              const LogicalType &, const tqex_gpu_store::GpuColumnStoreAPI *,
                              bool) {
    return false;
}
bool EnsureGpuFixedCompColumn(ClientContext &, DuckTableEntry &, StorageIndex,
                              const LogicalType &, const tqex_gpu_store::GpuColumnStoreAPI *,
                              bool) {
    return false;
}
bool EnsureGpuFixedCompColumns(ClientContext &, DuckTableEntry &, uint64_t, uint64_t,
                               const std::vector<GpuFixedCompColSpec> &,
                               const tqex_gpu_store::GpuColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuFixedCompColumns(ClientContext &, DuckTableEntry &,
                               const std::vector<GpuFixedCompColSpec> &,
                               const tqex_gpu_store::GpuColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuMixedCompColumns(ClientContext &, DuckTableEntry &, uint64_t, uint64_t,
                               const std::vector<GpuFixedCompColSpec> &,
                               const std::vector<StorageIndex> &,
                               const tqex_gpu_store::GpuColumnStoreAPI *, bool) {
    return false;
}
bool EnsureGpuSparseRgFixed(ClientContext &, RowGroupCollection &, uint64_t, uint64_t,
                            StorageIndex, const LogicalType &,
                            const std::vector<tqex::RowGroupInfo> &,
                            const tqex_gpu_store::GpuColumnStoreAPI *) {
    return false;
}

#endif // TQEX_PACKED_VARCHAR_130

} // namespace tqex
} // namespace duckdb
