// SPDX-License-Identifier: Apache-2.0
// Metadata cache documentation updates are licensed under LicenseRef-MITNAR-1.0.
// O(1) Plan-Time Column Statistics Provider, Epoch-Invalidated Bounded LRU
// RuntimeStatsCache (inheriting plan/exec_ir.hpp IRuntimeStatsSink), and O(N)
// bottom-up cardinality/NDV/VRAM propagation across ExecNode trees.
// Strict -std=c++11; ZERO executor/ includes; ZERO cold disk I/O at plan time.
#pragma once

#include "optimizer/cost/gpu_cost_profile.hpp"
#include "plan/exec_ir.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <unordered_map>

namespace duckdb {

class ClientContext;

namespace tenzza {

// Thread-safe bounded LRU cache of observed pipeline-breaker actuals keyed by
// (table_hash, committed_epoch, stage_fingerprint). Automatic epoch invalidation
// occurs whenever `committed_epoch` advances on a mutated table.
class RuntimeStatsCache : public IRuntimeStatsSink {
public:
    static const size_t kDefaultMaxEntries = 512u;

    explicit RuntimeStatsCache(size_t max_entries = kDefaultMaxEntries);
    ~RuntimeStatsCache() override;

    static RuntimeStatsCache &Instance();

    void RecordObservedBreakerStats(const BreakerStatsKey &key,
                                    const ObservedBreakerStats &stats) override;

    bool Lookup(const BreakerStatsKey &key, ObservedBreakerStats &out) const;

    size_t InvalidateTable(uint64_t table_hash);
    void Clear();
    size_t Size() const;
    size_t MaxEntries() const;
    void SetMaxEntries(size_t max_entries);

private:
    struct Entry {
        BreakerStatsKey key;
        ObservedBreakerStats stats;
    };

    typedef std::list<Entry> LruList;
    typedef std::unordered_map<BreakerStatsKey, LruList::iterator, BreakerStatsKeyHash> EntryMap;

    void EvictExcessLocked();

    mutable std::mutex mu_;
    size_t max_entries_;
    mutable LruList lru_;
    mutable EntryMap map_;
};

// Bounded metadata-only column statistics provider. No row data is scanned.
// Priority order:
//   1. `.tzdb` footer zone maps (all through 4096 row groups, then 32 samples)
//      + bounded per-(table_hash, epoch, phys_col) cache
//   2. Already-in-memory Parquet / Vortex metadata cache (`LocalFileMetadataCache`)
//   3. DuckDB 1.3.0 `BaseStatistics` (`table_function.statistics` / `DuckTableEntry::GetStatistics`)
//   4. Safe O(1) default statistics
class ColumnStatsProvider {
public:
    static const size_t kDefaultMaxCachedColumns = 1024u;

    explicit ColumnStatsProvider(size_t max_cached_columns = kDefaultMaxCachedColumns);

    // Extracts O(1) column statistics for scan output column `out_col_idx`.
    // Returns true when authoritative metadata (tzdb / cached parquet / DuckDB BaseStatistics)
    // populated `out`, or false when safe O(1) fallback defaults were filled into `out`.
    bool QueryScanColumnStats(ClientContext *ctx,
                              const ExecNode &scan,
                              size_t out_col_idx,
                              ColumnStatSummary &out) const;

    // Extracts O(1) column statistics directly by physical column index (used for
    // pushed-down table_filters referencing columns pruned from projection_ids).
    bool QueryScanPhysicalColumnStats(ClientContext *ctx,
                                      const ExecNode &scan,
                                      column_t phys_col,
                                      const LogicalType &col_type,
                                      ColumnStatSummary &out) const;

    // Estimates base row count of a scan node using strictly O(1) metadata.
    uint64_t EstimateScanRowCount(ClientContext *ctx, const ExecNode &scan) const;

    // Returns true iff the scan has an exact storage-metadata base row count
    // (`.tzdb` superblock, DuckDB storage table row count, or cached Parquet/Vortex metadata).
    bool HasExactScanRowCount(ClientContext *ctx,
                              const ExecNode &scan,
                              uint64_t &exact_rows_out) const;

    // Resolves `(table_hash, committed_epoch)` identity for a scan node (O(1)).
    void ResolveScanIdentity(ClientContext *ctx,
                             const ExecNode &scan,
                             uint64_t &table_hash_out,
                             uint64_t &committed_epoch_out) const;

    void ClearCache();

private:
    friend class BoundScanStats;

    struct ColCacheKey {
        uint64_t table_hash;
        uint64_t committed_epoch;
        uint64_t phys_col;

        bool operator==(const ColCacheKey &other) const {
            return table_hash == other.table_hash &&
                   committed_epoch == other.committed_epoch &&
                   phys_col == other.phys_col;
        }
    };

    struct ColCacheKeyHash {
        size_t operator()(const ColCacheKey &k) const {
            uint64_t h = 14695981039346656037ULL;
            const uint64_t fields[3] = {k.table_hash, k.committed_epoch, k.phys_col};
            for (size_t i = 0u; i < 3u; ++i) {
                uint64_t v = fields[i];
                for (unsigned b = 0u; b < 8u; ++b) {
                    h ^= (v & 0xFFULL);
                    h *= 1099511628211ULL;
                    v >>= 8u;
                }
            }
            return static_cast<size_t>(h);
        }
    };

    struct CachedColEntry {
        ColCacheKey key;
        ColumnStatSummary summary;
    };

    typedef std::list<CachedColEntry> ColLruList;
    typedef std::unordered_map<ColCacheKey, ColLruList::iterator, ColCacheKeyHash> ColEntryMap;

    bool LookupCachedColumn(const ColCacheKey &key, ColumnStatSummary &out) const;
    void StoreCachedColumn(const ColCacheKey &key, const ColumnStatSummary &summary) const;

    mutable std::mutex cache_mu_;
    size_t max_cached_columns_;
    mutable ColLruList cache_lru_;
    mutable ColEntryMap cache_map_;
};

// Returns true when `col_type` has an exact small mathematical finite domain
// (`BOOL` -> 2, `TINYINT`/`UTINYINT` -> 256).
bool TryResolveHardDomainTypeBound(const LogicalType &col_type, uint64_t &domain_bound_out);

// Single O(N) post-order DFS (`depth <= 64`) populating `node.est_stats` and
// mirroring `estimated_rows`/`estimated_vram_bytes`/`is_pipeline_breaker` onto
// `node.phys_plan`. Pipeline breakers query `rt_cache` on exact
// `(table_hash, committed_epoch, stage_fingerprint)` to prefer fresh AQE actuals.
void PropagatePlanStats(ClientContext *ctx,
                        ExecNode &root,
                        const ColumnStatsProvider &provider,
                        const RuntimeStatsCache &rt_cache);

} // namespace tenzza
} // namespace duckdb
