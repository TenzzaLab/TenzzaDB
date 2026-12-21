// SPDX-License-Identifier: Apache-2.0
// Thread-safe bounded in-process LRU metadata cache for local Parquet and Vortex files.
// Keyed strictly by (dev, ino, size, mtime_sec, mtime_nsec, backend_kind) for instant
// automatic invalidation if a file is replaced, truncated, appended, or touched.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/compressed_storage_source.hpp"
#include "storage/parquet_direct_adapter.hpp"
#include "storage/vortex_direct_adapter.hpp"
#include "parquet_types.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#endif

namespace duckdb {
class Connection;
namespace tenzza {

struct FileMetaCacheKey {
    uint64_t dev;
    uint64_t ino;
    uint64_t size;
    int64_t mtime_sec;
    int64_t mtime_nsec;
    uint8_t backend_kind;

    FileMetaCacheKey()
        : dev(0ULL),
          ino(0ULL),
          size(0ULL),
          mtime_sec(0),
          mtime_nsec(0),
          backend_kind(0u) {}

    bool operator==(const FileMetaCacheKey &o) const {
        return dev == o.dev && ino == o.ino && size == o.size &&
               mtime_sec == o.mtime_sec && mtime_nsec == o.mtime_nsec &&
               backend_kind == o.backend_kind;
    }
};

struct FileMetaCacheKeyHash {
    size_t operator()(const FileMetaCacheKey &k) const {
        uint64_t h = 14695981039346656037ULL;
        const uint64_t fields[6] = {
            k.dev,
            k.ino,
            k.size,
            static_cast<uint64_t>(k.mtime_sec),
            static_cast<uint64_t>(k.mtime_nsec),
            static_cast<uint64_t>(k.backend_kind),
        };
        for (size_t i = 0u; i < 6u; ++i) {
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

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
inline FileMetaCacheKey MakeFileMetaCacheKeyFromStat(const struct stat &st,
                                                     StorageBackendKind kind) {
    FileMetaCacheKey key;
    key.dev = static_cast<uint64_t>(st.st_dev);
    key.ino = static_cast<uint64_t>(st.st_ino);
    key.size = (st.st_size >= 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
#if defined(__linux__)
    key.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
    key.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
#elif defined(__APPLE__)
    key.mtime_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    key.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    key.mtime_sec = static_cast<int64_t>(st.st_mtime);
    key.mtime_nsec = 0;
#endif
    key.backend_kind = static_cast<uint8_t>(kind);
    return key;
}
#endif

struct ParquetCachedPageIndex {
    bool has_column_index;
    bool has_offset_index;
    duckdb_parquet::ColumnIndex column_index;
    duckdb_parquet::OffsetIndex offset_index;

    ParquetCachedPageIndex() : has_column_index(false), has_offset_index(false) {}
};

struct ParquetCachedBloomFilter {
    bool present;
    uint32_t num_blocks;
    std::vector<uint32_t> bitset_u32;

    ParquetCachedBloomFilter() : present(false), num_blocks(0u) {}
};

struct ParquetCachedMetadata {
    duckdb_parquet::FileMetaData file_meta;
    std::vector<ParquetColumnInfo> columns;
    std::vector<uint64_t> row_group_row_starts;
    uint64_t total_row_count;
    uint64_t table_identity_hash;
    size_t estimated_bytes;

    mutable std::mutex skip_index_mu;
    mutable std::unordered_map<uint64_t, std::shared_ptr<const ParquetCachedPageIndex> >
        page_indices;
    mutable std::unordered_map<uint64_t, std::shared_ptr<const ParquetCachedBloomFilter> >
        bloom_filters;

    ParquetCachedMetadata()
        : total_row_count(0ULL), table_identity_hash(0ULL), estimated_bytes(0u) {}

    static uint64_t MakeSkipKey(uint32_t rg_idx, uint32_t col_idx) {
        return (static_cast<uint64_t>(rg_idx) << 32u) | static_cast<uint64_t>(col_idx);
    }

    std::shared_ptr<const ParquetCachedPageIndex> FindPageIndex(uint32_t rg_idx,
                                                                uint32_t col_idx) const {
        std::lock_guard<std::mutex> lk(skip_index_mu);
        const uint64_t k = MakeSkipKey(rg_idx, col_idx);
        std::unordered_map<uint64_t,
                           std::shared_ptr<const ParquetCachedPageIndex> >::const_iterator it =
            page_indices.find(k);
        return (it == page_indices.end()) ? std::shared_ptr<const ParquetCachedPageIndex>()
                                          : it->second;
    }

    void StorePageIndex(uint32_t rg_idx, uint32_t col_idx,
                        std::shared_ptr<const ParquetCachedPageIndex> entry) const {
        std::lock_guard<std::mutex> lk(skip_index_mu);
        page_indices[MakeSkipKey(rg_idx, col_idx)] = std::move(entry);
    }

    std::shared_ptr<const ParquetCachedBloomFilter> FindBloomFilter(uint32_t rg_idx,
                                                                    uint32_t col_idx) const {
        std::lock_guard<std::mutex> lk(skip_index_mu);
        const uint64_t k = MakeSkipKey(rg_idx, col_idx);
        std::unordered_map<uint64_t,
                           std::shared_ptr<const ParquetCachedBloomFilter> >::const_iterator it =
            bloom_filters.find(k);
        return (it == bloom_filters.end()) ? std::shared_ptr<const ParquetCachedBloomFilter>()
                                           : it->second;
    }

    void StoreBloomFilter(uint32_t rg_idx, uint32_t col_idx,
                          std::shared_ptr<const ParquetCachedBloomFilter> entry) const {
        std::lock_guard<std::mutex> lk(skip_index_mu);
        bloom_filters[MakeSkipKey(rg_idx, col_idx)] = std::move(entry);
    }
};

struct VortexCachedMetadata {
    uint16_t format_version;
    uint64_t table_identity_hash;
    uint64_t total_row_count;
    std::vector<VortexColumnSchema> columns;
    std::vector<std::string> array_specs;
    std::vector<std::string> layout_specs;
    std::vector<VortexSegmentSpec> segment_specs;
    std::vector<VortexBlockLayout> blocks;
    size_t estimated_bytes;

    VortexCachedMetadata()
        : format_version(0u),
          table_identity_hash(0ULL),
          total_row_count(0ULL),
          estimated_bytes(0u) {}
};

struct LocalFileMetaCacheStats {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t entries;
    uint64_t estimated_bytes;

    LocalFileMetaCacheStats()
        : hits(0ULL), misses(0ULL), evictions(0ULL), entries(0ULL), estimated_bytes(0ULL) {}
};

class LocalFileMetadataCache {
public:
    static const size_t kDefaultMaxEntries = 256u;
    static const size_t kDefaultMaxBytes = 128ULL * 1024ULL * 1024ULL;

    static LocalFileMetadataCache &Instance();

    std::shared_ptr<const ParquetCachedMetadata> LookupParquet(const FileMetaCacheKey &key);
    void InsertParquet(const FileMetaCacheKey &key,
                       std::shared_ptr<const ParquetCachedMetadata> meta);

    std::shared_ptr<const VortexCachedMetadata> LookupVortex(const FileMetaCacheKey &key);
    void InsertVortex(const FileMetaCacheKey &key,
                      std::shared_ptr<const VortexCachedMetadata> meta);

    void Clear();
    void ResetStats();
    LocalFileMetaCacheStats GetStats() const;

    void SetLimits(size_t max_entries, size_t max_bytes);
    void ReconfigureFromEnv();

private:
    struct CacheEntry {
        FileMetaCacheKey key;
        size_t estimated_bytes;
        std::shared_ptr<const ParquetCachedMetadata> parquet_meta;
        std::shared_ptr<const VortexCachedMetadata> vortex_meta;

        CacheEntry() : estimated_bytes(0u) {}
    };

    typedef std::list<CacheEntry> LruList;
    typedef std::unordered_map<FileMetaCacheKey, LruList::iterator, FileMetaCacheKeyHash>
        EntryMap;

    LocalFileMetadataCache();
    LocalFileMetadataCache(const LocalFileMetadataCache &) = delete;
    LocalFileMetadataCache &operator=(const LocalFileMetadataCache &) = delete;

    void EvictLocked();
    void InsertEntryLocked(const FileMetaCacheKey &key, CacheEntry &entry);

    mutable std::mutex mu_;
    size_t max_entries_;
    size_t max_bytes_;
    size_t total_bytes_;
    uint64_t hits_;
    uint64_t misses_;
    uint64_t evictions_;
    LruList lru_;
    EntryMap map_;
};

// Registers strictly read-only diagnostic table function `tenzza_meta_cache_stats()`.
void RegisterMetaCacheStatsFunction(const Connection &connection);

} // namespace tenzza
} // namespace duckdb
