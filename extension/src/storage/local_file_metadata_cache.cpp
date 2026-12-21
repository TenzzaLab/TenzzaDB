// SPDX-License-Identifier: Apache-2.0
// Thread-safe bounded LRU metadata cache for local Parquet & Vortex files.
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/local_file_metadata_cache.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"

#include <cstdlib>
#include <limits>
#include <utility>

namespace duckdb {
namespace tenzza {

namespace {

bool ParseEnvSize(const char *name, size_t &out) {
    const char *raw = std::getenv(name);
    if (!raw || raw[0] == '\0') {
        return false;
    }
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(raw, &end, 10);
    if (!end || *end != '\0') {
        return false;
    }
    if (parsed > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
        out = std::numeric_limits<size_t>::max();
    } else {
        out = static_cast<size_t>(parsed);
    }
    return true;
}

struct MetaCacheStatsBindData : public TableFunctionData {
    unique_ptr<FunctionData> Copy() const override {
        return make_uniq<MetaCacheStatsBindData>();
    }
    bool Equals(const FunctionData & /*other*/) const override { return true; }
};

struct MetaCacheStatsGlobalState : public GlobalTableFunctionState {
    bool finished;
    MetaCacheStatsGlobalState() : finished(false) {}
};

unique_ptr<FunctionData> MetaCacheStatsBind(ClientContext & /*context*/,
                                            TableFunctionBindInput & /*input*/,
                                            vector<LogicalType> &return_types,
                                            vector<string> &names) {
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("hits");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("misses");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("evictions");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("entries");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("estimated_bytes");
    return make_uniq<MetaCacheStatsBindData>();
}

unique_ptr<GlobalTableFunctionState> MetaCacheStatsInit(ClientContext & /*context*/,
                                                        TableFunctionInitInput & /*input*/) {
    return make_uniq<MetaCacheStatsGlobalState>();
}

void MetaCacheStatsScan(ClientContext & /*context*/, TableFunctionInput &input,
                        DataChunk &output) {
    auto &gstate = input.global_state->Cast<MetaCacheStatsGlobalState>();
    if (gstate.finished) {
        output.SetCardinality(0);
        return;
    }
    const LocalFileMetaCacheStats st = LocalFileMetadataCache::Instance().GetStats();
    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BIGINT(static_cast<int64_t>(st.hits)));
    output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(st.misses)));
    output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(st.evictions)));
    output.SetValue(3, 0, Value::BIGINT(static_cast<int64_t>(st.entries)));
    output.SetValue(4, 0, Value::BIGINT(static_cast<int64_t>(st.estimated_bytes)));
    gstate.finished = true;
}

} // namespace

LocalFileMetadataCache &LocalFileMetadataCache::Instance() {
    static LocalFileMetadataCache *inst = new LocalFileMetadataCache();
    return *inst;
}

LocalFileMetadataCache::LocalFileMetadataCache()
    : max_entries_(kDefaultMaxEntries),
      max_bytes_(kDefaultMaxBytes),
      total_bytes_(0u),
      hits_(0ULL),
      misses_(0ULL),
      evictions_(0ULL) {
    ReconfigureFromEnv();
}

void LocalFileMetadataCache::ReconfigureFromEnv() {
    std::lock_guard<std::mutex> lk(mu_);
    size_t env_entries = kDefaultMaxEntries;
    size_t env_bytes = kDefaultMaxBytes;
    if (ParseEnvSize("TENZZA_META_CACHE_MAX_ENTRIES", env_entries)) {
        max_entries_ = env_entries;
    } else {
        max_entries_ = kDefaultMaxEntries;
    }
    if (ParseEnvSize("TENZZA_META_CACHE_MAX_BYTES", env_bytes)) {
        max_bytes_ = env_bytes;
    } else {
        max_bytes_ = kDefaultMaxBytes;
    }
    EvictLocked();
}

void LocalFileMetadataCache::SetLimits(size_t max_entries, size_t max_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    max_entries_ = max_entries;
    max_bytes_ = max_bytes;
    EvictLocked();
}

void LocalFileMetadataCache::Clear() {
    std::lock_guard<std::mutex> lk(mu_);
    map_.clear();
    lru_.clear();
    total_bytes_ = 0u;
}

void LocalFileMetadataCache::ResetStats() {
    std::lock_guard<std::mutex> lk(mu_);
    hits_ = 0ULL;
    misses_ = 0ULL;
    evictions_ = 0ULL;
}

LocalFileMetaCacheStats LocalFileMetadataCache::GetStats() const {
    std::lock_guard<std::mutex> lk(mu_);
    LocalFileMetaCacheStats st;
    st.hits = hits_;
    st.misses = misses_;
    st.evictions = evictions_;
    st.entries = static_cast<uint64_t>(map_.size());
    st.estimated_bytes = static_cast<uint64_t>(total_bytes_);
    return st;
}

void LocalFileMetadataCache::EvictLocked() {
    while (!lru_.empty() && (map_.size() > max_entries_ || total_bytes_ > max_bytes_)) {
        const CacheEntry &tail = lru_.back();
        if (total_bytes_ >= tail.estimated_bytes) {
            total_bytes_ -= tail.estimated_bytes;
        } else {
            total_bytes_ = 0u;
        }
        map_.erase(tail.key);
        lru_.pop_back();
        ++evictions_;
    }
}

void LocalFileMetadataCache::InsertEntryLocked(const FileMetaCacheKey &key, CacheEntry &entry) {
    if (max_entries_ == 0u || max_bytes_ == 0u || entry.estimated_bytes > max_bytes_) {
        return;
    }
    EntryMap::iterator it = map_.find(key);
    if (it != map_.end()) {
        if (total_bytes_ >= it->second->estimated_bytes) {
            total_bytes_ -= it->second->estimated_bytes;
        } else {
            total_bytes_ = 0u;
        }
        lru_.erase(it->second);
        map_.erase(it);
    }
    entry.key = key;
    lru_.push_front(std::move(entry));
    map_[key] = lru_.begin();
    total_bytes_ += lru_.front().estimated_bytes;
    EvictLocked();
}

std::shared_ptr<const ParquetCachedMetadata> LocalFileMetadataCache::LookupParquet(
    const FileMetaCacheKey &key) {
    std::lock_guard<std::mutex> lk(mu_);
    EntryMap::iterator it = map_.find(key);
    if (it == map_.end() || !it->second->parquet_meta) {
        ++misses_;
        return std::shared_ptr<const ParquetCachedMetadata>();
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    ++hits_;
    return it->second->parquet_meta;
}

void LocalFileMetadataCache::InsertParquet(const FileMetaCacheKey &key,
                                           std::shared_ptr<const ParquetCachedMetadata> meta) {
    if (!meta) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    CacheEntry entry;
    entry.estimated_bytes = (meta->estimated_bytes > 0u) ? meta->estimated_bytes : 4096u;
    entry.parquet_meta = std::move(meta);
    InsertEntryLocked(key, entry);
}

std::shared_ptr<const VortexCachedMetadata> LocalFileMetadataCache::LookupVortex(
    const FileMetaCacheKey &key) {
    std::lock_guard<std::mutex> lk(mu_);
    EntryMap::iterator it = map_.find(key);
    if (it == map_.end() || !it->second->vortex_meta) {
        ++misses_;
        return std::shared_ptr<const VortexCachedMetadata>();
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    ++hits_;
    return it->second->vortex_meta;
}

void LocalFileMetadataCache::InsertVortex(const FileMetaCacheKey &key,
                                          std::shared_ptr<const VortexCachedMetadata> meta) {
    if (!meta) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    CacheEntry entry;
    entry.estimated_bytes = (meta->estimated_bytes > 0u) ? meta->estimated_bytes : 4096u;
    entry.vortex_meta = std::move(meta);
    InsertEntryLocked(key, entry);
}

void RegisterMetaCacheStatsFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    TableFunction fn("tenzza_meta_cache_stats", {}, MetaCacheStatsScan, MetaCacheStatsBind,
                     MetaCacheStatsInit);
    CreateTableFunctionInfo info(fn);
    catalog.CreateTableFunction(*connection.context, info);
}

} // namespace tenzza
} // namespace duckdb
