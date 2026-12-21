#pragma once

#include "storage/tzdb_store.hpp"
#include <functional>

namespace duckdb {
class Connection;
namespace tenzza {

bool DeltaBaseOnly();
bool DeltaMaterializing();
TzdbWriteStats ReadDeltaWriteStats(const std::string &name);
bool HasDeltaManifest(const std::string &path);
std::shared_ptr<TzdbTableHandle> OpenDeltaBase(const std::string &path, std::string &err);
std::shared_ptr<TzdbTableHandle> PinDeltaView(std::shared_ptr<TzdbTableHandle> base,
                                             std::string &err);
void VisitDeltaRows(const TzdbTableHandle &handle, uint64_t offset,
                    const std::vector<uint64_t> &deleted,
                    const std::function<void(DataChunk &)> &visit);
void CommitDeltaAppend(const std::string &path, const std::string &staged_path,
                       uint64_t &total_bytes);
void PublishStaticTzdb(const std::string &path, const std::string &staged_path);
void RegisterTzdbDeltaFunctions(const Connection &con);

} // namespace tenzza
} // namespace duckdb
