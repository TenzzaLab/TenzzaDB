// SPDX-License-Identifier: Apache-2.0
// Thin C++11 bridge connecting DuckDB DuckTableEntry / TableCatalogEntry planner & execution
// hooks to companion `.tzdb` columnar storage handles.
// Strict -std=c++11; zero patches to third_party/duckdb.
#pragma once

#include "storage/tzdb_store.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/storage/data_table.hpp"

#include <cstdint>
#include <memory>

namespace duckdb {
namespace tenzza {

inline std::shared_ptr<TzdbTableHandle> FindTzdbForDuckTable(ClientContext &ctx,
                                                             DuckTableEntry &dt) {
    return TzdbRegistry::Instance().FindForDuckTable(ctx, dt);
}

inline std::shared_ptr<TzdbTableHandle> FindTzdbForDuckTable(DuckTableEntry &dt) {
    return TzdbRegistry::Instance().FindForDuckTable(dt);
}

inline std::shared_ptr<TzdbTableHandle> FindTzdbForTable(ClientContext &ctx,
                                                         TableCatalogEntry &tbl) {
    if (!tbl.IsDuckTable()) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    return FindTzdbForDuckTable(ctx, tbl.Cast<DuckTableEntry>());
}

inline std::shared_ptr<TzdbTableHandle> FindTzdbForTable(TableCatalogEntry &tbl) {
    if (!tbl.IsDuckTable()) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    return FindTzdbForDuckTable(tbl.Cast<DuckTableEntry>());
}

inline uint64_t TenzzaGetTableTotalRows(ClientContext &ctx, DuckTableEntry &dt) {
    std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt);
    if (tz) {
        return tz->total_rows();
    }
    return static_cast<uint64_t>(dt.GetStorage().GetTotalRows());
}

inline uint64_t TenzzaGetTableTotalRows(DuckTableEntry &dt) {
    std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(dt);
    if (tz) {
        return tz->total_rows();
    }
    return static_cast<uint64_t>(dt.GetStorage().GetTotalRows());
}

inline uint64_t TenzzaGetTableTotalRows(ClientContext &ctx, TableCatalogEntry &tbl) {
    if (tbl.IsDuckTable()) {
        return TenzzaGetTableTotalRows(ctx, tbl.Cast<DuckTableEntry>());
    }
    return static_cast<uint64_t>(tbl.GetStorage().GetTotalRows());
}

inline uint64_t TenzzaGetTableTotalRows(TableCatalogEntry &tbl) {
    if (tbl.IsDuckTable()) {
        return TenzzaGetTableTotalRows(tbl.Cast<DuckTableEntry>());
    }
    return static_cast<uint64_t>(tbl.GetStorage().GetTotalRows());
}

inline uint64_t TenzzaGetTableRowGroupSize(ClientContext &ctx, DuckTableEntry &dt) {
    std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt);
    if (tz && tz->rg_count() > 0u) {
        const uint32_t c0 = tz->row_count(0u);
        return (c0 > 0u) ? static_cast<uint64_t>(c0) : 122880ULL;
    }
    return static_cast<uint64_t>(dt.GetStorage().GetRowGroupSize());
}

inline uint64_t TenzzaGetTableRowGroupSize(DuckTableEntry &dt) {
    std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(dt);
    if (tz && tz->rg_count() > 0u) {
        const uint32_t c0 = tz->row_count(0u);
        return (c0 > 0u) ? static_cast<uint64_t>(c0) : 122880ULL;
    }
    return static_cast<uint64_t>(dt.GetStorage().GetRowGroupSize());
}

} // namespace tenzza
} // namespace duckdb
