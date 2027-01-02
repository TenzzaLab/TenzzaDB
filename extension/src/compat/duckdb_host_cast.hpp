// SPDX-License-Identifier: Apache-2.0
// Pure-leaf RTTI-free checked downcasts for DuckDB host types across DSO boundaries
// under EXTENSION_STATIC_BUILD=ON (-fvisibility=hidden -Wl,--exclude-libs,ALL).
// Safe in both Release and Debug builds (never invokes DuckDB's cross-DSO DynamicCastCheck).
// Strict -std=c++11; ZERO includes from plan/, optimizer/, planner/, executor/, storage/, abi/.
#pragma once

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/catalog/duck_catalog.hpp"
#include "duckdb/common/multi_file/base_file_reader.hpp"
#include "duckdb/common/multi_file/multi_file_list.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/database_manager.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/transaction/duck_transaction_manager.hpp"
#include "duckdb/transaction/transaction_manager.hpp"

#include <cctype>
#include <cstring>
#include <string>

namespace duckdb {

class ParquetReader;

namespace tenzza {

namespace compat_detail {

inline bool AsciiCaseEquals(const std::string &s, const char *lit) {
    const size_t n = std::strlen(lit);
    if (s.size() != n) {
        return false;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))) != lit[i]) {
            return false;
        }
    }
    return true;
}

} // namespace compat_detail

inline bool IsDuckSeqScanFunctionName(const std::string &fn_name) {
    return compat_detail::AsciiCaseEquals(fn_name, "seq_scan");
}

inline bool IsParquetScanFunctionName(const std::string &fn_name) {
    return compat_detail::AsciiCaseEquals(fn_name, "parquet_scan") ||
           compat_detail::AsciiCaseEquals(fn_name, "read_parquet");
}

inline DuckTableEntry *TryAsDuckTableEntry(TableCatalogEntry *entry) {
    if (entry == nullptr || !entry->IsDuckTable()) {
        return nullptr;
    }
    return static_cast<DuckTableEntry *>(entry);
}

inline const DuckTableEntry *TryAsDuckTableEntry(const TableCatalogEntry *entry) {
    if (entry == nullptr || !entry->IsDuckTable()) {
        return nullptr;
    }
    return static_cast<const DuckTableEntry *>(entry);
}

inline DuckTableEntry *TryAsDuckTableEntry(CatalogEntry &entry) {
    if (entry.type != CatalogType::TABLE_ENTRY) {
        return nullptr;
    }
    return TryAsDuckTableEntry(static_cast<TableCatalogEntry *>(&entry));
}

inline DuckCatalog *TryAsDuckCatalog(Catalog &catalog) {
    if (!catalog.IsDuckCatalog()) {
        return nullptr;
    }
    return static_cast<DuckCatalog *>(&catalog);
}

inline DuckTransactionManager *TryAsDuckTransactionManager(TransactionManager &tx_mgr) {
    if (!tx_mgr.IsDuckTransactionManager()) {
        return nullptr;
    }
    return static_cast<DuckTransactionManager *>(&tx_mgr);
}

inline const TableScanBindData *TryAsTableScanBindData(const TableFunction &tf,
                                                       const FunctionData *bind) {
    if (bind == nullptr || !IsDuckSeqScanFunctionName(tf.name)) {
        return nullptr;
    }
    return static_cast<const TableScanBindData *>(bind);
}

inline TableScanBindData *TryAsTableScanBindData(const TableFunction &tf, FunctionData *bind) {
    if (bind == nullptr || !IsDuckSeqScanFunctionName(tf.name)) {
        return nullptr;
    }
    return static_cast<TableScanBindData *>(bind);
}

inline const MultiFileBindData *TryAsParquetMultiFileBindData(const std::string &fn_name,
                                                              const FunctionData *bind) {
    if (bind == nullptr || !IsParquetScanFunctionName(fn_name)) {
        return nullptr;
    }
    return static_cast<const MultiFileBindData *>(bind);
}

inline MultiFileBindData *TryAsParquetMultiFileBindData(const std::string &fn_name,
                                                        FunctionData *bind) {
    if (bind == nullptr || !IsParquetScanFunctionName(fn_name)) {
        return nullptr;
    }
    return static_cast<MultiFileBindData *>(bind);
}

template <typename ParquetReaderT = ParquetReader>
inline const ParquetReaderT *TryAsParquetReader(const BaseFileReader *reader) {
    if (reader == nullptr || reader->GetReaderType() != "Parquet") {
        return nullptr;
    }
    return static_cast<const ParquetReaderT *>(reader);
}

inline bool HasSingleFileStorageManager(AttachedDatabase &attached) {
    return !attached.IsSystem() && attached.GetCatalog().IsDuckCatalog();
}

inline bool IsPersistentSingleFileStorage(AttachedDatabase &attached) {
    if (!HasSingleFileStorageManager(attached)) {
        return false;
    }
    StorageManager &manager = attached.GetStorageManager();
    return manager.IsLoaded() && !manager.InMemory();
}

inline bool TryGetDuckStorageDbPath(AttachedDatabase &attached, std::string &path_out) {
    if (!HasSingleFileStorageManager(attached)) {
        return false;
    }
    path_out = attached.GetStorageManager().GetDBPath();
    return true;
}

inline bool AllAttachedCatalogsAreDuckCatalogs(ClientContext &context) {
    try {
        auto &db_mgr = DatabaseManager::Get(context);
        const auto dbs = db_mgr.GetDatabases(context);
        for (size_t i = 0u; i < dbs.size(); ++i) {
            if (!dbs[i].get().GetCatalog().IsDuckCatalog()) {
                return false;
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

inline bool NormalizeLocalFilePath(const std::string &path, std::string &local_path_out) {
    if (path.empty()) {
        return false;
    }
    if (path.find("://") != std::string::npos) {
        if (path.compare(0u, 7u, "file://") != 0) {
            return false;
        }
        local_path_out = path.substr(7u);
        return !local_path_out.empty();
    }
    local_path_out = path;
    return true;
}

inline bool TryExtractSingleLocalPathFromMultiFileBind(const MultiFileBindData *mf,
                                                       std::string &local_path_out) {
    if (mf == nullptr || !mf->file_list || mf->file_list->GetTotalFileCount() != 1u) {
        return false;
    }
    const OpenFileInfo first = mf->file_list->GetFirstFile();
    return NormalizeLocalFilePath(first.path, local_path_out);
}

} // namespace tenzza
} // namespace duckdb
