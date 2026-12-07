// SPDX-License-Identifier: Apache-2.0
// SQL table functions `tenzza_pin` and `tenzza_unpin` for explicit GPU VRAM residency pinning
// protected from LRU eviction and capped at <= 80% of the unified VRAM store budget
// (strict -std=c++11).

#include "runtime/tenzza_pin_functions.hpp"

#include "runtime/legacy_scans/legacy_scan_decl.hpp"
#include "runtime/table_cache_invalidation.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "tqex_gpu_column_store_c_api.h"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/storage/data_table.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

struct TenzzaPinBindData : public TableFunctionData {
    std::string table_name;
    std::vector<std::string> requested_columns;
    bool has_column_filter;
    bool pin_mode;

    TenzzaPinBindData() : has_column_filter(false), pin_mode(true) {}
};

struct TenzzaPinGlobalState : public GlobalTableFunctionState {
    bool finished;
    TenzzaPinGlobalState() : finished(false) {}
};

std::string StripIdentifierQuotes(const std::string &token) {
    std::string out = token;
    StringUtil::Trim(out);
    if (out.size() >= 2u && out.front() == '"' && out.back() == '"') {
        out = out.substr(1u, out.size() - 2u);
        out = StringUtil::Replace(out, "\"\"", "\"");
    }
    return out;
}

void ParseQualifiedTableName(const std::string &raw, std::string &catalog_out,
                             std::string &schema_out, std::string &table_out) {
    catalog_out = INVALID_CATALOG;
    schema_out = INVALID_SCHEMA;
    std::vector<std::string> parts;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        const char ch = raw[i];
        if (ch == '"') {
            if (in_quotes && i + 1u < raw.size() && raw[i + 1u] == '"') {
                cur.push_back('"');
                cur.push_back('"');
                ++i;
            } else {
                in_quotes = !in_quotes;
                cur.push_back(ch);
            }
        } else if (ch == '.' && !in_quotes) {
            parts.push_back(StripIdentifierQuotes(cur));
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    parts.push_back(StripIdentifierQuotes(cur));

    if (parts.size() == 1u) {
        table_out = parts[0];
    } else if (parts.size() == 2u) {
        schema_out = parts[0];
        table_out = parts[1];
    } else if (parts.size() == 3u) {
        catalog_out = parts[0];
        schema_out = parts[1];
        table_out = parts[2];
    } else {
        throw BinderException("invalid table identifier '%s'", raw);
    }
    if (table_out.empty()) {
        throw BinderException("table name cannot be empty");
    }
}

bool IsSupportedFixedPinType(const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_TZ:
        return true;
    default:
        return false;
    }
}

unique_ptr<FunctionData> TenzzaPinBindImpl(bool pin_mode, TableFunctionBindInput &input,
                                           vector<LogicalType> &return_types,
                                           vector<string> &names) {
    if (input.inputs.empty() || input.inputs[0].IsNull()) {
        throw BinderException("%s requires a non-NULL table name",
                              pin_mode ? "tenzza_pin" : "tenzza_unpin");
    }
    auto data = make_uniq<TenzzaPinBindData>();
    data->pin_mode = pin_mode;
    data->table_name = input.inputs[0].ToString();
    StringUtil::Trim(data->table_name);
    if (data->table_name.empty()) {
        throw BinderException("%s table name cannot be empty",
                              pin_mode ? "tenzza_pin" : "tenzza_unpin");
    }

    if (input.inputs.size() >= 2u && !input.inputs[1].IsNull()) {
        data->has_column_filter = true;
        const auto &children = ListValue::GetChildren(input.inputs[1]);
        if (children.empty()) {
            throw BinderException("%s columns list cannot be empty",
                                  pin_mode ? "tenzza_pin" : "tenzza_unpin");
        }
        for (size_t i = 0; i < children.size(); ++i) {
            if (children[i].IsNull()) {
                throw BinderException("%s columns list cannot contain NULL",
                                      pin_mode ? "tenzza_pin" : "tenzza_unpin");
            }
            std::string col = StripIdentifierQuotes(children[i].ToString());
            if (col.empty()) {
                throw BinderException("%s column name cannot be empty",
                                      pin_mode ? "tenzza_pin" : "tenzza_unpin");
            }
            data->requested_columns.push_back(col);
        }
    }

    return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("table_name");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("pinned_columns");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("pinned_bytes");
    return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("status");
    return std::move(data);
}

unique_ptr<FunctionData> TenzzaPinBind(ClientContext & /*context*/, TableFunctionBindInput &input,
                                       vector<LogicalType> &return_types, vector<string> &names) {
    return TenzzaPinBindImpl(true, input, return_types, names);
}

unique_ptr<FunctionData> TenzzaUnpinBind(ClientContext & /*context*/,
                                         TableFunctionBindInput &input,
                                         vector<LogicalType> &return_types,
                                         vector<string> &names) {
    return TenzzaPinBindImpl(false, input, return_types, names);
}

unique_ptr<GlobalTableFunctionState> TenzzaPinInit(ClientContext & /*context*/,
                                                   TableFunctionInitInput & /*input*/) {
    return make_uniq<TenzzaPinGlobalState>();
}

void TenzzaPinExecute(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    auto &state = input.global_state->Cast<TenzzaPinGlobalState>();
    if (state.finished) {
        return;
    }
    const auto &data = input.bind_data->Cast<TenzzaPinBindData>();

    std::string catalog_name;
    std::string schema_name;
    std::string tbl_name;
    ParseQualifiedTableName(data.table_name, catalog_name, schema_name, tbl_name);

    auto &entry =
        Catalog::GetEntry<TableCatalogEntry>(context, catalog_name, schema_name, tbl_name);
    if (!entry.IsDuckTable()) {
        throw InvalidInputException("%s requires a persistent DuckDB table",
                                    data.pin_mode ? "tenzza_pin" : "tenzza_unpin");
    }
    auto &dt = entry.Cast<DuckTableEntry>();

    // Resolve requested physical column indices against table schema.
    const ColumnList &col_list = dt.GetColumns();
    std::unordered_map<std::string, idx_t> name_to_logical;
    for (auto &col : col_list.Physical()) {
        name_to_logical.emplace(StringUtil::Lower(col.Name()), col.Logical().index);
    }

    std::vector<uint32_t> target_col_ids;
    std::vector<GpuFixedCompColSpec> fixed_specs;
    std::vector<StorageIndex> str_cols;
    std::unordered_set<uint32_t> seen_ids;

    if (data.has_column_filter) {
        for (size_t i = 0; i < data.requested_columns.size(); ++i) {
            const std::string lower_name = StringUtil::Lower(data.requested_columns[i]);
            auto it = name_to_logical.find(lower_name);
            if (it == name_to_logical.end()) {
                throw BinderException("Column '%s' not found in table '%s'",
                                      data.requested_columns[i], data.table_name);
            }
            const auto &col_def = col_list.GetColumn(LogicalIndex(it->second));
            const auto phys = col_list.LogicalToPhysical(col_def.Logical());
            const uint32_t cidx = static_cast<uint32_t>(phys.index);
            if (!seen_ids.insert(cidx).second) {
                continue;
            }
            if (data.pin_mode) {
                if (IsSupportedFixedPinType(col_def.Type())) {
                    GpuFixedCompColSpec spec;
                    spec.col_idx = StorageIndex(phys.index);
                    spec.col_type = col_def.Type();
                    fixed_specs.push_back(spec);
                    target_col_ids.push_back(cidx);
                } else if (col_def.Type().id() == LogicalTypeId::VARCHAR) {
                    str_cols.push_back(StorageIndex(phys.index));
                    target_col_ids.push_back(cidx);
                } else {
                    throw InvalidInputException(
                        "tenzza_pin does not yet support pinning column '%s' of type %s",
                        col_def.Name(), col_def.Type().ToString());
                }
            } else {
                target_col_ids.push_back(cidx);
            }
        }
    } else {
        for (auto &col : col_list.Physical()) {
            const auto phys = col_list.LogicalToPhysical(col.Logical());
            const uint32_t cidx = static_cast<uint32_t>(phys.index);
            if (!seen_ids.insert(cidx).second) {
                continue;
            }
            if (IsSupportedFixedPinType(col.Type())) {
                GpuFixedCompColSpec spec;
                spec.col_idx = StorageIndex(phys.index);
                spec.col_type = col.Type();
                fixed_specs.push_back(spec);
                target_col_ids.push_back(cidx);
            } else if (col.Type().id() == LogicalTypeId::VARCHAR) {
                str_cols.push_back(StorageIndex(phys.index));
                target_col_ids.push_back(cidx);
            }
        }
    }

    const tqex_gpu_store::GpuColumnStoreAPI *store =
        NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->set_table_pinned || !store->pinned_bytes) {
        if (!data.pin_mode) {
            output.SetCardinality(1);
            output.SetValue(0, 0, Value(dt.name));
            output.SetValue(1, 0, Value::BIGINT(0));
            output.SetValue(2, 0, Value::BIGINT(0));
            output.SetValue(3, 0, Value("unpinned"));
            state.finished = true;
            return;
        }
        throw InvalidInputException(
            "tenzza_pin requires an active GPU column store (libtqex_rocm_fast.so with GPU device)");
    }

    if (!data.pin_mode) {
        const uint64_t th = ComputeVersionedGpuTableHash(dt);
        uint64_t total_pinned = 0ULL;
        const uint32_t *col_ptr =
            (data.has_column_filter && !target_col_ids.empty()) ? target_col_ids.data() : nullptr;
        const uint32_t col_cnt =
            data.has_column_filter ? static_cast<uint32_t>(target_col_ids.size()) : 0u;
        const int rc = store->set_table_pinned(th, col_ptr, col_cnt, 0, &total_pinned);
        if (rc != 0) {
            throw InternalException("tenzza_unpin failed with error code %d", rc);
        }
        output.SetCardinality(1);
        output.SetValue(0, 0, Value(dt.name));
        output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(target_col_ids.size())));
        output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(total_pinned)));
        output.SetValue(3, 0, Value("unpinned"));
        state.finished = true;
        return;
    }

    // Pin path: table must be a cleanly checkpointed persistent DuckDB table.
    if (!IsTableCleanForGpuResidentCache(context, dt)) {
        throw InvalidInputException(
            "tenzza_pin requires a checkpointed persistent DuckDB table (run CHECKPOINT first)");
    }
    const uint64_t total_rows = static_cast<uint64_t>(dt.GetStorage().GetTotalRows());
    if (total_rows == 0ULL) {
        output.SetCardinality(1);
        output.SetValue(0, 0, Value(dt.name));
        output.SetValue(1, 0, Value::BIGINT(0));
        output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(store->pinned_bytes())));
        output.SetValue(3, 0, Value("empty"));
        state.finished = true;
        return;
    }
    if (target_col_ids.empty()) {
        output.SetCardinality(1);
        output.SetValue(0, 0, Value(dt.name));
        output.SetValue(1, 0, Value::BIGINT(0));
        output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(store->pinned_bytes())));
        output.SetValue(3, 0, Value("no_supported_columns"));
        state.finished = true;
        return;
    }

    const uint64_t th = ComputeVersionedGpuTableHash(dt);
#ifdef TQEX_PACKED_VARCHAR_130
    if (!EnsureGpuMixedCompColumns(context, dt, th, total_rows, fixed_specs, str_cols, store,
                                   /*allow_fallback=*/true)) {
        throw InvalidInputException(
            "tenzza_pin failed to load requested columns of '%s' into the GPU column store",
            data.table_name);
    }
#else
    throw InvalidInputException("tenzza_pin requires DuckDB 1.3.0 compressed column-store support");
#endif

    uint64_t total_pinned = 0ULL;
    const int rc = store->set_table_pinned(th, target_col_ids.data(),
                                           static_cast<uint32_t>(target_col_ids.size()), 1,
                                           &total_pinned);
    if (rc == -2) {
        throw OutOfMemoryException(
            "tenzza_pin rejected: pinning '%s' exceeds the 80%% GPU VRAM pin budget "
            "(current pinned_bytes=%llu)",
            data.table_name, static_cast<unsigned long long>(total_pinned));
    }
    if (rc != 0) {
        throw InternalException("tenzza_pin failed with error code %d", rc);
    }

    output.SetCardinality(1);
    output.SetValue(0, 0, Value(dt.name));
    output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(target_col_ids.size())));
    output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(total_pinned)));
    output.SetValue(3, 0, Value("pinned"));
    state.finished = true;
}

} // namespace

void RegisterTenzzaPinFunctions(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);

    TableFunctionSet pin_set("tenzza_pin");
    pin_set.AddFunction(
        TableFunction({LogicalType::VARCHAR}, TenzzaPinExecute, TenzzaPinBind, TenzzaPinInit));
    pin_set.AddFunction(TableFunction({LogicalType::VARCHAR, LogicalType::LIST(LogicalType::VARCHAR)},
                                      TenzzaPinExecute, TenzzaPinBind, TenzzaPinInit));
    CreateTableFunctionInfo pin_info(pin_set);
    catalog.CreateTableFunction(*connection.context, pin_info);

    TableFunctionSet unpin_set("tenzza_unpin");
    unpin_set.AddFunction(
        TableFunction({LogicalType::VARCHAR}, TenzzaPinExecute, TenzzaUnpinBind, TenzzaPinInit));
    unpin_set.AddFunction(
        TableFunction({LogicalType::VARCHAR, LogicalType::LIST(LogicalType::VARCHAR)},
                      TenzzaPinExecute, TenzzaUnpinBind, TenzzaPinInit));
    CreateTableFunctionInfo unpin_info(unpin_set);
    catalog.CreateTableFunction(*connection.context, unpin_info);
}

} // namespace tqex
} // namespace duckdb
