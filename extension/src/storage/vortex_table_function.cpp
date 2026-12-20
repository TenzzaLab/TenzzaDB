// SPDX-License-Identifier: Apache-2.0
#include "storage/vortex_table_function.hpp"
#include "storage/vortex_direct_adapter.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

LogicalType VortexColumnToLogicalType(const VortexColumnSchema &col, std::string &error_out) {
    switch (col.kind) {
    case VortexTypeKind::NULL_TYPE:
        return LogicalType::SQLNULL;
    case VortexTypeKind::BOOL:
        return LogicalType::BOOLEAN;
    case VortexTypeKind::UTF8:
        return LogicalType::VARCHAR;
    case VortexTypeKind::BINARY:
        return LogicalType::BLOB;
    case VortexTypeKind::PRIMITIVE:
        switch (col.ptype) {
        case VortexPType::U8:
            return LogicalType::UTINYINT;
        case VortexPType::U16:
            return LogicalType::USMALLINT;
        case VortexPType::U32:
            return LogicalType::UINTEGER;
        case VortexPType::U64:
            return LogicalType::UBIGINT;
        case VortexPType::I8:
            return LogicalType::TINYINT;
        case VortexPType::I16:
            return LogicalType::SMALLINT;
        case VortexPType::I32:
            return LogicalType::INTEGER;
        case VortexPType::I64:
            return LogicalType::BIGINT;
        case VortexPType::F32:
            return LogicalType::FLOAT;
        case VortexPType::F64:
            return LogicalType::DOUBLE;
        default:
            error_out = "UNSUPPORTED_VORTEX_LAYOUT: unsupported primitive type for column '" +
                        col.name + "'";
            return LogicalType::INVALID;
        }
    default:
        error_out = "UNSUPPORTED_VORTEX_LAYOUT: unsupported column type for '" + col.name + "'";
        return LogicalType::INVALID;
    }
}

struct ReadVortexBindData : public TableFunctionData {
    std::string path;
    std::shared_ptr<VortexDirectAdapter> adapter;
};

struct ReadVortexGlobalState : public GlobalTableFunctionState {
    std::mutex scan_mu;
    uint32_t current_block;
    uint64_t row_in_block;
    bool block_loaded;
    uint64_t current_block_rows;
    std::vector<VortexDecodedColumn> decoded_cols;

    ReadVortexGlobalState()
        : current_block(0), row_in_block(0), block_loaded(false), current_block_rows(0) {}

    idx_t MaxThreads() const override { return 1; }
};

void WriteColumnSliceToVector(const VortexDecodedColumn &col, uint64_t src_offset,
                              idx_t count, Vector &vec) {
    if (col.kind == VortexTypeKind::NULL_TYPE) {
        auto &validity = FlatVector::Validity(vec);
        validity.SetAllInvalid(count);
        return;
    }
    auto &validity = FlatVector::Validity(vec);
    validity.SetAllValid(count);

    if (col.kind == VortexTypeKind::BOOL) {
        auto *dst = FlatVector::GetData<bool>(vec);
        for (idx_t i = 0; i < count; ++i) {
            const uint64_t s = src_offset + static_cast<uint64_t>(i);
            if (!col.IsValid(s)) {
                validity.SetInvalid(i);
                dst[i] = false;
            } else {
                dst[i] = (col.bool_values[static_cast<size_t>(s)] != 0u);
            }
        }
        return;
    }

    if (col.kind == VortexTypeKind::UTF8 || col.kind == VortexTypeKind::BINARY) {
        auto *dst = FlatVector::GetData<string_t>(vec);
        for (idx_t i = 0; i < count; ++i) {
            const uint64_t s = src_offset + static_cast<uint64_t>(i);
            if (!col.IsValid(s)) {
                validity.SetInvalid(i);
                continue;
            }
            const size_t si = static_cast<size_t>(s);
            const uint32_t bstart = col.str_offsets[si];
            const uint32_t bend = col.str_offsets[si + 1u];
            const idx_t slen = static_cast<idx_t>(bend - bstart);
            const char *sptr = (slen > 0u)
                                   ? reinterpret_cast<const char *>(col.str_bytes.data() + bstart)
                                   : "";
            if (col.kind == VortexTypeKind::UTF8) {
                dst[i] = StringVector::AddString(vec, sptr, slen);
            } else {
                dst[i] = StringVector::AddStringOrBlob(vec, sptr, slen);
            }
        }
        return;
    }

    if (col.kind == VortexTypeKind::PRIMITIVE) {
        switch (col.ptype) {
        case VortexPType::U8: {
            auto *dst = FlatVector::GetData<uint8_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0;
                } else {
                    dst[i] = static_cast<uint8_t>(col.u64_values[static_cast<size_t>(s)]);
                }
            }
            return;
        }
        case VortexPType::U16: {
            auto *dst = FlatVector::GetData<uint16_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0;
                } else {
                    dst[i] = static_cast<uint16_t>(col.u64_values[static_cast<size_t>(s)]);
                }
            }
            return;
        }
        case VortexPType::U32: {
            auto *dst = FlatVector::GetData<uint32_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0;
                } else {
                    dst[i] = static_cast<uint32_t>(col.u64_values[static_cast<size_t>(s)]);
                }
            }
            return;
        }
        case VortexPType::U64: {
            auto *dst = FlatVector::GetData<uint64_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0;
                } else {
                    dst[i] = col.u64_values[static_cast<size_t>(s)];
                }
            }
            return;
        }
        case VortexPType::I8: {
            auto *dst = FlatVector::GetData<int8_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0;
                } else {
                    dst[i] = static_cast<int8_t>(col.i64_values[static_cast<size_t>(s)]);
                }
            }
            return;
        }
        case VortexPType::I16: {
            auto *dst = FlatVector::GetData<int16_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0;
                } else {
                    dst[i] = static_cast<int16_t>(col.i64_values[static_cast<size_t>(s)]);
                }
            }
            return;
        }
        case VortexPType::I32: {
            auto *dst = FlatVector::GetData<int32_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0;
                } else {
                    dst[i] = static_cast<int32_t>(col.i64_values[static_cast<size_t>(s)]);
                }
            }
            return;
        }
        case VortexPType::I64: {
            auto *dst = FlatVector::GetData<int64_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0;
                } else {
                    dst[i] = col.i64_values[static_cast<size_t>(s)];
                }
            }
            return;
        }
        case VortexPType::F32: {
            auto *dst = FlatVector::GetData<float>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0.0f;
                } else {
                    dst[i] = col.f32_values[static_cast<size_t>(s)];
                }
            }
            return;
        }
        case VortexPType::F64: {
            auto *dst = FlatVector::GetData<double>(vec);
            for (idx_t i = 0; i < count; ++i) {
                const uint64_t s = src_offset + static_cast<uint64_t>(i);
                if (!col.IsValid(s)) {
                    validity.SetInvalid(i);
                    dst[i] = 0.0;
                } else {
                    dst[i] = col.f64_values[static_cast<size_t>(s)];
                }
            }
            return;
        }
        default:
            break;
        }
    }
}

unique_ptr<FunctionData> ReadVortexBind(ClientContext &context, TableFunctionBindInput &input,
                                        vector<LogicalType> &return_types, vector<string> &names) {
    if (input.inputs.empty() || input.inputs[0].IsNull()) {
        throw BinderException("UNSUPPORTED_VORTEX_LAYOUT: read_vortex(path) requires a non-NULL path");
    }
    const std::string path = input.inputs[0].ToString();
    std::shared_ptr<VortexDirectAdapter> adapter(new VortexDirectAdapter());
    std::string err;
    if (!adapter->Open(path, &err)) {
        throw InvalidInputException("%s", err.c_str());
    }
    const auto &cols = adapter->Columns();
    for (size_t i = 0; i < cols.size(); ++i) {
        std::string type_err;
        LogicalType lt = VortexColumnToLogicalType(cols[i], type_err);
        if (lt.id() == LogicalTypeId::INVALID) {
            throw InvalidInputException("%s", type_err.c_str());
        }
        names.emplace_back(cols[i].name);
        return_types.emplace_back(lt);
    }

    auto hook_state = GetOrCreateTenzzaState(context);
    if (hook_state) {
        auto stats_state = hook_state->GetOrCreateStorageStatsState();
        ScopedStorageStatsContext scoped_stats(stats_state.get());
        SetStorageBackend(StorageBackendKindToName(adapter->BackendKind()));
        SetStorageIoTransport(IoTransportKindToName(adapter->TransportKind()));
    }

    auto bind_data = make_uniq<ReadVortexBindData>();
    bind_data->path = path;
    bind_data->adapter = adapter;
    return std::move(bind_data);
}

unique_ptr<GlobalTableFunctionState> ReadVortexInit(ClientContext &context,
                                                    TableFunctionInitInput &input) {
    const auto &bind_data = input.bind_data->Cast<ReadVortexBindData>();
    auto hook_state = GetOrCreateTenzzaState(context);
    if (hook_state) {
        auto stats_state = hook_state->GetOrCreateStorageStatsState();
        ScopedStorageStatsContext scoped_stats(stats_state.get());
        ResetStorageStats();
        SetStorageBackend(StorageBackendKindToName(bind_data.adapter->BackendKind()));
        SetStorageIoTransport(IoTransportKindToName(bind_data.adapter->TransportKind()));
    }
    return make_uniq<ReadVortexGlobalState>();
}

void ReadVortexScan(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    const auto &bind_data = input.bind_data->Cast<ReadVortexBindData>();
    auto &gstate = input.global_state->Cast<ReadVortexGlobalState>();
    std::lock_guard<std::mutex> lk(gstate.scan_mu);

    const uint32_t block_count = bind_data.adapter->GetBlockCount();
    const uint32_t col_count = bind_data.adapter->GetColumnCount();

    auto hook_state = GetOrCreateTenzzaState(context);
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext scoped_stats(stats_state.get());

    while (gstate.current_block < block_count) {
        if (!gstate.block_loaded) {
            uint64_t rstart = 0;
            uint64_t rcount = 0;
            if (!bind_data.adapter->GetBlockRange(gstate.current_block, rstart, rcount)) {
                throw InvalidInputException("UNSUPPORTED_VORTEX_LAYOUT: invalid block range");
            }
            gstate.decoded_cols.clear();
            gstate.decoded_cols.resize(col_count);
            int64_t segs_loaded = 0;
            for (uint32_t c = 0; c < col_count; ++c) {
                std::string err;
                if (!bind_data.adapter->DecodeColumnBlock(gstate.current_block, c,
                                                          gstate.decoded_cols[c], &err)) {
                    throw InvalidInputException("%s", err.c_str());
                }
                ++segs_loaded;
            }
            gstate.current_block_rows = rcount;
            gstate.row_in_block = 0;
            gstate.block_loaded = true;
            SetStorageBackend(StorageBackendKindToName(bind_data.adapter->BackendKind()));
            SetStorageIoTransport(IoTransportKindToName(bind_data.adapter->TransportKind()));
            AddStorageRgLoaded(1);
            AddStorageCompressedSegsLoaded(segs_loaded);
        }

        if (gstate.row_in_block >= gstate.current_block_rows) {
            ++gstate.current_block;
            gstate.block_loaded = false;
            gstate.decoded_cols.clear();
            continue;
        }

        const uint64_t remaining = gstate.current_block_rows - gstate.row_in_block;
        const idx_t emit_count = static_cast<idx_t>(
            std::min<uint64_t>(remaining, static_cast<uint64_t>(STANDARD_VECTOR_SIZE)));
        for (uint32_t c = 0; c < col_count; ++c) {
            WriteColumnSliceToVector(gstate.decoded_cols[c], gstate.row_in_block, emit_count,
                                     output.data[c]);
        }
        gstate.row_in_block += static_cast<uint64_t>(emit_count);
        output.SetCardinality(emit_count);
        return;
    }

    output.SetCardinality(0);
}

} // namespace

void RegisterReadVortexTableFunction(const Connection &connection) {
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);
    TableFunction fn("read_vortex", {LogicalType::VARCHAR}, ReadVortexScan, ReadVortexBind,
                     ReadVortexInit);
    CreateTableFunctionInfo info(fn);
    catalog.CreateTableFunction(*connection.context, info);
}

} // namespace tenzza
} // namespace duckdb
