// SPDX-License-Identifier: Apache-2.0
#include "storage/vortex_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/local_file_metadata_cache.hpp"
#include "storage/vortex_direct_adapter.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

struct VortexZonePredicate {
    uint32_t col_idx;
    ExpressionType op;
    Value constant;

    VortexZonePredicate() : col_idx(0u), op(ExpressionType::INVALID) {}
};

struct ReadVortexBindData : public TableFunctionData {
    std::string path;
    std::shared_ptr<VortexDirectAdapter> adapter;
    std::vector<LogicalType> col_types;
    std::vector<VortexZonePredicate> predicates;

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<ReadVortexBindData>();
        copy->path = path;
        copy->adapter = adapter;
        copy->col_types = col_types;
        copy->predicates = predicates;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<ReadVortexBindData>();
        return path == other.path && adapter.get() == other.adapter.get();
    }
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

template <typename T>
bool EvalZoneRangeKeep(ExpressionType op, T cval, T mn, T mx) {
    switch (op) {
    case ExpressionType::COMPARE_EQUAL:                return cval >= mn && cval <= mx;
    case ExpressionType::COMPARE_NOTEQUAL:             return !(mn == cval && mx == cval);
    case ExpressionType::COMPARE_LESSTHAN:             return mn < cval;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:    return mn <= cval;
    case ExpressionType::COMPARE_GREATERTHAN:          return mx > cval;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return mx >= cval;
    default:                                           return true;
    }
}

bool BlockMayMatchZonePredicate(const StorageBlockStats &st, const LogicalType &col_type,
                                const VortexZonePredicate &pred) {
    const ExpressionType op = pred.op;
    if (op != ExpressionType::COMPARE_EQUAL && op != ExpressionType::COMPARE_NOTEQUAL &&
        op != ExpressionType::COMPARE_LESSTHAN && op != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
        op != ExpressionType::COMPARE_GREATERTHAN &&
        op != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
        return true;
    }
    if (pred.constant.IsNull() || st.all_null) {
        return false;
    }
    if (!st.has_min_max) {
        return true;
    }
    Value cast_v;
    try {
        cast_v = (pred.constant.type() == col_type) ? pred.constant
                                                    : pred.constant.DefaultCastAs(col_type);
    } catch (...) {
        return true;
    }
    if (cast_v.IsNull()) {
        return false;
    }
    if (st.is_floating) {
        if (std::isnan(st.min_f64) || std::isnan(st.max_f64)) {
            return true;
        }
        double cval = 0.0;
        if (col_type.InternalType() == PhysicalType::FLOAT) {
            cval = static_cast<double>(FloatValue::Get(cast_v));
        } else if (col_type.InternalType() == PhysicalType::DOUBLE) {
            cval = DoubleValue::Get(cast_v);
        } else {
            return true;
        }
        if (std::isnan(cval)) {
            return true;
        }
        return EvalZoneRangeKeep(op, cval, st.min_f64, st.max_f64);
    }

    int64_t cval = 0;
    switch (col_type.InternalType()) {
    case PhysicalType::BOOL:   cval = BooleanValue::Get(cast_v) ? 1 : 0; break;
    case PhysicalType::INT8:   cval = static_cast<int64_t>(TinyIntValue::Get(cast_v)); break;
    case PhysicalType::INT16:  cval = static_cast<int64_t>(SmallIntValue::Get(cast_v)); break;
    case PhysicalType::INT32:  cval = static_cast<int64_t>(IntegerValue::Get(cast_v)); break;
    case PhysicalType::INT64:  cval = BigIntValue::Get(cast_v); break;
    case PhysicalType::UINT8:  cval = static_cast<int64_t>(UTinyIntValue::Get(cast_v)); break;
    case PhysicalType::UINT16: cval = static_cast<int64_t>(USmallIntValue::Get(cast_v)); break;
    case PhysicalType::UINT32: cval = static_cast<int64_t>(UIntegerValue::Get(cast_v)); break;
    case PhysicalType::UINT64: {
        const uint64_t u = UBigIntValue::Get(cast_v);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return true;
        }
        cval = static_cast<int64_t>(u);
        break;
    }
    default:
        return true;
    }
    if (st.min_i64 > st.max_i64) {
        return true;
    }
    return EvalZoneRangeKeep(op, cval, st.min_i64, st.max_i64);
}

void ReadVortexPushPredicates(ClientContext & /*context*/, LogicalGet &get, FunctionData *bind_data,
                              vector<unique_ptr<Expression> > &filters) {
    auto &binding = (bind_data ? bind_data : get.bind_data.get())->Cast<ReadVortexBindData>();
    const auto &ids = get.GetColumnIds();
    for (size_t i = 0u; i < filters.size(); ++i) {
        const auto &expr = filters[i];
        if (!expr || expr->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) {
            continue;
        }
        const auto &cmp = expr->Cast<BoundComparisonExpression>();
        const Expression *column = cmp.left.get();
        const Expression *constant = cmp.right.get();
        ExpressionType op = cmp.GetExpressionType();
        if (column->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            std::swap(column, constant);
            op = FlipComparisonExpression(op);
        }
        if (column->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
            constant->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            continue;
        }
        const auto &ref = column->Cast<BoundColumnRefExpression>().binding;
        if (ref.table_index == get.table_index && ref.column_index < ids.size()) {
            VortexZonePredicate zp;
            zp.col_idx = static_cast<uint32_t>(ids[ref.column_index].GetPrimaryIndex());
            zp.op = op;
            zp.constant = constant->Cast<BoundConstantExpression>().value;
            binding.predicates.push_back(zp);
        }
    }
    for (auto it = get.table_filters.filters.begin(); it != get.table_filters.filters.end(); ++it) {
        if (it->second && it->second->filter_type == TableFilterType::CONSTANT_COMPARISON &&
            it->first < ids.size()) {
            const auto &f = it->second->Cast<ConstantFilter>();
            VortexZonePredicate zp;
            zp.col_idx = static_cast<uint32_t>(ids[it->first].GetPrimaryIndex());
            zp.op = f.comparison_type;
            zp.constant = f.constant;
            binding.predicates.push_back(zp);
        }
    }
}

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
    std::vector<LogicalType> col_types;
    col_types.reserve(cols.size());
    for (size_t i = 0; i < cols.size(); ++i) {
        std::string type_err;
        LogicalType lt = VortexColumnToLogicalType(cols[i], type_err);
        if (lt.id() == LogicalTypeId::INVALID) {
            throw InvalidInputException("%s", type_err.c_str());
        }
        names.emplace_back(cols[i].name);
        return_types.emplace_back(lt);
        col_types.push_back(lt);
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
    bind_data->col_types = std::move(col_types);
    return unique_ptr<FunctionData>(bind_data.release());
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
            bool pruned = false;
            for (size_t pi = 0u; pi < bind_data.predicates.size(); ++pi) {
                const VortexZonePredicate &pred = bind_data.predicates[pi];
                if (pred.col_idx >= col_count || pred.col_idx >= bind_data.col_types.size()) {
                    continue;
                }
                StorageBlockStats st;
                if (bind_data.adapter->GetBlockStats(gstate.current_block, pred.col_idx, st) &&
                    !BlockMayMatchZonePredicate(st, bind_data.col_types[pred.col_idx], pred)) {
                    pruned = true;
                    break;
                }
            }
            if (pruned) {
                SetStorageBackend(StorageBackendKindToName(bind_data.adapter->BackendKind()));
                SetStorageIoTransport(IoTransportKindToName(bind_data.adapter->TransportKind()));
                AddStorageRgPruned(1);
                ++gstate.current_block;
                continue;
            }

            uint64_t rstart = 0;
            uint64_t rcount = 0;
            if (!bind_data.adapter->GetBlockRange(gstate.current_block, rstart, rcount)) {
                throw InvalidInputException("UNSUPPORTED_VORTEX_LAYOUT: invalid block range");
            }

            std::vector<uint32_t> all_cols(col_count);
            for (uint32_t c = 0u; c < col_count; ++c) {
                all_cols[c] = c;
            }
            std::string err;
            if (!bind_data.adapter->DecodeBlockColumnsBatch(gstate.current_block, all_cols,
                                                            gstate.decoded_cols, &err)) {
                throw InvalidInputException("%s", err.c_str());
            }

            gstate.current_block_rows = rcount;
            gstate.row_in_block = 0;
            gstate.block_loaded = true;
            SetStorageBackend(StorageBackendKindToName(bind_data.adapter->BackendKind()));
            SetStorageIoTransport(IoTransportKindToName(bind_data.adapter->TransportKind()));
            AddStorageRgLoaded(1);
            AddStorageCompressedSegsLoaded(static_cast<int64_t>(col_count));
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
    fn.pushdown_complex_filter = ReadVortexPushPredicates;
    CreateTableFunctionInfo info(fn);
    catalog.CreateTableFunction(*connection.context, info);
    RegisterMetaCacheStatsFunction(connection);
}

} // namespace tenzza
} // namespace duckdb
