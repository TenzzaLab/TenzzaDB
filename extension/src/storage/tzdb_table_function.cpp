// SPDX-License-Identifier: Apache-2.0
// SQL table functions for `.tzdb` v1 columnar storage:
//   1. tenzza_scan_tzdb(path VARCHAR) with projection pushdown, filter pushdown,
//      ZoneMap + Bloom64 row-group pruning, and parallel multi-threaded scan.
//   2. tenzza_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec])
//   3. tenzza_append_tzdb(tzdb_path, source_sql [, outer_codec])
//   4. tenzza_tzdb_info(tzdb_path)
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/tzdb_table_function.hpp"
#include "storage/tzdb_delta_compactor.hpp"
#include "storage/tzdb_skip_index.hpp"
#include "plan/func_alias_canonical.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "tenzza_optimizer_hook.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/constants.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/file_system.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/copy_function.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/query_result.hpp"
#include "duckdb/parser/parsed_data/create_copy_function_info.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"
#include "duckdb/planner/operator/logical_copy_to_file.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/table_filter.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

// ============================================================================
// ZoneMap + Bloom64 Row-Group Pruning for tenzza_scan_tzdb
// ============================================================================

bool ExtractSignedInt64FromValue(const TzdbColSchema &schema, const Value &val, int64_t &out) {
    if (val.IsNull()) {
        return false;
    }
    const LogicalType &lt = val.type();
    switch (static_cast<TzdbLogicalType>(schema.logical_type)) {
    case TZDB_TYPE_INT8:
        if (lt.id() == LogicalTypeId::TINYINT) {
            out = static_cast<int64_t>(val.GetValueUnsafe<int8_t>());
            return true;
        }
        return false;
    case TZDB_TYPE_INT16:
        if (lt.id() == LogicalTypeId::SMALLINT) {
            out = static_cast<int64_t>(val.GetValueUnsafe<int16_t>());
            return true;
        }
        return false;
    case TZDB_TYPE_INT32:
        if (lt.id() == LogicalTypeId::INTEGER) {
            out = static_cast<int64_t>(val.GetValueUnsafe<int32_t>());
            return true;
        }
        return false;
    case TZDB_TYPE_INT64:
        if (lt.id() == LogicalTypeId::BIGINT) {
            out = val.GetValueUnsafe<int64_t>();
            return true;
        }
        return false;
    case TZDB_TYPE_DATE:
        if (lt.id() == LogicalTypeId::DATE) {
            out = static_cast<int64_t>(val.GetValueUnsafe<date_t>().days);
            return true;
        }
        return false;
    case TZDB_TYPE_TIMESTAMP:
        if (lt.id() == LogicalTypeId::TIMESTAMP) {
            out = val.GetValueUnsafe<timestamp_t>().value;
            return true;
        }
        return false;
    case TZDB_TYPE_TIMESTAMP_S:
        if (lt.id() == LogicalTypeId::TIMESTAMP_SEC) {
            out = val.GetValueUnsafe<timestamp_sec_t>().value;
            return true;
        }
        return false;
    case TZDB_TYPE_TIMESTAMP_MS:
        if (lt.id() == LogicalTypeId::TIMESTAMP_MS) {
            out = val.GetValueUnsafe<timestamp_ms_t>().value;
            return true;
        }
        return false;
    case TZDB_TYPE_TIMESTAMP_NS:
        if (lt.id() == LogicalTypeId::TIMESTAMP_NS) {
            out = val.GetValueUnsafe<timestamp_ns_t>().value;
            return true;
        }
        return false;
    case TZDB_TYPE_DECIMAL_16:
        if (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(lt) == schema.type_scale &&
            lt.InternalType() == PhysicalType::INT16) {
            out = static_cast<int64_t>(val.GetValueUnsafe<int16_t>());
            return true;
        }
        return false;
    case TZDB_TYPE_DECIMAL_32:
        if (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(lt) == schema.type_scale &&
            lt.InternalType() == PhysicalType::INT32) {
            out = static_cast<int64_t>(val.GetValueUnsafe<int32_t>());
            return true;
        }
        return false;
    case TZDB_TYPE_DECIMAL_64:
        if (lt.id() == LogicalTypeId::DECIMAL && DecimalType::GetScale(lt) == schema.type_scale &&
            lt.InternalType() == PhysicalType::INT64) {
            out = val.GetValueUnsafe<int64_t>();
            return true;
        }
        return false;
    default:
        return false;
    }
}

bool ExtractUnsignedInt64FromValue(const TzdbColSchema &schema, const Value &val, uint64_t &out) {
    if (val.IsNull()) {
        return false;
    }
    const LogicalType &lt = val.type();
    switch (static_cast<TzdbLogicalType>(schema.logical_type)) {
    case TZDB_TYPE_BOOL:
        if (lt.id() == LogicalTypeId::BOOLEAN) {
            out = val.GetValueUnsafe<bool>() ? 1ULL : 0ULL;
            return true;
        }
        return false;
    case TZDB_TYPE_UINT8:
        if (lt.id() == LogicalTypeId::UTINYINT) {
            out = static_cast<uint64_t>(val.GetValueUnsafe<uint8_t>());
            return true;
        }
        return false;
    case TZDB_TYPE_UINT16:
        if (lt.id() == LogicalTypeId::USMALLINT) {
            out = static_cast<uint64_t>(val.GetValueUnsafe<uint16_t>());
            return true;
        }
        return false;
    case TZDB_TYPE_UINT32:
        if (lt.id() == LogicalTypeId::UINTEGER) {
            out = static_cast<uint64_t>(val.GetValueUnsafe<uint32_t>());
            return true;
        }
        return false;
    case TZDB_TYPE_UINT64:
        if (lt.id() == LogicalTypeId::UBIGINT) {
            out = val.GetValueUnsafe<uint64_t>();
            return true;
        }
        return false;
    default:
        return false;
    }
}

bool ExtractDoubleFromValue(const TzdbColSchema &schema, const Value &val, double &out) {
    if (val.IsNull()) {
        return false;
    }
    if (schema.logical_type == TZDB_TYPE_FLOAT && val.type().id() == LogicalTypeId::FLOAT) {
        out = static_cast<double>(val.GetValueUnsafe<float>());
        return true;
    }
    if (schema.logical_type == TZDB_TYPE_DOUBLE && val.type().id() == LogicalTypeId::DOUBLE) {
        out = val.GetValueUnsafe<double>();
        return true;
    }
    return false;
}

bool ZoneMapCanMatchComparison(const TzdbColSchema &schema, const TzdbChunkDesc &chunk,
                               ExpressionType cmp_type, const Value &val) {
    const TzdbRgZoneMap &zm = chunk.zone_map;
    if (cmp_type != ExpressionType::COMPARE_EQUAL &&
        cmp_type != ExpressionType::COMPARE_NOTEQUAL &&
        cmp_type != ExpressionType::COMPARE_LESSTHAN &&
        cmp_type != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
        cmp_type != ExpressionType::COMPARE_GREATERTHAN &&
        cmp_type != ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
        return true;
    }
    if (val.IsNull()) {
        // Standard SQL comparison with NULL never yields TRUE.
        return false;
    }
    if (chunk.row_count == 0u || chunk.validity_mode == TZDB_VAL_ALL_NULL ||
        zm.null_count >= chunk.row_count) {
        return false;
    }

    // VARCHAR pruning via 8-byte big-endian prefix bounds + exact Bloom64 hash.
    if (schema.logical_type == TZDB_TYPE_VARCHAR) {
        if (val.type().id() != LogicalTypeId::VARCHAR) {
            return true;
        }
        const std::string &sv = StringValue::Get(val);
        const uint8_t *sp =
            sv.empty() ? nullptr : reinterpret_cast<const uint8_t *>(sv.data());
        const uint32_t slen = static_cast<uint32_t>(sv.size());
        if (cmp_type == ExpressionType::COMPARE_NOTEQUAL && slen == 0u && chunk.extra_u32_1 == 0u) {
            return false;
        }
        if (cmp_type == ExpressionType::COMPARE_EQUAL && slen > chunk.extra_u32_1) {
            return false;
        }
        const uint64_t p8 = tzdb_str_prefix8_be(sp, slen);
        if (zm.has_min_max) {
            if (cmp_type == ExpressionType::COMPARE_EQUAL) {
                if (p8 < zm.min_str8 || p8 > zm.max_str8) return false;
            } else if (cmp_type == ExpressionType::COMPARE_LESSTHAN) {
                if (sv.empty() || p8 < zm.min_str8) return false;
            } else if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO) {
                if (p8 < zm.min_str8) return false;
            } else if (cmp_type == ExpressionType::COMPARE_GREATERTHAN ||
                       cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO) {
                if (p8 > zm.max_str8) return false;
            }
        }
        if (cmp_type == ExpressionType::COMPARE_EQUAL) {
            const uint64_t h = tzdb_hash_bytes64(sp, slen);
            if (!tzdb_bloom64_may_contain_hash(zm.bloom64, h)) {
                return false;
            }
        }
        return true;
    }

    // HUGEINT / 128-bit DECIMAL.
    if (schema.logical_type == TZDB_TYPE_HUGEINT) {
        if (val.type().InternalType() != PhysicalType::INT128) {
            return true;
        }
        if (schema.type_precision > 0u &&
            (val.type().id() != LogicalTypeId::DECIMAL ||
             DecimalType::GetScale(val.type()) != schema.type_scale)) {
            return true;
        }
        const hugeint_t hv = val.GetValueUnsafe<hugeint_t>();
        if (cmp_type == ExpressionType::COMPARE_EQUAL) {
            const uint64_t h = tzdb_hash_bytes64(reinterpret_cast<const uint8_t *>(&hv), 16u);
            if (!tzdb_bloom64_may_contain_hash(zm.bloom64, h)) {
                return false;
            }
        }
        const int64_t expected_hi = (static_cast<int64_t>(hv.lower) < 0) ? -1LL : 0LL;
        if (zm.has_min_max && !zm.is_floating && !zm.is_unsigned && hv.upper == expected_hi) {
            const int64_t c = static_cast<int64_t>(hv.lower);
            if (cmp_type == ExpressionType::COMPARE_EQUAL && (c < zm.min_i64 || c > zm.max_i64)) {
                return false;
            }
            if (cmp_type == ExpressionType::COMPARE_NOTEQUAL && zm.min_i64 == c && zm.max_i64 == c) {
                return false;
            }
            if (cmp_type == ExpressionType::COMPARE_LESSTHAN && zm.min_i64 >= c) return false;
            if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO && zm.min_i64 > c) return false;
            if (cmp_type == ExpressionType::COMPARE_GREATERTHAN && zm.max_i64 <= c) return false;
            if (cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO && zm.max_i64 < c) {
                return false;
            }
        }
        return true;
    }

    // Floating-point columns (conservative on NaN / signed zero).
    if (IsTzdbFixedFloating(schema.logical_type)) {
        double dv = 0.0;
        if (!ExtractDoubleFromValue(schema, val, dv) || std::isnan(dv)) {
            return true;
        }
        if (zm.has_min_max && zm.is_floating && !std::isnan(zm.min_f64) && !std::isnan(zm.max_f64)) {
            if (cmp_type == ExpressionType::COMPARE_EQUAL && (dv < zm.min_f64 || dv > zm.max_f64)) {
                return false;
            }
            if (cmp_type == ExpressionType::COMPARE_LESSTHAN && zm.min_f64 >= dv) return false;
            if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO && zm.min_f64 > dv) {
                return false;
            }
            // Fail open on >, >=, and !=: under DuckDB total-order float semantics,
            // NaN > finite is TRUE, while TZDB ZoneMap min/max ignores NaN values.
        }
        if (cmp_type == ExpressionType::COMPARE_EQUAL && dv != 0.0) {
            uint64_t raw_u64 = 0ULL;
            if (schema.logical_type == TZDB_TYPE_FLOAT) {
                const float fv = val.GetValueUnsafe<float>();
                uint32_t bits = 0u;
                std::memcpy(&bits, &fv, 4u);
                raw_u64 = static_cast<uint64_t>(bits);
            } else {
                std::memcpy(&raw_u64, &dv, 8u);
            }
            if (!tzdb_bloom64_may_contain_hash(zm.bloom64, tzdb_mix64(raw_u64))) {
                return false;
            }
        }
        return true;
    }

    // Signed integer / date / timestamp / decimal16/32/64.
    if (IsTzdbFixedSigned(schema.logical_type)) {
        int64_t cv = 0LL;
        if (!ExtractSignedInt64FromValue(schema, val, cv)) {
            return true;
        }
        if (zm.has_min_max && !zm.is_floating && !zm.is_unsigned) {
            if (cmp_type == ExpressionType::COMPARE_EQUAL && (cv < zm.min_i64 || cv > zm.max_i64)) {
                return false;
            }
            if (cmp_type == ExpressionType::COMPARE_NOTEQUAL && zm.min_i64 == cv && zm.max_i64 == cv) {
                return false;
            }
            if (cmp_type == ExpressionType::COMPARE_LESSTHAN && zm.min_i64 >= cv) return false;
            if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO && zm.min_i64 > cv) {
                return false;
            }
            if (cmp_type == ExpressionType::COMPARE_GREATERTHAN && zm.max_i64 <= cv) return false;
            if (cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO && zm.max_i64 < cv) {
                return false;
            }
        }
        if (cmp_type == ExpressionType::COMPARE_EQUAL) {
            if (!tzdb_bloom64_may_contain_hash(zm.bloom64, tzdb_mix64(static_cast<uint64_t>(cv)))) {
                return false;
            }
        }
        return true;
    }

    // Unsigned integer / BOOL.
    uint64_t uv = 0ULL;
    if (!ExtractUnsignedInt64FromValue(schema, val, uv)) {
        return true;
    }
    if (zm.has_min_max && !zm.is_floating && zm.is_unsigned) {
        uint64_t min_u = 0ULL;
        uint64_t max_u = 0ULL;
        std::memcpy(&min_u, &zm.min_i64, 8u);
        std::memcpy(&max_u, &zm.max_i64, 8u);
        if (cmp_type == ExpressionType::COMPARE_EQUAL && (uv < min_u || uv > max_u)) return false;
        if (cmp_type == ExpressionType::COMPARE_NOTEQUAL && min_u == uv && max_u == uv) return false;
        if (cmp_type == ExpressionType::COMPARE_LESSTHAN && min_u >= uv) return false;
        if (cmp_type == ExpressionType::COMPARE_LESSTHANOREQUALTO && min_u > uv) return false;
        if (cmp_type == ExpressionType::COMPARE_GREATERTHAN && max_u <= uv) return false;
        if (cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO && max_u < uv) return false;
    }
    if (cmp_type == ExpressionType::COMPARE_EQUAL) {
        if (!tzdb_bloom64_may_contain_hash(zm.bloom64, tzdb_mix64(uv))) {
            return false;
        }
    }
    return true;
}

bool ZoneMapCanMatchFilter(const TzdbColSchema &schema, const TzdbChunkDesc &chunk,
                           const TableFilter &filter) {
    switch (filter.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = filter.Cast<OptionalFilter>();
        return !opt.child_filter || ZoneMapCanMatchFilter(schema, chunk, *opt.child_filter);
    }
    case TableFilterType::IS_NULL:
        return chunk.zone_map.null_count > 0ULL;
    case TableFilterType::IS_NOT_NULL:
        return chunk.row_count > 0u && chunk.validity_mode != TZDB_VAL_ALL_NULL &&
               chunk.zone_map.null_count < chunk.row_count;
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cf = filter.Cast<ConstantFilter>();
        return ZoneMapCanMatchComparison(schema, chunk, cf.comparison_type, cf.constant);
    }
    case TableFilterType::IN_FILTER: {
        const auto &inf = filter.Cast<InFilter>();
        for (size_t i = 0; i < inf.values.size(); ++i) {
            if (ZoneMapCanMatchComparison(schema, chunk, ExpressionType::COMPARE_EQUAL,
                                          inf.values[i])) {
                return true;
            }
        }
        return false;
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &cf = filter.Cast<ConjunctionAndFilter>();
        for (size_t i = 0; i < cf.child_filters.size(); ++i) {
            if (!ZoneMapCanMatchFilter(schema, chunk, *cf.child_filters[i])) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const auto &cf = filter.Cast<ConjunctionOrFilter>();
        if (cf.child_filters.empty()) {
            return true;
        }
        for (size_t i = 0; i < cf.child_filters.size(); ++i) {
            if (ZoneMapCanMatchFilter(schema, chunk, *cf.child_filters[i])) {
                return true;
            }
        }
        return false;
    }
    default:
        // Conservative on OPTIONAL_FILTER, DYNAMIC_FILTER, EXPRESSION_FILTER, etc.
        return true;
    }
}

// ============================================================================
// 1. tenzza_scan_tzdb(path VARCHAR)
// ============================================================================

struct TzdbComplexPrunePred {
    uint32_t col_idx;
    std::string func_name;
    std::string pattern;
};

struct ScanTzdbBindData : public TableFunctionData {
    std::string path;
    std::shared_ptr<TzdbTableHandle> handle;
    bool is_companion_fallback = false;
    std::vector<TzdbComplexPrunePred> complex_prunes;

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<ScanTzdbBindData>();
        copy->path = path;
        copy->handle = handle;
        copy->is_companion_fallback = is_companion_fallback;
        copy->complex_prunes = complex_prunes;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<ScanTzdbBindData>();
        return path == other.path && handle == other.handle;
    }
};

struct ScanTzdbGlobalState : public GlobalTableFunctionState {
    std::vector<column_t> column_ids;
    std::vector<idx_t> projection_ids;
    std::vector<LogicalType> output_types; // aligned 1:1 with column_ids
    std::vector<uint8_t> col_needed;       // aligned 1:1 with column_ids
    std::vector<uint8_t> col_is_filter;    // aligned 1:1 with column_ids
    std::vector<idx_t> filter_col_indices; // scan column indices referenced by filters
    std::vector<uint32_t> active_rgs;
    unique_ptr<TableFilterSet> filters_copy;
    std::atomic<size_t> next_rg_cursor;
    idx_t max_threads;

    ScanTzdbGlobalState() : next_rg_cursor(0u), max_threads(1) {}

    idx_t MaxThreads() const override { return max_threads; }
};

struct DecodedRgColBuf {
    bool decoded_for_current_rg;
    bool is_varchar;
    bool is_all_null;
    bool all_valid;
    bool is_dict;
    std::vector<uint8_t> fixed_vals;
    std::vector<uint32_t> str_offs;
    std::vector<uint8_t> str_bytes;
    size_t str_logical_bytes;
    std::vector<uint64_t> valid_bits;
    TzdbVarcharDictRgDecoded dict_decoded;
    std::string dict_id;

    DecodedRgColBuf()
        : decoded_for_current_rg(false),
          is_varchar(false),
          is_all_null(false),
          all_valid(true),
          is_dict(false),
          str_logical_bytes(0u) {}
};

struct ScanTzdbLocalState : public LocalTableFunctionState {
    bool has_rg;
    uint32_t current_rg;
    uint64_t rg_row_start;
    uint32_t rg_row_count;
    uint32_t row_in_rg;
    // Decoded columns aligned 1:1 with gstate.column_ids (populated lazily per RG).
    std::vector<DecodedRgColBuf> decoded_cols;

    // Reusable per-thread I/O & outer decompression scratch buffers (zero per-RG realloc).
    std::vector<uint8_t> comp_buf;
    std::vector<uint64_t> comp_offs;
    std::vector<uint8_t> zstd_inner;

    DataChunk filter_chunk;
    bool has_filter_chunk;
    DataChunk pending_out;
    bool has_pending_out;
    unique_ptr<Expression> filter_expr;
    unique_ptr<ExpressionExecutor> filter_executor;
    SelectionVector sel;

    ScanTzdbLocalState()
        : has_rg(false),
          current_rg(0u),
          rg_row_start(0ULL),
          rg_row_count(0u),
          row_in_rg(0u),
          has_filter_chunk(false),
          has_pending_out(false),
          sel(STANDARD_VECTOR_SIZE) {}
};

unique_ptr<FunctionData> ScanTzdbBind(ClientContext &context, TableFunctionBindInput &input,
                                      vector<LogicalType> &return_types, vector<string> &names) {
    if (input.inputs.empty() || input.inputs[0].IsNull()) {
        throw BinderException("tenzza_scan_tzdb(path) requires a non-NULL path");
    }
    const std::string path = input.inputs[0].ToString();
    std::string err;
    std::shared_ptr<TzdbTableHandle> handle = TzdbRegistry::Instance().OpenOrGet(path, err);
    if (!handle) {
        throw InvalidInputException("tenzza_scan_tzdb failed to open '%s': %s", path.c_str(),
                                    err.c_str());
    }

    const std::vector<std::string> &col_names = handle->col_names();
    const std::vector<LogicalType> &col_types = handle->duckdb_types();
    for (size_t i = 0; i < col_names.size(); ++i) {
        names.emplace_back(col_names[i]);
        return_types.emplace_back(col_types[i]);
    }

    auto hook_state = GetOrCreateTenzzaState(context);
    if (hook_state) {
        auto stats_state = hook_state->GetOrCreateStorageStatsState();
        ScopedStorageStatsContext scoped_stats(stats_state.get());
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(handle->transport_kind()));
    }

    auto bind_data = make_uniq<ScanTzdbBindData>();
    bind_data->path = path;
    bind_data->handle = handle;
    return unique_ptr<FunctionData>(bind_data.release());
}

unique_ptr<NodeStatistics> ScanTzdbCardinality(ClientContext &context,
                                               const FunctionData *bind_data_p) {
    (void)context;
    const auto &bind_data = bind_data_p->Cast<ScanTzdbBindData>();
    const idx_t rows = static_cast<idx_t>(bind_data.handle->total_rows());
    return make_uniq<NodeStatistics>(rows, rows);
}

unique_ptr<BaseStatistics> ScanTzdbStatistics(ClientContext &context,
                                              const FunctionData *bind_data_p,
                                              column_t column_index) {
    (void)context;
    if (!bind_data_p) {
        return nullptr;
    }
    const auto &bind_data = bind_data_p->Cast<ScanTzdbBindData>();
    if (!bind_data.handle || column_index == COLUMN_IDENTIFIER_ROW_ID ||
        column_index == COLUMN_IDENTIFIER_EMPTY ||
        column_index >= bind_data.handle->num_cols()) {
        return nullptr;
    }
    return BuildTzdbColumnStatistics(*bind_data.handle, static_cast<uint32_t>(column_index));
}

unique_ptr<GlobalTableFunctionState> ScanTzdbInitGlobal(ClientContext &context,
                                                        TableFunctionInitInput &input) {
    const auto &bind_data = input.bind_data->Cast<ScanTzdbBindData>();
    const TzdbTableHandle &handle = *bind_data.handle;

    auto gstate = make_uniq<ScanTzdbGlobalState>();
    gstate->column_ids = input.column_ids;
    gstate->projection_ids = input.projection_ids;
    gstate->output_types.reserve(input.column_ids.size());
    for (size_t i = 0; i < input.column_ids.size(); ++i) {
        const column_t cid = input.column_ids[i];
        if (cid == COLUMN_IDENTIFIER_ROW_ID) {
            gstate->output_types.push_back(LogicalType::BIGINT);
        } else if (cid == COLUMN_IDENTIFIER_EMPTY || cid >= handle.num_cols()) {
            gstate->output_types.push_back(LogicalType::BOOLEAN);
        } else {
            gstate->output_types.push_back(handle.duckdb_types()[cid]);
        }
    }

    if (input.filters && !input.filters->filters.empty()) {
        gstate->filters_copy = input.filters->Copy();
    }

    if (gstate->projection_ids.empty()) {
        gstate->col_needed.assign(gstate->column_ids.size(), 1u);
    } else {
        gstate->col_needed.assign(gstate->column_ids.size(), 0u);
        for (size_t i = 0; i < gstate->projection_ids.size(); ++i) {
            if (gstate->projection_ids[i] < gstate->col_needed.size()) {
                gstate->col_needed[gstate->projection_ids[i]] = 1u;
            }
        }
        if (gstate->filters_copy) {
            for (auto it = gstate->filters_copy->filters.begin();
                 it != gstate->filters_copy->filters.end(); ++it) {
                if (it->first < gstate->col_needed.size()) {
                    gstate->col_needed[it->first] = 1u;
                }
            }
        }
    }

    gstate->col_is_filter.assign(gstate->column_ids.size(), 0u);
    if (gstate->filters_copy) {
        for (auto it = gstate->filters_copy->filters.begin();
             it != gstate->filters_copy->filters.end(); ++it) {
            if (it->first < gstate->col_is_filter.size() && gstate->col_is_filter[it->first] == 0u) {
                gstate->col_is_filter[it->first] = 1u;
                gstate->filter_col_indices.push_back(it->first);
            }
        }
    }

    const uint32_t total_rgs = handle.rg_count();
    gstate->active_rgs.reserve(total_rgs);
    int64_t pruned_count = 0;

    for (uint32_t rg = 0u; rg < total_rgs; ++rg) {
        bool keep = true;
        if (gstate->filters_copy) {
            for (auto it = gstate->filters_copy->filters.begin();
                 it != gstate->filters_copy->filters.end(); ++it) {
                const idx_t scan_col_idx = it->first;
                if (scan_col_idx >= gstate->column_ids.size()) {
                    continue;
                }
                const column_t table_col_idx = gstate->column_ids[scan_col_idx];
                if (table_col_idx == COLUMN_IDENTIFIER_ROW_ID ||
                    table_col_idx == COLUMN_IDENTIFIER_EMPTY ||
                    table_col_idx >= handle.num_cols()) {
                    continue;
                }
                const uint32_t tc = static_cast<uint32_t>(table_col_idx);
                if (!ZoneMapCanMatchFilter(handle.col_schema(tc), handle.chunk(tc, rg),
                                           *it->second) ||
                    !TzdbSkipIndexMayMatchTableFilter(handle, tc, rg, *it->second,
                                                      gstate->output_types[scan_col_idx])) {
                    keep = false;
                    break;
                }
            }
        }
        if (keep && !bind_data.complex_prunes.empty()) {
            for (size_t pi = 0u; pi < bind_data.complex_prunes.size(); ++pi) {
                const TzdbComplexPrunePred &cp = bind_data.complex_prunes[pi];
                if (!TzdbSkipIndexMayMatchStringFunc(handle, cp.col_idx, rg, cp.func_name,
                                                     cp.pattern)) {
                    keep = false;
                    break;
                }
            }
        }
        if (keep) {
            gstate->active_rgs.push_back(rg);
        } else {
            ++pruned_count;
        }
    }

    const idx_t hw = static_cast<idx_t>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    gstate->max_threads =
        std::min<idx_t>(std::max<idx_t>(1, static_cast<idx_t>(gstate->active_rgs.size())), hw);

    auto hook_state = GetOrCreateTenzzaState(context);
    if (hook_state) {
        auto stats_state = hook_state->GetOrCreateStorageStatsState();
        ScopedStorageStatsContext scoped_stats(stats_state.get());
        ResetStorageStats();
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(handle.transport_kind()));
        if (pruned_count > 0) {
            AddStorageRgPruned(pruned_count);
        }
    }
    return unique_ptr<GlobalTableFunctionState>(gstate.release());
}

unique_ptr<LocalTableFunctionState> ScanTzdbInitLocal(ExecutionContext &context,
                                                      TableFunctionInitInput &input,
                                                      GlobalTableFunctionState *global_state) {
    (void)input;
    const auto &gstate = global_state->Cast<ScanTzdbGlobalState>();
    auto lstate = make_uniq<ScanTzdbLocalState>();
    lstate->decoded_cols.resize(gstate.column_ids.size());

    if (gstate.filters_copy && !gstate.filters_copy->filters.empty()) {
        vector<unique_ptr<Expression>> filter_exprs;
        for (auto it = gstate.filters_copy->filters.begin();
             it != gstate.filters_copy->filters.end(); ++it) {
            const idx_t scan_col_idx = it->first;
            if (scan_col_idx >= gstate.output_types.size()) {
                continue;
            }
            BoundReferenceExpression col_ref(gstate.output_types[scan_col_idx], scan_col_idx);
            filter_exprs.push_back(it->second->ToExpression(col_ref));
        }
        if (filter_exprs.size() == 1u) {
            lstate->filter_expr = std::move(filter_exprs[0]);
        } else if (filter_exprs.size() > 1u) {
            auto conj = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
            for (size_t i = 0; i < filter_exprs.size(); ++i) {
                conj->children.push_back(std::move(filter_exprs[i]));
            }
            lstate->filter_expr = std::move(conj);
        }
        if (lstate->filter_expr) {
            lstate->filter_executor =
                make_uniq<ExpressionExecutor>(context.client, *lstate->filter_expr);
            if (!gstate.projection_ids.empty()) {
                vector<LogicalType> scan_types(gstate.output_types.begin(),
                                               gstate.output_types.end());
                lstate->filter_chunk.Initialize(context.client, scan_types);
                lstate->has_filter_chunk = true;
            }
        }
    }
    return unique_ptr<LocalTableFunctionState>(lstate.release());
}

void EnsureColDecodedForCurrentRg(const TzdbTableHandle &handle,
                                  const ScanTzdbGlobalState &gstate,
                                  ScanTzdbLocalState &lstate, idx_t scan_col_idx) {
    DecodedRgColBuf &dbuf = lstate.decoded_cols[scan_col_idx];
    if (dbuf.decoded_for_current_rg) {
        return;
    }
    dbuf.decoded_for_current_rg = true;
    dbuf.is_all_null = false;
    dbuf.all_valid = true;
    dbuf.is_dict = false;

    const column_t cid = gstate.column_ids[scan_col_idx];
    if (cid == COLUMN_IDENTIFIER_ROW_ID || cid == COLUMN_IDENTIFIER_EMPTY ||
        cid >= handle.num_cols()) {
        return;
    }

    const uint32_t col_idx = static_cast<uint32_t>(cid);
    const uint32_t rg = lstate.current_rg;
    const TzdbColSchema &sc = handle.col_schema(col_idx);
    const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);

    dbuf.is_varchar = (sc.logical_type == TZDB_TYPE_VARCHAR);
    if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL) {
        dbuf.is_all_null = true;
        dbuf.all_valid = false;
        return;
    }

    std::string err;
    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
        dbuf.fixed_vals.resize(static_cast<size_t>(cd.row_count) * sc.type_width);
        if (cd.validity_mode == TZDB_VAL_ALL_VALID) {
            dbuf.all_valid = true;
            if (!handle.DecodeFixedRgCpu(col_idx, rg, dbuf.fixed_vals.data(), nullptr, err,
                                         /*prefer_direct=*/false,
                                         /*allow_parallel_blocks=*/false)) {
                throw InvalidInputException("tenzza_scan_tzdb ref decode failed: %s", err.c_str());
            }
        } else {
            dbuf.all_valid = false;
            dbuf.valid_bits.resize((cd.row_count + 63u) / 64u, 0ULL);
            if (!handle.DecodeFixedRgCpu(
                    col_idx, rg, dbuf.fixed_vals.data(),
                    dbuf.valid_bits.empty() ? nullptr : dbuf.valid_bits.data(), err,
                    /*prefer_direct=*/false, /*allow_parallel_blocks=*/false)) {
                throw InvalidInputException("tenzza_scan_tzdb ref decode failed: %s", err.c_str());
            }
        }
        AddStorageCompressedSegsLoaded(1);
        return;
    }
    if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
        dbuf.all_valid = false;
        if (!handle.DecodeVarcharRgCpu(col_idx, rg, dbuf.str_offs, dbuf.str_bytes,
                                       dbuf.valid_bits, err, /*prefer_direct=*/false,
                                       /*allow_parallel_blocks=*/false)) {
            throw InvalidInputException("tenzza_scan_tzdb ref decode failed: %s", err.c_str());
        }
        dbuf.str_logical_bytes = dbuf.str_bytes.size();
        AddStorageCompressedSegsLoaded(1);
        return;
    }

    // Use buffered I/O (fd_buffered_) to leverage the OS page cache and reuse scratch buffers.
    if (!handle.ReadColumnChunks(col_idx, &rg, 1u, lstate.comp_buf, lstate.comp_offs, err,
                                 /*prefer_direct=*/false)) {
        throw IOException("tenzza_scan_tzdb read failed: %s", err.c_str());
    }
    const uint8_t *src =
        (cd.compressed_bytes > 0u) ? (lstate.comp_buf.data() + lstate.comp_offs[0]) : nullptr;

    if (!dbuf.is_varchar) {
        dbuf.fixed_vals.resize(static_cast<size_t>(cd.row_count) * sc.type_width);
        if (cd.validity_mode == TZDB_VAL_ALL_VALID) {
            dbuf.all_valid = true;
            if (!DecodeTzdbFixedChunkCpu(cd, sc, src, dbuf.fixed_vals.data(), nullptr, err,
                                         /*allow_parallel_blocks=*/false, &lstate.zstd_inner)) {
                throw InvalidInputException("tenzza_scan_tzdb decode failed: %s", err.c_str());
            }
        } else {
            dbuf.all_valid = false;
            dbuf.valid_bits.resize((cd.row_count + 63u) / 64u, 0ULL);
            if (!DecodeTzdbFixedChunkCpu(
                    cd, sc, src, dbuf.fixed_vals.data(),
                    dbuf.valid_bits.empty() ? nullptr : dbuf.valid_bits.data(), err,
                    /*allow_parallel_blocks=*/false, &lstate.zstd_inner)) {
                throw InvalidInputException("tenzza_scan_tzdb decode failed: %s", err.c_str());
            }
        }
    } else {
        bool used_dict = false;
        if (cd.inner_codec == TZDB_INNER_VARCHAR_DICT_SUBSTREAM ||
            cd.inner_codec == TZDB_INNER_VARCHAR_SORTED_FC_DICT) {
            if (!DecodeTzdbVarcharDictChunkCpu(cd, src, dbuf.dict_decoded, used_dict, err,
                                               /*allow_parallel_blocks=*/false,
                                               &lstate.zstd_inner)) {
                throw InvalidInputException("tenzza_scan_tzdb dict decode failed: %s", err.c_str());
            }
        }
        if (used_dict) {
            dbuf.is_dict = true;
            dbuf.all_valid = !dbuf.dict_decoded.has_null;
            dbuf.dict_id = "tzdb_" + std::to_string(handle.table_hash()) + "_" +
                           std::to_string(col_idx) + "_" + std::to_string(rg);
        } else {
            dbuf.all_valid = (cd.validity_mode == TZDB_VAL_ALL_VALID);
            if (!DecodeTzdbVarcharChunkCpu(cd, src, dbuf.str_offs, dbuf.str_bytes, dbuf.valid_bits,
                                           err, /*allow_parallel_blocks=*/false,
                                           &dbuf.str_logical_bytes, &lstate.zstd_inner)) {
                throw InvalidInputException("tenzza_scan_tzdb decode failed: %s", err.c_str());
            }
        }
    }
    AddStorageCompressedSegsLoaded(1);
}

inline bool TzdbBitValid(const uint64_t *valid_bits, uint32_t idx) {
    if (!valid_bits) {
        return true;
    }
    return ((valid_bits[idx >> 6u] >> (idx & 63u)) & 1ULL) != 0ULL;
}

template <typename T>
void GatherFixedSelected(const uint8_t *src_raw, const uint64_t *valid_bits, uint32_t row_in_rg,
                         const SelectionVector &row_sel, idx_t out_count, Vector &dst_vec) {
    const T *src = reinterpret_cast<const T *>(src_raw);
    T *dst = FlatVector::GetData<T>(dst_vec);
    auto &validity = FlatVector::Validity(dst_vec);
    validity.Reset(std::max<idx_t>(out_count, STANDARD_VECTOR_SIZE));
    if (valid_bits == nullptr) {
        for (idx_t r = 0; r < out_count; ++r) {
            dst[r] = src[row_in_rg + static_cast<uint32_t>(row_sel.get_index(r))];
        }
    } else {
        for (idx_t r = 0; r < out_count; ++r) {
            const uint32_t s = row_in_rg + static_cast<uint32_t>(row_sel.get_index(r));
            if (!TzdbBitValid(valid_bits, s)) {
                validity.SetInvalid(r);
                dst[r] = T();
            } else {
                dst[r] = src[s];
            }
        }
    }
}

void EmitDecodedColToVectorSelected(const TzdbTableHandle &handle, column_t cid,
                                    DecodedRgColBuf &dbuf, uint64_t rg_row_start,
                                    uint32_t row_in_rg, const SelectionVector *row_sel,
                                    idx_t out_count, Vector &dst_vec) {
    if (cid == COLUMN_IDENTIFIER_ROW_ID) {
        if (dst_vec.GetType().id() == LogicalTypeId::BIGINT) {
            int64_t *dst = FlatVector::GetData<int64_t>(dst_vec);
            FlatVector::Validity(dst_vec).Reset(std::max<idx_t>(out_count, STANDARD_VECTOR_SIZE));
            const uint64_t base = rg_row_start + row_in_rg;
            if (row_sel == nullptr) {
                for (idx_t r = 0; r < out_count; ++r) {
                    dst[r] = static_cast<int64_t>(base + static_cast<uint64_t>(r));
                }
            } else {
                for (idx_t r = 0; r < out_count; ++r) {
                    dst[r] = static_cast<int64_t>(base + static_cast<uint64_t>(row_sel->get_index(r)));
                }
            }
        } else {
            dst_vec.Reference(Value(dst_vec.GetType()));
        }
        return;
    }
    if (cid == COLUMN_IDENTIFIER_EMPTY || cid >= handle.num_cols() || dbuf.is_all_null) {
        dst_vec.Reference(Value(dst_vec.GetType()));
        return;
    }

    const uint32_t col_idx = static_cast<uint32_t>(cid);
    const TzdbColSchema &sc = handle.col_schema(col_idx);

    if (dbuf.is_varchar) {
        if (dbuf.is_dict && dbuf.dict_decoded.dict_vec) {
            // Allocate an owned SelectionVector (<= 8 KiB) so emitted DictionaryVectors remain
            // 100% refcounted and safe across subsequent chunks / row groups.
            SelectionVector slice_sel(std::max<idx_t>(out_count, static_cast<idx_t>(1)));
            sel_t *sptr = slice_sel.data();
            const sel_t *rg_codes = dbuf.dict_decoded.codes.data() + row_in_rg;
            if (row_sel == nullptr) {
                if (out_count > 0u) {
                    std::memcpy(sptr, rg_codes, static_cast<size_t>(out_count) * sizeof(sel_t));
                }
            } else {
                for (idx_t r = 0; r < out_count; ++r) {
                    sptr[r] = rg_codes[row_sel->get_index(r)];
                }
            }
            dst_vec.Dictionary(*dbuf.dict_decoded.dict_vec, dbuf.dict_decoded.dict_entries,
                               slice_sel, out_count);
            DictionaryVector::SetDictionaryId(dst_vec, dbuf.dict_id);
            return;
        }

        const uint64_t *vptr =
            dbuf.all_valid ? nullptr : (dbuf.valid_bits.empty() ? nullptr : dbuf.valid_bits.data());
        if (row_sel == nullptr) {
            WriteTzdbVarcharSliceToVector(dbuf.str_offs.data(), dbuf.str_bytes.data(), vptr,
                                          row_in_rg, out_count, dst_vec);
            return;
        }
        auto &validity = FlatVector::Validity(dst_vec);
        validity.Reset(std::max<idx_t>(out_count, STANDARD_VECTOR_SIZE));
        string_t *dst = FlatVector::GetData<string_t>(dst_vec);
        const uint32_t *offs = dbuf.str_offs.data();
        const uint8_t *bytes = dbuf.str_bytes.data();
        for (idx_t r = 0; r < out_count; ++r) {
            const uint32_t s = row_in_rg + static_cast<uint32_t>(row_sel->get_index(r));
            if (!TzdbBitValid(vptr, s)) {
                validity.SetInvalid(r);
                continue;
            }
            const uint32_t b0 = offs[s];
            const uint32_t b1 = offs[s + 1u];
            const idx_t slen = static_cast<idx_t>(b1 - b0);
            const char *sptr = (slen > 0u) ? reinterpret_cast<const char *>(bytes + b0) : "";
            dst[r] = StringVector::AddString(dst_vec, sptr, slen);
        }
        return;
    }

    const uint64_t *vptr =
        dbuf.all_valid ? nullptr : (dbuf.valid_bits.empty() ? nullptr : dbuf.valid_bits.data());
    if (row_sel == nullptr) {
        WriteTzdbFixedSliceToVector(sc, dbuf.fixed_vals.data(), vptr, row_in_rg, out_count,
                                    dst_vec);
        return;
    }

    if (sc.logical_type == TZDB_TYPE_BOOL) {
        bool *dst = FlatVector::GetData<bool>(dst_vec);
        auto &validity = FlatVector::Validity(dst_vec);
        validity.Reset(std::max<idx_t>(out_count, STANDARD_VECTOR_SIZE));
        const uint8_t *vals = dbuf.fixed_vals.data();
        for (idx_t r = 0; r < out_count; ++r) {
            const uint32_t s = row_in_rg + static_cast<uint32_t>(row_sel->get_index(r));
            if (!TzdbBitValid(vptr, s)) {
                validity.SetInvalid(r);
                dst[r] = false;
            } else {
                dst[r] = (vals[s] != 0u);
            }
        }
        return;
    }

    switch (sc.type_width) {
    case 1u:
        GatherFixedSelected<uint8_t>(dbuf.fixed_vals.data(), vptr, row_in_rg, *row_sel, out_count,
                                     dst_vec);
        return;
    case 2u:
        GatherFixedSelected<uint16_t>(dbuf.fixed_vals.data(), vptr, row_in_rg, *row_sel, out_count,
                                      dst_vec);
        return;
    case 4u:
        GatherFixedSelected<uint32_t>(dbuf.fixed_vals.data(), vptr, row_in_rg, *row_sel, out_count,
                                      dst_vec);
        return;
    case 8u:
        GatherFixedSelected<uint64_t>(dbuf.fixed_vals.data(), vptr, row_in_rg, *row_sel, out_count,
                                      dst_vec);
        return;
    case 16u:
        GatherFixedSelected<hugeint_t>(dbuf.fixed_vals.data(), vptr, row_in_rg, *row_sel,
                                       out_count, dst_vec);
        return;
    default: {
        auto &validity = FlatVector::Validity(dst_vec);
        validity.Reset(std::max<idx_t>(out_count, STANDARD_VECTOR_SIZE));
        uint8_t *dst = FlatVector::GetData<uint8_t>(dst_vec);
        const uint32_t eb = sc.type_width;
        for (idx_t r = 0; r < out_count; ++r) {
            const uint32_t s = row_in_rg + static_cast<uint32_t>(row_sel->get_index(r));
            if (!TzdbBitValid(vptr, s)) {
                validity.SetInvalid(r);
                std::memset(dst + static_cast<size_t>(r) * eb, 0, eb);
            } else {
                std::memcpy(dst + static_cast<size_t>(r) * eb,
                            dbuf.fixed_vals.data() + static_cast<size_t>(s) * eb, eb);
            }
        }
        return;
    }
    }
}

void ScanTzdbFunction(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    const auto &bind_data = input.bind_data->Cast<ScanTzdbBindData>();
    auto &gstate = input.global_state->Cast<ScanTzdbGlobalState>();
    auto &lstate = input.local_state->Cast<ScanTzdbLocalState>();
    const TzdbTableHandle &handle = *bind_data.handle;

    auto hook_state = GetOrCreateTenzzaState(context);
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext scoped_stats(stats_state.get());

    auto emit_or_coalesce_filtered = [&](idx_t sel_cnt) -> bool {
        // DuckDB 1.3.0 list_extract (used by split_part) converts size==1 outputs into
        // CONSTANT_VECTOR, corrupting multi-threaded RadixPartitionedHashTable hashing.
        // Coalesce 1-row filtered chunks with subsequent matches so no non-final chunk has size 1.
        const idx_t cur_pending = lstate.has_pending_out ? lstate.pending_out.size() : 0u;
        if (cur_pending == 0u && sel_cnt >= 2u) {
            output.SetCardinality(sel_cnt);
            return true;
        }
        output.SetCardinality(sel_cnt);
        output.Flatten();
        if (!lstate.has_pending_out) {
            lstate.pending_out.Initialize(context, output.GetTypes());
            lstate.has_pending_out = true;
        }
        lstate.pending_out.Append(output, true);
        if (lstate.pending_out.size() < 2u) {
            return false;
        }
        output.Reset();
        output.Append(lstate.pending_out, true);
        lstate.pending_out.Reset();
        return true;
    };

    for (;;) {
        if (!lstate.has_rg || lstate.row_in_rg >= lstate.rg_row_count) {
            const size_t pos = gstate.next_rg_cursor.fetch_add(1u, std::memory_order_relaxed);
            if (pos >= gstate.active_rgs.size()) {
                if (lstate.has_pending_out && lstate.pending_out.size() > 0u) {
                    output.Reset();
                    output.Append(lstate.pending_out, true);
                    lstate.pending_out.Reset();
                    return;
                }
                output.SetCardinality(0);
                return;
            }
            const uint32_t rg = gstate.active_rgs[pos];
            lstate.current_rg = rg;
            lstate.rg_row_start = handle.row_start(rg);
            lstate.rg_row_count = handle.row_count(rg);
            lstate.row_in_rg = 0u;
            lstate.has_rg = true;
            for (size_t i = 0; i < lstate.decoded_cols.size(); ++i) {
                lstate.decoded_cols[i].decoded_for_current_rg = false;
            }
            AddStorageRgLoaded(1);
        }

        const uint32_t remaining = lstate.rg_row_count - lstate.row_in_rg;
        const idx_t pending_rows = lstate.has_pending_out ? lstate.pending_out.size() : 0u;
        const idx_t max_emit = (pending_rows < STANDARD_VECTOR_SIZE)
                                   ? (STANDARD_VECTOR_SIZE - pending_rows)
                                   : static_cast<idx_t>(1);
        const idx_t emit_count = static_cast<idx_t>(
            std::min<uint32_t>(remaining, static_cast<uint32_t>(max_emit)));
        if (emit_count == 0u) {
            lstate.has_rg = false;
            continue;
        }

        const uint32_t cur_row_in_rg = lstate.row_in_rg;
        lstate.row_in_rg += static_cast<uint32_t>(emit_count);

        // Path 1: No projection pruning (output aligns 1:1 with gstate.column_ids).
        if (gstate.projection_ids.empty()) {
            if (lstate.filter_executor) {
                // Filter-before-decode: decode & emit ONLY filter columns first!
                output.Reset();
                for (size_t fi = 0; fi < gstate.filter_col_indices.size(); ++fi) {
                    const idx_t col_slot = gstate.filter_col_indices[fi];
                    EnsureColDecodedForCurrentRg(handle, gstate, lstate, col_slot);
                    EmitDecodedColToVectorSelected(handle, gstate.column_ids[col_slot],
                                                   lstate.decoded_cols[col_slot],
                                                   lstate.rg_row_start, cur_row_in_rg, nullptr,
                                                   emit_count, output.data[col_slot]);
                }
                output.SetCardinality(emit_count);
                const idx_t sel_cnt = lstate.filter_executor->SelectExpression(output, lstate.sel);
                if (sel_cnt == 0u) {
                    continue;
                }
                const SelectionVector *row_sel = (sel_cnt < emit_count) ? &lstate.sel : nullptr;
                if (row_sel != nullptr) {
                    for (size_t fi = 0; fi < gstate.filter_col_indices.size(); ++fi) {
                        output.data[gstate.filter_col_indices[fi]].Slice(lstate.sel, sel_cnt);
                    }
                }
                for (size_t i = 0; i < gstate.column_ids.size(); ++i) {
                    if (gstate.col_is_filter[i] != 0u) {
                        continue;
                    }
                    EnsureColDecodedForCurrentRg(handle, gstate, lstate, i);
                    EmitDecodedColToVectorSelected(handle, gstate.column_ids[i],
                                                   lstate.decoded_cols[i], lstate.rg_row_start,
                                                   cur_row_in_rg, row_sel, sel_cnt, output.data[i]);
                }
                if (emit_or_coalesce_filtered(sel_cnt)) {
                    return;
                }
                continue;
            }

            output.Reset();
            for (size_t i = 0; i < gstate.column_ids.size(); ++i) {
                EnsureColDecodedForCurrentRg(handle, gstate, lstate, i);
                EmitDecodedColToVectorSelected(handle, gstate.column_ids[i], lstate.decoded_cols[i],
                                               lstate.rg_row_start, cur_row_in_rg, nullptr,
                                               emit_count, output.data[i]);
            }
            output.SetCardinality(emit_count);
            return;
        }

        // Path 2: Filter pushdown + projection pruning (filter-before-decode, zero triple copy).
        if (lstate.filter_executor && lstate.has_filter_chunk) {
            lstate.filter_chunk.Reset();
            for (size_t fi = 0; fi < gstate.filter_col_indices.size(); ++fi) {
                const idx_t col_slot = gstate.filter_col_indices[fi];
                EnsureColDecodedForCurrentRg(handle, gstate, lstate, col_slot);
                EmitDecodedColToVectorSelected(handle, gstate.column_ids[col_slot],
                                               lstate.decoded_cols[col_slot], lstate.rg_row_start,
                                               cur_row_in_rg, nullptr, emit_count,
                                               lstate.filter_chunk.data[col_slot]);
            }
            lstate.filter_chunk.SetCardinality(emit_count);
            const idx_t sel_cnt =
                lstate.filter_executor->SelectExpression(lstate.filter_chunk, lstate.sel);
            if (sel_cnt == 0u) {
                continue;
            }
            const SelectionVector *row_sel = (sel_cnt < emit_count) ? &lstate.sel : nullptr;
            output.Reset();
            for (size_t out_i = 0; out_i < gstate.projection_ids.size(); ++out_i) {
                const idx_t in_i = gstate.projection_ids[out_i];
                EnsureColDecodedForCurrentRg(handle, gstate, lstate, in_i);
                EmitDecodedColToVectorSelected(handle, gstate.column_ids[in_i],
                                               lstate.decoded_cols[in_i], lstate.rg_row_start,
                                               cur_row_in_rg, row_sel, sel_cnt, output.data[out_i]);
            }
            if (emit_or_coalesce_filtered(sel_cnt)) {
                return;
            }
            continue;
        }

        // Path 3: Projection pruning without filters.
        output.Reset();
        for (size_t out_i = 0; out_i < gstate.projection_ids.size(); ++out_i) {
            const idx_t in_i = gstate.projection_ids[out_i];
            EnsureColDecodedForCurrentRg(handle, gstate, lstate, in_i);
            EmitDecodedColToVectorSelected(handle, gstate.column_ids[in_i],
                                           lstate.decoded_cols[in_i], lstate.rg_row_start,
                                           cur_row_in_rg, nullptr, emit_count, output.data[out_i]);
        }
        output.SetCardinality(emit_count);
        return;
    }
}

// ============================================================================
// 2. tenzza_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec])
// ============================================================================

struct WriteTzdbBindData : public TableFunctionData {
    std::string tzdb_path;
    std::string table_name;
    std::string source_sql;
    uint32_t outer_codec_pref;

    WriteTzdbBindData() : outer_codec_pref(TENZZA_TZDB_OUTER_PREF_AUTO) {}

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<WriteTzdbBindData>();
        copy->tzdb_path = tzdb_path;
        copy->table_name = table_name;
        copy->source_sql = source_sql;
        copy->outer_codec_pref = outer_codec_pref;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<WriteTzdbBindData>();
        return tzdb_path == other.tzdb_path && table_name == other.table_name &&
               source_sql == other.source_sql && outer_codec_pref == other.outer_codec_pref;
    }
};

struct SingleShotGlobalState : public GlobalTableFunctionState {
    bool finished;
    SingleShotGlobalState() : finished(false) {}
    idx_t MaxThreads() const override { return 1; }
};

unique_ptr<FunctionData> WriteTzdbBind(ClientContext &context, TableFunctionBindInput &input,
                                       vector<LogicalType> &return_types, vector<string> &names) {
    (void)context;
    if (input.inputs.size() < 3u || input.inputs[0].IsNull() || input.inputs[2].IsNull()) {
        throw BinderException(
            "tenzza_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec]) requires non-NULL "
            "tzdb_path and source_sql");
    }
    auto bind_data = make_uniq<WriteTzdbBindData>();
    bind_data->tzdb_path = input.inputs[0].ToString();
    bind_data->table_name = input.inputs[1].IsNull() ? std::string() : input.inputs[1].ToString();
    bind_data->source_sql = input.inputs[2].ToString();
    if (input.inputs.size() >= 4u && !input.inputs[3].IsNull()) {
        std::string perr;
        if (!ParseTzdbOuterCodecPref(input.inputs[3].ToString(), bind_data->outer_codec_pref,
                                     perr)) {
            throw InvalidInputException("%s", perr.c_str());
        }
    }

    names.emplace_back("rows_written");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("file_bytes");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("num_stripes");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("num_rgs");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("elapsed_sec");
    return_types.emplace_back(LogicalType::DOUBLE);
    return unique_ptr<FunctionData>(bind_data.release());
}

unique_ptr<GlobalTableFunctionState> SingleShotInit(ClientContext &context,
                                                    TableFunctionInitInput &input) {
    (void)context;
    (void)input;
    return make_uniq<SingleShotGlobalState>();
}

void WriteTzdbExecute(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    const auto &bind_data = input.bind_data->Cast<WriteTzdbBindData>();
    auto &gstate = input.global_state->Cast<SingleShotGlobalState>();
    if (gstate.finished) {
        output.SetCardinality(0);
        return;
    }
    gstate.finished = true;

    uint64_t rows = 0ULL;
    uint64_t bytes = 0ULL;
    TzdbWriteStats stats;
    std::string err;
    if (!WriteQueryToTzdb(context, bind_data.tzdb_path, bind_data.table_name, bind_data.source_sql,
                          bind_data.outer_codec_pref, rows, bytes, err, &stats)) {
        throw IOException("tenzza_write_tzdb failed: %s", err.c_str());
    }

    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BIGINT(static_cast<int64_t>(stats.rows_written)));
    output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(stats.file_bytes)));
    output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(stats.num_stripes)));
    output.SetValue(3, 0, Value::BIGINT(static_cast<int64_t>(stats.num_rgs)));
    output.SetValue(4, 0, Value::DOUBLE(stats.elapsed_sec));
}

// ============================================================================
// 3. tenzza_append_tzdb(tzdb_path, source_sql [, outer_codec])
// ============================================================================

struct AppendTzdbBindData : public TableFunctionData {
    std::string tzdb_path;
    std::string source_sql;
    uint32_t outer_codec_pref;

    AppendTzdbBindData() : outer_codec_pref(TENZZA_TZDB_OUTER_PREF_AUTO) {}

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<AppendTzdbBindData>();
        copy->tzdb_path = tzdb_path;
        copy->source_sql = source_sql;
        copy->outer_codec_pref = outer_codec_pref;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<AppendTzdbBindData>();
        return tzdb_path == other.tzdb_path && source_sql == other.source_sql &&
               outer_codec_pref == other.outer_codec_pref;
    }
};

unique_ptr<FunctionData> AppendTzdbBind(ClientContext &context, TableFunctionBindInput &input,
                                        vector<LogicalType> &return_types, vector<string> &names) {
    (void)context;
    if (input.inputs.size() < 2u || input.inputs[0].IsNull() || input.inputs[1].IsNull()) {
        throw BinderException(
            "tenzza_append_tzdb(tzdb_path, source_sql [, outer_codec]) requires non-NULL tzdb_path "
            "and source_sql");
    }
    auto bind_data = make_uniq<AppendTzdbBindData>();
    bind_data->tzdb_path = input.inputs[0].ToString();
    bind_data->source_sql = input.inputs[1].ToString();
    if (input.inputs.size() >= 3u && !input.inputs[2].IsNull()) {
        std::string perr;
        if (!ParseTzdbOuterCodecPref(input.inputs[2].ToString(), bind_data->outer_codec_pref,
                                     perr)) {
            throw InvalidInputException("%s", perr.c_str());
        }
    }

    names.emplace_back("rows_appended");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("total_rows");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("file_bytes");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("elapsed_sec");
    return_types.emplace_back(LogicalType::DOUBLE);
    return unique_ptr<FunctionData>(bind_data.release());
}

void AppendTzdbExecute(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    const auto &bind_data = input.bind_data->Cast<AppendTzdbBindData>();
    auto &gstate = input.global_state->Cast<SingleShotGlobalState>();
    if (gstate.finished) {
        output.SetCardinality(0);
        return;
    }
    gstate.finished = true;

    uint64_t rows_appended = 0ULL;
    uint64_t total_bytes = 0ULL;
    TzdbWriteStats stats;
    std::string err;
    if (!AppendQueryToTzdb(context, bind_data.tzdb_path, bind_data.source_sql,
                           bind_data.outer_codec_pref, rows_appended, total_bytes, err, &stats)) {
        throw IOException("tenzza_append_tzdb failed: %s", err.c_str());
    }

    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BIGINT(static_cast<int64_t>(rows_appended)));
    output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(stats.total_rows)));
    output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(total_bytes)));
    output.SetValue(3, 0, Value::DOUBLE(stats.elapsed_sec));
}

// ============================================================================
// 4. tenzza_tzdb_info(tzdb_path)
// ============================================================================

struct TzdbInfoBindData : public TableFunctionData {
    std::string tzdb_path;
    std::shared_ptr<TzdbTableHandle> handle;

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<TzdbInfoBindData>();
        copy->tzdb_path = tzdb_path;
        copy->handle = handle;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<TzdbInfoBindData>();
        return tzdb_path == other.tzdb_path && handle == other.handle;
    }
};

struct TzdbInfoGlobalState : public GlobalTableFunctionState {
    uint32_t next_col;
    TzdbInfoGlobalState() : next_col(0u) {}
    idx_t MaxThreads() const override { return 1; }
};

std::string FormatCodecHistogram(const std::map<std::string, uint32_t> &counts) {
    if (counts.empty()) {
        return std::string();
    }
    std::ostringstream oss;
    bool first = true;
    for (std::map<std::string, uint32_t>::const_iterator it = counts.begin(); it != counts.end();
         ++it) {
        if (!first) oss << ",";
        first = false;
        oss << it->first << "(" << it->second << ")";
    }
    return oss.str();
}

unique_ptr<FunctionData> TzdbInfoBind(ClientContext &context, TableFunctionBindInput &input,
                                      vector<LogicalType> &return_types, vector<string> &names) {
    (void)context;
    if (input.inputs.empty() || input.inputs[0].IsNull()) {
        throw BinderException("tenzza_tzdb_info(tzdb_path) requires a non-NULL path");
    }
    const std::string path = input.inputs[0].ToString();
    std::string err;
    std::shared_ptr<TzdbTableHandle> handle = TzdbRegistry::Instance().OpenOrGet(path, err);
    if (!handle) {
        throw InvalidInputException("tenzza_tzdb_info failed to open '%s': %s", path.c_str(),
                                    err.c_str());
    }

    names.emplace_back("column_name");
    return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("logical_type");
    return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("num_rgs");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("compressed_bytes");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("uncompressed_bytes");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("inner_codecs");
    return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("outer_codecs");
    return_types.emplace_back(LogicalType::VARCHAR);
    names.emplace_back("has_subpage_index");
    return_types.emplace_back(LogicalType::BOOLEAN);

    auto bind_data = make_uniq<TzdbInfoBindData>();
    bind_data->tzdb_path = path;
    bind_data->handle = handle;
    return unique_ptr<FunctionData>(bind_data.release());
}

unique_ptr<GlobalTableFunctionState> TzdbInfoInit(ClientContext &context,
                                                  TableFunctionInitInput &input) {
    (void)context;
    (void)input;
    return make_uniq<TzdbInfoGlobalState>();
}

void TzdbInfoExecute(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    (void)context;
    const auto &bind_data = input.bind_data->Cast<TzdbInfoBindData>();
    auto &gstate = input.global_state->Cast<TzdbInfoGlobalState>();
    const TzdbTableHandle &handle = *bind_data.handle;

    const uint32_t num_cols = handle.num_cols();
    const uint32_t num_rgs = handle.rg_count();
    idx_t emitted = 0;

    while (gstate.next_col < num_cols && emitted < STANDARD_VECTOR_SIZE) {
        const uint32_t c = gstate.next_col++;
        const TzdbColSchema &sc = handle.col_schema(c);
        uint64_t comp_sum = 0ULL;
        uint64_t uncomp_sum = 0ULL;
        std::map<std::string, uint32_t> inner_hist;
        std::map<std::string, uint32_t> outer_hist;
        for (uint32_t r = 0u; r < num_rgs; ++r) {
            const TzdbChunkDesc &cd = handle.chunk(c, r);
            comp_sum += cd.compressed_bytes;
            uncomp_sum += cd.uncompressed_bytes;
            inner_hist[TzdbInnerCodecName(cd.inner_codec)] += 1u;
            outer_hist[TzdbOuterCodecName(cd.outer_codec)] += 1u;
        }

        output.SetValue(0, emitted, Value(handle.col_names()[c]));
        output.SetValue(1, emitted, Value(TzdbSchemaLogicalTypeString(sc)));
        output.SetValue(2, emitted, Value::BIGINT(static_cast<int64_t>(num_rgs)));
        output.SetValue(3, emitted, Value::BIGINT(static_cast<int64_t>(comp_sum)));
        output.SetValue(4, emitted, Value::BIGINT(static_cast<int64_t>(uncomp_sum)));
        output.SetValue(5, emitted, Value(FormatCodecHistogram(inner_hist)));
        output.SetValue(6, emitted, Value(FormatCodecHistogram(outer_hist)));
        output.SetValue(7, emitted, Value::BOOLEAN(handle.has_subpage_index()));
        ++emitted;
    }
    output.SetCardinality(emitted);
}

// ============================================================================
// 4b. tenzza_tzdb_substream_stats(tzdb_path, col_name)
// ============================================================================

struct TzdbSubstreamStatsBindData : public TableFunctionData {
    std::string tzdb_path;
    std::string col_name;
    std::shared_ptr<TzdbTableHandle> handle;
    uint32_t col_idx;

    TzdbSubstreamStatsBindData() : col_idx(0u) {}

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<TzdbSubstreamStatsBindData>();
        copy->tzdb_path = tzdb_path;
        copy->col_name = col_name;
        copy->handle = handle;
        copy->col_idx = col_idx;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<TzdbSubstreamStatsBindData>();
        return tzdb_path == other.tzdb_path && col_name == other.col_name &&
               handle == other.handle && col_idx == other.col_idx;
    }
};

unique_ptr<FunctionData> TzdbSubstreamStatsBind(ClientContext &context,
                                                TableFunctionBindInput &input,
                                                vector<LogicalType> &return_types,
                                                vector<string> &names) {
    (void)context;
    if (input.inputs.size() < 2u || input.inputs[0].IsNull() || input.inputs[1].IsNull()) {
        throw BinderException(
            "tenzza_tzdb_substream_stats(tzdb_path, col_name) requires non-NULL arguments");
    }
    const std::string path = input.inputs[0].ToString();
    const std::string cname = input.inputs[1].ToString();
    std::string err;
    std::shared_ptr<TzdbTableHandle> handle = TzdbRegistry::Instance().OpenOrGet(path, err);
    if (!handle) {
        throw InvalidInputException("tenzza_tzdb_substream_stats failed to open '%s': %s",
                                    path.c_str(), err.c_str());
    }
    uint32_t cidx = 0u;
    if (!handle->FindColumnIndex(cname, cidx)) {
        throw InvalidInputException("tenzza_tzdb_substream_stats: column '%s' not found in '%s'",
                                    cname.c_str(), path.c_str());
    }

    names.emplace_back("has_agg_stats");
    return_types.emplace_back(LogicalType::BOOLEAN);
    names.emplace_back("compressed_bytes");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("all_ascii");
    return_types.emplace_back(LogicalType::BOOLEAN);
    names.emplace_back("used_dict_only");
    return_types.emplace_back(LogicalType::BOOLEAN);
    names.emplace_back("dict_entry_count");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("dict_distinct_count");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("dict_non_null_rows");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("dict_bytes_read");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("used_len_only");
    return_types.emplace_back(LogicalType::BOOLEAN);
    names.emplace_back("len_valid_rows");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("len_sum");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("len_nonempty_rows");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("len_bytes_read");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("rle_all_rle");
    return_types.emplace_back(LogicalType::BOOLEAN);
    names.emplace_back("rle_val_count");
    return_types.emplace_back(LogicalType::BIGINT);
    names.emplace_back("rle_distinct_count");
    return_types.emplace_back(LogicalType::BIGINT);

    auto bind_data = make_uniq<TzdbSubstreamStatsBindData>();
    bind_data->tzdb_path = path;
    bind_data->col_name = cname;
    bind_data->handle = handle;
    bind_data->col_idx = cidx;
    return unique_ptr<FunctionData>(bind_data.release());
}

void TzdbSubstreamStatsExecute(ClientContext &context, TableFunctionInput &input,
                               DataChunk &output) {
    (void)context;
    const auto &bind_data = input.bind_data->Cast<TzdbSubstreamStatsBindData>();
    auto &gstate = input.global_state->Cast<SingleShotGlobalState>();
    if (gstate.finished) {
        output.SetCardinality(0);
        return;
    }
    gstate.finished = true;

    const TzdbTableHandle &handle = *bind_data.handle;
    const uint32_t cidx = bind_data.col_idx;
    const TzdbColSchema &sc = handle.col_schema(cidx);

    const bool has_agg = handle.has_agg_stats();
    const uint64_t comp_bytes = handle.ColumnCompressedBytes(cidx);
    const bool all_ascii =
        (sc.logical_type == TZDB_TYPE_VARCHAR) ? handle.IsVarcharColumnAllAscii(cidx) : false;

    bool used_dict_only = false;
    int64_t dict_entry_count = 0;
    int64_t dict_distinct_count = 0;
    int64_t dict_non_null_rows = 0;
    uint64_t dict_bytes_read = 0ULL;

    bool used_len_only = false;
    int64_t len_valid_rows = 0;
    int64_t len_sum = 0;
    int64_t len_nonempty_rows = 0;
    uint64_t len_bytes_read = 0ULL;

    bool rle_all_rle = false;
    int64_t rle_val_count = 0;
    int64_t rle_distinct_count = 0;

    std::string err;
    if (sc.logical_type == TZDB_TYPE_VARCHAR) {
        std::vector<uint32_t> dict_offs;
        std::vector<uint8_t> dict_bytes;
        uint64_t non_null_rows = 0ULL;
        if (!handle.ReadVarcharDictEntriesCpu(cidx, nullptr, 0u, dict_offs, dict_bytes,
                                              non_null_rows, used_dict_only, err,
                                              &dict_bytes_read)) {
            throw IOException("ReadVarcharDictEntriesCpu failed: %s", err.c_str());
        }
        if (used_dict_only && !dict_offs.empty()) {
            const size_t n_ent = dict_offs.size() - 1u;
            dict_entry_count = static_cast<int64_t>(n_ent);
            dict_non_null_rows = static_cast<int64_t>(non_null_rows);
            std::unordered_set<std::string> uniq;
            uniq.reserve(n_ent);
            for (size_t i = 0u; i < n_ent; ++i) {
                const uint32_t b0 = dict_offs[i];
                const uint32_t b1 = dict_offs[i + 1u];
                uniq.emplace(reinterpret_cast<const char *>(dict_bytes.data() + b0), b1 - b0);
            }
            dict_distinct_count = static_cast<int64_t>(uniq.size());
        }

        std::vector<TzdbVarcharRgLenCodes> rg_lens;
        bool used_rg_sub = false;
        uint64_t sub_bytes_read = 0ULL;
        if (!handle.ReadVarcharDictLensAndCodesForRgs(cidx, nullptr, 0u, rg_lens, used_rg_sub, err,
                                                      &sub_bytes_read)) {
            throw IOException("ReadVarcharDictLensAndCodesForRgs failed: %s", err.c_str());
        }
        std::vector<uint32_t> flat_lens;
        std::vector<uint64_t> flat_valid;
        if (!handle.ReadVarcharLengthsOnlyCpu(cidx, nullptr, 0u, flat_lens, flat_valid,
                                              used_len_only, err, &len_bytes_read)) {
            throw IOException("ReadVarcharLengthsOnlyCpu failed: %s", err.c_str());
        }
        if (used_rg_sub != used_len_only) {
            throw InternalException("ReadVarcharDictLensAndCodesForRgs vs ReadVarcharLengthsOnlyCpu mismatch");
        }
        if (used_len_only) {
            int64_t sub_valid = 0;
            int64_t sub_sum = 0;
            int64_t sub_nonempty = 0;
            for (size_t ri = 0u; ri < rg_lens.size(); ++ri) {
                const TzdbVarcharRgLenCodes &rg = rg_lens[ri];
                for (uint32_t r = 0u; r < rg.row_count; ++r) {
                    const uint32_t code = rg.codes[r];
                    if (code != 0u) {
                        ++sub_valid;
                        const uint32_t ln = rg.dict_lens[code];
                        sub_sum += static_cast<int64_t>(ln);
                        if (ln > 0u) ++sub_nonempty;
                    }
                }
            }
            int64_t fl_valid = 0;
            int64_t fl_sum = 0;
            int64_t fl_nonempty = 0;
            const bool has_vbits = !flat_valid.empty();
            for (size_t r = 0u; r < flat_lens.size(); ++r) {
                const bool ok =
                    !has_vbits || (((flat_valid[r >> 6u] >> (r & 63u)) & 1ULL) != 0ULL);
                if (ok) {
                    ++fl_valid;
                    fl_sum += static_cast<int64_t>(flat_lens[r]);
                    if (flat_lens[r] > 0u) ++fl_nonempty;
                }
            }
            if (sub_valid != fl_valid || sub_sum != fl_sum || sub_nonempty != fl_nonempty) {
                throw InternalException(
                    "Substream length totals mismatch between per-RG and flat helpers");
            }
            len_valid_rows = fl_valid;
            len_sum = fl_sum;
            len_nonempty_rows = fl_nonempty;
            len_bytes_read = sub_bytes_read;
        }
    } else if (sc.type_width >= 1u && sc.type_width <= 8u &&
               !IsTzdbFixedFloating(sc.logical_type)) {
        std::vector<int64_t> vals;
        if (!handle.ReadFixedRleUniqueValuesCpu(cidx, nullptr, 0u, vals, rle_all_rle, err)) {
            throw IOException("ReadFixedRleUniqueValuesCpu failed: %s", err.c_str());
        }
        rle_val_count = static_cast<int64_t>(vals.size());
        std::unordered_set<int64_t> uniq(vals.begin(), vals.end());
        rle_distinct_count = static_cast<int64_t>(uniq.size());
    }

    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BOOLEAN(has_agg));
    output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(comp_bytes)));
    output.SetValue(2, 0, Value::BOOLEAN(all_ascii));
    output.SetValue(3, 0, Value::BOOLEAN(used_dict_only));
    output.SetValue(4, 0, Value::BIGINT(dict_entry_count));
    output.SetValue(5, 0, Value::BIGINT(dict_distinct_count));
    output.SetValue(6, 0, Value::BIGINT(dict_non_null_rows));
    output.SetValue(7, 0, Value::BIGINT(static_cast<int64_t>(dict_bytes_read)));
    output.SetValue(8, 0, Value::BOOLEAN(used_len_only));
    output.SetValue(9, 0, Value::BIGINT(len_valid_rows));
    output.SetValue(10, 0, Value::BIGINT(len_sum));
    output.SetValue(11, 0, Value::BIGINT(len_nonempty_rows));
    output.SetValue(12, 0, Value::BIGINT(static_cast<int64_t>(len_bytes_read)));
    output.SetValue(13, 0, Value::BOOLEAN(rle_all_rle));
    output.SetValue(14, 0, Value::BIGINT(rle_val_count));
    output.SetValue(15, 0, Value::BIGINT(rle_distinct_count));
}

// ============================================================================
// 5. Parallel CopyFunction("tenzza") — COPY (...) TO '...' (FORMAT TENZZA, ...)
// ============================================================================

struct TzdbCopyBindData : public TableFunctionData {
    std::vector<std::string> names;
    std::vector<LogicalType> sql_types;
    std::vector<TzdbColSchema> col_schemas;
    uint32_t outer_codec_pref;
    uint32_t rg_size;
    bool append;
    bool emit_agg_stats;
    bool emit_agg_stats_explicit;
    bool emit_skip_index;
    bool emit_skip_index_explicit;
    bool emit_subpage_index;
    bool emit_subpage_index_explicit;
    std::string table_name;

    TzdbCopyBindData()
        : outer_codec_pref(TENZZA_TZDB_OUTER_PREF_AUTO),
          rg_size(122880u),
          append(false),
          emit_agg_stats(false),
          emit_agg_stats_explicit(false),
          emit_skip_index(false),
          emit_skip_index_explicit(false),
          emit_subpage_index(false),
          emit_subpage_index_explicit(false) {}

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<TzdbCopyBindData>();
        copy->names = names;
        copy->sql_types = sql_types;
        copy->col_schemas = col_schemas;
        copy->outer_codec_pref = outer_codec_pref;
        copy->rg_size = rg_size;
        copy->append = append;
        copy->emit_agg_stats = emit_agg_stats;
        copy->emit_agg_stats_explicit = emit_agg_stats_explicit;
        copy->emit_skip_index = emit_skip_index;
        copy->emit_skip_index_explicit = emit_skip_index_explicit;
        copy->emit_subpage_index = emit_subpage_index;
        copy->emit_subpage_index_explicit = emit_subpage_index_explicit;
        copy->table_name = table_name;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<TzdbCopyBindData>();
        return names == other.names && sql_types == other.sql_types &&
               outer_codec_pref == other.outer_codec_pref && rg_size == other.rg_size &&
               append == other.append && emit_agg_stats == other.emit_agg_stats &&
               emit_agg_stats_explicit == other.emit_agg_stats_explicit &&
               emit_skip_index == other.emit_skip_index &&
               emit_skip_index_explicit == other.emit_skip_index_explicit &&
               emit_subpage_index == other.emit_subpage_index &&
               emit_subpage_index_explicit == other.emit_subpage_index_explicit &&
               table_name == other.table_name;
    }
};

struct TzdbCopyGlobalState : public GlobalFunctionData {
    TzdbParallelWriter writer;
    CopyFunctionFileStatistics *written_stats;
    uint64_t final_file_bytes;
    uint64_t final_footer_bytes;
    uint64_t final_rows;
    uint32_t final_num_stripes;
    uint32_t final_num_rgs;

    TzdbCopyGlobalState()
        : written_stats(nullptr),
          final_file_bytes(0ULL),
          final_footer_bytes(0ULL),
          final_rows(0ULL),
          final_num_stripes(0u),
          final_num_rgs(0u) {}
};

struct TzdbCopyLocalState : public LocalFunctionData {
    TzdbLocalRgBuffer buffer;
};

bool ParseCopyBoolOption(ClientContext &context, const vector<Value> &arg) {
    if (arg.empty()) {
        return true;
    }
    if (arg.size() != 1u || arg[0].IsNull()) {
        throw BinderException("COPY TENZZA boolean option expects a single non-NULL value");
    }
    return arg[0].CastAs(context, LogicalType::BOOLEAN).GetValue<bool>();
}

CopyFunctionExecutionMode TzdbCopyExecutionMode(bool preserve_insertion_order,
                                                bool supports_batch_index) {
    (void)preserve_insertion_order;
    (void)supports_batch_index;
    return CopyFunctionExecutionMode::PARALLEL_COPY_TO_FILE;
}

unique_ptr<FunctionData> TzdbCopyBind(ClientContext &context, CopyFunctionBindInput &input,
                                      const vector<string> &names,
                                      const vector<LogicalType> &sql_types) {
    if (names.size() != sql_types.size() || names.empty()) {
        throw BinderException("COPY (FORMAT TENZZA) requires at least one column");
    }

    auto bind_data = make_uniq<TzdbCopyBindData>();
    for (case_insensitive_map_t<vector<Value>>::const_iterator it = input.info.options.begin();
         it != input.info.options.end(); ++it) {
        const string lopt = StringUtil::Lower(it->first);
        if (lopt == "codec" || lopt == "compression") {
            if (it->second.size() != 1u || it->second[0].IsNull()) {
                throw BinderException("CODEC requires a single non-NULL string argument");
            }
            std::string perr;
            if (!ParseTzdbOuterCodecPref(it->second[0].ToString(), bind_data->outer_codec_pref,
                                         perr)) {
                throw BinderException("%s", perr.c_str());
            }
        } else if (lopt == "append") {
            bind_data->append = ParseCopyBoolOption(context, it->second);
        } else if (lopt == "agg_stats") {
            bind_data->emit_agg_stats = ParseCopyBoolOption(context, it->second);
            bind_data->emit_agg_stats_explicit = true;
        } else if (lopt == "skip_index") {
            bind_data->emit_skip_index = ParseCopyBoolOption(context, it->second);
            bind_data->emit_skip_index_explicit = true;
        } else if (lopt == "subpage_index") {
            bind_data->emit_subpage_index = ParseCopyBoolOption(context, it->second);
            bind_data->emit_subpage_index_explicit = true;
        } else if (lopt == "table_name") {
            if (it->second.size() != 1u) {
                throw BinderException("TABLE_NAME requires a single string argument");
            }
            bind_data->table_name = it->second[0].IsNull() ? std::string() : it->second[0].ToString();
        } else if (lopt == "rg_size" || lopt == "row_group_size") {
            if (it->second.size() != 1u || it->second[0].IsNull()) {
                throw BinderException("RG_SIZE requires a single positive integer argument");
            }
            const int64_t val =
                it->second[0].CastAs(context, LogicalType::BIGINT).GetValue<int64_t>();
            if (val <= 0LL || val > 16777216LL) {
                throw BinderException("RG_SIZE must be between 1 and 16777216");
            }
            bind_data->rg_size = static_cast<uint32_t>(val);
        } else {
            throw BinderException("Unrecognized option for TENZZA copy format: %s",
                                  it->first.c_str());
        }
    }

    bind_data->names.assign(names.begin(), names.end());
    bind_data->sql_types.assign(sql_types.begin(), sql_types.end());
    bind_data->col_schemas.resize(names.size());
    for (size_t c = 0; c < names.size(); ++c) {
        std::string serr;
        if (!LogicalTypeToTzdbSchema(bind_data->names[c], bind_data->sql_types[c],
                                     bind_data->col_schemas[c], serr)) {
            throw BinderException("%s", serr.c_str());
        }
    }
    return unique_ptr<FunctionData>(bind_data.release());
}

unique_ptr<GlobalFunctionData> TzdbCopyInitGlobal(ClientContext &context, FunctionData &bind_data_p,
                                                  const string &file_path) {
    (void)context;
    const auto &bind_data = bind_data_p.Cast<TzdbCopyBindData>();
    auto gstate = make_uniq<TzdbCopyGlobalState>();

    TzdbParallelWriteOptions opts;
    opts.file_path = file_path;
    opts.col_names = bind_data.names;
    opts.col_types = bind_data.sql_types;
    opts.outer_codec_pref = bind_data.outer_codec_pref;
    opts.rg_target_rows = bind_data.rg_size;
    opts.append = bind_data.append;
    opts.emit_agg_stats =
        bind_data.emit_agg_stats_explicit ? bind_data.emit_agg_stats : TzdbDefaultEmitAggStats();
    opts.emit_skip_index = bind_data.emit_skip_index_explicit ? bind_data.emit_skip_index
                                                              : TzdbDefaultEmitSkipIndex();
    opts.emit_subpage_index = bind_data.emit_subpage_index_explicit
                                  ? bind_data.emit_subpage_index
                                  : TzdbDefaultEmitSubPageIndex();

    std::string err;
    if (!gstate->writer.Open(opts, err)) {
        throw IOException("COPY (FORMAT TENZZA) init failed: %s", err.c_str());
    }
    return unique_ptr<GlobalFunctionData>(gstate.release());
}

unique_ptr<LocalFunctionData> TzdbCopyInitLocal(ExecutionContext &context,
                                                FunctionData &bind_data_p) {
    (void)context;
    const auto &bind_data = bind_data_p.Cast<TzdbCopyBindData>();
    auto lstate = make_uniq<TzdbCopyLocalState>();
    lstate->buffer.Init(bind_data.col_schemas, bind_data.rg_size);
    return unique_ptr<LocalFunctionData>(lstate.release());
}

void TzdbCopyGetWrittenStatistics(ClientContext &context, FunctionData &bind_data,
                                  GlobalFunctionData &gstate_p,
                                  CopyFunctionFileStatistics &statistics) {
    (void)context;
    (void)bind_data;
    auto &gstate = gstate_p.Cast<TzdbCopyGlobalState>();
    gstate.written_stats = &statistics;
}

void TzdbCopySink(ExecutionContext &context, FunctionData &bind_data, GlobalFunctionData &gstate_p,
                  LocalFunctionData &lstate_p, DataChunk &input) {
    (void)context;
    (void)bind_data;
    if (input.size() == 0u) {
        return;
    }
    auto &gstate = gstate_p.Cast<TzdbCopyGlobalState>();
    auto &lstate = lstate_p.Cast<TzdbCopyLocalState>();
    lstate.buffer.AppendChunk(input);
    if (lstate.buffer.ShouldFlush()) {
        std::string err;
        if (!gstate.writer.FlushLocalRg(lstate.buffer, err)) {
            throw IOException("COPY (FORMAT TENZZA) sink failed: %s", err.c_str());
        }
    }
}

void TzdbCopyCombine(ExecutionContext &context, FunctionData &bind_data,
                     GlobalFunctionData &gstate_p, LocalFunctionData &lstate_p) {
    (void)context;
    (void)bind_data;
    auto &gstate = gstate_p.Cast<TzdbCopyGlobalState>();
    auto &lstate = lstate_p.Cast<TzdbCopyLocalState>();
    if (lstate.buffer.buffered_rows() > 0u) {
        std::string err;
        if (!gstate.writer.FlushLocalRg(lstate.buffer, err)) {
            throw IOException("COPY (FORMAT TENZZA) combine failed: %s", err.c_str());
        }
    }
}

void TzdbCopyFinalize(ClientContext &context, FunctionData &bind_data,
                      GlobalFunctionData &gstate_p) {
    (void)context;
    (void)bind_data;
    auto &gstate = gstate_p.Cast<TzdbCopyGlobalState>();
    TzdbWriteStats stats;
    uint64_t footer_bytes = 0ULL;
    std::string err;
    if (!gstate.writer.Finalize(stats, &footer_bytes, err)) {
        throw IOException("COPY (FORMAT TENZZA) finalize failed: %s", err.c_str());
    }
    gstate.final_file_bytes = stats.file_bytes;
    gstate.final_footer_bytes = footer_bytes;
    gstate.final_rows = stats.total_rows;
    gstate.final_num_stripes = stats.num_stripes;
    gstate.final_num_rgs = stats.num_rgs;
    if (gstate.written_stats != nullptr) {
        gstate.written_stats->row_count = static_cast<idx_t>(stats.rows_written);
        gstate.written_stats->file_size_bytes = static_cast<idx_t>(stats.file_bytes);
        gstate.written_stats->footer_size_bytes = Value::UBIGINT(footer_bytes);
    }
}

BoundStatement TzdbCopyToPlan(Binder &binder, CopyStatement &stmt) {
    auto &context = binder.context;
    auto &copy_info = *stmt.info;

    auto node_copy = copy_info.select_statement->Copy();
    auto select_node = binder.Bind(*node_copy);

    bool append = false;
    std::string table_name;
    bool write_empty_file = true;
    PreserveOrderType preserve_order = PreserveOrderType::AUTOMATIC;
    CopyFunctionReturnType return_type = CopyFunctionReturnType::CHANGED_ROWS;

    case_insensitive_map_t<vector<Value>> original_options = copy_info.options;
    copy_info.options.clear();
    for (case_insensitive_map_t<vector<Value>>::const_iterator it = original_options.begin();
         it != original_options.end(); ++it) {
        const string lopt = StringUtil::Lower(it->first);
        if (lopt == "use_tmp_file" || lopt == "overwrite" || lopt == "overwrite_or_ignore") {
            (void)ParseCopyBoolOption(context, it->second);
        } else if (lopt == "write_empty_file") {
            write_empty_file = ParseCopyBoolOption(context, it->second);
        } else if (lopt == "return_files") {
            if (ParseCopyBoolOption(context, it->second)) {
                return_type = CopyFunctionReturnType::CHANGED_ROWS_AND_FILE_LIST;
            }
        } else if (lopt == "return_stats") {
            if (ParseCopyBoolOption(context, it->second)) {
                return_type = CopyFunctionReturnType::WRITTEN_FILE_STATISTICS;
            }
        } else if (lopt == "preserve_order") {
            preserve_order = ParseCopyBoolOption(context, it->second)
                                 ? PreserveOrderType::PRESERVE_ORDER
                                 : PreserveOrderType::DONT_PRESERVE_ORDER;
        } else if (lopt == "append") {
            append = ParseCopyBoolOption(context, it->second);
            copy_info.options[it->first] = it->second;
        } else if (lopt == "table_name") {
            if (it->second.size() != 1u) {
                throw BinderException("TABLE_NAME requires a single string argument");
            }
            table_name = it->second[0].IsNull() ? std::string() : it->second[0].ToString();
            copy_info.options[it->first] = it->second;
        } else {
            copy_info.options[it->first] = it->second;
        }
    }

    // Resolve target schema (from existing `.tzdb` for APPEND, or catalog table for TABLE_NAME)
    // and inject a vectorized DuckDB projection with casts whenever source types differ.
    bool has_target_schema = false;
    vector<string> target_names;
    vector<LogicalType> target_types;

    if (append) {
        const std::string expanded = FileSystem::GetFileSystem(context).ExpandPath(copy_info.file_path);
        std::string oerr;
        std::shared_ptr<TzdbTableHandle> existing = OpenDeltaBase(expanded, oerr);
        if (!existing) {
            throw IOException("COPY (FORMAT TENZZA, APPEND) failed to open '%s': %s",
                              expanded.c_str(), oerr.c_str());
        }
        if (select_node.types.size() != existing->num_cols()) {
            throw BinderException(
                "COPY (FORMAT TENZZA, APPEND) source query returned %zu columns, expected %u",
                select_node.types.size(), existing->num_cols());
        }
        target_names.assign(existing->col_names().begin(), existing->col_names().end());
        target_types.assign(existing->duckdb_types().begin(), existing->duckdb_types().end());
        has_target_schema = true;
    } else if (!table_name.empty()) {
        optional_ptr<TableCatalogEntry> tbl = Catalog::GetEntry<TableCatalogEntry>(
            context, INVALID_CATALOG, INVALID_SCHEMA, table_name, OnEntryNotFound::RETURN_NULL);
        if (tbl) {
            for (auto &col : tbl->GetColumns().Logical()) {
                target_names.push_back(col.Name());
                target_types.push_back(col.Type());
            }
            if (select_node.types.size() != target_types.size()) {
                throw BinderException(
                    "COPY (FORMAT TENZZA) source query returned %zu columns, expected %zu for "
                    "table '%s'",
                    select_node.types.size(), target_types.size(), table_name.c_str());
            }
            has_target_schema = true;
        }
    }

    if (has_target_schema) {
        bool any_cast = false;
        for (idx_t i = 0; i < target_types.size(); ++i) {
            if (select_node.types[i] != target_types[i]) {
                any_cast = true;
                break;
            }
        }
        if (any_cast) {
            auto bindings = select_node.plan->GetColumnBindings();
            if (bindings.size() != target_types.size()) {
                throw InternalException(
                    "COPY (FORMAT TENZZA) column binding count mismatch during cast projection");
            }
            vector<unique_ptr<Expression>> new_select_list;
            new_select_list.reserve(bindings.size());
            for (idx_t i = 0; i < bindings.size(); ++i) {
                auto ref = make_uniq<BoundColumnRefExpression>(target_names[i],
                                                               select_node.types[i], bindings[i]);
                if (select_node.types[i] != target_types[i]) {
                    auto cast_expr = BoundCastExpression::AddCastToType(
                        context, std::move(ref), target_types[i], false);
                    cast_expr->SetAlias(target_names[i]);
                    new_select_list.push_back(std::move(cast_expr));
                } else {
                    ref->SetAlias(target_names[i]);
                    new_select_list.push_back(std::move(ref));
                }
            }
            auto projection = make_uniq<LogicalProjection>(binder.GenerateTableIndex(),
                                                           std::move(new_select_list));
            projection->children.push_back(std::move(select_node.plan));
            projection->ResolveOperatorTypes();
            select_node.plan = std::move(projection);
        }
        select_node.names = target_names;
        select_node.types = target_types;
    }

    vector<string> names_to_write = select_node.names;
    if (!has_target_schema) {
        QueryResult::DeduplicateColumns(names_to_write);
    }

    CopyFunctionBindInput bind_input(copy_info);
    bind_input.file_extension = "tzdb";
    unique_ptr<FunctionData> function_data =
        TzdbCopyBind(context, bind_input, names_to_write, select_node.types);

    CopyFunction copy_fn = MakeTzdbCopyFunction();
    const string file_path = copy_info.file_path;
    auto copy = make_uniq<LogicalCopyToFile>(std::move(copy_fn), std::move(function_data),
                                             std::move(stmt.info));
    copy->file_path = file_path;
    // `.tzdb` handles atomic tmp-file + fsync + rename internally (and in-place atomic commit for
    // APPEND), so never let DuckDB wrap with `tmp_` prefix or MoveTmpFile.
    copy->use_tmp_file = false;
    copy->overwrite_mode = CopyOverwriteMode::COPY_OVERWRITE_OR_IGNORE;
    copy->file_extension = "tzdb";
    copy->per_thread_output = false;
    copy->rotate = false;
    copy->partition_output = false;
    copy->write_partition_columns = false;
    copy->write_empty_file = append ? true : write_empty_file;
    copy->return_type = return_type;
    copy->preserve_order = preserve_order;
    copy->hive_file_pattern = false;
    copy->names = names_to_write;
    copy->expected_types = select_node.types;
    copy->AddChild(std::move(select_node.plan));

    auto &properties = binder.GetStatementProperties();
    switch (copy->return_type) {
    case CopyFunctionReturnType::CHANGED_ROWS:
        properties.return_type = StatementReturnType::CHANGED_ROWS;
        break;
    case CopyFunctionReturnType::CHANGED_ROWS_AND_FILE_LIST:
    case CopyFunctionReturnType::WRITTEN_FILE_STATISTICS:
        properties.return_type = StatementReturnType::QUERY_RESULT;
        break;
    default:
        throw NotImplementedException("Unknown CopyFunctionReturnType");
    }

    BoundStatement result;
    result.names = GetCopyFunctionReturnNames(copy->return_type);
    result.types = GetCopyFunctionReturnLogicalTypes(copy->return_type);
    result.plan = std::move(copy);
    return result;
}

} // namespace

void VisitDeltaRows(const TzdbTableHandle &handle, uint64_t offset,
                    const std::vector<uint64_t> &deleted,
                    const std::function<void(DataChunk &)> &visit) {
    ScanTzdbGlobalState gstate;
    ScanTzdbLocalState lstate;
    for (uint32_t col = 0; col < handle.num_cols(); ++col) {
        gstate.column_ids.push_back(col);
    }
    lstate.decoded_cols.resize(handle.num_cols());
    const auto &types = handle.duckdb_types();
    DataChunk chunk;
    chunk.Initialize(Allocator::DefaultAllocator(), vector<LogicalType>(types.begin(), types.end()));
    for (uint32_t rg = 0; rg < handle.rg_count(); ++rg) {
        lstate.current_rg = rg;
        for (auto &buf : lstate.decoded_cols) {
            buf.decoded_for_current_rg = false;
        }
        const uint64_t start = handle.row_start(rg);
        const uint32_t rows = handle.row_count(rg);
        for (uint32_t first = 0; first < rows;) {
            const uint32_t count = std::min<uint32_t>(STANDARD_VECTOR_SIZE, rows - first);
            idx_t live = count;
            if (!deleted.empty()) {
                live = 0;
                for (uint32_t row = 0; row < count; ++row) {
                    const uint64_t id = offset + start + first + row;
                    if (!(deleted.at(id / 64) & (UINT64_C(1) << (id % 64)))) {
                        lstate.sel.set_index(live++, row);
                    }
                }
            }
            if (live) {
                chunk.Reset();
                const SelectionVector *sel = live == count ? nullptr : &lstate.sel;
                for (uint32_t col = 0; col < handle.num_cols(); ++col) {
                    EnsureColDecodedForCurrentRg(handle, gstate, lstate, col);
                    EmitDecodedColToVectorSelected(handle, col, lstate.decoded_cols[col], start,
                                                   first, sel, live, chunk.data[col]);
                }
                chunk.SetCardinality(live);
                visit(chunk);
            }
            first += count;
        }
    }
}

CopyFunction MakeTzdbCopyFunction() {
    CopyFunction fn("tenzza");
    fn.plan = TzdbCopyToPlan;
    fn.copy_to_bind = TzdbCopyBind;
    fn.copy_to_initialize_global = TzdbCopyInitGlobal;
    fn.copy_to_initialize_local = TzdbCopyInitLocal;
    fn.copy_to_get_written_statistics = TzdbCopyGetWrittenStatistics;
    fn.copy_to_sink = TzdbCopySink;
    fn.copy_to_combine = TzdbCopyCombine;
    fn.copy_to_finalize = TzdbCopyFinalize;
    fn.execution_mode = TzdbCopyExecutionMode;
    fn.extension = "tzdb";
    return fn;
}

static void ScanTzdbPushdownComplexFilter(ClientContext & /*context*/, LogicalGet &get,
                                          FunctionData *bind_data_p,
                                          vector<unique_ptr<Expression> > &filters) {
    FunctionData *raw_bd = bind_data_p ? bind_data_p : get.bind_data.get();
    if (!raw_bd) return;
    auto &bd = raw_bd->Cast<ScanTzdbBindData>();
    const auto &ids = get.GetColumnIds();
    for (size_t i = 0u; i < filters.size(); ++i) {
        if (!filters[i] || filters[i]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
            continue;
        }
        const auto &fn = filters[i]->Cast<BoundFunctionExpression>();
        if (fn.children.size() != 2u || !fn.children[0] || !fn.children[1] ||
            fn.children[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
            fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
            continue;
        }
        const std::string fname = CanonicalFuncName(fn);
        if (fname != "~~" && fname != "~~*" && fname != "contains" && fname != "prefix" &&
            fname != "suffix") {
            continue;
        }
        const auto &cref = fn.children[0]->Cast<BoundColumnRefExpression>().binding;
        const Value &val = fn.children[1]->Cast<BoundConstantExpression>().value;
        if (cref.table_index != get.table_index || cref.column_index >= ids.size() ||
            val.IsNull() || val.type().id() != LogicalTypeId::VARCHAR) {
            continue;
        }
        TzdbComplexPrunePred cp;
        cp.col_idx = static_cast<uint32_t>(ids[cref.column_index].GetPrimaryIndex());
        cp.func_name = fname;
        cp.pattern = StringValue::Get(val);
        bd.complex_prunes.push_back(cp);
    }
}

TableFunction MakeTzdbScanTableFunction(bool filter_prune) {
    TableFunction scan_fn("tenzza_scan_tzdb", {LogicalType::VARCHAR}, ScanTzdbFunction, ScanTzdbBind,
                          ScanTzdbInitGlobal, ScanTzdbInitLocal);
    scan_fn.projection_pushdown = true;
    scan_fn.filter_pushdown = true;
    scan_fn.filter_prune = filter_prune;
    scan_fn.pushdown_complex_filter = ScanTzdbPushdownComplexFilter;
    scan_fn.cardinality = ScanTzdbCardinality;
    scan_fn.statistics = ScanTzdbStatistics;
    return scan_fn;
}

unique_ptr<FunctionData> MakeTzdbScanBindData(std::shared_ptr<TzdbTableHandle> handle) {
    auto bind_data = make_uniq<ScanTzdbBindData>();
    if (handle) {
        bind_data->path = handle->path();
    }
    bind_data->handle = std::move(handle);
    bind_data->is_companion_fallback = true;
    return unique_ptr<FunctionData>(bind_data.release());
}

bool IsCompanionFallbackTzdbBindData(const FunctionData *bind_data) {
    if (!bind_data) return false;
    const auto *sb = dynamic_cast<const ScanTzdbBindData *>(bind_data);
    return sb != nullptr && sb->is_companion_fallback;
}

std::shared_ptr<TzdbTableHandle> GetTzdbHandleFromBindData(const FunctionData *bind_data) {
    if (!bind_data) return std::shared_ptr<TzdbTableHandle>();
    const auto *sb = dynamic_cast<const ScanTzdbBindData *>(bind_data);
    return sb ? sb->handle : std::shared_ptr<TzdbTableHandle>();
}

void RegisterTzdbTableFunctions(const Connection &connection) {
    RegisterTzdbDeltaFunctions(connection);
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);

    // 1. tenzza_scan_tzdb(path VARCHAR)
    TableFunction scan_fn = MakeTzdbScanTableFunction(/*filter_prune=*/false);
    CreateTableFunctionInfo scan_info(scan_fn);
    catalog.CreateTableFunction(*connection.context, scan_info);

    // 2. tenzza_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec])
    TableFunctionSet write_set("tenzza_write_tzdb");
    write_set.AddFunction(
        TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
                      WriteTzdbExecute, WriteTzdbBind, SingleShotInit));
    write_set.AddFunction(TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR,
                                         LogicalType::VARCHAR, LogicalType::VARCHAR},
                                        WriteTzdbExecute, WriteTzdbBind, SingleShotInit));
    CreateTableFunctionInfo write_info(write_set);
    catalog.CreateTableFunction(*connection.context, write_info);

    // 3. tenzza_append_tzdb(tzdb_path, source_sql [, outer_codec])
    TableFunctionSet append_set("tenzza_append_tzdb");
    append_set.AddFunction(TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR},
                                         AppendTzdbExecute, AppendTzdbBind, SingleShotInit));
    append_set.AddFunction(
        TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
                      AppendTzdbExecute, AppendTzdbBind, SingleShotInit));
    CreateTableFunctionInfo append_info(append_set);
    catalog.CreateTableFunction(*connection.context, append_info);

    // 4. tenzza_tzdb_info(tzdb_path)
    TableFunction info_fn("tenzza_tzdb_info", {LogicalType::VARCHAR}, TzdbInfoExecute, TzdbInfoBind,
                          TzdbInfoInit);
    CreateTableFunctionInfo info_reg(info_fn);
    catalog.CreateTableFunction(*connection.context, info_reg);

    // 4b. tenzza_tzdb_substream_stats(tzdb_path, col_name)
    TableFunction sub_stats_fn("tenzza_tzdb_substream_stats",
                               {LogicalType::VARCHAR, LogicalType::VARCHAR},
                               TzdbSubstreamStatsExecute, TzdbSubstreamStatsBind, SingleShotInit);
    CreateTableFunctionInfo sub_stats_reg(sub_stats_fn);
    catalog.CreateTableFunction(*connection.context, sub_stats_reg);

    // 5. Parallel CopyFunction("tenzza") (+ auto-detected `.tzdb` extension alias)
    CopyFunction tenzza_copy = MakeTzdbCopyFunction();
    CreateCopyFunctionInfo tenzza_copy_info(tenzza_copy);
    tenzza_copy_info.on_conflict = OnCreateConflict::IGNORE_ON_CONFLICT;
    catalog.CreateCopyFunction(*connection.context, tenzza_copy_info);

    CopyFunction tzdb_copy = MakeTzdbCopyFunction();
    tzdb_copy.name = "tzdb";
    CreateCopyFunctionInfo tzdb_copy_info(tzdb_copy);
    tzdb_copy_info.on_conflict = OnCreateConflict::IGNORE_ON_CONFLICT;
    catalog.CreateCopyFunction(*connection.context, tzdb_copy_info);
}

void RegisterTzdbTableFunctions(DatabaseInstance &db) {
    Connection con(db);
    con.BeginTransaction();
    RegisterTzdbTableFunctions(con);
    con.Commit();
}

} // namespace tenzza
} // namespace duckdb
