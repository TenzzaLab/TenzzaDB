// SPDX-License-Identifier: Apache-2.0
// SQL table functions for `.tzdb` v1 columnar storage:
//   1. tqex_scan_tzdb(path VARCHAR) with projection pushdown, filter pushdown,
//      ZoneMap + Bloom64 row-group pruning, and parallel multi-threaded scan.
//   2. tqex_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec])
//   3. tqex_append_tzdb(tzdb_path, source_sql [, outer_codec])
//   4. tqex_tzdb_info(tzdb_path)
// Strict -std=c++11; zero patches to third_party/duckdb.

#include "storage/tzdb_table_function.hpp"
#include "storage/tzdb_json_codec.hpp"
#include "storage/tzdb_store.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"
#include "tqex_optimizer_hook.hpp"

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
namespace tqex {

namespace {

// ============================================================================
// ZoneMap + Bloom64 Row-Group Pruning for tqex_scan_tzdb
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
            if (cmp_type == ExpressionType::COMPARE_GREATERTHAN && zm.max_f64 <= dv) return false;
            if (cmp_type == ExpressionType::COMPARE_GREATERTHANOREQUALTO && zm.max_f64 < dv) {
                return false;
            }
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
// 1. tqex_scan_tzdb(path VARCHAR)
// ============================================================================

struct ScanTzdbBindData : public TableFunctionData {
    std::string path;
    std::shared_ptr<TzdbTableHandle> handle;
    bool is_companion_fallback = false;
    bool logical_json_mode = false;

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<ScanTzdbBindData>();
        copy->path = path;
        copy->handle = handle;
        copy->is_companion_fallback = is_companion_fallback;
        copy->logical_json_mode = logical_json_mode;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<ScanTzdbBindData>();
        return path == other.path && handle == other.handle &&
               logical_json_mode == other.logical_json_mode;
    }
};

struct ScanTzdbGlobalState : public GlobalTableFunctionState {
    std::vector<column_t> column_ids;
    std::vector<idx_t> projection_ids;
    std::vector<LogicalType> output_types; // aligned 1:1 with column_ids
    std::vector<uint8_t> col_needed;       // aligned 1:1 with column_ids
    std::vector<uint32_t> active_rgs;
    unique_ptr<TableFilterSet> filters_copy;
    std::atomic<size_t> next_rg_cursor;
    idx_t max_threads;

    ScanTzdbGlobalState() : next_rg_cursor(0u), max_threads(1) {}

    idx_t MaxThreads() const override { return max_threads; }
};

struct DecodedRgColBuf {
    bool is_varchar;
    std::vector<uint8_t> fixed_vals;
    std::vector<uint32_t> str_offs;
    std::vector<uint8_t> str_bytes;
    std::vector<uint64_t> valid_bits;

    DecodedRgColBuf() : is_varchar(false) {}
};

// Decoded physical columns needed to reconstruct one logical JSON column for the current RG.
struct DecodedJsonLogicalBuf {
    bool active;
    uint32_t logical_col_idx;
    DecodedRgColBuf remainder_buf;
    std::vector<uint32_t> subcol_indices;
    std::vector<std::vector<std::string>> subcol_segments;
    std::vector<uint8_t> subcol_types;
    std::vector<DecodedRgColBuf> subcol_bufs;

    DecodedJsonLogicalBuf() : active(false), logical_col_idx(0u) {}
};

struct ScanTzdbLocalState : public LocalTableFunctionState {
    bool has_rg;
    uint32_t current_rg;
    uint64_t rg_row_start;
    uint32_t rg_row_count;
    uint32_t row_in_rg;
    // Decoded columns aligned 1:1 with gstate.column_ids (only populated for needed real cols).
    std::vector<DecodedRgColBuf> decoded_cols;
    // Populated only when bind_data.logical_json_mode && handle.has_json_catalog().
    std::vector<DecodedJsonLogicalBuf> decoded_json_cols;

    DataChunk filter_chunk;
    bool has_filter_chunk;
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
          sel(STANDARD_VECTOR_SIZE) {}
};

void DecodeSinglePhysicalColRg(const TzdbTableHandle &handle, uint32_t col_idx, uint32_t rg,
                               DecodedRgColBuf &dbuf) {
    const TzdbColSchema &sc = handle.col_schema(col_idx);
    const TzdbChunkDesc &cd = handle.chunk(col_idx, rg);
    dbuf.is_varchar = (sc.logical_type == TZDB_TYPE_VARCHAR);
    std::string err;

    if (cd.inner_codec == TZDB_INNER_FIXED_REF_DELTA) {
        dbuf.fixed_vals.resize(static_cast<size_t>(cd.row_count) * sc.type_width);
        dbuf.valid_bits.resize((cd.row_count + 63u) / 64u, 0ULL);
        if (!handle.DecodeFixedRgCpu(col_idx, rg, dbuf.fixed_vals.data(),
                                     dbuf.valid_bits.empty() ? nullptr : dbuf.valid_bits.data(),
                                     err)) {
            throw InvalidInputException("tqex_scan_tzdb ref decode failed: %s", err.c_str());
        }
    } else if (cd.inner_codec == TZDB_INNER_VARCHAR_REF_MASK) {
        if (!handle.DecodeVarcharRgCpu(col_idx, rg, dbuf.str_offs, dbuf.str_bytes, dbuf.valid_bits,
                                       err)) {
            throw InvalidInputException("tqex_scan_tzdb ref decode failed: %s", err.c_str());
        }
    } else {
        std::vector<uint8_t> comp_buf;
        std::vector<uint64_t> comp_offs;
        if (!handle.ReadColumnChunks(col_idx, &rg, 1u, comp_buf, comp_offs, err)) {
            throw IOException("tqex_scan_tzdb read failed: %s", err.c_str());
        }
        const uint8_t *src =
            (cd.compressed_bytes > 0u) ? (comp_buf.data() + comp_offs[0]) : nullptr;
        if (!dbuf.is_varchar) {
            dbuf.fixed_vals.resize(static_cast<size_t>(cd.row_count) * sc.type_width);
            dbuf.valid_bits.resize((cd.row_count + 63u) / 64u, 0ULL);
            if (!DecodeTzdbFixedChunkCpu(cd, sc, src, dbuf.fixed_vals.data(),
                                         dbuf.valid_bits.empty() ? nullptr : dbuf.valid_bits.data(),
                                         err)) {
                throw InvalidInputException("tqex_scan_tzdb decode failed: %s", err.c_str());
            }
        } else {
            if (!DecodeTzdbVarcharChunkCpu(cd, src, dbuf.str_offs, dbuf.str_bytes, dbuf.valid_bits,
                                           err)) {
                throw InvalidInputException("tqex_scan_tzdb decode failed: %s", err.c_str());
            }
        }
    }
}

inline bool IsRowBitValid(const std::vector<uint64_t> &valid_bits, uint32_t row_idx) {
    if (valid_bits.empty()) {
        return true;
    }
    const size_t w = row_idx >> 6u;
    if (w >= valid_bits.size()) {
        return false;
    }
    return ((valid_bits[w] >> (row_idx & 63u)) & 1ULL) != 0ULL;
}

void EmitReconstructedJsonSliceToVector(const DecodedJsonLogicalBuf &jbuf, uint32_t row_in_rg,
                                        idx_t emit_count, Vector &dst_vec) {
    std::vector<JsonRowSubcolValue> row_vals(jbuf.subcol_indices.size());
    std::string out_json;
    std::string err;
    for (idx_t r = 0; r < emit_count; ++r) {
        const uint32_t idx = row_in_rg + static_cast<uint32_t>(r);
        const bool rem_valid = IsRowBitValid(jbuf.remainder_buf.valid_bits, idx);
        const char *rem_ptr = nullptr;
        size_t rem_len = 0u;
        if (rem_valid && idx + 1u < jbuf.remainder_buf.str_offs.size()) {
            const uint32_t s = jbuf.remainder_buf.str_offs[idx];
            const uint32_t e = jbuf.remainder_buf.str_offs[idx + 1u];
            rem_len = (e >= s) ? static_cast<size_t>(e - s) : 0u;
            if (rem_len > 0u && e <= jbuf.remainder_buf.str_bytes.size()) {
                rem_ptr = reinterpret_cast<const char *>(jbuf.remainder_buf.str_bytes.data() + s);
            }
        }
        bool any_sub_valid = false;
        for (size_t k = 0; k < jbuf.subcol_indices.size(); ++k) {
            JsonRowSubcolValue &sv = row_vals[k];
            sv.path_segments = &jbuf.subcol_segments[k];
            sv.logical_type = jbuf.subcol_types[k];
            const DecodedRgColBuf &sb = jbuf.subcol_bufs[k];
            const bool valid = IsRowBitValid(sb.valid_bits, idx);
            sv.is_null = !valid;
            if (!valid) {
                continue;
            }
            any_sub_valid = true;
            switch (sv.logical_type) {
            case TZDB_TYPE_BOOL:
                sv.bool_val = (idx < sb.fixed_vals.size() && sb.fixed_vals[idx] != 0u);
                break;
            case TZDB_TYPE_INT64: {
                int64_t v = 0LL;
                std::memcpy(&v, sb.fixed_vals.data() + static_cast<size_t>(idx) * 8u, 8u);
                sv.int64_val = v;
                break;
            }
            case TZDB_TYPE_DOUBLE: {
                double d = 0.0;
                std::memcpy(&d, sb.fixed_vals.data() + static_cast<size_t>(idx) * 8u, 8u);
                sv.double_val = d;
                break;
            }
            default: {
                const uint32_t s = sb.str_offs[idx];
                const uint32_t e = sb.str_offs[idx + 1u];
                sv.str_len = (e >= s) ? static_cast<size_t>(e - s) : 0u;
                sv.str_ptr = (sv.str_len > 0u)
                                 ? reinterpret_cast<const char *>(sb.str_bytes.data() + s)
                                 : "";
                break;
            }
            }
        }
        if (!rem_valid && !any_sub_valid) {
            FlatVector::SetNull(dst_vec, r, true);
            continue;
        }
        if (!ReconstructJsonDocumentRow(rem_ptr, rem_len, !rem_valid, row_vals, out_json, err)) {
            throw InvalidInputException("tqex_scan_tzdb JSON reconstruct failed: %s", err.c_str());
        }
        FlatVector::SetNull(dst_vec, r, false);
        FlatVector::GetData<string_t>(dst_vec)[r] =
            StringVector::AddString(dst_vec, out_json.data(), out_json.size());
    }
}

unique_ptr<FunctionData> ScanTzdbBind(ClientContext &context, TableFunctionBindInput &input,
                                      vector<LogicalType> &return_types, vector<string> &names) {
    if (input.inputs.empty() || input.inputs[0].IsNull()) {
        throw BinderException("tqex_scan_tzdb(path) requires a non-NULL path");
    }
    const std::string path = input.inputs[0].ToString();
    std::string err;
    std::shared_ptr<TzdbTableHandle> handle = TzdbRegistry::Instance().OpenOrGet(path, err);
    if (!handle) {
        throw InvalidInputException("tqex_scan_tzdb failed to open '%s': %s", path.c_str(),
                                    err.c_str());
    }

    const bool use_logical_json = handle->has_json_catalog();
    if (use_logical_json) {
        const auto &lcols = handle->json_logical_cols();
        for (size_t i = 0; i < lcols.size(); ++i) {
            names.emplace_back(lcols[i].name);
            return_types.emplace_back(lcols[i].duckdb_type);
        }
    } else {
        const std::vector<std::string> &col_names = handle->col_names();
        const std::vector<LogicalType> &col_types = handle->duckdb_types();
        for (size_t i = 0; i < col_names.size(); ++i) {
            names.emplace_back(col_names[i]);
            return_types.emplace_back(col_types[i]);
        }
    }

    auto hook_state = GetOrCreateTqexState(context);
    if (hook_state) {
        auto stats_state = hook_state->GetOrCreateStorageStatsState();
        ScopedStorageStatsContext scoped_stats(stats_state.get());
        SetStorageBackend("tzdb");
        SetStorageIoTransport(IoTransportKindToName(handle->transport_kind()));
    }

    auto bind_data = make_uniq<ScanTzdbBindData>();
    bind_data->path = path;
    bind_data->handle = handle;
    bind_data->logical_json_mode = use_logical_json;
    return unique_ptr<FunctionData>(bind_data.release());
}

unique_ptr<NodeStatistics> ScanTzdbCardinality(ClientContext &context,
                                               const FunctionData *bind_data_p) {
    (void)context;
    const auto &bind_data = bind_data_p->Cast<ScanTzdbBindData>();
    const idx_t rows = static_cast<idx_t>(bind_data.handle->total_rows());
    return make_uniq<NodeStatistics>(rows, rows);
}

unique_ptr<GlobalTableFunctionState> ScanTzdbInitGlobal(ClientContext &context,
                                                        TableFunctionInitInput &input) {
    const auto &bind_data = input.bind_data->Cast<ScanTzdbBindData>();
    const TzdbTableHandle &handle = *bind_data.handle;

    const bool json_mode = bind_data.logical_json_mode && handle.has_json_catalog();
    auto gstate = make_uniq<ScanTzdbGlobalState>();
    gstate->column_ids = input.column_ids;
    gstate->projection_ids = input.projection_ids;
    gstate->output_types.reserve(input.column_ids.size());
    for (size_t i = 0; i < input.column_ids.size(); ++i) {
        const column_t cid = input.column_ids[i];
        if (cid == COLUMN_IDENTIFIER_ROW_ID) {
            gstate->output_types.push_back(LogicalType::BIGINT);
        } else if (cid == COLUMN_IDENTIFIER_EMPTY) {
            gstate->output_types.push_back(LogicalType::BOOLEAN);
        } else if (json_mode) {
            if (cid >= handle.json_logical_cols().size()) {
                gstate->output_types.push_back(LogicalType::BOOLEAN);
            } else {
                gstate->output_types.push_back(handle.json_logical_cols()[cid].duckdb_type);
            }
        } else if (cid >= handle.num_cols()) {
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
                    table_col_idx == COLUMN_IDENTIFIER_EMPTY) {
                    continue;
                }
                uint32_t tc = static_cast<uint32_t>(table_col_idx);
                if (json_mode) {
                    if (table_col_idx >= handle.json_logical_cols().size() ||
                        handle.json_logical_cols()[table_col_idx].is_json) {
                        continue;
                    }
                    tc = handle.json_logical_cols()[table_col_idx].direct_phys_col_idx;
                }
                if (tc >= handle.num_cols()) {
                    continue;
                }
                if (!ZoneMapCanMatchFilter(handle.col_schema(tc), handle.chunk(tc, rg),
                                           *it->second)) {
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

    auto hook_state = GetOrCreateTqexState(context);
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
    const auto &bind_data = input.bind_data->Cast<ScanTzdbBindData>();
    const TzdbTableHandle &handle = *bind_data.handle;
    const bool json_mode = bind_data.logical_json_mode && handle.has_json_catalog();
    const auto &gstate = global_state->Cast<ScanTzdbGlobalState>();
    auto lstate = make_uniq<ScanTzdbLocalState>();
    lstate->decoded_cols.resize(gstate.column_ids.size());
    if (json_mode) {
        lstate->decoded_json_cols.resize(gstate.column_ids.size());
        for (size_t i = 0; i < gstate.column_ids.size(); ++i) {
            const column_t cid = gstate.column_ids[i];
            if (cid == COLUMN_IDENTIFIER_ROW_ID || cid == COLUMN_IDENTIFIER_EMPTY ||
                cid >= handle.json_logical_cols().size()) {
                continue;
            }
            const auto &lc = handle.json_logical_cols()[cid];
            if (!lc.is_json) {
                continue;
            }
            DecodedJsonLogicalBuf &jb = lstate->decoded_json_cols[i];
            jb.active = true;
            jb.logical_col_idx = static_cast<uint32_t>(cid);
            const auto &subs = handle.json_subcols();
            for (uint32_t s = lc.subcol_begin; s < lc.subcol_end && s < subs.size(); ++s) {
                std::string norm;
                std::vector<std::string> segs;
                if (!NormalizeSimpleJsonPath(subs[s].path, norm, segs)) {
                    continue;
                }
                jb.subcol_indices.push_back(subs[s].primary_phys_col_idx);
                jb.subcol_segments.push_back(std::move(segs));
                jb.subcol_types.push_back(
                    handle.col_schema(subs[s].primary_phys_col_idx).logical_type);
            }
            jb.subcol_bufs.resize(jb.subcol_indices.size());
        }
    }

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

void EmitDecodedColToVector(const TzdbTableHandle &handle, column_t cid,
                            const DecodedRgColBuf &dbuf, uint64_t rg_row_start,
                            uint32_t row_in_rg, idx_t emit_count, Vector &dst_vec) {
    if (cid == COLUMN_IDENTIFIER_ROW_ID) {
        if (dst_vec.GetType().id() == LogicalTypeId::BIGINT) {
            int64_t *dst = FlatVector::GetData<int64_t>(dst_vec);
            FlatVector::Validity(dst_vec).SetAllValid(emit_count);
            const uint64_t base = rg_row_start + row_in_rg;
            for (idx_t r = 0; r < emit_count; ++r) {
                dst[r] = static_cast<int64_t>(base + static_cast<uint64_t>(r));
            }
        } else {
            dst_vec.Reference(Value(dst_vec.GetType()));
        }
        return;
    }
    if (cid == COLUMN_IDENTIFIER_EMPTY || cid >= handle.num_cols()) {
        dst_vec.Reference(Value(dst_vec.GetType()));
        return;
    }
    const uint32_t col_idx = static_cast<uint32_t>(cid);
    const TzdbColSchema &sc = handle.col_schema(col_idx);
    const uint64_t *vptr = dbuf.valid_bits.empty() ? nullptr : dbuf.valid_bits.data();
    if (!dbuf.is_varchar) {
        WriteTzdbFixedSliceToVector(sc, dbuf.fixed_vals.data(), vptr, row_in_rg, emit_count,
                                    dst_vec);
    } else {
        WriteTzdbVarcharSliceToVector(dbuf.str_offs.data(), dbuf.str_bytes.data(), vptr, row_in_rg,
                                      emit_count, dst_vec);
    }
}

void ScanTzdbFunction(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    const auto &bind_data = input.bind_data->Cast<ScanTzdbBindData>();
    auto &gstate = input.global_state->Cast<ScanTzdbGlobalState>();
    auto &lstate = input.local_state->Cast<ScanTzdbLocalState>();
    const TzdbTableHandle &handle = *bind_data.handle;

    auto hook_state = GetOrCreateTqexState(context);
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState()
                                  : shared_ptr<TqexStorageStatsState>();
    ScopedStorageStatsContext scoped_stats(stats_state.get());

    for (;;) {
        if (!lstate.has_rg || lstate.row_in_rg >= lstate.rg_row_count) {
            const size_t pos = gstate.next_rg_cursor.fetch_add(1u, std::memory_order_relaxed);
            if (pos >= gstate.active_rgs.size()) {
                output.SetCardinality(0);
                return;
            }
            const uint32_t rg = gstate.active_rgs[pos];
            lstate.current_rg = rg;
            lstate.rg_row_start = handle.row_start(rg);
            lstate.rg_row_count = handle.row_count(rg);
            lstate.row_in_rg = 0u;
            lstate.has_rg = true;

            const bool json_mode = bind_data.logical_json_mode && handle.has_json_catalog();
            int64_t segs_loaded = 0;
            for (size_t i = 0; i < gstate.column_ids.size(); ++i) {
                if (i < gstate.col_needed.size() && gstate.col_needed[i] == 0u) {
                    continue;
                }
                const column_t cid = gstate.column_ids[i];
                if (cid == COLUMN_IDENTIFIER_ROW_ID || cid == COLUMN_IDENTIFIER_EMPTY) {
                    continue;
                }
                if (json_mode) {
                    if (cid >= handle.json_logical_cols().size()) {
                        continue;
                    }
                    const auto &lc = handle.json_logical_cols()[cid];
                    if (lc.is_json) {
                        DecodedJsonLogicalBuf &jb = lstate.decoded_json_cols[i];
                        DecodeSinglePhysicalColRg(handle, lc.direct_phys_col_idx, rg,
                                                  jb.remainder_buf);
                        ++segs_loaded;
                        for (size_t k = 0; k < jb.subcol_indices.size(); ++k) {
                            DecodeSinglePhysicalColRg(handle, jb.subcol_indices[k], rg,
                                                      jb.subcol_bufs[k]);
                            ++segs_loaded;
                        }
                    } else {
                        DecodeSinglePhysicalColRg(handle, lc.direct_phys_col_idx, rg,
                                                  lstate.decoded_cols[i]);
                        ++segs_loaded;
                    }
                    continue;
                }
                if (cid >= handle.num_cols()) {
                    continue;
                }
                DecodeSinglePhysicalColRg(handle, static_cast<uint32_t>(cid), rg,
                                          lstate.decoded_cols[i]);
                ++segs_loaded;
            }
            AddStorageRgLoaded(1);
            if (segs_loaded > 0) {
                AddStorageCompressedSegsLoaded(segs_loaded);
            }
        }

        const uint32_t remaining = lstate.rg_row_count - lstate.row_in_rg;
        const idx_t emit_count = static_cast<idx_t>(
            std::min<uint32_t>(remaining, static_cast<uint32_t>(STANDARD_VECTOR_SIZE)));
        if (emit_count == 0u) {
            lstate.has_rg = false;
            continue;
        }

        const uint32_t cur_row_in_rg = lstate.row_in_rg;
        lstate.row_in_rg += static_cast<uint32_t>(emit_count);

        const bool json_mode = bind_data.logical_json_mode && handle.has_json_catalog();
        auto emit_col = [&](size_t col_slot, Vector &dst_vec) {
            const column_t cid = gstate.column_ids[col_slot];
            if (json_mode && cid != COLUMN_IDENTIFIER_ROW_ID && cid != COLUMN_IDENTIFIER_EMPTY &&
                cid < handle.json_logical_cols().size()) {
                const auto &lc = handle.json_logical_cols()[cid];
                if (lc.is_json) {
                    EmitReconstructedJsonSliceToVector(lstate.decoded_json_cols[col_slot],
                                                       cur_row_in_rg, emit_count, dst_vec);
                } else {
                    EmitDecodedColToVector(handle, lc.direct_phys_col_idx,
                                           lstate.decoded_cols[col_slot], lstate.rg_row_start,
                                           cur_row_in_rg, emit_count, dst_vec);
                }
                return;
            }
            EmitDecodedColToVector(handle, cid, lstate.decoded_cols[col_slot], lstate.rg_row_start,
                                   cur_row_in_rg, emit_count, dst_vec);
        };

        if (gstate.projection_ids.empty()) {
            output.Reset();
            for (size_t i = 0; i < gstate.column_ids.size(); ++i) {
                emit_col(i, output.data[i]);
            }
            output.SetCardinality(emit_count);

            if (lstate.filter_executor) {
                const idx_t sel_cnt = lstate.filter_executor->SelectExpression(output, lstate.sel);
                if (sel_cnt == 0u) {
                    continue;
                }
                if (sel_cnt < emit_count) {
                    output.Slice(lstate.sel, sel_cnt);
                }
            }
            return;
        }

        if (lstate.filter_executor && lstate.has_filter_chunk) {
            lstate.filter_chunk.Reset();
            for (size_t i = 0; i < gstate.column_ids.size(); ++i) {
                if (gstate.col_needed[i] == 0u) {
                    lstate.filter_chunk.data[i].Reference(
                        Value(lstate.filter_chunk.data[i].GetType()));
                    continue;
                }
                emit_col(i, lstate.filter_chunk.data[i]);
            }
            lstate.filter_chunk.SetCardinality(emit_count);
            const idx_t sel_cnt =
                lstate.filter_executor->SelectExpression(lstate.filter_chunk, lstate.sel);
            if (sel_cnt == 0u) {
                continue;
            }
            output.Reset();
            for (size_t out_i = 0; out_i < gstate.projection_ids.size(); ++out_i) {
                const idx_t in_i = gstate.projection_ids[out_i];
                if (sel_cnt < emit_count) {
                    VectorOperations::Copy(lstate.filter_chunk.data[in_i], output.data[out_i],
                                           lstate.sel, sel_cnt, 0, 0);
                } else {
                    VectorOperations::Copy(lstate.filter_chunk.data[in_i], output.data[out_i],
                                           emit_count, 0, 0);
                }
            }
            output.SetCardinality(sel_cnt);
            return;
        }

        output.Reset();
        for (size_t out_i = 0; out_i < gstate.projection_ids.size(); ++out_i) {
            const idx_t in_i = gstate.projection_ids[out_i];
            emit_col(in_i, output.data[out_i]);
        }
        output.SetCardinality(emit_count);
        return;
    }
}

// ============================================================================
// 2. tqex_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec])
// ============================================================================

struct WriteTzdbBindData : public TableFunctionData {
    std::string tzdb_path;
    std::string table_name;
    std::string source_sql;
    uint32_t outer_codec_pref;

    WriteTzdbBindData() : outer_codec_pref(TQEX_TZDB_OUTER_PREF_AUTO) {}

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
            "tqex_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec]) requires non-NULL "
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

    TzdbWriteStats stats;
    std::string err;
    if (!WriteJsonQueryToTzdb(context, bind_data.tzdb_path, bind_data.table_name,
                              bind_data.source_sql, bind_data.outer_codec_pref, 0u, stats, err)) {
        throw IOException("tqex_write_tzdb failed: %s", err.c_str());
    }

    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BIGINT(static_cast<int64_t>(stats.rows_written)));
    output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(stats.file_bytes)));
    output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(stats.num_stripes)));
    output.SetValue(3, 0, Value::BIGINT(static_cast<int64_t>(stats.num_rgs)));
    output.SetValue(4, 0, Value::DOUBLE(stats.elapsed_sec));
}

// ============================================================================
// 2b. tqex_write_tzdb_ndjson(tzdb_path, table_name, file_glob [, outer_codec [, max_dynamic_paths]])
// ============================================================================

struct WriteTzdbNdjsonBindData : public TableFunctionData {
    std::string tzdb_path;
    std::string table_name;
    std::string file_glob;
    uint32_t outer_codec_pref;
    uint32_t max_dynamic_paths;

    WriteTzdbNdjsonBindData()
        : outer_codec_pref(TQEX_TZDB_OUTER_PREF_AUTO), max_dynamic_paths(0u) {}

    unique_ptr<FunctionData> Copy() const override {
        auto copy = make_uniq<WriteTzdbNdjsonBindData>();
        copy->tzdb_path = tzdb_path;
        copy->table_name = table_name;
        copy->file_glob = file_glob;
        copy->outer_codec_pref = outer_codec_pref;
        copy->max_dynamic_paths = max_dynamic_paths;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<WriteTzdbNdjsonBindData>();
        return tzdb_path == other.tzdb_path && table_name == other.table_name &&
               file_glob == other.file_glob && outer_codec_pref == other.outer_codec_pref &&
               max_dynamic_paths == other.max_dynamic_paths;
    }
};

unique_ptr<FunctionData> WriteTzdbNdjsonBind(ClientContext &context, TableFunctionBindInput &input,
                                             vector<LogicalType> &return_types,
                                             vector<string> &names) {
    (void)context;
    if (input.inputs.size() < 3u || input.inputs[0].IsNull() || input.inputs[2].IsNull()) {
        throw BinderException(
            "tqex_write_tzdb_ndjson(tzdb_path, table_name, file_glob [, outer_codec [, "
            "max_dynamic_paths]]) requires non-NULL tzdb_path and file_glob");
    }
    auto bind_data = make_uniq<WriteTzdbNdjsonBindData>();
    bind_data->tzdb_path = input.inputs[0].ToString();
    bind_data->table_name = input.inputs[1].IsNull() ? std::string() : input.inputs[1].ToString();
    bind_data->file_glob = input.inputs[2].ToString();
    if (input.inputs.size() >= 4u && !input.inputs[3].IsNull()) {
        std::string perr;
        if (!ParseTzdbOuterCodecPref(input.inputs[3].ToString(), bind_data->outer_codec_pref,
                                     perr)) {
            throw InvalidInputException("%s", perr.c_str());
        }
    }
    if (input.inputs.size() >= 5u && !input.inputs[4].IsNull()) {
        const int64_t v = input.inputs[4].GetValue<int64_t>();
        if (v < 0 || v > 512) {
            throw InvalidInputException("max_dynamic_paths must be in [0, 512]");
        }
        bind_data->max_dynamic_paths = static_cast<uint32_t>(v);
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

void WriteTzdbNdjsonExecute(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
    const auto &bind_data = input.bind_data->Cast<WriteTzdbNdjsonBindData>();
    auto &gstate = input.global_state->Cast<SingleShotGlobalState>();
    if (gstate.finished) {
        output.SetCardinality(0);
        return;
    }
    gstate.finished = true;

    FileSystem &fs = FileSystem::GetFileSystem(context);
    vector<OpenFileInfo> matched =
        fs.GlobFiles(bind_data.file_glob, context, FileGlobOptions::DISALLOW_EMPTY);
    std::vector<std::string> files;
    files.reserve(matched.size());
    for (size_t i = 0; i < matched.size(); ++i) {
        files.push_back(matched[i].path);
    }
    std::sort(files.begin(), files.end());

    TzdbWriteStats stats;
    std::string err;
    if (!WriteNdjsonFilesToTzdb(context, bind_data.tzdb_path, bind_data.table_name, files,
                                bind_data.outer_codec_pref, bind_data.max_dynamic_paths,
                                /*ignore_errors=*/true, stats, err)) {
        throw IOException("tqex_write_tzdb_ndjson failed: %s", err.c_str());
    }

    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BIGINT(static_cast<int64_t>(stats.rows_written)));
    output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(stats.file_bytes)));
    output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(stats.num_stripes)));
    output.SetValue(3, 0, Value::BIGINT(static_cast<int64_t>(stats.num_rgs)));
    output.SetValue(4, 0, Value::DOUBLE(stats.elapsed_sec));
}

// ============================================================================
// 3. tqex_append_tzdb(tzdb_path, source_sql [, outer_codec])
// ============================================================================

struct AppendTzdbBindData : public TableFunctionData {
    std::string tzdb_path;
    std::string source_sql;
    uint32_t outer_codec_pref;

    AppendTzdbBindData() : outer_codec_pref(TQEX_TZDB_OUTER_PREF_AUTO) {}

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
            "tqex_append_tzdb(tzdb_path, source_sql [, outer_codec]) requires non-NULL tzdb_path "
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
        throw IOException("tqex_append_tzdb failed: %s", err.c_str());
    }

    output.SetCardinality(1);
    output.SetValue(0, 0, Value::BIGINT(static_cast<int64_t>(rows_appended)));
    output.SetValue(1, 0, Value::BIGINT(static_cast<int64_t>(stats.total_rows)));
    output.SetValue(2, 0, Value::BIGINT(static_cast<int64_t>(total_bytes)));
    output.SetValue(3, 0, Value::DOUBLE(stats.elapsed_sec));
}

// ============================================================================
// 4. tqex_tzdb_info(tzdb_path)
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
        throw BinderException("tqex_tzdb_info(tzdb_path) requires a non-NULL path");
    }
    const std::string path = input.inputs[0].ToString();
    std::string err;
    std::shared_ptr<TzdbTableHandle> handle = TzdbRegistry::Instance().OpenOrGet(path, err);
    if (!handle) {
        throw InvalidInputException("tqex_tzdb_info failed to open '%s': %s", path.c_str(),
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
        ++emitted;
    }
    output.SetCardinality(emitted);
}

// ============================================================================
// 4b. tqex_tzdb_substream_stats(tzdb_path, col_name)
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
            "tqex_tzdb_substream_stats(tzdb_path, col_name) requires non-NULL arguments");
    }
    const std::string path = input.inputs[0].ToString();
    const std::string cname = input.inputs[1].ToString();
    std::string err;
    std::shared_ptr<TzdbTableHandle> handle = TzdbRegistry::Instance().OpenOrGet(path, err);
    if (!handle) {
        throw InvalidInputException("tqex_tzdb_substream_stats failed to open '%s': %s",
                                    path.c_str(), err.c_str());
    }
    uint32_t cidx = 0u;
    if (!handle->FindColumnIndex(cname, cidx)) {
        throw InvalidInputException("tqex_tzdb_substream_stats: column '%s' not found in '%s'",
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
    std::string table_name;

    TzdbCopyBindData()
        : outer_codec_pref(TQEX_TZDB_OUTER_PREF_AUTO),
          rg_size(122880u),
          append(false),
          emit_agg_stats(false),
          emit_agg_stats_explicit(false) {}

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
        copy->table_name = table_name;
        return unique_ptr<FunctionData>(copy.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto &other = other_p.Cast<TzdbCopyBindData>();
        return names == other.names && sql_types == other.sql_types &&
               outer_codec_pref == other.outer_codec_pref && rg_size == other.rg_size &&
               append == other.append && emit_agg_stats == other.emit_agg_stats &&
               emit_agg_stats_explicit == other.emit_agg_stats_explicit &&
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
        std::shared_ptr<TzdbTableHandle> existing = TzdbTableHandle::Open(expanded, oerr);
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

TableFunction MakeTzdbScanTableFunction(bool filter_prune) {
    TableFunction scan_fn("tqex_scan_tzdb", {LogicalType::VARCHAR}, ScanTzdbFunction, ScanTzdbBind,
                          ScanTzdbInitGlobal, ScanTzdbInitLocal);
    scan_fn.projection_pushdown = true;
    scan_fn.filter_pushdown = true;
    scan_fn.filter_prune = filter_prune;
    scan_fn.cardinality = ScanTzdbCardinality;
    return scan_fn;
}

unique_ptr<FunctionData> MakeTzdbScanBindData(std::shared_ptr<TzdbTableHandle> handle,
                                              bool logical_json_mode) {
    auto bind_data = make_uniq<ScanTzdbBindData>();
    if (handle) {
        bind_data->path = handle->path();
    }
    bind_data->handle = std::move(handle);
    bind_data->is_companion_fallback = true;
    bind_data->logical_json_mode = logical_json_mode;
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
    auto &catalog = Catalog::GetSystemCatalog(*connection.context);

    // 1. tqex_scan_tzdb(path VARCHAR)
    TableFunction scan_fn = MakeTzdbScanTableFunction(/*filter_prune=*/false);
    CreateTableFunctionInfo scan_info(scan_fn);
    catalog.CreateTableFunction(*connection.context, scan_info);

    // 2. tqex_write_tzdb(tzdb_path, table_name, source_sql [, outer_codec])
    TableFunctionSet write_set("tqex_write_tzdb");
    write_set.AddFunction(
        TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
                      WriteTzdbExecute, WriteTzdbBind, SingleShotInit));
    write_set.AddFunction(TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR,
                                         LogicalType::VARCHAR, LogicalType::VARCHAR},
                                        WriteTzdbExecute, WriteTzdbBind, SingleShotInit));
    CreateTableFunctionInfo write_info(write_set);
    catalog.CreateTableFunction(*connection.context, write_info);

    // 2b. tqex_write_tzdb_ndjson(tzdb_path, table_name, file_glob [, outer_codec [, max_dynamic_paths]])
    TableFunctionSet write_ndjson_set("tqex_write_tzdb_ndjson");
    write_ndjson_set.AddFunction(
        TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
                      WriteTzdbNdjsonExecute, WriteTzdbNdjsonBind, SingleShotInit));
    write_ndjson_set.AddFunction(
        TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR,
                       LogicalType::VARCHAR},
                      WriteTzdbNdjsonExecute, WriteTzdbNdjsonBind, SingleShotInit));
    write_ndjson_set.AddFunction(
        TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR,
                       LogicalType::VARCHAR, LogicalType::BIGINT},
                      WriteTzdbNdjsonExecute, WriteTzdbNdjsonBind, SingleShotInit));
    CreateTableFunctionInfo write_ndjson_info(write_ndjson_set);
    catalog.CreateTableFunction(*connection.context, write_ndjson_info);

    // 3. tqex_append_tzdb(tzdb_path, source_sql [, outer_codec])
    TableFunctionSet append_set("tqex_append_tzdb");
    append_set.AddFunction(TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR},
                                         AppendTzdbExecute, AppendTzdbBind, SingleShotInit));
    append_set.AddFunction(
        TableFunction({LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
                      AppendTzdbExecute, AppendTzdbBind, SingleShotInit));
    CreateTableFunctionInfo append_info(append_set);
    catalog.CreateTableFunction(*connection.context, append_info);

    // 4. tqex_tzdb_info(tzdb_path)
    TableFunction info_fn("tqex_tzdb_info", {LogicalType::VARCHAR}, TzdbInfoExecute, TzdbInfoBind,
                          TzdbInfoInit);
    CreateTableFunctionInfo info_reg(info_fn);
    catalog.CreateTableFunction(*connection.context, info_reg);

    // 4b. tqex_tzdb_substream_stats(tzdb_path, col_name)
    TableFunction sub_stats_fn("tqex_tzdb_substream_stats",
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

} // namespace tqex
} // namespace duckdb
