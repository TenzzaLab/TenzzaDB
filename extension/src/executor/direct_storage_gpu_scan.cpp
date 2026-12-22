// SPDX-License-Identifier: Apache-2.0
// Direct Parquet / Vortex GPU-assisted scan bridge wiring StorageSourceFactory,
// metadata-only ZoneMap row-group pruning, and gpu_codec.hip (tenzza_codec_decompress_batch)
// into live SQL execution without touching libtenzza_engine.so (strict -std=c++11).

#include "executor/direct_storage_gpu_scan.hpp"

#include "abi/primitives_loader.hpp"
#include "storage/parquet_direct_adapter.hpp"
#include "storage/parquet_multi_file_adapter.hpp"
#include "storage/parquet_vortex_lakehouse.hpp"
#include "storage/storage_source_factory.hpp"
#include "storage/vortex_direct_adapter.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "tenzza_optimizer_hook.hpp"
#include "parquet_reader.hpp"

#include "duckdb/common/constants.hpp"
#include "duckdb/common/enums/expression_type.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

// ============================================================================
// Utilities & Copyable Captured Bind Descriptor
// ============================================================================

std::string ToLowerAscii(const std::string &s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

bool FailReason(std::string &out, const std::string &msg) { out = msg; return false; }
bool FailOpt(std::string *out, const std::string &msg) { if (out) *out = msg; return false; }

uint32_t LoadLE32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

std::string NormalizeLocalFileUri(const std::string &path) {
    const std::string low = ToLowerAscii(path);
    if (low.compare(0, 17, "file://localhost/") == 0) { return path.substr(16u); }
    if (low.compare(0, 7, "file://") == 0) { return path.substr(7u); }
    return path;
}

bool ClassifyExternalFunctionName(const std::string &name, StorageBackendKind &out) {
    const std::string low = ToLowerAscii(name);
    if (low == "parquet_scan" || low == "read_parquet") { out = StorageBackendKind::PARQUET; return true; }
    if (low == "vortex_scan" || low == "read_vortex") { out = StorageBackendKind::VORTEX; return true; }
    if (low == "read_iceberg" || low == "iceberg_scan") { out = StorageBackendKind::ICEBERG; return true; }
    return false;
}

std::string NormalizeFactoryFunctionName(StorageBackendKind backend, const std::string &name) {
    if (backend == StorageBackendKind::VORTEX) { return "read_vortex"; }
    if (backend == StorageBackendKind::ICEBERG) { return "read_iceberg"; }
    const std::string low = ToLowerAscii(name);
    return (low == "parquet_scan" || low == "read_parquet") ? low : std::string("read_parquet");
}

bool ValidateAndNormalizeLocalPathDirect(const std::string &path, std::string &local_out,
                                         std::string &fail_reason) {
    if (IsRemoteOrUnsupportedParquetPath(path, &fail_reason)) { return false; }
    local_out = NormalizeLocalFileUri(path);
    if (local_out.find('*') != std::string::npos || local_out.find('?') != std::string::npos) {
        return FailReason(fail_reason, "glob pattern is ineligible for direct storage: " + path);
    }
    return true;
}

bool CheckParquetNamedParamsDirect(const named_parameter_map_t &named_params,
                                   std::string &fail_reason) {
    for (named_parameter_map_t::const_iterator it = named_params.begin();
         it != named_params.end(); ++it) {
        const std::string key = ToLowerAscii(it->first);
        const Value &val = it->second;
        if (key == "encryption_config" && !val.IsNull()) {
            return FailReason(fail_reason, "encrypted parquet is ineligible");
        }
        if (key == "file_row_number" && !val.IsNull() &&
            val.type().id() == LogicalTypeId::BOOLEAN && BooleanValue::Get(val)) {
            return FailReason(fail_reason, "virtual column file_row_number is ineligible");
        }
        if (key == "filename" && !val.IsNull()) {
            const bool disabled =
                (val.type().id() == LogicalTypeId::BOOLEAN && !BooleanValue::Get(val));
            if (!disabled) { return FailReason(fail_reason, "virtual column filename is ineligible"); }
        }
    }
    return true;
}

struct CapturedDirectStorageBindData : public TableFunctionData {
    StorageBackendKind backend;
    std::string function_name;
    unique_ptr<FunctionData> inner_bind_data;
    vector<Value> parameters;
    named_parameter_map_t named_parameters;
    virtual_column_map_t virtual_columns;
    optional_idx total_files;
    std::string local_path_hint;

    CapturedDirectStorageBindData() : backend(StorageBackendKind::DUCKDB) {}

    unique_ptr<FunctionData> Copy() const override {
        auto res = make_uniq<CapturedDirectStorageBindData>();
        res->backend = backend;
        res->function_name = function_name;
        if (inner_bind_data) { res->inner_bind_data = inner_bind_data->Copy(); }
        res->parameters = parameters;
        res->named_parameters = named_parameters;
        res->virtual_columns = virtual_columns;
        res->total_files = total_files;
        res->local_path_hint = local_path_hint;
        return unique_ptr<FunctionData>(res.release());
    }

    bool Equals(const FunctionData &other_p) const override {
        const auto *o = dynamic_cast<const CapturedDirectStorageBindData *>(&other_p);
        return o && backend == o->backend && function_name == o->function_name &&
               local_path_hint == o->local_path_hint;
    }
};

bool ResolveLogicalGetOutputType(const LogicalGet &get, const ColumnIndex &cidx,
                                 LogicalType &out_type, std::string &fail_reason) {
    if (cidx.HasChildren()) { return FailReason(fail_reason, "nested subfield projection ineligible"); }
    if (cidx.IsVirtualColumn()) {
        auto it = get.virtual_columns.find(cidx.GetPrimaryIndex());
        if (it != get.virtual_columns.end()) { out_type = it->second.type; return true; }
        if (cidx.IsEmptyColumn()) { out_type = LogicalType::BOOLEAN; return true; }
        if (cidx.IsRowIdColumn()) { out_type = LogicalType::BIGINT; return true; }
        return FailReason(fail_reason, "unknown virtual column index in LogicalGet");
    }
    const idx_t p = cidx.GetPrimaryIndex();
    if (p >= get.returned_types.size()) { return FailReason(fail_reason, "column index OOB"); }
    out_type = get.returned_types[p];
    return true;
}

// ============================================================================
// Decoded Column Block & Vector Materialization
// ============================================================================

struct DecodedColumnBlock {
    LogicalType type;
    uint32_t row_count;
    bool all_valid;
    std::vector<uint8_t> valid;        // empty iff all_valid
    std::vector<int64_t> i64_vals;     // BOOL, INT8..64, DATE, TIME, TIMESTAMP*, DECIMAL(<=18)
    std::vector<uint64_t> u64_vals;    // UINT8..64
    std::vector<hugeint_t> i128_vals;  // HUGEINT, DECIMAL(19..38)
    std::vector<float> f32_vals;       // FLOAT
    std::vector<double> f64_vals;      // DOUBLE
    std::vector<uint32_t> str_offsets; // VARCHAR, BLOB (size row_count + 1)
    std::vector<uint8_t> str_bytes;

    DecodedColumnBlock() : type(LogicalType::INVALID), row_count(0u), all_valid(true) {}
    bool IsValid(uint32_t row) const { return all_valid || (row < valid.size() && valid[row] != 0u); }

    void Reserve(const LogicalType &lt, uint32_t n) {
        *this = DecodedColumnBlock();
        type = lt;
        if (lt.id() == LogicalTypeId::SQLNULL) { all_valid = false; valid.reserve(n); return; }
        switch (lt.InternalType()) {
        case PhysicalType::BOOL: case PhysicalType::INT8: case PhysicalType::INT16:
        case PhysicalType::INT32: case PhysicalType::INT64: i64_vals.reserve(n); break;
        case PhysicalType::UINT8: case PhysicalType::UINT16:
        case PhysicalType::UINT32: case PhysicalType::UINT64: u64_vals.reserve(n); break;
        case PhysicalType::INT128: i128_vals.reserve(n); break;
        case PhysicalType::FLOAT: f32_vals.reserve(n); break;
        case PhysicalType::DOUBLE: f64_vals.reserve(n); break;
        case PhysicalType::VARCHAR:
            str_offsets.reserve(static_cast<size_t>(n) + 1u);
            str_offsets.push_back(0u);
            break;
        default: break;
        }
    }

    void AppendNullRows(uint32_t count) {
        if (count == 0u) { return; }
        if (all_valid) { valid.assign(row_count, 1u); all_valid = false; }
        valid.insert(valid.end(), count, 0u);
        if (type.id() != LogicalTypeId::SQLNULL) {
            switch (type.InternalType()) {
            case PhysicalType::BOOL: case PhysicalType::INT8: case PhysicalType::INT16:
            case PhysicalType::INT32: case PhysicalType::INT64: i64_vals.insert(i64_vals.end(), count, 0); break;
            case PhysicalType::UINT8: case PhysicalType::UINT16:
            case PhysicalType::UINT32: case PhysicalType::UINT64: u64_vals.insert(u64_vals.end(), count, 0ULL); break;
            case PhysicalType::INT128: i128_vals.insert(i128_vals.end(), count, hugeint_t(0)); break;
            case PhysicalType::FLOAT: f32_vals.insert(f32_vals.end(), count, 0.0f); break;
            case PhysicalType::DOUBLE: f64_vals.insert(f64_vals.end(), count, 0.0); break;
            case PhysicalType::VARCHAR: str_offsets.insert(str_offsets.end(), count, static_cast<uint32_t>(str_bytes.size())); break;
            default: break;
            }
        }
        row_count += count;
    }

    void AppendValidityFlags(const std::vector<uint8_t> &flags) {
        bool has_null = false;
        for (size_t i = 0; i < flags.size(); ++i) { if (flags[i] == 0u) { has_null = true; break; } }
        if (all_valid && !has_null) { return; }
        if (all_valid) { valid.assign(row_count, 1u); all_valid = false; }
        valid.insert(valid.end(), flags.begin(), flags.end());
    }
};

bool IsSupportedDirectLogicalType(const LogicalType &lt) {
    if (lt.IsNested()) { return false; }
    switch (lt.id()) {
    case LogicalTypeId::SQLNULL: case LogicalTypeId::BOOLEAN: case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT: case LogicalTypeId::INTEGER: case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT: case LogicalTypeId::UTINYINT: case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER: case LogicalTypeId::UBIGINT: case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE: case LogicalTypeId::DATE: case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP: case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS: case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ: case LogicalTypeId::DECIMAL:
    case LogicalTypeId::VARCHAR: case LogicalTypeId::BLOB:
        return true;
    default: return false;
    }
}

template <typename DstT, typename SrcT>
void WriteNumericSlice(const DecodedColumnBlock &col, const std::vector<SrcT> &src,
                       const uint32_t *sel_rows, idx_t count, Vector &vec) {
    auto &validity = FlatVector::Validity(vec);
    auto *dst = FlatVector::GetData<DstT>(vec);
    for (idx_t i = 0; i < count; ++i) {
        const uint32_t r = sel_rows[i];
        if (!col.IsValid(r)) { validity.SetInvalid(i); dst[i] = DstT(); }
        else { dst[i] = static_cast<DstT>(src[r]); }
    }
}

void WriteDecodedRowsToVector(const DecodedColumnBlock &col, const uint32_t *sel_rows, idx_t count,
                              Vector &vec) {
    auto &validity = FlatVector::Validity(vec);
    if (col.type.id() == LogicalTypeId::SQLNULL) { validity.SetAllInvalid(count); return; }
    validity.SetAllValid(count);
    switch (col.type.InternalType()) {
    case PhysicalType::BOOL: {
        auto *dst = FlatVector::GetData<bool>(vec);
        for (idx_t i = 0; i < count; ++i) {
            const uint32_t r = sel_rows[i];
            if (!col.IsValid(r)) { validity.SetInvalid(i); dst[i] = false; }
            else { dst[i] = (col.i64_vals[r] != 0); }
        }
        return;
    }
    case PhysicalType::INT8:   WriteNumericSlice<int8_t>(col, col.i64_vals, sel_rows, count, vec); return;
    case PhysicalType::INT16:  WriteNumericSlice<int16_t>(col, col.i64_vals, sel_rows, count, vec); return;
    case PhysicalType::INT32:  WriteNumericSlice<int32_t>(col, col.i64_vals, sel_rows, count, vec); return;
    case PhysicalType::INT64:  WriteNumericSlice<int64_t>(col, col.i64_vals, sel_rows, count, vec); return;
    case PhysicalType::UINT8:  WriteNumericSlice<uint8_t>(col, col.u64_vals, sel_rows, count, vec); return;
    case PhysicalType::UINT16: WriteNumericSlice<uint16_t>(col, col.u64_vals, sel_rows, count, vec); return;
    case PhysicalType::UINT32: WriteNumericSlice<uint32_t>(col, col.u64_vals, sel_rows, count, vec); return;
    case PhysicalType::UINT64: WriteNumericSlice<uint64_t>(col, col.u64_vals, sel_rows, count, vec); return;
    case PhysicalType::INT128: WriteNumericSlice<hugeint_t>(col, col.i128_vals, sel_rows, count, vec); return;
    case PhysicalType::FLOAT:  WriteNumericSlice<float>(col, col.f32_vals, sel_rows, count, vec); return;
    case PhysicalType::DOUBLE: WriteNumericSlice<double>(col, col.f64_vals, sel_rows, count, vec); return;
    case PhysicalType::VARCHAR: {
        auto *dst = FlatVector::GetData<string_t>(vec);
        const bool is_blob = (col.type.id() == LogicalTypeId::BLOB);
        for (idx_t i = 0; i < count; ++i) {
            const uint32_t r = sel_rows[i];
            if (!col.IsValid(r)) { validity.SetInvalid(i); continue; }
            const uint32_t s = col.str_offsets[r], e = col.str_offsets[r + 1u];
            const idx_t slen = static_cast<idx_t>(e - s);
            const char *sptr = (slen > 0u) ? reinterpret_cast<const char *>(col.str_bytes.data() + s) : "";
            dst[i] = is_blob ? StringVector::AddStringOrBlob(vec, sptr, slen)
                             : StringVector::AddString(vec, sptr, slen);
        }
        return;
    }
    default: return;
    }
}

// ============================================================================
// Metadata-Only ZoneMap Row-Group Pruning
// ============================================================================

bool ExtractScaledInt64FromValue(const Value &val, const LogicalType &col_type, int64_t &out) {
    if (val.IsNull()) { return false; }
    Value cast_v;
    try { cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type); }
    catch (...) { return false; }
    if (cast_v.IsNull()) { return false; }
    switch (col_type.InternalType()) {
    case PhysicalType::BOOL:   out = BooleanValue::Get(cast_v) ? 1 : 0; return true;
    case PhysicalType::INT8:   out = static_cast<int64_t>(TinyIntValue::Get(cast_v)); return true;
    case PhysicalType::INT16:  out = static_cast<int64_t>(SmallIntValue::Get(cast_v)); return true;
    case PhysicalType::INT32:  out = static_cast<int64_t>(IntegerValue::Get(cast_v)); return true;
    case PhysicalType::INT64:  out = BigIntValue::Get(cast_v); return true;
    case PhysicalType::UINT8:  out = static_cast<int64_t>(UTinyIntValue::Get(cast_v)); return true;
    case PhysicalType::UINT16: out = static_cast<int64_t>(USmallIntValue::Get(cast_v)); return true;
    case PhysicalType::UINT32: out = static_cast<int64_t>(UIntegerValue::Get(cast_v)); return true;
    case PhysicalType::UINT64: {
        const uint64_t u = UBigIntValue::Get(cast_v);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { return false; }
        out = static_cast<int64_t>(u);
        return true;
    }
    default: return false;
    }
}

bool ExtractDoubleFromValue(const Value &val, const LogicalType &col_type, double &out) {
    if (val.IsNull()) { return false; }
    Value cast_v;
    try { cast_v = (val.type() == col_type) ? val : val.DefaultCastAs(col_type); }
    catch (...) { return false; }
    if (cast_v.IsNull()) { return false; }
    if (col_type.InternalType() == PhysicalType::FLOAT) { out = static_cast<double>(FloatValue::Get(cast_v)); return true; }
    if (col_type.InternalType() == PhysicalType::DOUBLE) { out = DoubleValue::Get(cast_v); return true; }
    return false;
}

template <typename T>
bool EvalRangeCmp(ExpressionType cmp, T cval, T mn, T mx) {
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL:                return cval >= mn && cval <= mx;
    case ExpressionType::COMPARE_NOTEQUAL:             return !(mn == cval && mx == cval);
    case ExpressionType::COMPARE_LESSTHAN:             return mn < cval;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:    return mn <= cval;
    case ExpressionType::COMPARE_GREATERTHAN:          return mx > cval;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return mx >= cval;
    default: return true;
    }
}

// Sound ZoneMap evaluation: returns true = KEEP block, false = PRUNE block.
bool EvalTableFilterOnBlockStats(const TableFilter &tf, const StorageBlockStats &st,
                                 const LogicalType &col_type) {
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        return !opt.child_filter || EvalTableFilterOnBlockStats(*opt.child_filter, st, col_type);
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (conj.child_filters[i] && !EvalTableFilterOnBlockStats(*conj.child_filters[i], st, col_type)) { return false; }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const auto &conj = tf.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) { return true; }
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i] || EvalTableFilterOnBlockStats(*conj.child_filters[i], st, col_type)) { return true; }
        }
        return false;
    }
    case TableFilterType::IS_NULL:     return st.has_null;
    case TableFilterType::IS_NOT_NULL: return !st.all_null;
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cmp = tf.Cast<ConstantFilter>();
        const ExpressionType op = cmp.comparison_type;
        if (op != ExpressionType::COMPARE_EQUAL && op != ExpressionType::COMPARE_NOTEQUAL &&
            op != ExpressionType::COMPARE_LESSTHAN && op != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
            op != ExpressionType::COMPARE_GREATERTHAN && op != ExpressionType::COMPARE_GREATERTHANOREQUALTO) { return true; }
        if (cmp.constant.IsNull() || st.all_null) { return false; }
        if (!st.has_min_max) { return true; }
        if (st.is_floating) {
            // Under DuckDB total-order float semantics, NaN > finite / >= finite / != finite
            // are TRUE, while Parquet/storage float min/max exclude NaN unless proven NaN-free.
            if (op == ExpressionType::COMPARE_GREATERTHAN ||
                op == ExpressionType::COMPARE_GREATERTHANOREQUALTO ||
                op == ExpressionType::COMPARE_NOTEQUAL) { return true; }
            double cval = 0.0;
            if (!ExtractDoubleFromValue(cmp.constant, col_type, cval) ||
                std::isnan(cval) || std::isnan(st.min_f64) || std::isnan(st.max_f64)) { return true; }
            return EvalRangeCmp(op, cval, st.min_f64, st.max_f64);
        }
        int64_t cval = 0;
        if (st.min_i64 > st.max_i64 || !ExtractScaledInt64FromValue(cmp.constant, col_type, cval)) { return true; }
        return EvalRangeCmp(op, cval, st.min_i64, st.max_i64);
    }
    case TableFilterType::IN_FILTER: {
        const auto &inf = tf.Cast<InFilter>();
        if (st.all_null || inf.values.empty()) { return false; }
        if (!st.has_min_max) { return true; }
        for (idx_t i = 0; i < inf.values.size(); ++i) {
            if (inf.values[i].IsNull()) { continue; }
            if (st.is_floating) {
                double v = 0.0;
                if (std::isnan(st.min_f64) || std::isnan(st.max_f64) ||
                    !ExtractDoubleFromValue(inf.values[i], col_type, v) || std::isnan(v)) { return true; }
                if (v >= st.min_f64 && v <= st.max_f64) { return true; }
            } else {
                int64_t v = 0;
                if (st.min_i64 > st.max_i64 || !ExtractScaledInt64FromValue(inf.values[i], col_type, v)) { return true; }
                if (v >= st.min_i64 && v <= st.max_i64) { return true; }
            }
        }
        return false;
    }
    default: return true;
    }
}

// ============================================================================
// Parquet Binary Stream & Page Decoders
// ============================================================================

bool ReadUleb128(const uint8_t *src, size_t len, size_t &pos, uint64_t &out) {
    uint64_t res = 0ULL;
    for (unsigned sh = 0u; pos < len && sh < 64u; sh += 7u) {
        const uint8_t b = src[pos++];
        res |= static_cast<uint64_t>(b & 0x7Fu) << sh;
        if ((b & 0x80u) == 0u) { out = res; return true; }
    }
    return false;
}

bool ReadZigZagSleb128(const uint8_t *src, size_t len, size_t &pos, int64_t &out) {
    uint64_t u = 0ULL;
    if (!ReadUleb128(src, len, pos, u)) { return false; }
    const uint64_t dec = (u >> 1u) ^ (~(u & 1ULL) + 1ULL);
    std::memcpy(&out, &dec, sizeof(int64_t));
    return true;
}

bool DecodeRleBitPackedStreamLocal(const uint8_t *src, size_t len, uint8_t bit_width,
                                   uint32_t num_values, std::vector<uint32_t> &out,
                                   size_t *bytes_consumed, std::string *err) {
    out.clear();
    out.reserve(num_values);
    if (bytes_consumed) { *bytes_consumed = 0u; }
    if (num_values == 0u) { return true; }
    if (bit_width > 32u) { return FailOpt(err, "Parquet RLE/bitpacked bit_width > 32"); }
    if (bit_width == 0u && len == 0u) { out.assign(num_values, 0u); return true; }
    if (!src && len > 0u) { return FailOpt(err, "null Parquet RLE/bitpacked buffer"); }

    size_t pos = 0u;
    const uint32_t byte_w = (static_cast<uint32_t>(bit_width) + 7u) / 8u;
    const uint64_t vmask = (bit_width == 32u) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);

    while (out.size() < num_values) {
        uint64_t hdr = 0ULL;
        if (pos >= len || !ReadUleb128(src, len, pos, hdr)) {
            return FailOpt(err, "truncated/invalid Parquet RLE/bitpacked header");
        }
        if ((hdr & 1ULL) == 0ULL) {
            const uint64_t rlen = hdr >> 1u;
            if (rlen == 0ULL || byte_w > len - pos) { return FailOpt(err, "invalid Parquet RLE run"); }
            uint32_t val = 0u;
            for (uint32_t b = 0u; b < byte_w; ++b) { val |= static_cast<uint32_t>(src[pos++]) << (b * 8u); }
            val = static_cast<uint32_t>(static_cast<uint64_t>(val) & vmask);
            out.insert(out.end(), static_cast<size_t>(std::min<uint64_t>(rlen, num_values - out.size())), val);
        } else {
            const uint64_t ng = hdr >> 1u;
            const uint64_t pbytes = ng * static_cast<uint64_t>(bit_width);
            if (ng == 0ULL || pbytes > len - pos) { return FailOpt(err, "invalid Parquet bitpacked run"); }
            const uint8_t *rp = src + pos;
            pos += static_cast<size_t>(pbytes);
            const uint64_t emit = std::min<uint64_t>(ng * 8ULL, num_values - out.size());
            if (bit_width == 0u) {
                out.insert(out.end(), static_cast<size_t>(emit), 0u);
            } else {
                for (uint64_t k = 0ULL, bp = 0ULL; k < emit; ++k, bp += bit_width) {
                    const size_t bi = static_cast<size_t>(bp >> 3u);
                    uint64_t w = 0ULL;
                    std::memcpy(&w, rp + bi, std::min<size_t>(8u, static_cast<size_t>(pbytes) - bi));
                    out.push_back(static_cast<uint32_t>((w >> (bp & 7u)) & vmask));
                }
            }
        }
    }
    if (bytes_consumed) { *bytes_consumed = pos; }
    return true;
}

bool DecodeDeltaBinaryPackedLocal(const uint8_t *src, size_t len, uint32_t expected_values,
                                  bool wrap_i32, std::vector<int64_t> &out, std::string *err,
                                  size_t *bytes_consumed_out = nullptr) {
    out.clear();
    out.reserve(expected_values);
    if (expected_values == 0u) { return true; }
    if (!src || len == 0u) { return FailOpt(err, "empty DELTA_BINARY_PACKED payload"); }

    size_t pos = 0u;
    uint64_t blk_sz = 0ULL, mb_cnt = 0ULL, tot_cnt = 0ULL;
    int64_t first_val = 0;
    if (!ReadUleb128(src, len, pos, blk_sz) || !ReadUleb128(src, len, pos, mb_cnt) ||
        !ReadUleb128(src, len, pos, tot_cnt) || !ReadZigZagSleb128(src, len, pos, first_val) ||
        mb_cnt == 0ULL || blk_sz == 0ULL || (blk_sz % mb_cnt) != 0ULL || tot_cnt < expected_values) {
        return FailOpt(err, "invalid DELTA_BINARY_PACKED header");
    }
    const uint64_t vpm = blk_sz / mb_cnt;
    if ((vpm % 8ULL) != 0ULL) { return FailOpt(err, "DELTA_BINARY_PACKED miniblock not multiple of 8"); }

    auto push_val = [&](uint64_t u) {
        if (wrap_i32) {
            int32_t v32 = 0; const uint32_t u32 = static_cast<uint32_t>(u);
            std::memcpy(&v32, &u32, 4u);
            out.push_back(static_cast<int64_t>(v32));
        } else {
            int64_t s64 = 0; std::memcpy(&s64, &u, 8u);
            out.push_back(s64);
        }
    };
    uint64_t cur_u = static_cast<uint64_t>(first_val);
    push_val(cur_u);

    while (out.size() < expected_values) {
        int64_t min_delta = 0;
        if (!ReadZigZagSleb128(src, len, pos, min_delta) || mb_cnt > len - pos) {
            return FailOpt(err, "truncated DELTA_BINARY_PACKED block");
        }
        const uint8_t *widths = src + pos;
        pos += static_cast<size_t>(mb_cnt);
        for (uint64_t mb = 0ULL; mb < mb_cnt && out.size() < expected_values; ++mb) {
            const uint8_t bw = widths[mb];
            if (bw > 64u) { return FailOpt(err, "DELTA_BINARY_PACKED bit width > 64"); }
            const uint64_t mbb = (vpm * static_cast<uint64_t>(bw)) / 8ULL;
            if (mbb > len - pos) { return FailOpt(err, "truncated DELTA_BINARY_PACKED miniblock"); }
            const uint8_t *mp = src + pos;
            pos += static_cast<size_t>(mbb);
            const uint64_t mask = (bw == 64u) ? ~uint64_t(0) : ((1ULL << bw) - 1ULL);
            for (uint64_t i = 0ULL, bp = 0ULL; i < vpm && out.size() < expected_values; ++i) {
                uint64_t ud = 0ULL;
                if (bw > 0u) {
                    const size_t bi = static_cast<size_t>(bp >> 3u);
                    const unsigned bo = static_cast<unsigned>(bp & 7u);
                    uint64_t lo = 0ULL;
                    std::memcpy(&lo, mp + bi, std::min<size_t>(8u, static_cast<size_t>(mbb) - bi));
                    ud = lo >> bo;
                    if (bo + bw > 64u && bi + 8u < mbb) { ud |= static_cast<uint64_t>(mp[bi + 8u]) << (64u - bo); }
                    ud &= mask;
                    bp += bw;
                }
                cur_u += static_cast<uint64_t>(min_delta) + ud;
                push_val(cur_u);
            }
        }
    }
    if (bytes_consumed_out) { *bytes_consumed_out = pos; }
    return true;
}

bool DecodeBigEndianSigned128(const uint8_t *bytes, size_t len, hugeint_t &out) {
    if (!bytes || len == 0u) { return false; }
    const bool neg = (bytes[0] & 0x80u) != 0u;
    if (len > 16u) {
        const uint8_t sb = neg ? 0xFFu : 0x00u;
        for (size_t i = 0; i < len - 16u; ++i) { if (bytes[i] != sb) return false; }
        if (((bytes[len - 16u] & 0x80u) != 0u) != neg) { return false; }
    }
    uint8_t be[16];
    std::memset(be, neg ? 0xFF : 0x00, sizeof(be));
    const size_t take = (len > 16u) ? 16u : len;
    std::memcpy(be + (16u - take), bytes + (len - take), take);
    uint64_t hi = 0ULL, lo = 0ULL;
    for (size_t i = 0; i < 8u; ++i) {
        hi = (hi << 8u) | static_cast<uint64_t>(be[i]);
        lo = (lo << 8u) | static_cast<uint64_t>(be[8u + i]);
    }
    std::memcpy(&out.upper, &hi, sizeof(int64_t));
    out.lower = lo;
    return true;
}

bool DecodeBigEndianSigned64(const uint8_t *bytes, size_t len, int64_t &out) {
    hugeint_t h;
    if (!DecodeBigEndianSigned128(bytes, len, h)) { return false; }
    return Hugeint::TryCast<int64_t>(h, out);
}

struct DecodedParquetDict {
    bool initialized;
    uint32_t count;
    std::vector<int64_t> i64_vals;
    std::vector<uint64_t> u64_vals;
    std::vector<hugeint_t> i128_vals;
    std::vector<float> f32_vals;
    std::vector<double> f64_vals;
    std::vector<uint32_t> str_offsets;
    std::vector<uint8_t> str_bytes;
    DecodedParquetDict() : initialized(false), count(0u) {}
};

bool CheckPlainLen(size_t need, size_t len, bool exact) { return need <= len && (!exact || need == len); }

bool DecodeParquetPlainDense(const uint8_t *ptr, size_t len, uint32_t count,
                             const ParquetColumnInfo &ci, const LogicalType &col_type,
                             bool exact_end, DecodedParquetDict &out, std::string &fail_reason) {
    out = DecodedParquetDict();
    out.count = count;
    if (count == 0u) { out.initialized = true; return true; }
    if (!ptr) { return FailReason(fail_reason, "null Parquet PLAIN buffer"); }

    const PhysicalType dst_pt = col_type.InternalType();
    const ParquetPhysicalType pq_pt = ci.physical_type;

    if (dst_pt == PhysicalType::VARCHAR) {
        out.str_offsets.reserve(static_cast<size_t>(count) + 1u);
        out.str_offsets.push_back(0u);
        if (pq_pt == ParquetPhysicalType::BYTE_ARRAY) {
            size_t pos = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                if (pos + 4u > len) { return FailReason(fail_reason, "truncated PLAIN BYTE_ARRAY len"); }
                const uint32_t slen = LoadLE32(ptr + pos); pos += 4u;
                if (slen > len - pos) { return FailReason(fail_reason, "truncated PLAIN BYTE_ARRAY"); }
                if (slen > 0u) {
                    if (out.str_bytes.size() + slen > 0xFFFFFFFFULL) {
                        return FailReason(fail_reason, "Parquet string block > 4 GiB");
                    }
                    out.str_bytes.insert(out.str_bytes.end(), ptr + pos, ptr + pos + slen);
                    pos += slen;
                }
                out.str_offsets.push_back(static_cast<uint32_t>(out.str_bytes.size()));
            }
            if (exact_end && pos != len) { return FailReason(fail_reason, "PLAIN BYTE_ARRAY trailing bytes"); }
            out.initialized = true;
            return true;
        }
        if (pq_pt == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY && ci.type_length > 0) {
            const size_t tlen = static_cast<size_t>(ci.type_length);
            const size_t need = static_cast<size_t>(count) * tlen;
            if (!CheckPlainLen(need, len, exact_end)) { return FailReason(fail_reason, "PLAIN FLBA mismatch"); }
            out.str_bytes.assign(ptr, ptr + need);
            for (uint32_t i = 0u; i < count; ++i) { out.str_offsets.push_back(static_cast<uint32_t>((i + 1u) * tlen)); }
            out.initialized = true;
            return true;
        }
        return FailReason(fail_reason, "unsupported Parquet physical type for VARCHAR/BLOB");
    }

    if (dst_pt == PhysicalType::BOOL) {
        if (pq_pt != ParquetPhysicalType::BOOLEAN || !CheckPlainLen((static_cast<size_t>(count) + 7u) / 8u, len, exact_end)) {
            return FailReason(fail_reason, "Parquet PLAIN BOOLEAN mismatch");
        }
        out.i64_vals.resize(count);
        for (uint32_t i = 0u; i < count; ++i) { out.i64_vals[i] = static_cast<int64_t>((ptr[i >> 3u] >> (i & 7u)) & 1u); }
        out.initialized = true;
        return true;
    }

    if (dst_pt == PhysicalType::FLOAT) {
        const size_t need = static_cast<size_t>(count) * 4u;
        if (pq_pt != ParquetPhysicalType::FLOAT || !CheckPlainLen(need, len, exact_end)) {
            return FailReason(fail_reason, "Parquet PLAIN FLOAT mismatch");
        }
        out.f32_vals.resize(count);
        std::memcpy(out.f32_vals.data(), ptr, need);
        out.initialized = true;
        return true;
    }

    if (dst_pt == PhysicalType::DOUBLE) {
        if (pq_pt == ParquetPhysicalType::DOUBLE && CheckPlainLen(static_cast<size_t>(count) * 8u, len, exact_end)) {
            out.f64_vals.resize(count);
            std::memcpy(out.f64_vals.data(), ptr, static_cast<size_t>(count) * 8u);
            out.initialized = true;
            return true;
        }
        if (pq_pt == ParquetPhysicalType::FLOAT && CheckPlainLen(static_cast<size_t>(count) * 4u, len, exact_end)) {
            out.f64_vals.resize(count);
            for (uint32_t i = 0u; i < count; ++i) {
                float f = 0.0f; std::memcpy(&f, ptr + static_cast<size_t>(i) * 4u, 4u);
                out.f64_vals[i] = static_cast<double>(f);
            }
            out.initialized = true;
            return true;
        }
        return FailReason(fail_reason, "Parquet PLAIN DOUBLE mismatch");
    }

    if (dst_pt == PhysicalType::UINT8 || dst_pt == PhysicalType::UINT16 ||
        dst_pt == PhysicalType::UINT32 || dst_pt == PhysicalType::UINT64) {
        out.u64_vals.resize(count);
        if (pq_pt == ParquetPhysicalType::INT32 && CheckPlainLen(static_cast<size_t>(count) * 4u, len, exact_end)) {
            for (uint32_t i = 0u; i < count; ++i) { out.u64_vals[i] = LoadLE32(ptr + static_cast<size_t>(i) * 4u); }
            out.initialized = true;
            return true;
        }
        if (pq_pt == ParquetPhysicalType::INT64 && CheckPlainLen(static_cast<size_t>(count) * 8u, len, exact_end)) {
            std::memcpy(out.u64_vals.data(), ptr, static_cast<size_t>(count) * 8u);
            out.initialized = true;
            return true;
        }
        return FailReason(fail_reason, "Parquet PLAIN unsigned integer mismatch");
    }

    // Signed integer, DATE, TIME, TIMESTAMP*, DECIMAL(1..38), HUGEINT
    const bool is_i128 = (dst_pt == PhysicalType::INT128);
    if (is_i128) { out.i128_vals.resize(count); } else { out.i64_vals.resize(count); }

    if (pq_pt == ParquetPhysicalType::INT32 && CheckPlainLen(static_cast<size_t>(count) * 4u, len, exact_end)) {
        for (uint32_t i = 0u; i < count; ++i) {
            int32_t v = 0; std::memcpy(&v, ptr + static_cast<size_t>(i) * 4u, 4u);
            if (is_i128) { out.i128_vals[i] = hugeint_t(v); } else { out.i64_vals[i] = static_cast<int64_t>(v); }
        }
        out.initialized = true;
        return true;
    }
    if (pq_pt == ParquetPhysicalType::INT64 && CheckPlainLen(static_cast<size_t>(count) * 8u, len, exact_end)) {
        for (uint32_t i = 0u; i < count; ++i) {
            int64_t v = 0; std::memcpy(&v, ptr + static_cast<size_t>(i) * 8u, 8u);
            if (is_i128) { out.i128_vals[i] = hugeint_t(v); } else { out.i64_vals[i] = v; }
        }
        out.initialized = true;
        return true;
    }
    if ((pq_pt == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY || pq_pt == ParquetPhysicalType::BYTE_ARRAY) &&
        (ci.is_decimal || col_type.id() == LogicalTypeId::DECIMAL)) {
        size_t pos = 0u;
        const bool flba = (pq_pt == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY);
        if (flba && (ci.type_length <= 0 || !CheckPlainLen(static_cast<size_t>(count) * static_cast<size_t>(ci.type_length), len, exact_end))) {
            return FailReason(fail_reason, "PLAIN FLBA decimal size mismatch");
        }
        for (uint32_t i = 0u; i < count; ++i) {
            size_t slen = 0u;
            if (flba) {
                slen = static_cast<size_t>(ci.type_length);
            } else {
                if (pos + 4u > len) { return FailReason(fail_reason, "truncated BYTE_ARRAY decimal len"); }
                slen = static_cast<size_t>(LoadLE32(ptr + pos)); pos += 4u;
                if (slen > len - pos) { return FailReason(fail_reason, "truncated BYTE_ARRAY decimal"); }
            }
            const bool ok = is_i128 ? DecodeBigEndianSigned128(ptr + pos, slen, out.i128_vals[i])
                                    : DecodeBigEndianSigned64(ptr + pos, slen, out.i64_vals[i]);
            if (!ok) { return FailReason(fail_reason, "Parquet decimal overflows target integer width"); }
            pos += slen;
        }
        if (!flba && exact_end && pos != len) { return FailReason(fail_reason, "BYTE_ARRAY decimal trailing bytes"); }
        out.initialized = true;
        return true;
    }
    return FailReason(fail_reason, "unsupported Parquet physical type for column");
}

template <typename T>
bool AppendTypedScalarDense(const std::vector<uint8_t> &page_valid, const std::vector<T> &src,
                            const uint32_t *dict_indices, std::vector<T> &dst, const T &zero,
                            std::string &fail_reason) {
    uint32_t d = 0u;
    for (size_t i = 0; i < page_valid.size(); ++i) {
        if (page_valid[i] == 0u) {
            dst.push_back(zero);
        } else {
            const uint32_t idx = dict_indices ? dict_indices[d++] : d++;
            if (idx >= src.size()) { return FailReason(fail_reason, "Parquet dict/dense index OOB"); }
            dst.push_back(src[idx]);
        }
    }
    return true;
}

bool AppendDenseToDecodedBlock(const std::vector<uint8_t> &page_valid,
                               const DecodedParquetDict &dense, const uint32_t *dict_indices,
                               DecodedColumnBlock &dst, std::string &fail_reason) {
    dst.AppendValidityFlags(page_valid);
    bool ok = false;
    switch (dst.type.InternalType()) {
    case PhysicalType::BOOL: case PhysicalType::INT8: case PhysicalType::INT16:
    case PhysicalType::INT32: case PhysicalType::INT64:
        ok = AppendTypedScalarDense<int64_t>(page_valid, dense.i64_vals, dict_indices, dst.i64_vals, 0, fail_reason); break;
    case PhysicalType::UINT8: case PhysicalType::UINT16:
    case PhysicalType::UINT32: case PhysicalType::UINT64:
        ok = AppendTypedScalarDense<uint64_t>(page_valid, dense.u64_vals, dict_indices, dst.u64_vals, 0ULL, fail_reason); break;
    case PhysicalType::INT128:
        ok = AppendTypedScalarDense<hugeint_t>(page_valid, dense.i128_vals, dict_indices, dst.i128_vals, hugeint_t(0), fail_reason); break;
    case PhysicalType::FLOAT:
        ok = AppendTypedScalarDense<float>(page_valid, dense.f32_vals, dict_indices, dst.f32_vals, 0.0f, fail_reason); break;
    case PhysicalType::DOUBLE:
        ok = AppendTypedScalarDense<double>(page_valid, dense.f64_vals, dict_indices, dst.f64_vals, 0.0, fail_reason); break;
    case PhysicalType::VARCHAR: {
        uint32_t d = 0u;
        for (size_t i = 0; i < page_valid.size(); ++i) {
            if (page_valid[i] != 0u) {
                const uint32_t si = dict_indices ? dict_indices[d++] : d++;
                if (static_cast<size_t>(si) + 1u >= dense.str_offsets.size()) {
                    return FailReason(fail_reason, "Parquet VARCHAR dict/dense index OOB");
                }
                const uint32_t s = dense.str_offsets[si], e = dense.str_offsets[si + 1u];
                if (e > s) {
                    if (dst.str_bytes.size() + (e - s) > 0xFFFFFFFFULL) {
                        return FailReason(fail_reason, "Parquet string column > 4 GiB");
                    }
                    dst.str_bytes.insert(dst.str_bytes.end(), dense.str_bytes.begin() + s,
                                         dense.str_bytes.begin() + e);
                }
            }
            dst.str_offsets.push_back(static_cast<uint32_t>(dst.str_bytes.size()));
        }
        ok = true;
        break;
    }
    default: return FailReason(fail_reason, "unsupported physical type in Parquet append");
    }
    if (ok) { dst.row_count += static_cast<uint32_t>(page_valid.size()); }
    return ok;
}

bool DecodeParquetPagePayload(const StorageChunkView &chunk, const uint8_t *val_ptr, size_t val_len,
                              const std::vector<uint8_t> &page_valid, uint32_t non_null,
                              const ParquetColumnInfo &ci, const LogicalType &col_type,
                              const DecodedParquetDict *dict, bool strict_end,
                              DecodedColumnBlock &dst, std::string &fail_reason) {
    if (non_null == 0u) { dst.AppendNullRows(chunk.row_count); return true; }

    if (chunk.encoding == StorageEncodingTag::CONSTANT) {
        DecodedParquetDict dense;
        dense.count = 1u;
        const PhysicalType pt = col_type.InternalType();
        if (pt == PhysicalType::VARCHAR) {
            dense.str_offsets.push_back(0u);
            if (chunk.bytes_ptr != nullptr && chunk.bytes_len > 0u) {
                dense.str_bytes.assign(chunk.bytes_ptr, chunk.bytes_ptr + chunk.bytes_len);
            }
            dense.str_offsets.push_back(static_cast<uint32_t>(dense.str_bytes.size()));
        } else if (pt == PhysicalType::FLOAT) {
            const uint32_t bits = static_cast<uint32_t>(chunk.const_i64);
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            dense.f32_vals.assign(1u, f);
        } else if (pt == PhysicalType::DOUBLE) {
            double d = 0.0;
            std::memcpy(&d, &chunk.const_i64, sizeof(double));
            dense.f64_vals.assign(1u, d);
        } else if (pt == PhysicalType::UINT8 || pt == PhysicalType::UINT16 ||
                   pt == PhysicalType::UINT32 || pt == PhysicalType::UINT64) {
            dense.u64_vals.assign(1u, static_cast<uint64_t>(chunk.const_i64));
        } else if (pt == PhysicalType::INT128) {
            dense.i128_vals.assign(1u, hugeint_t(chunk.const_i64));
        } else {
            dense.i64_vals.assign(1u, chunk.const_i64);
        }
        dense.initialized = true;
        std::vector<uint32_t> zeros(non_null, 0u);
        return AppendDenseToDecodedBlock(page_valid, dense, zeros.data(), dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::PARQUET_BYTE_STREAM_SPLIT) {
        uint32_t width = ci.value_width_bytes;
        if (ci.physical_type == ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY && ci.type_length > 0) {
            width = static_cast<uint32_t>(ci.type_length);
        } else if (width == 0u) {
            width = chunk.value_width_bytes;
        }
        std::vector<uint8_t> interleaved;
        std::string bss_err;
        if (!DecodeParquetByteStreamSplit(val_ptr, val_len, non_null, width, interleaved,
                                          &bss_err)) {
            return FailReason(fail_reason,
                              bss_err.empty() ? "BYTE_STREAM_SPLIT decode failed" : bss_err);
        }
        DecodedParquetDict dense;
        return DecodeParquetPlainDense(interleaved.data(), interleaved.size(), non_null, ci,
                                       col_type, strict_end, dense, fail_reason) &&
               AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::UNCOMPRESSED_FIXED ||
        chunk.encoding == StorageEncodingTag::UNCOMPRESSED_VARCHAR_FORWARD) {
        DecodedParquetDict dense;
        return DecodeParquetPlainDense(val_ptr, val_len, non_null, ci, col_type, strict_end, dense,
                                       fail_reason) &&
               AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::PARQUET_RLE_DICT) {
        if (!dict || !dict->initialized) { return FailReason(fail_reason, "missing Parquet dict page"); }
        if (!val_ptr || val_len < 1u) { return FailReason(fail_reason, "missing RLE_DICT bit_width"); }
        std::vector<uint32_t> indices;
        size_t consumed = 0u;
        std::string err;
        if (!DecodeRleBitPackedStreamLocal(val_ptr + 1u, val_len - 1u, val_ptr[0], non_null,
                                           indices, &consumed, &err)) {
            return FailReason(fail_reason, err);
        }
        if (strict_end && consumed != val_len - 1u) { return FailReason(fail_reason, "RLE_DICT trailing bytes"); }
        for (uint32_t i = 0u; i < non_null; ++i) {
            if (indices[i] >= dict->count) { return FailReason(fail_reason, "RLE_DICT index OOB"); }
        }
        return AppendDenseToDecodedBlock(page_valid, *dict, indices.data(), dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::PARQUET_DELTA_BP) {
        const bool wrap_i32 = (ci.physical_type == ParquetPhysicalType::INT32);
        std::vector<int64_t> dvals;
        std::string err;
        if (!DecodeDeltaBinaryPackedLocal(val_ptr, val_len, non_null, wrap_i32, dvals, &err)) {
            return FailReason(fail_reason, err);
        }
        DecodedParquetDict dense;
        dense.count = non_null;
        const PhysicalType pt = col_type.InternalType();
        if (pt == PhysicalType::UINT8 || pt == PhysicalType::UINT16 ||
            pt == PhysicalType::UINT32 || pt == PhysicalType::UINT64) {
            dense.u64_vals.resize(non_null);
            for (uint32_t i = 0u; i < non_null; ++i) {
                dense.u64_vals[i] = wrap_i32 ? static_cast<uint64_t>(static_cast<uint32_t>(dvals[i]))
                                             : static_cast<uint64_t>(dvals[i]);
            }
        } else if (pt == PhysicalType::INT128) {
            dense.i128_vals.resize(non_null);
            for (uint32_t i = 0u; i < non_null; ++i) { dense.i128_vals[i] = hugeint_t(dvals[i]); }
        } else {
            dense.i64_vals.swap(dvals);
        }
        return AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }

    if (chunk.encoding == StorageEncodingTag::RLE) {
        if (col_type.InternalType() != PhysicalType::BOOL || !val_ptr || val_len < 4u) {
            return FailReason(fail_reason, "invalid Parquet RLE boolean payload");
        }
        const uint32_t rle_len = LoadLE32(val_ptr);
        if (static_cast<size_t>(rle_len) > val_len - 4u) { return FailReason(fail_reason, "RLE boolean OOB"); }
        std::vector<uint32_t> bvals;
        std::string err;
        if (!DecodeRleBitPackedStreamLocal(val_ptr + 4u, rle_len, 1u, non_null, bvals, nullptr, &err)) {
            return FailReason(fail_reason, err);
        }
        DecodedParquetDict dense;
        dense.count = non_null;
        dense.i64_vals.resize(non_null);
        for (uint32_t i = 0u; i < non_null; ++i) { dense.i64_vals[i] = (bvals[i] != 0u) ? 1 : 0; }
        return AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }
    if (chunk.encoding == StorageEncodingTag::PARQUET_DELTA_LEN_BA) {
        std::vector<int64_t> lens;
        size_t consumed = 0u;
        std::string err;
        if (!DecodeDeltaBinaryPackedLocal(val_ptr, val_len, non_null, true, lens, &err, &consumed)) {
            return FailReason(fail_reason, err);
        }
        DecodedParquetDict dense;
        dense.count = non_null;
        dense.str_offsets.resize(static_cast<size_t>(non_null) + 1u, 0u);
        uint64_t total_str_bytes = 0ULL;
        for (uint32_t i = 0u; i < non_null; ++i) {
            if (lens[i] < 0 || static_cast<uint64_t>(lens[i]) > val_len - consumed - total_str_bytes) {
                return FailReason(fail_reason, "DELTA_LENGTH_BYTE_ARRAY string OOB");
            }
            total_str_bytes += static_cast<uint64_t>(lens[i]);
            dense.str_offsets[static_cast<size_t>(i) + 1u] = static_cast<uint32_t>(total_str_bytes);
        }
        if (total_str_bytes > 0ULL) {
            dense.str_bytes.assign(val_ptr + consumed, val_ptr + consumed + total_str_bytes);
        }
        return AppendDenseToDecodedBlock(page_valid, dense, nullptr, dst, fail_reason);
    }
    return FailReason(fail_reason, "unsupported Parquet StorageEncodingTag");
}

bool CheckV1AllValidDefPrefix(const uint8_t *ptr, size_t len, uint8_t bw, uint8_t max_def,
                              uint32_t rows, uint32_t &def_len_out) {
    def_len_out = 0u;
    if (!ptr || len < 4u) { return false; }
    const uint32_t dlen = LoadLE32(ptr);
    if (static_cast<size_t>(dlen) > len - 4u) { return false; }
    std::vector<uint32_t> lvls;
    size_t consumed = 0u;
    if (!DecodeRleBitPackedStreamLocal(ptr + 4u, dlen, bw, rows, lvls, &consumed, nullptr) ||
        consumed != dlen || lvls.size() != rows) {
        return false;
    }
    for (uint32_t i = 0u; i < rows; ++i) { if (lvls[i] != static_cast<uint32_t>(max_def)) return false; }
    def_len_out = dlen;
    return true;
}

bool ExpectedFixedPlainBytes(const ParquetColumnInfo &ci, uint32_t non_null, size_t &out) {
    switch (ci.physical_type) {
    case ParquetPhysicalType::BOOLEAN: out = (static_cast<size_t>(non_null) + 7u) / 8u; return true;
    case ParquetPhysicalType::INT32: case ParquetPhysicalType::FLOAT: out = static_cast<size_t>(non_null) * 4u; return true;
    case ParquetPhysicalType::INT64: case ParquetPhysicalType::DOUBLE: out = static_cast<size_t>(non_null) * 8u; return true;
    case ParquetPhysicalType::FIXED_LEN_BYTE_ARRAY:
        if (ci.type_length <= 0) { return false; }
        out = static_cast<size_t>(non_null) * static_cast<size_t>(ci.type_length);
        return true;
    default: return false;
    }
}

bool DecodeParquetChunkIntoBlock(const StorageChunkView &chunk, const uint8_t *page_ptr,
                                 size_t page_len, const ParquetColumnInfo &ci,
                                 const LogicalType &col_type, const DecodedParquetDict *dict,
                                 DecodedColumnBlock &dst, std::string &fail_reason) {
    if (chunk.row_count == 0u) { return true; }
    if (chunk.validity.encoding == StorageValidityEncoding::ALL_NULL) {
        dst.AppendNullRows(chunk.row_count);
        return true;
    }

    std::vector<uint8_t> page_valid;
    const uint8_t *val_ptr = page_ptr;
    size_t val_len = page_len;
    bool maybe_v1_prefix = false;

    if (chunk.validity.encoding == StorageValidityEncoding::ALL_VALID) {
        page_valid.assign(chunk.row_count, 1u);
        maybe_v1_prefix = (chunk.outer_codec != TENZZA_CODEC_NONE && chunk.validity.max_def_level > 0u);
    } else if (chunk.validity.encoding == StorageValidityEncoding::BITMASK_LSB) {
        const size_t nw = (static_cast<size_t>(chunk.row_count) + 63u) / 64u;
        if (!chunk.validity.bitmask_words || static_cast<size_t>(chunk.validity.bitmask_bytes) < nw * 8u) {
            return FailReason(fail_reason, "truncated BITMASK_LSB buffer");
        }
        page_valid.resize(chunk.row_count);
        for (uint32_t i = 0u; i < chunk.row_count; ++i) {
            page_valid[i] = static_cast<uint8_t>((chunk.validity.bitmask_words[i >> 6u] >> (i & 63u)) & 1ULL);
        }
    } else if (chunk.validity.encoding == StorageValidityEncoding::PARQUET_DEF_LEVELS_RLE) {
        std::string err;
        if (chunk.validity.def_levels_ptr != nullptr) {
            if (!DecodeParquetDefLevelsRle(chunk.validity.def_levels_ptr, chunk.validity.def_levels_bytes,
                                           chunk.validity.bit_width, chunk.validity.max_def_level,
                                           chunk.row_count, page_valid, &err)) {
                return FailReason(fail_reason, err);
            }
        } else {
            if (!page_ptr || page_len < 4u) { return FailReason(fail_reason, "truncated V1 def_levels"); }
            const uint32_t dlen = LoadLE32(page_ptr);
            if (static_cast<size_t>(dlen) > page_len - 4u) { return FailReason(fail_reason, "V1 def_levels OOB"); }
            if (!DecodeParquetDefLevelsRle(page_ptr + 4u, dlen, chunk.validity.bit_width,
                                           chunk.validity.max_def_level, chunk.row_count, page_valid, &err)) {
                return FailReason(fail_reason, err);
            }
            val_ptr = page_ptr + 4u + dlen;
            val_len = page_len - 4u - dlen;
        }
    } else {
        return FailReason(fail_reason, "unsupported StorageValidityEncoding");
    }

    uint32_t non_null = 0u;
    for (uint32_t i = 0u; i < chunk.row_count; ++i) { non_null += (page_valid[i] != 0u) ? 1u : 0u; }

    auto run_payload = [&](const uint8_t *p, size_t l, bool strict, DecodedColumnBlock &tgt, std::string &err) {
        return DecodeParquetPagePayload(chunk, p, l, page_valid, non_null, ci, col_type, dict, strict, tgt, err);
    };

    if (maybe_v1_prefix) {
        size_t exact_plain = 0u;
        if (chunk.encoding == StorageEncodingTag::UNCOMPRESSED_FIXED &&
            ExpectedFixedPlainBytes(ci, non_null, exact_plain)) {
            if (page_len == exact_plain) { return run_payload(page_ptr, page_len, false, dst, fail_reason); }
            uint32_t dlen = 0u;
            if (CheckV1AllValidDefPrefix(page_ptr, page_len, chunk.validity.bit_width,
                                         chunk.validity.max_def_level, chunk.row_count, dlen)) {
                return run_payload(page_ptr + 4u + dlen, page_len - 4u - dlen, false, dst, fail_reason);
            }
            return FailReason(fail_reason, "compressed Parquet fixed page def-level framing mismatch");
        }
        uint32_t dlen = 0u;
        if (CheckV1AllValidDefPrefix(page_ptr, page_len, chunk.validity.bit_width,
                                     chunk.validity.max_def_level, chunk.row_count, dlen)) {
            DecodedColumnBlock trial; trial.Reserve(col_type, chunk.row_count);
            std::string tmp_err;
            if (run_payload(page_ptr + 4u + dlen, page_len - 4u - dlen, true, trial, tmp_err)) {
                return run_payload(page_ptr + 4u + dlen, page_len - 4u - dlen, true, dst, fail_reason);
            }
            trial.Reserve(col_type, chunk.row_count);
            if (run_payload(page_ptr, page_len, true, trial, tmp_err)) {
                return run_payload(page_ptr, page_len, true, dst, fail_reason);
            }
            return run_payload(page_ptr + 4u + dlen, page_len - 4u - dlen, false, dst, fail_reason);
        }
    }
    return run_payload(val_ptr, val_len, false, dst, fail_reason);
}

// ============================================================================
// Vortex Conversion & Batched GPU Decompression via gpu_codec.hip
// ============================================================================

bool ConvertVortexColumnToBlock(VortexDecodedColumn &vx, const LogicalType &col_type,
                                DecodedColumnBlock &out, std::string &fail_reason) {
    out = DecodedColumnBlock();
    out.type = col_type;
    out.row_count = static_cast<uint32_t>(vx.row_count);
    out.all_valid = vx.validity.empty();
    if (!out.all_valid) { out.valid.swap(vx.validity); }

    if (col_type.id() == LogicalTypeId::SQLNULL || vx.kind == VortexTypeKind::NULL_TYPE) {
        out.all_valid = false;
        out.valid.assign(out.row_count, 0u);
        return true;
    }
    if (vx.kind == VortexTypeKind::BOOL) {
        out.i64_vals.resize(out.row_count);
        for (uint32_t i = 0u; i < out.row_count; ++i) { out.i64_vals[i] = (vx.bool_values[i] != 0u) ? 1 : 0; }
        return true;
    }
    if (vx.kind == VortexTypeKind::UTF8 || vx.kind == VortexTypeKind::BINARY) {
        out.str_offsets.swap(vx.str_offsets);
        out.str_bytes.swap(vx.str_bytes);
        return true;
    }
    if (vx.kind == VortexTypeKind::PRIMITIVE) {
        if (VortexPTypeIsUnsignedInt(vx.ptype)) { out.u64_vals.swap(vx.u64_values); return true; }
        if (VortexPTypeIsSignedInt(vx.ptype))   { out.i64_vals.swap(vx.i64_values); return true; }
        if (vx.ptype == VortexPType::F32)       { out.f32_vals.swap(vx.f32_values); return true; }
        if (vx.ptype == VortexPType::F64)       { out.f64_vals.swap(vx.f64_values); return true; }
    }
    return FailReason(fail_reason, "unsupported Vortex column type conversion");
}

uint32_t CodecKindToCapBit(TenzzaBlockCodecKind codec) {
    switch (codec) {
    case TENZZA_CODEC_SNAPPY:  return static_cast<uint32_t>(TENZZA_CODEC_CAP_SNAPPY);
    case TENZZA_CODEC_LZ4_RAW: return static_cast<uint32_t>(TENZZA_CODEC_CAP_LZ4_RAW);
    case TENZZA_CODEC_ZSTD:    return static_cast<uint32_t>(TENZZA_CODEC_CAP_ZSTD);
    case TENZZA_CODEC_GZIP:    return static_cast<uint32_t>(TENZZA_CODEC_CAP_GZIP);
    default:                 return static_cast<uint32_t>(TENZZA_CODEC_CAP_NONE);
    }
}

struct GpuDecompressBatch {
    std::vector<TenzzaCodecPageDesc> descs;
    std::vector<uint8_t> src_buf;
    std::vector<uint8_t> dst_buf;
    std::vector<uint32_t> actual_bytes;
    std::vector<int32_t> page_status;

    bool AddPage(TenzzaBlockCodecKind codec, const uint8_t *comp_ptr, uint64_t comp_bytes,
                 uint64_t uncomp_bytes, size_t &batch_idx_out, std::string &fail_reason) {
        const uint64_t max32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
        if (comp_bytes > max32 || uncomp_bytes > max32) { return FailReason(fail_reason, "page > 4 GiB"); }
        if (comp_bytes > 0ULL && comp_ptr == nullptr) { return FailReason(fail_reason, "null page ptr"); }
        TenzzaCodecPageDesc desc;
        desc.src_offset = static_cast<uint64_t>(src_buf.size());
        desc.dst_offset = static_cast<uint64_t>(dst_buf.size());
        desc.compressed_bytes = static_cast<uint32_t>(comp_bytes);
        desc.expected_uncompressed_bytes = static_cast<uint32_t>(uncomp_bytes);
        desc.codec = static_cast<int32_t>(codec);
        desc.flags = 0u;
        if (comp_bytes > 0ULL) { src_buf.insert(src_buf.end(), comp_ptr, comp_ptr + static_cast<size_t>(comp_bytes)); }
        dst_buf.resize(dst_buf.size() + static_cast<size_t>(uncomp_bytes));
        batch_idx_out = descs.size();
        descs.push_back(desc);
        return true;
    }

    bool ExecuteOnGpu(DirectStorageScanTelemetry &telemetry, std::string &fail_reason) {
        if (descs.empty()) { return true; }
        const PrimitivesApiTable &api = GetPrimitivesApi();
        if (!api.HasGpuCodecApi()) { return FailReason(fail_reason, "GPU codec API unavailable in libtenzza_engine.so"); }
        const uint32_t caps = api.gpu_codec_probe();
        if (caps == static_cast<uint32_t>(TENZZA_CODEC_CAP_NONE)) {
            return FailReason(fail_reason, "no active GPU device reported by tenzza_codec_probe");
        }
        for (size_t i = 0; i < descs.size(); ++i) {
            const TenzzaBlockCodecKind ck = static_cast<TenzzaBlockCodecKind>(descs[i].codec);
            if (ck != TENZZA_CODEC_NONE && (caps & CodecKindToCapBit(ck)) == 0u) {
                return FailReason(fail_reason, "outer block codec unsupported by active GPU codec backend");
            }
        }
        const uint32_t num_pages = static_cast<uint32_t>(descs.size());
        actual_bytes.assign(num_pages, 0u);
        page_status.assign(num_pages, 0);
        const int32_t rc = api.gpu_decompress_batch(
            descs.data(), num_pages, src_buf.empty() ? nullptr : src_buf.data(), src_buf.size(),
            dst_buf.empty() ? nullptr : dst_buf.data(), dst_buf.size(), TENZZA_CODEC_FLAG_HOST_IO,
            nullptr, actual_bytes.data(), page_status.data());
        if (rc != TENZZA_CODEC_OK) { return FailReason(fail_reason, "tenzza_codec_decompress_batch failed: " + std::to_string(rc)); }
        for (uint32_t i = 0u; i < num_pages; ++i) {
            if (page_status[i] != TENZZA_CODEC_OK || actual_bytes[i] != descs[i].expected_uncompressed_bytes) {
                return FailReason(fail_reason, "GPU decompression page failure at index " + std::to_string(i));
            }
        }
        telemetry.gpu_decompressed_pages += static_cast<uint64_t>(num_pages);
        telemetry.used_gpu_codec = true;
        return true;
    }

    const uint8_t *PageData(size_t bi) const { return dst_buf.data() + static_cast<size_t>(descs[bi].dst_offset); }
    size_t PageLength(size_t bi) const { return static_cast<size_t>(actual_bytes[bi]); }
};

// ============================================================================
// Exact Row-Wise TableFilter Evaluation & Projection Helpers
// ============================================================================

template <typename T>
bool EvalOrderedCmp(ExpressionType op, const T &lhs, const T &rhs) {
    switch (op) {
    case ExpressionType::COMPARE_EQUAL: case ExpressionType::COMPARE_NOT_DISTINCT_FROM: return lhs == rhs;
    case ExpressionType::COMPARE_NOTEQUAL: case ExpressionType::COMPARE_DISTINCT_FROM:  return lhs != rhs;
    case ExpressionType::COMPARE_LESSTHAN:             return lhs < rhs;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:    return lhs <= rhs;
    case ExpressionType::COMPARE_GREATERTHAN:          return lhs > rhs;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return lhs >= rhs;
    default: return false;
    }
}

template <typename F>
bool EvalFloatCmp(ExpressionType op, F lhs, F rhs) {
    const bool ln = std::isnan(lhs), rn = std::isnan(rhs);
    return (ln || rn) ? EvalOrderedCmp(op, (ln && rn) ? 0 : (ln ? 1 : -1), 0)
                      : EvalOrderedCmp(op, lhs, rhs);
}

template <typename T>
void FillScalarFilterMask(const DecodedColumnBlock &col, const std::vector<T> &vals,
                          ExpressionType op, const T &rhs, uint8_t null_pass,
                          std::vector<uint8_t> &mask_out) {
    for (uint32_t r = 0u; r < col.row_count; ++r) {
        mask_out[r] = !col.IsValid(r) ? null_pass : (EvalOrderedCmp(op, vals[r], rhs) ? 1u : 0u);
    }
}

template <typename F>
void FillFloatFilterMask(const DecodedColumnBlock &col, const std::vector<F> &vals,
                         ExpressionType op, F rhs, uint8_t null_pass,
                         std::vector<uint8_t> &mask_out) {
    for (uint32_t r = 0u; r < col.row_count; ++r) {
        mask_out[r] = !col.IsValid(r) ? null_pass : (EvalFloatCmp(op, vals[r], rhs) ? 1u : 0u);
    }
}

bool EvalConstantFilterRows(const ConstantFilter &cmp, const DecodedColumnBlock &col,
                            std::vector<uint8_t> &mask_out, std::string &fail_reason) {
    const uint32_t n = col.row_count;
    mask_out.assign(n, 0u);
    const ExpressionType op = cmp.comparison_type;
    if (op != ExpressionType::COMPARE_EQUAL && op != ExpressionType::COMPARE_NOTEQUAL &&
        op != ExpressionType::COMPARE_LESSTHAN && op != ExpressionType::COMPARE_LESSTHANOREQUALTO &&
        op != ExpressionType::COMPARE_GREATERTHAN && op != ExpressionType::COMPARE_GREATERTHANOREQUALTO &&
        op != ExpressionType::COMPARE_DISTINCT_FROM && op != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
        return FailReason(fail_reason, "unsupported ConstantFilter operator");
    }
    if (cmp.constant.IsNull()) {
        if (op == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            for (uint32_t r = 0u; r < n; ++r) { mask_out[r] = col.IsValid(r) ? 0u : 1u; }
        } else if (op == ExpressionType::COMPARE_DISTINCT_FROM) {
            for (uint32_t r = 0u; r < n; ++r) { mask_out[r] = col.IsValid(r) ? 1u : 0u; }
        }
        return true;
    }
    Value cast_v;
    try { cast_v = (cmp.constant.type() == col.type) ? cmp.constant : cmp.constant.DefaultCastAs(col.type); }
    catch (...) { return FailReason(fail_reason, "failed to cast ConstantFilter literal"); }
    if (cast_v.IsNull()) { return true; }

    const uint8_t np = (op == ExpressionType::COMPARE_DISTINCT_FROM) ? 1u : 0u;
    switch (col.type.InternalType()) {
    case PhysicalType::BOOL: case PhysicalType::INT8: case PhysicalType::INT16:
    case PhysicalType::INT32: case PhysicalType::INT64: {
        int64_t rhs = 0;
        if (!ExtractScaledInt64FromValue(cast_v, col.type, rhs)) { return FailReason(fail_reason, "bad signed literal"); }
        FillScalarFilterMask(col, col.i64_vals, op, rhs, np, mask_out);
        return true;
    }
    case PhysicalType::UINT8: case PhysicalType::UINT16:
    case PhysicalType::UINT32: case PhysicalType::UINT64: {
        const uint64_t rhs = (col.type.InternalType() == PhysicalType::UINT8) ? UTinyIntValue::Get(cast_v)
                           : (col.type.InternalType() == PhysicalType::UINT16) ? USmallIntValue::Get(cast_v)
                           : (col.type.InternalType() == PhysicalType::UINT32) ? UIntegerValue::Get(cast_v)
                                                                               : UBigIntValue::Get(cast_v);
        FillScalarFilterMask(col, col.u64_vals, op, rhs, np, mask_out);
        return true;
    }
    case PhysicalType::INT128: FillScalarFilterMask(col, col.i128_vals, op, HugeIntValue::Get(cast_v), np, mask_out); return true;
    case PhysicalType::FLOAT:  FillFloatFilterMask(col, col.f32_vals, op, FloatValue::Get(cast_v), np, mask_out); return true;
    case PhysicalType::DOUBLE: FillFloatFilterMask(col, col.f64_vals, op, DoubleValue::Get(cast_v), np, mask_out); return true;
    case PhysicalType::VARCHAR: {
        const std::string rhs = StringValue::Get(cast_v);
        const uint8_t *rp = reinterpret_cast<const uint8_t *>(rhs.data());
        const size_t rlen = rhs.size();
        for (uint32_t r = 0u; r < n; ++r) {
            if (!col.IsValid(r)) { mask_out[r] = np; continue; }
            const uint32_t s = col.str_offsets[r], e = col.str_offsets[r + 1u];
            const size_t llen = static_cast<size_t>(e - s), mn = (llen < rlen) ? llen : rlen;
            int ord = (mn > 0u) ? std::memcmp(col.str_bytes.data() + s, rp, mn) : 0;
            if (ord == 0) { ord = (llen < rlen) ? -1 : ((llen > rlen) ? 1 : 0); }
            mask_out[r] = EvalOrderedCmp(op, ord, 0) ? 1u : 0u;
        }
        return true;
    }
    default: return FailReason(fail_reason, "unsupported column type in ConstantFilter");
    }
}

bool EvalTableFilterRows(ClientContext &context, const TableFilter &tf,
                         const DecodedColumnBlock &col, std::vector<uint8_t> &mask_out,
                         std::string &fail_reason) {
    const uint32_t n = col.row_count;
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        std::string opt_err;
        if (opt.child_filter && EvalTableFilterRows(context, *opt.child_filter, col, mask_out, opt_err)) {
            return true;
        }
        mask_out.assign(n, 1u);
        return true;
    }
    case TableFilterType::IS_NULL:
        mask_out.resize(n);
        for (uint32_t r = 0u; r < n; ++r) { mask_out[r] = col.IsValid(r) ? 0u : 1u; }
        return true;
    case TableFilterType::IS_NOT_NULL:
        mask_out.resize(n);
        for (uint32_t r = 0u; r < n; ++r) { mask_out[r] = col.IsValid(r) ? 1u : 0u; }
        return true;
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        mask_out.assign(n, 1u);
        std::vector<uint8_t> cm;
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) { continue; }
            if (!EvalTableFilterRows(context, *conj.child_filters[i], col, cm, fail_reason)) { return false; }
            for (uint32_t r = 0u; r < n; ++r) { mask_out[r] = static_cast<uint8_t>(mask_out[r] & cm[r]); }
        }
        return true;
    }
    case TableFilterType::CONJUNCTION_OR: {
        const auto &conj = tf.Cast<ConjunctionOrFilter>();
        if (conj.child_filters.empty()) { mask_out.assign(n, 1u); return true; }
        mask_out.assign(n, 0u);
        std::vector<uint8_t> cm;
        for (idx_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i]) { continue; }
            if (!EvalTableFilterRows(context, *conj.child_filters[i], col, cm, fail_reason)) { return false; }
            for (uint32_t r = 0u; r < n; ++r) { mask_out[r] = static_cast<uint8_t>(mask_out[r] | cm[r]); }
        }
        return true;
    }
    case TableFilterType::CONSTANT_COMPARISON:
        return EvalConstantFilterRows(tf.Cast<ConstantFilter>(), col, mask_out, fail_reason);
    case TableFilterType::IN_FILTER: {
        const auto &inf = tf.Cast<InFilter>();
        mask_out.assign(n, 0u);
        std::vector<uint8_t> em;
        for (idx_t i = 0; i < inf.values.size(); ++i) {
            if (inf.values[i].IsNull()) { continue; }
            ConstantFilter eq(ExpressionType::COMPARE_EQUAL, inf.values[i]);
            if (!EvalConstantFilterRows(eq, col, em, fail_reason)) { return false; }
            for (uint32_t r = 0u; r < n; ++r) { mask_out[r] = static_cast<uint8_t>(mask_out[r] | em[r]); }
        }
        return true;
    }
    case TableFilterType::EXPRESSION_FILTER: {
        const auto &ef = tf.Cast<ExpressionFilter>();
        if (!ef.expr) { mask_out.assign(n, 1u); return true; }
        try {
            mask_out.assign(n, 0u);
            ExpressionExecutor executor(context, *ef.expr);
            vector<LogicalType> stype(1, col.type);
            DataChunk chunk;
            chunk.Initialize(Allocator::Get(context), stype);
            SelectionVector sel(STANDARD_VECTOR_SIZE);
            std::vector<uint32_t> rows(STANDARD_VECTOR_SIZE);
            for (uint32_t base = 0u; base < n; base += STANDARD_VECTOR_SIZE) {
                const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(STANDARD_VECTOR_SIZE), n - base);
                for (uint32_t k = 0u; k < take; ++k) { rows[k] = base + k; }
                chunk.Reset();
                WriteDecodedRowsToVector(col, rows.data(), static_cast<idx_t>(take), chunk.data[0]);
                chunk.SetCardinality(static_cast<idx_t>(take));
                const idx_t matched = executor.SelectExpression(chunk, sel);
                for (idx_t m = 0; m < matched; ++m) { mask_out[base + static_cast<uint32_t>(sel.get_index(m))] = 1u; }
            }
            return true;
        } catch (const std::exception &ex) {
            return FailReason(fail_reason, std::string("ExpressionFilter failed: ") + ex.what());
        }
    }
    default: return FailReason(fail_reason, "unsupported TableFilterType in direct external scan");
    }
}

enum class OutputColKind : uint8_t {
    PHYSICAL_COL = 0,
    EMPTY_COL = 1,
    ROW_ID_COL = 2,
    FILE_INDEX_COL = 3,
    FILE_ROW_NUMBER_COL = 4
};

struct OutputColPlan {
    OutputColKind kind;
    uint32_t phys_col_idx;
    size_t decoded_slot;
    LogicalType type;
    OutputColPlan() : kind(OutputColKind::EMPTY_COL), phys_col_idx(0u), decoded_slot(0u), type(LogicalType::INVALID) {}
};

void EmitSyntheticColToVector(OutputColKind kind, const LogicalType &type, uint64_t block_row_start,
                              uint64_t block_file_idx, uint64_t block_file_row_start,
                              const uint32_t *sel_rows, idx_t count, Vector &vec) {
    auto &validity = FlatVector::Validity(vec);
    validity.SetAllValid(count);
    if (kind == OutputColKind::ROW_ID_COL) {
        auto *dst = FlatVector::GetData<int64_t>(vec);
        for (idx_t i = 0; i < count; ++i) {
            dst[i] = static_cast<int64_t>(block_row_start + static_cast<uint64_t>(sel_rows[i]));
        }
    } else if (kind == OutputColKind::FILE_INDEX_COL) {
        if (type.InternalType() == PhysicalType::UINT64) {
            auto *dst = FlatVector::GetData<uint64_t>(vec);
            for (idx_t i = 0; i < count; ++i) { dst[i] = block_file_idx; }
        } else {
            auto *dst = FlatVector::GetData<int64_t>(vec);
            for (idx_t i = 0; i < count; ++i) { dst[i] = static_cast<int64_t>(block_file_idx); }
        }
    } else if (kind == OutputColKind::FILE_ROW_NUMBER_COL) {
        if (type.InternalType() == PhysicalType::UINT64) {
            auto *dst = FlatVector::GetData<uint64_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                dst[i] = block_file_row_start + static_cast<uint64_t>(sel_rows[i]);
            }
        } else {
            auto *dst = FlatVector::GetData<int64_t>(vec);
            for (idx_t i = 0; i < count; ++i) {
                dst[i] = static_cast<int64_t>(block_file_row_start + static_cast<uint64_t>(sel_rows[i]));
            }
        }
    } else if (type.InternalType() == PhysicalType::BOOL) {
        auto *dst = FlatVector::GetData<bool>(vec);
        for (idx_t i = 0; i < count; ++i) { dst[i] = false; }
    } else {
        validity.SetAllInvalid(count);
    }
}

unique_ptr<CompressedStorageSource> OpenSourceFromSpec(ClientContext &context,
                                                       const DirectStorageScanSpec &spec,
                                                       StorageBackendKind backend,
                                                       std::string &local_path_out,
                                                       std::string &fail_reason) {
    const auto *cap = dynamic_cast<const CapturedDirectStorageBindData *>(spec.bind_data.get());
    unique_ptr<FunctionData> bind_clone;
    vector<Value> params;
    named_parameter_map_t named_params;
    virtual_column_map_t vcols;
    optional_idx total_files;

    if (cap != nullptr) {
        local_path_out = cap->local_path_hint; params = cap->parameters;
        named_params = cap->named_parameters; vcols = cap->virtual_columns; total_files = cap->total_files;
        if (cap->inner_bind_data) {
            try { bind_clone = cap->inner_bind_data->Copy(); }
            catch (const std::exception &ex) { fail_reason = std::string("clone inner bind_data: ") + ex.what(); return nullptr; }
        }
    } else if (backend == StorageBackendKind::PARQUET && spec.bind_data != nullptr) {
        const auto *mf = dynamic_cast<const MultiFileBindData *>(spec.bind_data.get());
        if (!mf) { fail_reason = "parquet DirectStorageScanSpec bind_data invalid"; return nullptr; }
        if (mf->file_list) {
            const vector<OpenFileInfo> files = mf->file_list->GetAllFiles();
            if (files.size() == 1u) { local_path_out = files[0].path; }
        }
        try { bind_clone = spec.bind_data->Copy(); }
        catch (const std::exception &ex) { fail_reason = std::string("clone parquet bind_data: ") + ex.what(); return nullptr; }
    } else {
        fail_reason = "DirectStorageScanSpec missing captured bind_data"; return nullptr;
    }

    vector<ColumnIndex> fcols;
    std::unordered_set<idx_t> seen;
    for (size_t i = 0; i < spec.column_ids.size(); ++i) {
        if (spec.column_ids[i].IsRowIdColumn()) { continue; }
        fcols.push_back(spec.column_ids[i]);
        if (!spec.column_ids[i].IsVirtualColumn()) { seen.insert(spec.column_ids[i].GetPrimaryIndex()); }
    }
    if (spec.table_filters) {
        for (auto it = spec.table_filters->filters.begin(); it != spec.table_filters->filters.end(); ++it) {
            if (seen.insert(it->first).second) { fcols.push_back(ColumnIndex(it->first)); }
        }
    }

    TableFunction fn(NormalizeFactoryFunctionName(backend, spec.function_name), {}, nullptr, nullptr);
    LogicalGet tmp(0, fn, std::move(bind_clone), spec.returned_types, spec.names, vcols);
    tmp.parameters = params;
    tmp.named_parameters = named_params;
    tmp.extra_info.total_files = total_files;
    tmp.SetColumnIds(std::move(fcols));

    unique_ptr<CompressedStorageSource> src = StorageSourceFactory::CreateForLogicalGet(context, tmp, &fail_reason);
    if (!src && fail_reason.empty()) { fail_reason = "StorageSourceFactory::CreateForLogicalGet failed"; }
    return src;
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

bool IsDirectExternalStorageGet(const LogicalGet &get) {
    StorageBackendKind kind = StorageBackendKind::DUCKDB;
    if (!ClassifyExternalFunctionName(get.function.name, kind)) { return false; }
    return get.dynamic_filters == nullptr && get.extra_info.sample_options == nullptr &&
           get.extra_info.file_filters.empty() && get.projected_input.empty();
}

bool CaptureDirectStorageScanSpec(const LogicalGet &get, DirectStorageScanSpec &out,
                                  std::string &fail_reason) {
    out = DirectStorageScanSpec();
    fail_reason.clear();
    StorageBackendKind backend = StorageBackendKind::DUCKDB;
    if (!IsDirectExternalStorageGet(get) || !ClassifyExternalFunctionName(get.function.name, backend)) {
        return FailReason(fail_reason, "LogicalGet is ineligible for direct external storage scan");
    }

    out.function_name = get.function.name;
    out.expected_backend = backend;
    out.column_ids = get.GetColumnIds();
    out.projection_ids = get.projection_ids;
    out.returned_types = get.returned_types;
    out.names = get.names;

    if (!get.types.empty()) {
        out.output_types = get.types;
    } else {
        const size_t n = out.projection_ids.empty() ? out.column_ids.size() : out.projection_ids.size();
        out.output_types.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const idx_t cid_pos = out.projection_ids.empty() ? static_cast<idx_t>(i) : out.projection_ids[i];
            if (cid_pos >= out.column_ids.size()) { return FailReason(fail_reason, "projection_id OOB"); }
            LogicalType lt;
            if (!ResolveLogicalGetOutputType(get, out.column_ids[cid_pos], lt, fail_reason)) { return false; }
            out.output_types.push_back(lt);
        }
    }
    if (!get.table_filters.filters.empty()) { out.table_filters = get.table_filters.Copy(); }

    auto cap = make_uniq<CapturedDirectStorageBindData>();
    cap->backend = backend;
    cap->function_name = get.function.name;
    cap->parameters = get.parameters;
    cap->named_parameters = get.named_parameters;
    cap->virtual_columns = get.virtual_columns;
    cap->total_files = get.extra_info.total_files;

    if (backend == StorageBackendKind::PARQUET) {
        const auto *mf = get.bind_data ? dynamic_cast<const MultiFileBindData *>(get.bind_data.get()) : nullptr;
        if (!mf) { return FailReason(fail_reason, "parquet LogicalGet missing MultiFileBindData"); }
        if (mf->file_list) {
            const vector<OpenFileInfo> files = mf->file_list->GetAllFiles();
            if (files.size() == 1u) { cap->local_path_hint = files[0].path; }
        }
        try { cap->inner_bind_data = get.bind_data->Copy(); }
        catch (const std::exception &ex) {
            return FailReason(fail_reason, std::string("failed to clone parquet bind_data: ") + ex.what());
        }
    } else if (backend == StorageBackendKind::ICEBERG) {
        if (!get.bind_data) { return FailReason(fail_reason, "iceberg LogicalGet missing bind_data"); }
        try { cap->inner_bind_data = get.bind_data->Copy(); }
        catch (const std::exception &ex) {
            return FailReason(fail_reason, std::string("failed to clone iceberg bind_data: ") + ex.what());
        }
    } else if (backend == StorageBackendKind::VORTEX) {
        if (get.parameters.empty() || get.parameters[0].IsNull() ||
            get.parameters[0].type().id() != LogicalTypeId::VARCHAR) {
            return FailReason(fail_reason, "vortex LogicalGet missing non-NULL VARCHAR path");
        }
        cap->local_path_hint = StringValue::Get(get.parameters[0]);
    }
    out.bind_data = std::move(cap);
    return true;
}

bool CanOpenDirectExternalStorage(ClientContext &context, const LogicalGet &get,
                                  StorageBackendKind &backend_out, std::string &fail_reason) {
    fail_reason.clear();
    if (!IsDirectExternalStorageGet(get)) {
        return FailReason(fail_reason, "LogicalGet is ineligible for direct external storage scan");
    }
    unique_ptr<CompressedStorageSource> src;
    if (ToLowerAscii(get.function.name) == "vortex_scan") {
        TableFunction fn("read_vortex", {LogicalType::VARCHAR}, nullptr, nullptr);
        LogicalGet alias(get.table_index, fn, nullptr, get.returned_types, get.names, get.virtual_columns);
        alias.parameters = get.parameters; alias.named_parameters = get.named_parameters;
        alias.extra_info.file_filters = get.extra_info.file_filters; alias.extra_info.total_files = get.extra_info.total_files;
        vector<ColumnIndex> cids = get.GetColumnIds(); alias.SetColumnIds(std::move(cids));
        src = StorageSourceFactory::CreateForLogicalGet(context, alias, &fail_reason);
    } else {
        src = StorageSourceFactory::CreateForLogicalGet(context, get, &fail_reason);
    }
    if (!src) {
        if (fail_reason.empty()) { fail_reason = "StorageSourceFactory::CreateForLogicalGet failed"; }
        return false;
    }
    backend_out = src->BackendKind();
    // Plan-time GPU outer codec capability check (metadata-only, 0 data page reads):
    // ensures unsupported codecs (e.g. ZSTD/GZIP when optional libnvcomp.so is absent)
    // fail closed cleanly at lowering time so auto mode falls back cleanly without errors.
    if ((backend_out == StorageBackendKind::PARQUET || backend_out == StorageBackendKind::ICEBERG) && src->GetBlockCount() > 0u) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        const uint32_t caps = papi.HasGpuCodecApi() ? papi.gpu_codec_probe() : 0u;
        const vector<ColumnIndex> cids = get.GetColumnIds();
        for (size_t i = 0; i < cids.size(); ++i) {
            if (cids[i].IsRowIdColumn() || cids[i].IsVirtualColumn() || cids[i].IsEmptyColumn()) {
                continue;
            }
            const uint32_t phys = static_cast<uint32_t>(cids[i].GetPrimaryIndex());
            if (phys >= src->GetColumnCount()) { continue; }
            for (uint32_t rg = 0u; rg < src->GetBlockCount(); ++rg) {
                TenzzaBlockCodecKind codec = TENZZA_CODEC_NONE;
                if (!src->GetColumnBlockCodec(rg, phys, codec, &fail_reason)) {
                    return false;
                }
                if (codec != TENZZA_CODEC_NONE) {
                    if (!papi.HasGpuCodecApi() || (caps & CodecKindToCapBit(codec)) == 0u) {
                        return FailReason(fail_reason,
                                          "outer block codec unsupported by active GPU codec backend");
                    }
                }
            }
        }
    }
    return true;
}

bool EvalDirectTableFilterOnBlockStats(const TableFilter &tf, const StorageBlockStats &st,
                                       const LogicalType &col_type) {
    return EvalTableFilterOnBlockStats(tf, st, col_type);
}

bool OpenDirectStorageAdapters(ClientContext &context, const DirectStorageScanSpec &spec,
                               OpenedDirectStorageSource &out, std::string &fail_reason) {
    out = OpenedDirectStorageSource();
    fail_reason.clear();

    StorageBackendKind backend = spec.expected_backend;
    if (backend != StorageBackendKind::PARQUET && backend != StorageBackendKind::VORTEX &&
        backend != StorageBackendKind::ICEBERG &&
        !ClassifyExternalFunctionName(spec.function_name, backend)) {
        return FailReason(fail_reason,
                          "DirectStorageScanSpec does not target Parquet, Vortex, or Iceberg");
    }

    const auto *cap = dynamic_cast<const CapturedDirectStorageBindData *>(spec.bind_data.get());

    if (backend == StorageBackendKind::VORTEX) {
        std::string local_hint;
        unique_ptr<CompressedStorageSource> src =
            OpenSourceFromSpec(context, spec, backend, local_hint, fail_reason);
        if (!src) { return false; }
        out.backend = src->BackendKind();
        out.owned_source = std::move(src);
        out.source = out.owned_source.get();
        return true;
    }

    std::vector<idx_t> projected_col_ids;
    std::unordered_set<idx_t> seen_cols;
    for (size_t i = 0u; i < spec.column_ids.size(); ++i) {
        const ColumnIndex &ci = spec.column_ids[i];
        if (ci.IsEmptyColumn() || ci.IsRowIdColumn()) { continue; }
        if (ci.HasChildren()) {
            return FailReason(fail_reason, "nested subfield projected in direct scan");
        }
        const idx_t prim = ci.GetPrimaryIndex();
        if (ci.IsVirtualColumn()) {
            if (prim == MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX ||
                prim == MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER) {
                continue;
            }
            return FailReason(fail_reason, "virtual column projected in direct scan");
        }
        if (cap && cap->virtual_columns.find(prim) != cap->virtual_columns.end()) {
            return FailReason(fail_reason, "virtual column projected in direct scan");
        }
        if (seen_cols.insert(prim).second) { projected_col_ids.push_back(prim); }
    }
    if (spec.table_filters) {
        for (auto it = spec.table_filters->filters.begin();
             it != spec.table_filters->filters.end(); ++it) {
            if (seen_cols.insert(it->first).second) { projected_col_ids.push_back(it->first); }
        }
    }

    if (backend == StorageBackendKind::ICEBERG) {
        const FunctionData *inner_bd = cap ? cap->inner_bind_data.get() : spec.bind_data.get();
        if (!inner_bd) { return FailReason(fail_reason, "iceberg DirectStorageScanSpec missing bind_data"); }
        IcebergResolvedLocalPlan plan;
        if (!TryResolveIcebergLocalParquetFiles(inner_bd, plan, &fail_reason)) { return false; }
        if (plan.has_deletes) {
            return FailReason(
                fail_reason,
                "iceberg snapshot has active position/equality delete files requiring delete-merge scan");
        }
        std::vector<std::string> local_paths;
        local_paths.reserve(plan.data_file_paths.size());
        for (size_t i = 0u; i < plan.data_file_paths.size(); ++i) {
            std::string norm;
            if (!ValidateAndNormalizeLocalPathDirect(plan.data_file_paths[i], norm, fail_reason)) {
                return false;
            }
            local_paths.push_back(norm);
        }
        std::shared_ptr<AsyncIoTransport> io =
            local_paths.empty() ? std::shared_ptr<AsyncIoTransport>()
                                : CreateBestAsyncIoTransport(local_paths[0]);
        std::vector<bool> is_hive(plan.column_names.size(), false);
        std::shared_ptr<ParquetMultiFileAdapter> multi = ParquetMultiFileAdapter::OpenWithSchema(
            local_paths, plan.column_names, plan.column_types, is_hive, false, true,
            projected_col_ids, io, StorageBackendKind::ICEBERG, &fail_reason);
        if (!multi) {
            if (fail_reason.empty()) { fail_reason = "ParquetMultiFileAdapter::OpenWithSchema failed"; }
            return false;
        }
        out.backend = StorageBackendKind::ICEBERG;
        out.parquet_multi = multi;
        out.source = out.parquet_multi.get();
        out.manifest_files_pruned = plan.files_pruned;
        return true;
    }

    if (cap && !CheckParquetNamedParamsDirect(cap->named_parameters, fail_reason)) { return false; }
    const FunctionData *inner_bd = cap ? cap->inner_bind_data.get() : spec.bind_data.get();
    const auto *mf_bind = dynamic_cast<const MultiFileBindData *>(inner_bd);
    if (!mf_bind || !mf_bind->file_list) {
        return FailReason(fail_reason, "parquet DirectStorageScanSpec missing MultiFileBindData");
    }
    const vector<OpenFileInfo> all_files = mf_bind->file_list->GetAllFiles();
    if (all_files.empty()) { return FailReason(fail_reason, "no parquet files provided"); }

    ParquetEligibilityRequest req;
    for (size_t i = 0u; i < all_files.size(); ++i) { req.file_paths.push_back(all_files[i].path); }
    req.hive_partitioning = mf_bind->file_options.hive_partitioning ||
                            !mf_bind->reader_bind.hive_partitioning_indexes.empty();
    req.union_by_name = mf_bind->file_options.union_by_name || !mf_bind->union_readers.empty();
    req.has_filename_column =
        mf_bind->file_options.filename ||
        (mf_bind->reader_bind.filename_idx.IsValid() &&
         mf_bind->reader_bind.filename_idx.GetIndex() < VIRTUAL_COLUMN_START);
    if (mf_bind->initial_reader) {
        const auto *pr = dynamic_cast<const ParquetReader *>(mf_bind->initial_reader.get());
        if (pr) {
            if (pr->parquet_options.encryption_config != nullptr) { req.encrypted = true; }
            if (pr->parquet_options.file_row_number) { req.has_file_row_number_column = true; }
        }
    }

    std::vector<idx_t> cols_to_check = projected_col_ids;
    if (cols_to_check.empty()) {
        for (idx_t c = 0; c < mf_bind->types.size(); ++c) { cols_to_check.push_back(c); }
    }
    const std::string filename_col_low = ToLowerAscii(mf_bind->file_options.filename_column);
    for (size_t i = 0u; i < cols_to_check.size(); ++i) {
        const idx_t cid = cols_to_check[i];
        if (mf_bind->virtual_columns.find(cid) != mf_bind->virtual_columns.end() ||
            cid >= mf_bind->types.size()) {
            return FailReason(fail_reason, "virtual column projected in parquet MultiFileBindData");
        }
        if (cid < mf_bind->names.size()) {
            const std::string low = ToLowerAscii(mf_bind->names[cid]);
            if (low == "file_row_number" ||
                (req.has_filename_column && low == filename_col_low)) {
                return FailReason(fail_reason, "virtual column projected: " + mf_bind->names[cid]);
            }
            req.projected_column_names.push_back(mf_bind->names[cid]);
        }
        if (cid < mf_bind->columns.size() && !mf_bind->columns[cid].identifier.IsNull() &&
            mf_bind->columns[cid].identifier.type().id() == LogicalTypeId::INTEGER) {
            const int32_t fid = mf_bind->columns[cid].identifier.GetValue<int32_t>();
            if (fid == MultiFileReader::ORDINAL_FIELD_ID ||
                fid == MultiFileReader::FILENAME_FIELD_ID) {
                return FailReason(fail_reason, "virtual MultiFileReader field projected");
            }
        }
        req.projected_column_types.push_back(mf_bind->types[cid]);
    }

    if (!ParquetBindEligibilityCheck(req, &fail_reason)) { return false; }

    std::vector<std::string> local_paths;
    local_paths.reserve(all_files.size());
    for (size_t i = 0u; i < all_files.size(); ++i) {
        std::string norm;
        if (!ValidateAndNormalizeLocalPathDirect(all_files[i].path, norm, fail_reason)) {
            return false;
        }
        local_paths.push_back(norm);
    }

    std::shared_ptr<AsyncIoTransport> io = CreateBestAsyncIoTransport(local_paths[0]);
    if (local_paths.size() == 1u && !req.hive_partitioning && !req.union_by_name) {
        std::shared_ptr<ParquetDirectAdapter> ad =
            ParquetDirectAdapter::Open(local_paths[0], io, &fail_reason);
        if (!ad) {
            if (fail_reason.empty()) { fail_reason = "ParquetDirectAdapter::Open failed"; }
            return false;
        }
        for (size_t i = 0u; i < projected_col_ids.size(); ++i) {
            const idx_t cid = projected_col_ids[i];
            if (cid >= static_cast<idx_t>(ad->GetColumnCount()) ||
                !ad->IsColumnEligible(static_cast<uint32_t>(cid), &fail_reason)) {
                if (fail_reason.empty()) { fail_reason = "projected parquet column ineligible"; }
                return false;
            }
        }
        out.backend = StorageBackendKind::PARQUET;
        out.parquet_single = ad;
        out.source = out.parquet_single.get();
        return true;
    }

    std::shared_ptr<ParquetMultiFileAdapter> multi =
        ParquetMultiFileAdapter::OpenFromMultiFileBindData(*mf_bind, local_paths,
                                                           projected_col_ids, io, &fail_reason);
    if (!multi) {
        if (fail_reason.empty()) { fail_reason = "ParquetMultiFileAdapter::OpenFromMultiFileBindData failed"; }
        return false;
    }
    out.backend = StorageBackendKind::PARQUET;
    out.parquet_multi = multi;
    out.source = out.parquet_multi.get();
    return true;
}

bool ScanDirectExternalStorage(ClientContext &context, const DirectStorageScanSpec &spec,
                               ColumnDataCollection &out_collection,
                               DirectStorageScanTelemetry &telemetry_out, std::string &fail_reason) {
    telemetry_out = DirectStorageScanTelemetry();
    fail_reason.clear();

    OpenedDirectStorageSource opened;
    if (!OpenDirectStorageAdapters(context, spec, opened, fail_reason) || !opened.source) {
        if (fail_reason.empty()) { fail_reason = "OpenDirectStorageAdapters failed"; }
        return false;
    }
    CompressedStorageSource *source = opened.source;

    const StorageBackendKind actual_backend = source->BackendKind();
    const IoTransportKind actual_transport = source->TransportKind();
    telemetry_out.backend = actual_backend;
    telemetry_out.transport = actual_transport;

    shared_ptr<TenzzaStorageStatsState> owned_stats_state;
    TenzzaStorageStatsState *active_stats = CurrentStorageStatsState();
    if (!active_stats) {
        if (auto hook_state = GetOrCreateTenzzaState(context)) {
            owned_stats_state = hook_state->GetOrCreateStorageStatsState();
            active_stats = owned_stats_state.get();
        }
    }
    ScopedStorageStatsContext scoped_stats(active_stats);
    ResetStorageStats();
    SetStorageBackend(StorageBackendKindToName(actual_backend));
    SetStorageIoTransport(IoTransportKindToName(actual_transport));
    if (opened.manifest_files_pruned > 0) {
        telemetry_out.rg_pruned += static_cast<uint64_t>(opened.manifest_files_pruned);
        AddStorageRgPruned(opened.manifest_files_pruned);
    }

    const uint32_t src_col_count = source->GetColumnCount();
    const vector<LogicalType> &coll_types = out_collection.Types();
    vector<ColumnIndex> projected_cidxs;
    if (!spec.projection_ids.empty()) {
        projected_cidxs.reserve(spec.projection_ids.size());
        for (size_t i = 0; i < spec.projection_ids.size(); ++i) {
            if (spec.projection_ids[i] >= spec.column_ids.size()) {
                return FailReason(fail_reason, "projection_id out of bounds");
            }
            projected_cidxs.push_back(spec.column_ids[spec.projection_ids[i]]);
        }
    } else {
        projected_cidxs = spec.column_ids;
    }
    if (coll_types.size() != projected_cidxs.size()) {
        if (!(coll_types.empty() && projected_cidxs.size() == 1u && projected_cidxs[0].IsEmptyColumn())) {
            return FailReason(fail_reason, "out_collection column count does not match scan projection");
        }
        projected_cidxs.clear();
    }

    std::vector<uint32_t> needed_phys_cols;
    std::unordered_map<uint32_t, size_t> phys_to_slot;
    auto register_phys_col = [&](uint32_t phys_col, size_t &slot_out) -> bool {
        if (phys_col >= src_col_count || phys_col >= spec.returned_types.size()) {
            return FailReason(fail_reason, "physical column index out of bounds");
        }
        if (!IsSupportedDirectLogicalType(spec.returned_types[phys_col])) {
            return FailReason(fail_reason, "unsupported column type: " + spec.returned_types[phys_col].ToString());
        }
        auto it = phys_to_slot.find(phys_col);
        if (it != phys_to_slot.end()) { slot_out = it->second; return true; }
        slot_out = needed_phys_cols.size();
        phys_to_slot.emplace(phys_col, slot_out);
        needed_phys_cols.push_back(phys_col);
        return true;
    };

    std::vector<OutputColPlan> out_plan(projected_cidxs.size());
    for (size_t i = 0; i < projected_cidxs.size(); ++i) {
        const ColumnIndex &cidx = projected_cidxs[i];
        out_plan[i].type = coll_types[i];
        if (cidx.HasChildren()) { return FailReason(fail_reason, "nested subfield projection ineligible"); }
        if (cidx.IsEmptyColumn()) { out_plan[i].kind = OutputColKind::EMPTY_COL; }
        else if (cidx.IsRowIdColumn()) { out_plan[i].kind = OutputColKind::ROW_ID_COL; }
        else if (cidx.IsVirtualColumn()) {
            const idx_t prim = cidx.GetPrimaryIndex();
            if (prim == MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX) {
                out_plan[i].kind = OutputColKind::FILE_INDEX_COL;
            } else if (prim == MultiFileReader::COLUMN_IDENTIFIER_FILE_ROW_NUMBER) {
                out_plan[i].kind = OutputColKind::FILE_ROW_NUMBER_COL;
            } else {
                return FailReason(fail_reason, "virtual column ineligible");
            }
        }
        else {
            out_plan[i].kind = OutputColKind::PHYSICAL_COL;
            out_plan[i].phys_col_idx = static_cast<uint32_t>(cidx.GetPrimaryIndex());
            if (!register_phys_col(out_plan[i].phys_col_idx, out_plan[i].decoded_slot)) { return false; }
        }
    }

    struct BoundFilterEntry {
        uint32_t phys_col;
        size_t decoded_slot;
        LogicalType col_type;
        const TableFilter *filter;
    };
    std::vector<BoundFilterEntry> bound_filters;
    if (spec.table_filters) {
        for (auto it = spec.table_filters->filters.begin(); it != spec.table_filters->filters.end(); ++it) {
            if (!it->second) { continue; }
            if (it->first >= static_cast<idx_t>(src_col_count) || it->first >= spec.returned_types.size()) {
                return FailReason(fail_reason, "table_filter column index out of bounds");
            }
            BoundFilterEntry e;
            e.phys_col = static_cast<uint32_t>(it->first);
            if (!register_phys_col(e.phys_col, e.decoded_slot)) { return false; }
            e.col_type = spec.returned_types[e.phys_col];
            e.filter = it->second.get();
            bound_filters.push_back(e);
        }
    }

    VortexDirectAdapter *vortex_adapter = (actual_backend == StorageBackendKind::VORTEX)
                                              ? dynamic_cast<VortexDirectAdapter *>(source)
                                              : nullptr;
    if (actual_backend == StorageBackendKind::VORTEX && !vortex_adapter) {
        return FailReason(fail_reason, "VORTEX source is not VortexDirectAdapter");
    }

    ColumnDataAppendState append_state;
    out_collection.InitializeAppend(append_state);
    DataChunk emit_chunk;
    if (!coll_types.empty()) { emit_chunk.Initialize(Allocator::Get(context), coll_types); }

    auto emit_rows = [&](uint64_t blk_start, uint64_t blk_file_idx, uint64_t blk_file_row_start,
                         const std::vector<DecodedColumnBlock> *dcols,
                         const uint32_t *rows_ptr, uint32_t total_rows) {
        for (uint32_t base = 0u; base < total_rows; base += STANDARD_VECTOR_SIZE) {
            const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(STANDARD_VECTOR_SIZE), total_rows - base);
            const uint32_t *sel_ptr = rows_ptr + base;
            if (!coll_types.empty()) {
                emit_chunk.Reset();
                for (size_t oc = 0; oc < out_plan.size(); ++oc) {
                    if (out_plan[oc].kind == OutputColKind::PHYSICAL_COL && dcols != nullptr) {
                        WriteDecodedRowsToVector((*dcols)[out_plan[oc].decoded_slot], sel_ptr,
                                                 static_cast<idx_t>(take), emit_chunk.data[oc]);
                    } else {
                        EmitSyntheticColToVector(out_plan[oc].kind, out_plan[oc].type, blk_start,
                                                 blk_file_idx, blk_file_row_start,
                                                 sel_ptr, static_cast<idx_t>(take), emit_chunk.data[oc]);
                    }
                }
            }
            emit_chunk.SetCardinality(static_cast<idx_t>(take));
            out_collection.Append(append_state, emit_chunk);
            telemetry_out.rows_emitted += static_cast<uint64_t>(take);
        }
    };

    const uint32_t block_count = source->GetBlockCount();
    std::vector<uint32_t> surviving_rows;

    for (uint32_t blk = 0u; blk < block_count; ++blk) {
        bool block_pruned = false, have_range = false;
        uint64_t block_row_start = 0ULL;
        uint32_t block_row_count = 0u;
        for (size_t fi = 0; fi < bound_filters.size(); ++fi) {
            StorageBlockStats st;
            if (source->GetBlockStats(blk, bound_filters[fi].phys_col, st)) {
                if (!have_range) {
                    block_row_start = st.row_start;
                    block_row_count = st.row_count;
                    have_range = true;
                }
                if (!EvalTableFilterOnBlockStats(*bound_filters[fi].filter, st,
                                                 bound_filters[fi].col_type)) {
                    block_pruned = true;
                    break;
                }
            }
            if ((actual_backend == StorageBackendKind::PARQUET ||
                 actual_backend == StorageBackendKind::ICEBERG) &&
                !EvalDirectParquetBloomOnTableFilter(opened, blk, bound_filters[fi].phys_col,
                                                     *bound_filters[fi].filter,
                                                     bound_filters[fi].col_type)) {
                block_pruned = true;
                break;
            }
        }
        if (block_pruned) { telemetry_out.rg_pruned += 1ULL; AddStorageRgPruned(1); continue; }
        if (!have_range) {
            if (src_col_count > 0u) {
                StorageBlockStats st;
                if (!source->GetBlockStats(blk, 0u, st)) { return FailReason(fail_reason, "GetBlockStats failed"); }
                block_row_start = st.row_start; block_row_count = st.row_count;
            } else if (vortex_adapter) {
                uint64_t rc64 = 0ULL;
                if (!vortex_adapter->GetBlockRange(blk, block_row_start, rc64)) { return FailReason(fail_reason, "Vortex GetBlockRange failed"); }
                block_row_count = static_cast<uint32_t>(rc64);
            }
        }
        if (block_row_count == 0u) { continue; }

        uint64_t block_file_idx = 0ULL;
        uint64_t block_file_row_start = block_row_start;
        if (opened.parquet_multi) {
            size_t fi = 0u;
            uint64_t local_rs = 0ULL;
            if (!opened.parquet_multi->GetBlockFileRowOrigin(blk, fi, local_rs)) {
                return FailReason(fail_reason, "ParquetMultiFileAdapter block origin lookup failed");
            }
            block_file_idx = static_cast<uint64_t>(fi);
            block_file_row_start = local_rs;
        }

        if (needed_phys_cols.empty()) {
            telemetry_out.rg_loaded += 1ULL; AddStorageRgLoaded(1);
            surviving_rows.resize(block_row_count);
            for (uint32_t r = 0u; r < block_row_count; ++r) { surviving_rows[r] = r; }
            emit_rows(block_row_start, block_file_idx, block_file_row_start,
                      nullptr, surviving_rows.data(), block_row_count);
            continue;
        }

        std::vector<DecodedColumnBlock> decoded_cols(needed_phys_cols.size());
        uint64_t block_segs = 0ULL;

        if (actual_backend == StorageBackendKind::VORTEX) {
            std::vector<VortexDecodedColumn> vx_cols;
            std::string vx_err;
            if (!vortex_adapter->DecodeBlockColumnsBatch(blk, needed_phys_cols, vx_cols, &vx_err)) {
                return FailReason(fail_reason,
                                  vx_err.empty() ? "Vortex DecodeBlockColumnsBatch failed" : vx_err);
            }
            if (vx_cols.size() != needed_phys_cols.size()) {
                return FailReason(fail_reason, "Vortex DecodeBlockColumnsBatch column count mismatch");
            }
            for (size_t s = 0; s < needed_phys_cols.size(); ++s) {
                const uint32_t phys_col = needed_phys_cols[s];
                const LogicalType &col_type = spec.returned_types[phys_col];
                if (vx_cols[s].row_count != static_cast<uint64_t>(block_row_count) ||
                    !ConvertVortexColumnToBlock(vx_cols[s], col_type, decoded_cols[s], fail_reason)) {
                    if (fail_reason.empty()) { fail_reason = "Vortex decoded row count mismatch"; }
                    return false;
                }
            }
            block_segs = static_cast<uint64_t>(needed_phys_cols.size());
        } else {
            std::vector<std::pair<uint32_t, uint32_t> > blk_pairs;
            blk_pairs.reserve(needed_phys_cols.size());
            for (size_t s = 0; s < needed_phys_cols.size(); ++s) {
                blk_pairs.push_back(std::make_pair(blk, needed_phys_cols[s]));
            }
            std::vector<std::vector<StorageChunkView> > pinned_cols;
            std::string pin_err;
            if (!source->PinCompressedSegmentsBatch(blk_pairs, pinned_cols, &pin_err)) {
                return FailReason(fail_reason,
                                  pin_err.empty() ? "PinCompressedSegmentsBatch failed" : pin_err);
            }
            if (pinned_cols.size() != needed_phys_cols.size()) {
                return FailReason(fail_reason, "PinCompressedSegmentsBatch output size mismatch");
            }
            for (size_t s = 0; s < pinned_cols.size(); ++s) {
                for (size_t pi = 0; pi < pinned_cols[s].size(); ++pi) {
                    if (pinned_cols[s][pi].encoding == StorageEncodingTag::UNSUPPORTED_FAIL_CLOSED) {
                        return FailReason(fail_reason, pinned_cols[s][pi].fail_reason.empty()
                                                           ? "unsupported segment encoding"
                                                           : pinned_cols[s][pi].fail_reason);
                    }
                }
                block_segs += static_cast<uint64_t>(pinned_cols[s].size());
            }

            GpuDecompressBatch gpu_batch;
            std::vector<std::vector<int64_t> > data_batch_idx(needed_phys_cols.size());
            std::vector<int64_t> dict_batch_idx(needed_phys_cols.size(), -1);
            std::vector<ParquetDictionaryPageView> col_dict_views(needed_phys_cols.size());

            for (size_t s = 0; s < needed_phys_cols.size(); ++s) {
                const auto &chunks = pinned_cols[s];
                data_batch_idx[s].assign(chunks.size(), -1);
                for (size_t pi = 0; pi < chunks.size(); ++pi) {
                    const StorageChunkView &ch = chunks[pi];
                    if (ch.encoding == StorageEncodingTag::PARQUET_RLE_DICT && !col_dict_views[s].present) {
                        ParquetDictionaryPageView dv;
                        if (!ParquetDirectAdapter::GetDictionaryPageForChunk(ch, dv) || !dv.present) {
                            return FailReason(fail_reason, "PARQUET_RLE_DICT missing dictionary page");
                        }
                        col_dict_views[s] = dv;
                        if (dv.outer_codec != TENZZA_CODEC_NONE) {
                            size_t bi = 0u;
                            if (!gpu_batch.AddPage(dv.outer_codec, dv.data_ptr, dv.compressed_bytes,
                                                   dv.uncompressed_bytes, bi, fail_reason)) { return false; }
                            dict_batch_idx[s] = static_cast<int64_t>(bi);
                        }
                    }
                    if (ch.outer_codec != TENZZA_CODEC_NONE) {
                        size_t bi = 0u;
                        if (!gpu_batch.AddPage(ch.outer_codec, ch.data_ptr, ch.data_bytes,
                                               ch.uncompressed_bytes, bi, fail_reason)) { return false; }
                        data_batch_idx[s][pi] = static_cast<int64_t>(bi);
                    }
                }
            }
            if (!gpu_batch.ExecuteOnGpu(telemetry_out, fail_reason)) { return false; }

            size_t multi_file_idx = 0u;
            uint32_t multi_local_rg = 0u;
            if (opened.parquet_multi &&
                !opened.parquet_multi->ResolveBlockToFileRowGroup(blk, multi_file_idx,
                                                                  multi_local_rg)) {
                return FailReason(fail_reason, "ParquetMultiFileAdapter block resolve failed");
            }
            (void)multi_local_rg;

            for (size_t s = 0; s < needed_phys_cols.size(); ++s) {
                const uint32_t phys_col = needed_phys_cols[s];
                const LogicalType &col_type = spec.returned_types[phys_col];
                ParquetColumnInfo dummy_ci;
                const ParquetColumnInfo *ci_ptr = &dummy_ci;
                bool is_synthetic_col = false;
                if (opened.parquet_single) {
                    ci_ptr = opened.parquet_single->GetColumnInfo(phys_col);
                    if (!ci_ptr) { return FailReason(fail_reason, "ParquetColumnInfo OOB"); }
                } else if (opened.parquet_multi) {
                    MultiFileColumnMapping m;
                    if (!opened.parquet_multi->GetColumnMapping(multi_file_idx, phys_col, m)) {
                        return FailReason(fail_reason, "ParquetMultiFileAdapter column mapping OOB");
                    }
                    if (m.kind == MultiFileColumnSourceKind::PHYSICAL) {
                        std::shared_ptr<ParquetDirectAdapter> fad =
                            opened.parquet_multi->GetFileAdapter(multi_file_idx);
                        ci_ptr = fad ? fad->GetColumnInfo(m.phys_col_idx) : nullptr;
                        if (!ci_ptr) { return FailReason(fail_reason, "ParquetColumnInfo OOB"); }
                    } else {
                        is_synthetic_col = true;
                    }
                }
                const ParquetColumnInfo &ci = *ci_ptr;
                DecodedParquetDict decoded_dict;
                const DecodedParquetDict *dict_ptr = nullptr;
                if (!is_synthetic_col && col_dict_views[s].present) {
                    const uint8_t *db = (dict_batch_idx[s] >= 0)
                                            ? gpu_batch.PageData(static_cast<size_t>(dict_batch_idx[s]))
                                            : col_dict_views[s].data_ptr;
                    const size_t dl = (dict_batch_idx[s] >= 0)
                                          ? gpu_batch.PageLength(static_cast<size_t>(dict_batch_idx[s]))
                                          : static_cast<size_t>(col_dict_views[s].uncompressed_bytes);
                    if (!DecodeParquetPlainDense(db, dl, col_dict_views[s].num_values, ci, col_type,
                                                 false, decoded_dict, fail_reason)) { return false; }
                    dict_ptr = &decoded_dict;
                }
                decoded_cols[s].Reserve(col_type, block_row_count);
                for (size_t pi = 0; pi < pinned_cols[s].size(); ++pi) {
                    const StorageChunkView &ch = pinned_cols[s][pi];
                    const uint8_t *pp = (data_batch_idx[s][pi] >= 0)
                                            ? gpu_batch.PageData(static_cast<size_t>(data_batch_idx[s][pi]))
                                            : ch.data_ptr;
                    const size_t pl = (data_batch_idx[s][pi] >= 0)
                                          ? gpu_batch.PageLength(static_cast<size_t>(data_batch_idx[s][pi]))
                                          : static_cast<size_t>(ch.data_bytes);
                    if (!DecodeParquetChunkIntoBlock(ch, pp, pl, ci, col_type, dict_ptr,
                                                     decoded_cols[s], fail_reason)) { return false; }
                }
                if (decoded_cols[s].row_count != block_row_count) {
                    return FailReason(fail_reason, "Parquet row count mismatch");
                }
            }
        }

        telemetry_out.rg_loaded += 1ULL;
        telemetry_out.compressed_segs_loaded += block_segs;
        AddStorageRgLoaded(1);
        AddStorageCompressedSegsLoaded(static_cast<int64_t>(block_segs));

        surviving_rows.clear();
        if (bound_filters.empty()) {
            surviving_rows.resize(block_row_count);
            for (uint32_t r = 0u; r < block_row_count; ++r) { surviving_rows[r] = r; }
        } else {
            std::vector<uint8_t> row_mask(block_row_count, 1u), fmask;
            for (size_t fi = 0; fi < bound_filters.size(); ++fi) {
                if (!EvalTableFilterRows(context, *bound_filters[fi].filter,
                                         decoded_cols[bound_filters[fi].decoded_slot], fmask,
                                         fail_reason)) { return false; }
                for (uint32_t r = 0u; r < block_row_count; ++r) {
                    row_mask[r] = static_cast<uint8_t>(row_mask[r] & fmask[r]);
                }
            }
            surviving_rows.reserve(block_row_count);
            for (uint32_t r = 0u; r < block_row_count; ++r) {
                if (row_mask[r] != 0u) surviving_rows.push_back(r);
            }
        }
        if (!surviving_rows.empty()) {
            emit_rows(block_row_start, block_file_idx, block_file_row_start,
                      &decoded_cols, surviving_rows.data(),
                      static_cast<uint32_t>(surviving_rows.size()));
        }
    }
    return true;
}

} // namespace tenzza
} // namespace duckdb
