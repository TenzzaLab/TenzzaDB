// SPDX-License-Identifier: Apache-2.0
// Direct Parquet / Vortex GPU-assisted scan bridge wiring StorageSourceFactory,
// metadata-only ZoneMap row-group pruning, and gpu_codec.hip (tenzza_codec_decompress_batch)
// into live SQL execution without touching libtenzza_engine.so (strict -std=c++11).

#include "executor/direct_storage_gpu_scan.hpp"

#include "abi/primitives_loader.hpp"
#include "storage/direct_storage_cpu_decode.hpp"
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
        if (!ExtractDirectScaledInt64FromValue(cast_v, col.type, rhs)) { return FailReason(fail_reason, "bad signed literal"); }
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
                    if (!papi.HasGpuCodecApi() || (caps & DirectStorageCodecKindToCapBit(codec)) == 0u) {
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
    return EvalStorageTableFilterOnBlockStats(tf, st, col_type);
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
                if (!EvalStorageTableFilterOnBlockStats(*bound_filters[fi].filter, st,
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

        std::vector<DecodedColumnBlock> decoded_cols;
        uint64_t block_segs = 0ULL;
        if (!DecodeDirectStorageBlockCpu(*source, actual_backend, opened.parquet_single.get(),
                                         opened.parquet_multi.get(), blk, block_row_count,
                                         needed_phys_cols, spec.returned_types, decoded_cols,
                                         block_segs, telemetry_out.gpu_decompressed_pages,
                                         telemetry_out.used_gpu_codec, fail_reason)) {
            return false;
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
