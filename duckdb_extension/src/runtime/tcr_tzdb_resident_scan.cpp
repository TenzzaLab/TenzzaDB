// SPDX-License-Identifier: Apache-2.0
// GPU Resident `.tzdb` Column Store <-> TCR Execution Bridge & Exact GPU Temporal Evaluators.
// Strict -std=c++11; zero LibTorch; zero patches to third_party/duckdb.
#include "runtime/tcr_tzdb_resident_scan.hpp"

#include "runtime/exec_agg_join_sort_tcr.hpp"
#include "runtime/legacy_scans/gpu_column_store_loader_internal.hpp"
#include "runtime/tcr_expr_eval.hpp"
#include "runtime/tcr_primitives_api.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "tqex/execution/duckdb_storage_stats.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp"
#include "duckdb/common/allocator.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "tqex/native_aggregate_backend.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/in_filter.hpp"
#include "duckdb/planner/filter/null_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tqex {

namespace {

enum BridgeFilterOp : int32_t {
    BF_EQ = 0,
    BF_NE = 1,
    BF_LT = 2,
    BF_LE = 3,
    BF_GT = 4,
    BF_GE = 5,
    BF_IN = 6,
    BF_IS_NULL = 7,
    BF_IS_NOT_NULL = 8,
};

bool MapExprTypeToBridgeFilterOp(ExpressionType et, int32_t &out_op) {
    switch (et) {
    case ExpressionType::COMPARE_EQUAL:
        out_op = BF_EQ;
        return true;
    case ExpressionType::COMPARE_NOTEQUAL:
        out_op = BF_NE;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        out_op = BF_LT;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        out_op = BF_LE;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        out_op = BF_GT;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        out_op = BF_GE;
        return true;
    default:
        return false;
    }
}

struct FlattenedColFilter {
    uint32_t phys_col_idx;
    bool is_varchar;
    bool is_float;
    int32_t op;
    std::vector<uint8_t> lit_bytes;
    std::vector<uint32_t> lit_offs;
    std::vector<int64_t> ivals;
    std::vector<double> dvals;

    FlattenedColFilter()
        : phys_col_idx(0u), is_varchar(false), is_float(false), op(BF_EQ) {}
};

bool ExtractScalarValForTzdbCol(const TzdbColSchema &sc, const Value &v, int64_t &out_i,
                                double &out_d, bool &out_is_float) {
    if (v.IsNull()) return false;
    out_is_float = false;
    switch (static_cast<TzdbLogicalType>(sc.logical_type)) {
    case TZDB_TYPE_BOOL:
        out_i = v.DefaultCastAs(LogicalType::BOOLEAN).GetValue<bool>() ? 1LL : 0LL;
        return true;
    case TZDB_TYPE_INT8:
        out_i = static_cast<int64_t>(v.DefaultCastAs(LogicalType::TINYINT).GetValue<int8_t>());
        return true;
    case TZDB_TYPE_INT16:
        out_i = static_cast<int64_t>(v.DefaultCastAs(LogicalType::SMALLINT).GetValue<int16_t>());
        return true;
    case TZDB_TYPE_INT32:
        out_i = static_cast<int64_t>(v.DefaultCastAs(LogicalType::INTEGER).GetValue<int32_t>());
        return true;
    case TZDB_TYPE_INT64:
        out_i = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        return true;
    case TZDB_TYPE_UINT8:
        out_i = static_cast<int64_t>(v.DefaultCastAs(LogicalType::UTINYINT).GetValue<uint8_t>());
        return true;
    case TZDB_TYPE_UINT16:
        out_i = static_cast<int64_t>(v.DefaultCastAs(LogicalType::USMALLINT).GetValue<uint16_t>());
        return true;
    case TZDB_TYPE_UINT32:
        out_i = static_cast<int64_t>(v.DefaultCastAs(LogicalType::UINTEGER).GetValue<uint32_t>());
        return true;
    case TZDB_TYPE_UINT64: {
        const uint64_t uv = v.DefaultCastAs(LogicalType::UBIGINT).GetValue<uint64_t>();
        std::memcpy(&out_i, &uv, sizeof(out_i));
        return true;
    }
    case TZDB_TYPE_DATE:
        out_i = static_cast<int64_t>(v.DefaultCastAs(LogicalType::DATE).GetValue<date_t>().days);
        return true;
    case TZDB_TYPE_TIMESTAMP:
        out_i = v.DefaultCastAs(LogicalType::TIMESTAMP).GetValue<timestamp_t>().value;
        return true;
    case TZDB_TYPE_TIMESTAMP_S:
    case TZDB_TYPE_TIMESTAMP_MS:
    case TZDB_TYPE_TIMESTAMP_NS:
        out_i = v.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
        return true;
    case TZDB_TYPE_FLOAT:
        out_is_float = true;
        out_d = static_cast<double>(v.DefaultCastAs(LogicalType::FLOAT).GetValue<float>());
        return true;
    case TZDB_TYPE_DOUBLE:
        out_is_float = true;
        out_d = v.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
        return true;
    default:
        return false;
    }
}

bool FlattenTableFilterForTzdb(const TableFilter &tf, uint32_t phys_col_idx,
                               const TzdbColSchema &sc,
                               std::vector<FlattenedColFilter> &out_list) {
    const bool is_varchar = (sc.logical_type == TZDB_TYPE_VARCHAR);
    const bool is_float =
        (sc.logical_type == TZDB_TYPE_FLOAT || sc.logical_type == TZDB_TYPE_DOUBLE);
    switch (tf.filter_type) {
    case TableFilterType::OPTIONAL_FILTER: {
        const auto &opt = tf.Cast<OptionalFilter>();
        if (!opt.child_filter) return true;
        return FlattenTableFilterForTzdb(*opt.child_filter, phys_col_idx, sc, out_list);
    }
    case TableFilterType::CONJUNCTION_AND: {
        const auto &conj = tf.Cast<ConjunctionAndFilter>();
        for (size_t i = 0; i < conj.child_filters.size(); ++i) {
            if (!conj.child_filters[i] ||
                !FlattenTableFilterForTzdb(*conj.child_filters[i], phys_col_idx, sc, out_list)) {
                return false;
            }
        }
        return true;
    }
    case TableFilterType::IS_NULL:
    case TableFilterType::IS_NOT_NULL: {
        FlattenedColFilter f;
        f.phys_col_idx = phys_col_idx;
        f.is_varchar = is_varchar;
        f.is_float = is_float;
        f.op = (tf.filter_type == TableFilterType::IS_NULL) ? BF_IS_NULL : BF_IS_NOT_NULL;
        out_list.push_back(std::move(f));
        return true;
    }
    case TableFilterType::CONSTANT_COMPARISON: {
        const auto &cf = tf.Cast<ConstantFilter>();
        int32_t op = 0;
        if (!MapExprTypeToBridgeFilterOp(cf.comparison_type, op) || cf.constant.IsNull()) {
            return false;
        }
        FlattenedColFilter f;
        f.phys_col_idx = phys_col_idx;
        f.is_varchar = is_varchar;
        f.is_float = is_float;
        f.op = op;
        if (is_varchar) {
            if (cf.constant.type().id() != LogicalTypeId::VARCHAR) return false;
            const std::string &sv = StringValue::Get(cf.constant);
            f.lit_offs.push_back(0u);
            f.lit_bytes.assign(sv.begin(), sv.end());
            f.lit_offs.push_back(static_cast<uint32_t>(f.lit_bytes.size()));
        } else {
            int64_t iv = 0LL;
            double dv = 0.0;
            bool fl = false;
            if (!ExtractScalarValForTzdbCol(sc, cf.constant, iv, dv, fl)) return false;
            f.is_float = fl;
            if (fl) f.dvals.push_back(dv);
            else f.ivals.push_back(iv);
        }
        out_list.push_back(std::move(f));
        return true;
    }
    case TableFilterType::IN_FILTER: {
        const auto &inf = tf.Cast<InFilter>();
        if (inf.values.empty()) return false;
        FlattenedColFilter f;
        f.phys_col_idx = phys_col_idx;
        f.is_varchar = is_varchar;
        f.is_float = is_float;
        f.op = BF_IN;
        if (is_varchar) {
            f.lit_offs.push_back(0u);
            for (size_t i = 0; i < inf.values.size(); ++i) {
                if (inf.values[i].IsNull() || inf.values[i].type().id() != LogicalTypeId::VARCHAR) {
                    return false;
                }
                const std::string &sv = StringValue::Get(inf.values[i]);
                f.lit_bytes.insert(f.lit_bytes.end(), sv.begin(), sv.end());
                f.lit_offs.push_back(static_cast<uint32_t>(f.lit_bytes.size()));
            }
        } else {
            for (size_t i = 0; i < inf.values.size(); ++i) {
                int64_t iv = 0LL;
                double dv = 0.0;
                bool fl = false;
                if (!ExtractScalarValForTzdbCol(sc, inf.values[i], iv, dv, fl)) return false;
                f.is_float = fl;
                if (fl) f.dvals.push_back(dv);
                else f.ivals.push_back(iv);
            }
        }
        out_list.push_back(std::move(f));
        return true;
    }
    default:
        return false;
    }
}

bool ResolveTzdbFromScanNode(ClientContext &ctx, const TcrExecNode &scan_node,
                             std::shared_ptr<TzdbTableHandle> &tz_out, uint64_t &table_hash_out) {
    tz_out.reset();
    table_hash_out = 0ULL;
    if (scan_node.kind != TcrExecNodeKind::SEQ_SCAN || !scan_node.bind_data) {
        return false;
    }
    if (std::shared_ptr<TzdbTableHandle> tz_direct =
            GetTzdbHandleFromBindData(scan_node.bind_data.get())) {
        // Never bypass logical JSON reconstruction mode.
        if (tz_direct->has_json_catalog() &&
            scan_node.scan_returned_types.size() != tz_direct->num_cols()) {
            return false;
        }
        tz_out = std::move(tz_direct);
        table_hash_out = tz_out->table_hash();
        return true;
    }
    if (scan_node.table_function.name == "seq_scan") {
        auto &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (!bind.table.IsDuckTable()) return false;
        auto &dt = bind.table.Cast<DuckTableEntry>();
        std::shared_ptr<TzdbTableHandle> tz = FindTzdbForDuckTable(ctx, dt);
        if (!tz) return false;
        if (tz->has_json_catalog() && scan_node.scan_returned_types.size() != tz->num_cols()) {
            return false;
        }
        tz_out = std::move(tz);
        table_hash_out = TqexGpuTableHash(dt);
        return true;
    }
    return false;
}

bool IsTzdbFixedTypeSupportedByBridge(const TzdbColSchema &sc, const LogicalType &lt,
                                      TqexTcrDType &out_tcr_dt, uint8_t &out_dst_width,
                                      uint8_t &out_dst_signed, uint8_t &out_dst_float) {
    if (!TryMapLogicalTypeToBridgeDType(lt, out_tcr_dt)) return false;
    if (out_tcr_dt == TQEX_TCR_VARCHAR || out_tcr_dt == TQEX_TCR_I128) return false;
    if (sc.logical_type == TZDB_TYPE_VARCHAR || sc.logical_type == TZDB_TYPE_HUGEINT ||
        sc.type_width == 0u || sc.type_width > 8u) {
        return false;
    }
    out_dst_width = static_cast<uint8_t>(TcrDTypeElementBytes(out_tcr_dt));
    out_dst_float = (out_tcr_dt == TQEX_TCR_F32 || out_tcr_dt == TQEX_TCR_F64) ? 1u : 0u;
    out_dst_signed =
        (out_tcr_dt == TQEX_TCR_U8 || out_tcr_dt == TQEX_TCR_U16 || out_tcr_dt == TQEX_TCR_U32 ||
         out_tcr_dt == TQEX_TCR_U64 || out_tcr_dt == TQEX_TCR_BOOL)
            ? 0u
            : 1u;
    return out_dst_width == 1u || out_dst_width == 2u || out_dst_width == 4u || out_dst_width == 8u;
}

bool EnsureTzdbColInGpuStore(const TzdbTableHandle &tz, uint64_t table_hash, uint32_t cidx,
                             const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (cidx >= tz.num_cols()) return false;
    const TzdbColSchema &sc = tz.col_schema(cidx);
    if (sc.logical_type == TZDB_TYPE_VARCHAR) {
        return EnsureGpuTzdbVarcharColumn(tz, table_hash, cidx, store);
    }
    return EnsureGpuTzdbFixedCompColumn(tz, table_hash, cidx, store);
}

// Evaluates DuckDB's own `date_part('timezone', TIMESTAMPTZ)` at a list of microsecond probe
// timestamps. Returns true iff all probes succeed with an identical UTC offset in seconds.
bool ProbeConstantTimezoneOffsetUs(ClientContext &ctx, int64_t min_ts, int64_t max_ts,
                                   int64_t &out_offset_us) {
    constexpr int64_t kMicrosPerDay = 86400000000LL;
    constexpr int64_t kMaxSpanUs = kMicrosPerDay * 365LL * 10LL; // <= 10 years
    if (min_ts == std::numeric_limits<int64_t>::min() ||
        max_ts == std::numeric_limits<int64_t>::max() || max_ts < min_ts) {
        return false;
    }
    // Check span safely without signed overflow.
    if (min_ts < 0LL && max_ts > std::numeric_limits<int64_t>::max() + min_ts) {
        return false;
    }
    const int64_t span = max_ts - min_ts;
    if (span > kMaxSpanUs) {
        return false;
    }

    // Build probe points: min_ts, max_ts, and every 7 days in between (<= 525 points).
    std::vector<int64_t> probes;
    probes.reserve(static_cast<size_t>(span / (7LL * kMicrosPerDay)) + 4u);
    probes.push_back(min_ts);
    const int64_t step = 7LL * kMicrosPerDay;
    for (int64_t t = min_ts + step; t < max_ts; t += step) {
        probes.push_back(t);
    }
    if (max_ts != min_ts) {
        probes.push_back(max_ts);
    }

    try {
        auto &entry = Catalog::GetSystemCatalog(ctx).GetEntry<ScalarFunctionCatalogEntry>(
            ctx, DEFAULT_SCHEMA, "date_part");
        vector<unique_ptr<Expression>> args;
        args.push_back(make_uniq<BoundConstantExpression>(Value("timezone")));
        args.push_back(make_uniq<BoundReferenceExpression>(LogicalType::TIMESTAMP_TZ, 0));
        FunctionBinder fb(ctx);
        ErrorData err;
        auto best = fb.BindFunction("date_part", entry.functions, args, err);
        if (!best.IsValid()) return false;
        auto fn = entry.functions.GetFunctionByOffset(best.GetIndex());
        auto bound = fb.BindScalarFunction(fn, std::move(args));
        if (!bound) return false;

        ExpressionExecutor exec(ctx, *bound);
        vector<LogicalType> in_types;
        in_types.push_back(LogicalType::TIMESTAMP_TZ);
        DataChunk in_chunk;
        in_chunk.Initialize(Allocator::Get(ctx), in_types);
        Vector out_vec(bound->return_type);

        bool have_off = false;
        int64_t first_off_sec = 0LL;
        size_t pos = 0u;
        while (pos < probes.size()) {
            const idx_t n = static_cast<idx_t>(
                std::min<size_t>(probes.size() - pos, static_cast<size_t>(STANDARD_VECTOR_SIZE)));
            in_chunk.Reset();
            auto *dst = FlatVector::GetData<timestamp_tz_t>(in_chunk.data[0]);
            FlatVector::Validity(in_chunk.data[0]).SetAllValid(n);
            for (idx_t i = 0; i < n; ++i) {
                dst[i] = timestamp_tz_t(probes[pos + i]);
            }
            in_chunk.SetCardinality(n);
            exec.ExecuteExpression(in_chunk, out_vec);
            UnifiedVectorFormat uf;
            out_vec.ToUnifiedFormat(n, uf);
            const int64_t *od = UnifiedVectorFormat::GetData<int64_t>(uf);
            for (idx_t i = 0; i < n; ++i) {
                const idx_t si = uf.sel->get_index(i);
                if (!uf.validity.RowIsValid(si)) return false;
                const int64_t off_sec = od[si];
                if (!have_off) {
                    first_off_sec = off_sec;
                    have_off = true;
                } else if (off_sec != first_off_sec) {
                    return false; // DST transition detected inside range -> fail closed.
                }
            }
            pos += static_cast<size_t>(n);
        }
        if (!have_off) return false;
        out_offset_us = first_off_sec * 1000000LL;
        return true;
    } catch (...) {
        return false;
    }
}

TcrDeviceTable MakeEmptyTcrTable(const vector<LogicalType> &types,
                                 const vector<ColumnBinding> &bindings, int32_t device_id) {
    TcrDeviceTable tbl;
    tbl.row_count = 0ULL;
    tbl.device_id = device_id;
    tbl.bindings = bindings;
    tbl.columns.reserve(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        TqexTcrDType dt = TQEX_TCR_I64;
        if (!TryMapLogicalTypeToBridgeDType(types[i], dt)) {
            dt = TQEX_TCR_I64;
        }
        tbl.columns.push_back(AllocateDeviceColumn(types[i], dt, 0ULL, 0ULL, true, device_id));
    }
    return tbl;
}

} // namespace

bool TryExecuteTzdbGpuResidentScan(TcrExecRuntimeState &state, const TcrExecNode &node,
                                   TcrDeviceTable &out_table) {
#ifndef TQEX_PACKED_VARCHAR_130
    (void)state;
    (void)node;
    (void)out_table;
    return false;
#else
    if (!node.table_function.projection_pushdown) {
        return false;
    }
    const tqex_gpu_store::GpuColumnStoreAPI *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->eval_varchar_filter_mask || !store->eval_fixed_filter_mask ||
        !store->materialize_fixed_to_tcr || !store->measure_varchar_for_tcr ||
        !store->gather_varchar_for_tcr) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz;
    uint64_t table_hash = 0ULL;
    if (!ResolveTzdbFromScanNode(state.exec_ctx.client, node, tz, table_hash)) {
        return false;
    }
    const uint64_t total_rows = tz->total_rows();
    if (total_rows == 0ULL) {
        out_table = MakeEmptyTcrTable(node.output_types, node.output_bindings, state.device_id);
        return true;
    }
    if (total_rows > (1ULL << 30)) {
        return false;
    }

    // Resolve output column list (physical column indices in `.tzdb`).
    const bool use_proj = !node.projection_ids.empty();
    const size_t num_out = use_proj ? node.projection_ids.size() : node.column_ids.size();
    if (num_out != node.output_types.size() || num_out != node.output_bindings.size()) {
        return false;
    }

    struct OutColSpec {
        uint32_t phys_col_idx;
        bool is_varchar;
        LogicalType logical_type;
        TqexTcrDType tcr_dtype;
        uint8_t dst_width;
        uint8_t dst_signed;
        uint8_t dst_float;
    };
    std::vector<OutColSpec> out_cols;
    out_cols.reserve(num_out);
    for (size_t i = 0u; i < num_out; ++i) {
        const idx_t cid_slot = use_proj ? node.projection_ids[i] : static_cast<idx_t>(i);
        if (cid_slot >= node.column_ids.size()) return false;
        const ColumnIndex &ci = node.column_ids[cid_slot];
        if (ci.IsVirtualColumn() || ci.IsRowIdColumn()) return false;
        const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
        if (cidx >= tz->num_cols()) return false;
        const TzdbColSchema &sc = tz->col_schema(cidx);
        OutColSpec spec;
        spec.phys_col_idx = cidx;
        spec.logical_type = node.output_types[i];
        spec.is_varchar = (sc.logical_type == TZDB_TYPE_VARCHAR);
        if (spec.is_varchar) {
            if (spec.logical_type.id() != LogicalTypeId::VARCHAR) return false;
            spec.tcr_dtype = TQEX_TCR_VARCHAR;
            spec.dst_width = 0u;
            spec.dst_signed = 0u;
            spec.dst_float = 0u;
        } else {
            if (!IsTzdbFixedTypeSupportedByBridge(sc, spec.logical_type, spec.tcr_dtype,
                                                  spec.dst_width, spec.dst_signed,
                                                  spec.dst_float)) {
                return false;
            }
        }
        out_cols.push_back(spec);
    }

    // Flatten all pushed table_filters (keyed by slot index into `node.column_ids`).
    std::vector<FlattenedColFilter> flat_filters;
    if (node.table_filters && !node.table_filters->filters.empty()) {
        for (auto it = node.table_filters->filters.begin();
             it != node.table_filters->filters.end(); ++it) {
            if (it->first >= node.column_ids.size() || !it->second) return false;
            const ColumnIndex &ci = node.column_ids[it->first];
            if (ci.IsVirtualColumn() || ci.IsRowIdColumn()) return false;
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz->num_cols()) return false;
            if (!FlattenTableFilterForTzdb(*it->second, cidx, tz->col_schema(cidx), flat_filters)) {
                return false;
            }
        }
    }

    // Phase 1: Predicate-First GPU Filtering directly on compressed VRAM columns.
    bool has_selection = false;
    TcrDeviceBuffer d_row_ids;
    uint64_t active_rows = total_rows;

    if (!flat_filters.empty()) {
        // Upload ONLY filter columns first (skipping payload columns if 0 rows match!).
        std::unordered_set<uint32_t> filter_cols;
        for (size_t i = 0u; i < flat_filters.size(); ++i) {
            filter_cols.insert(flat_filters[i].phys_col_idx);
        }
        for (auto it = filter_cols.begin(); it != filter_cols.end(); ++it) {
            if (!EnsureTzdbColInGpuStore(*tz, table_hash, *it, store)) {
                return false;
            }
        }

        TcrDeviceBuffer d_mask(total_rows, state.device_id);
        d_mask.Memset(1, total_rows);

        for (size_t i = 0u; i < flat_filters.size(); ++i) {
            const FlattenedColFilter &f = flat_filters[i];
            const tqex_gpu_store::ColKey key{table_hash, total_rows, f.phys_col_idx, 0u};
            int rc = -1;
            if (f.is_varchar) {
                const uint32_t nl =
                    (f.lit_offs.size() > 1u) ? static_cast<uint32_t>(f.lit_offs.size() - 1u) : 0u;
                rc = store->eval_varchar_filter_mask(
                    key, f.op, f.lit_bytes.empty() ? nullptr : f.lit_bytes.data(),
                    f.lit_offs.empty() ? nullptr : f.lit_offs.data(), nl, d_mask.As<uint8_t>(),
                    state.device_id);
            } else {
                const uint32_t nv = static_cast<uint32_t>(f.is_float ? f.dvals.size() : f.ivals.size());
                rc = store->eval_fixed_filter_mask(
                    key, f.op, f.ivals.empty() ? nullptr : f.ivals.data(),
                    f.dvals.empty() ? nullptr : f.dvals.data(), nv, f.is_float ? 1u : 0u,
                    d_mask.As<uint8_t>(), state.device_id);
            }
            if (rc != 0) return false;
            state.RecordKernelLaunch(1ULL);
        }

        d_row_ids.Allocate(total_rows * sizeof(uint32_t), state.device_id);
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        uint64_t surviving = 0ULL;
        CheckTcrStatus(papi.select_nonzero(d_mask.As<uint8_t>(), nullptr, total_rows,
                                           d_row_ids.As<uint32_t>(), &surviving, state.device_id),
                       "TryExecuteTzdbGpuResidentScan:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surviving == 0ULL) {
            out_table =
                MakeEmptyTcrTable(node.output_types, node.output_bindings, state.device_id);
            return true;
        }
        has_selection = true;
        active_rows = surviving;
    }

    // Phase 2: Load ONLY projected output columns into GPU Resident Column Store & materialize.
    for (size_t i = 0u; i < out_cols.size(); ++i) {
        if (!EnsureTzdbColInGpuStore(*tz, table_hash, out_cols[i].phys_col_idx, store)) {
            return false;
        }
    }

    const uint32_t *sel_ptr = has_selection ? d_row_ids.As<uint32_t>() : nullptr;
    TcrDeviceTable table;
    table.row_count = active_rows;
    table.device_id = state.device_id;
    table.bindings = node.output_bindings;
    table.columns.reserve(out_cols.size());

    for (size_t i = 0u; i < out_cols.size(); ++i) {
        const OutColSpec &spec = out_cols[i];
        const tqex_gpu_store::ColKey key{table_hash, total_rows, spec.phys_col_idx, 0u};
        if (!spec.is_varchar) {
            TcrDeviceColumn col = AllocateDeviceColumn(spec.logical_type, spec.tcr_dtype,
                                                       active_rows, 0ULL, true, state.device_id);
            uint8_t has_null = 0u;
            const int rc = store->materialize_fixed_to_tcr(
                key, sel_ptr, active_rows, spec.dst_width, spec.dst_signed, spec.dst_float,
                col.data.Data(), col.valid_bits.As<uint64_t>(), &has_null, state.device_id);
            if (rc != 0) return false;
            col.has_nulls = (has_null != 0u);
            state.RecordKernelLaunch(1ULL);
            table.columns.push_back(std::move(col));
        } else {
            TcrDeviceColumn col;
            col.logical_type = spec.logical_type;
            col.dtype = TQEX_TCR_VARCHAR;
            col.row_count = active_rows;
            col.device_id = state.device_id;
            col.offsets.Allocate((active_rows + 1ULL) * sizeof(uint32_t), state.device_id);
            col.lengths.Allocate(std::max<uint64_t>(1ULL, active_rows) * sizeof(uint32_t),
                                 state.device_id);
            col.valid_bits.Allocate(std::max<uint64_t>(1ULL, BitmaskWordCount(active_rows)) * 8ULL,
                                    state.device_id);
            uint64_t total_bytes = 0ULL;
            uint8_t has_null = 0u;
            const int mrc = store->measure_varchar_for_tcr(
                key, sel_ptr, active_rows, col.lengths.As<uint32_t>(), col.offsets.As<uint32_t>(),
                col.valid_bits.As<uint64_t>(), &total_bytes, &has_null, state.device_id);
            if (mrc != 0) return false;
            col.byte_count = total_bytes;
            col.has_nulls = (has_null != 0u);
            col.data.Allocate(std::max<uint64_t>(1ULL, total_bytes), state.device_id);
            if (total_bytes > 0ULL) {
                const int grc = store->gather_varchar_for_tcr(
                    key, sel_ptr, active_rows, col.offsets.As<uint32_t>(),
                    col.lengths.As<uint32_t>(), col.data.As<uint8_t>(), state.device_id);
                if (grc != 0) return false;
            }
            state.RecordKernelLaunch(2ULL);
            table.columns.push_back(std::move(col));
        }
    }

    // Apply any residual scan expressions on GPU (matches standard ExecuteScanNode).
    if (!node.expressions.empty() && table.row_count > 0ULL) {
        TcrDeviceColumn pred =
            EvaluateConjunctionOnGpu(state, table, node.expressions, ExprLoweringSite::WHERE_FILTER);
        TcrDeviceBuffer d_res_ids(table.row_count * sizeof(uint32_t), state.device_id);
        uint64_t out_n = 0ULL;
        const TcrPrimitivesApiTable &papi = GetTcrPrimitivesApi();
        CheckTcrStatus(papi.select_nonzero(pred.data.As<uint8_t>(),
                                           pred.valid_bits.As<uint64_t>(), table.row_count,
                                           d_res_ids.As<uint32_t>(), &out_n, state.device_id),
                       "TryExecuteTzdbGpuResidentScan:residual_select");
        state.RecordKernelLaunch(1ULL);
        table = GatherTcrTable(table, d_res_ids.As<int32_t>(), out_n, false, state.device_id);
    }

    out_table = std::move(table);
    return true;
#endif
}

bool TryExecuteGpuLocalDictGroupedCount(TcrExecRuntimeState &state, const TcrExecNode &node,
                                        TcrDeviceTable &out_table) {
#ifndef TQEX_PACKED_VARCHAR_130
    (void)state;
    (void)node;
    (void)out_table;
    return false;
#else
    // Match: 1 VARCHAR group key, 1 COUNT(*) aggregate, unfiltered `.tzdb` scan child.
    if (node.groups.size() != 1u || node.expressions.size() != 1u || node.children.size() != 1u ||
        !node.children[0] || !node.groups[0] || !node.expressions[0]) {
        return false;
    }
    if (node.expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
        return false;
    }
    const auto &agg = node.expressions[0]->Cast<BoundAggregateExpression>();
    const std::string fname = StringUtil::Lower(agg.function.name);
    if (agg.IsDistinct() || agg.filter || (agg.order_bys && !agg.order_bys->orders.empty()) ||
        !(fname == "count_star" || (fname == "count" && agg.children.empty())) ||
        agg.return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }
    if (node.groups[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        node.groups[0]->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }

    // Resolve group key binding through optional single passthrough PROJECTION down to SEQ_SCAN.
    ColumnBinding key_binding = node.groups[0]->Cast<BoundColumnRefExpression>().binding;
    const TcrExecNode *cur = node.children[0].get();
    if (cur->kind == TcrExecNodeKind::PROJECTION) {
        if (cur->children.size() != 1u || !cur->children[0]) return false;
        idx_t pos = 0;
        bool found = false;
        for (size_t i = 0; i < cur->output_bindings.size(); ++i) {
            if (cur->output_bindings[i] == key_binding) {
                pos = i;
                found = true;
                break;
            }
        }
        if (!found || pos >= cur->expressions.size() || !cur->expressions[pos] ||
            cur->expressions[pos]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        key_binding = cur->expressions[pos]->Cast<BoundColumnRefExpression>().binding;
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != TcrExecNodeKind::SEQ_SCAN || !cur->expressions.empty() ||
        (cur->table_filters && !cur->table_filters->filters.empty())) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz;
    uint64_t table_hash = 0ULL;
    if (!ResolveTzdbFromScanNode(state.exec_ctx.client, *cur, tz, table_hash)) {
        return false;
    }
    if (tz->total_rows() == 0ULL || tz->total_rows() > (1ULL << 30)) return false;

    // Resolve physical column index of key_binding in `cur`.
    idx_t out_pos = 0;
    bool found_out = false;
    for (size_t i = 0; i < cur->output_bindings.size(); ++i) {
        if (cur->output_bindings[i] == key_binding) {
            out_pos = i;
            found_out = true;
            break;
        }
    }
    if (!found_out) return false;
    const idx_t cid_slot =
        !cur->projection_ids.empty()
            ? ((out_pos < cur->projection_ids.size()) ? cur->projection_ids[out_pos]
                                                      : cur->column_ids.size())
            : out_pos;
    if (cid_slot >= cur->column_ids.size() || cur->column_ids[cid_slot].IsVirtualColumn()) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(cur->column_ids[cid_slot].GetPrimaryIndex());
    if (cidx >= tz->num_cols() || tz->col_schema(cidx).logical_type != TZDB_TYPE_VARCHAR) {
        return false;
    }

    const tqex_gpu_store::GpuColumnStoreAPI *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->res_local_dict_grouped_count) return false;

    if (!EnsureGpuTzdbVarcharColumn(*tz, table_hash, cidx, store)) {
        return false;
    }

    struct EmitRow {
        std::string key;
        bool is_null;
        uint64_t count;
    };
    struct EmitCtx {
        std::vector<EmitRow> rows;
    } ectx;

    auto emit_cb = [](void *user_ctx, const uint8_t *bytes, uint32_t len, int32_t is_null,
                      uint64_t count) -> int {
        auto *c = reinterpret_cast<EmitCtx *>(user_ctx);
        EmitRow r;
        r.is_null = (is_null != 0);
        r.count = count;
        if (!r.is_null && bytes && len > 0u) {
            r.key.assign(reinterpret_cast<const char *>(bytes), len);
        }
        c->rows.push_back(std::move(r));
        return 0;
    };

    const tqex_gpu_store::ColKey key{table_hash, tz->total_rows(), cidx, 0u};
    const int rc = store->res_local_dict_grouped_count(key, emit_cb, &ectx);
    if (rc != 0) {
        return false; // High-card or non-LOCAL_DICT -> transparently fall back to general GPU agg.
    }

    ColumnDataCollection coll(state.exec_ctx.client, node.output_types);
    ColumnDataAppendState append_state;
    coll.InitializeAppend(append_state);
    DataChunk ch;
    ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
    size_t pos = 0u;
    while (pos < ectx.rows.size()) {
        const idx_t n = static_cast<idx_t>(
            std::min<size_t>(ectx.rows.size() - pos, static_cast<size_t>(STANDARD_VECTOR_SIZE)));
        ch.Reset();
        auto *k_data = FlatVector::GetData<string_t>(ch.data[0]);
        auto &k_val = FlatVector::Validity(ch.data[0]);
        k_val.SetAllValid(n);
        auto *c_data = FlatVector::GetData<int64_t>(ch.data[1]);
        FlatVector::Validity(ch.data[1]).SetAllValid(n);
        for (idx_t i = 0; i < n; ++i) {
            const EmitRow &r = ectx.rows[pos + i];
            if (r.is_null) {
                k_val.SetInvalid(i);
            } else {
                k_data[i] = StringVector::AddString(ch.data[0], r.key.data(), r.key.size());
            }
            c_data[i] = static_cast<int64_t>(r.count);
        }
        ch.SetCardinality(n);
        coll.Append(append_state, ch);
        pos += static_cast<size_t>(n);
    }

    state.RecordVariant("agg.a4_global_hash", "grouped_string_count_topn");
    state.RecordKernelLaunch(1ULL);
    out_table = UploadCollectionToTcrTable(coll, node.output_bindings, state.device_id);
    return true;
#endif
}

bool TryEvaluateGpuToTimestampSec(TcrExecRuntimeState &state, const TcrDeviceColumn &sec_col,
                                  const LogicalType &return_type, TcrDeviceColumn &out_col) {
    if (sec_col.dtype != TQEX_TCR_F64 || return_type.id() != LogicalTypeId::TIMESTAMP_TZ) {
        return false;
    }
    const tqex_gpu_store::GpuColumnStoreAPI *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->eval_to_timestamp_sec) return false;

    TcrDeviceColumn res = AllocateDeviceColumn(return_type, TQEX_TCR_I64, sec_col.row_count, 0ULL,
                                               true, state.device_id);
    const uint64_t vbytes = BitmaskWordCount(sec_col.row_count) * sizeof(uint64_t);
    if (sec_col.row_count > 0ULL) {
        if (sec_col.has_nulls && !sec_col.valid_bits.Empty()) {
            std::vector<uint64_t> h_v(BitmaskWordCount(sec_col.row_count), ~0ULL);
            sec_col.valid_bits.CopyToHost(h_v.data(), vbytes);
            res.valid_bits.CopyFromHost(h_v.data(), vbytes);
            res.has_nulls = true;
        } else {
            res.valid_bits.Memset(0xFF, vbytes);
            res.has_nulls = false;
        }
    }
    const int rc = store->eval_to_timestamp_sec(
        sec_col.data.As<double>(),
        res.has_nulls ? res.valid_bits.As<uint64_t>() : nullptr, sec_col.row_count,
        res.data.As<int64_t>(), state.device_id);
    if (rc != 0) {
        return false; // Overflow / NaN / Inf -> fail closed to DuckDB exact handling.
    }
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(res);
    return true;
}

bool TryEvaluateGpuExtractHour(TcrExecRuntimeState &state, const TcrDeviceColumn &ts_col,
                               const LogicalType &return_type, TcrDeviceColumn &out_col) {
    const LogicalTypeId tid = ts_col.logical_type.id();
    if ((tid != LogicalTypeId::TIMESTAMP && tid != LogicalTypeId::TIMESTAMP_TZ) ||
        ts_col.dtype != TQEX_TCR_I64 || return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }
    const tqex_gpu_store::GpuColumnStoreAPI *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->eval_extract_hour_offset || !store->eval_i64_minmax) return false;

    int64_t offset_us = 0LL;
    if (tid == LogicalTypeId::TIMESTAMP_TZ && ts_col.row_count > 0ULL) {
        int64_t min_ts = 0LL;
        int64_t max_ts = 0LL;
        uint8_t has_valid = 0u;
        const int mrc = store->eval_i64_minmax(
            ts_col.data.As<int64_t>(),
            ts_col.has_nulls ? ts_col.valid_bits.As<uint64_t>() : nullptr, ts_col.row_count,
            &min_ts, &max_ts, &has_valid, state.device_id);
        if (mrc != 0) return false;
        if (has_valid != 0u) {
            if (!ProbeConstantTimezoneOffsetUs(state.exec_ctx.client, min_ts, max_ts, offset_us)) {
                return false; // DST transition or >10yr span -> fail closed to DuckDB ICU.
            }
        }
    }

    TcrDeviceColumn res = AllocateDeviceColumn(return_type, TQEX_TCR_I64, ts_col.row_count, 0ULL,
                                               true, state.device_id);
    const uint64_t vbytes = BitmaskWordCount(ts_col.row_count) * sizeof(uint64_t);
    if (ts_col.row_count > 0ULL) {
        if (ts_col.has_nulls && !ts_col.valid_bits.Empty()) {
            std::vector<uint64_t> h_v(BitmaskWordCount(ts_col.row_count), ~0ULL);
            ts_col.valid_bits.CopyToHost(h_v.data(), vbytes);
            res.valid_bits.CopyFromHost(h_v.data(), vbytes);
            res.has_nulls = true;
        } else {
            res.valid_bits.Memset(0xFF, vbytes);
            res.has_nulls = false;
        }
    }
    const int rc = store->eval_extract_hour_offset(
        ts_col.data.As<int64_t>(),
        res.has_nulls ? res.valid_bits.As<uint64_t>() : nullptr, ts_col.row_count, offset_us,
        res.data.As<int64_t>(), state.device_id);
    if (rc != 0) {
        return false; // +/-infinity timestamp -> fail closed to DuckDB.
    }
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(res);
    return true;
}

bool TryEvaluateGpuDateDiff(TcrExecRuntimeState &state, const std::string &unit,
                            const TcrDeviceColumn &start_col, const TcrDeviceColumn &end_col,
                            const LogicalType &return_type, TcrDeviceColumn &out_col) {
    const LogicalTypeId sid = start_col.logical_type.id();
    const LogicalTypeId eid = end_col.logical_type.id();
    if (sid != eid ||
        (sid != LogicalTypeId::TIMESTAMP && sid != LogicalTypeId::TIMESTAMP_TZ) ||
        start_col.dtype != TQEX_TCR_I64 || end_col.dtype != TQEX_TCR_I64 ||
        start_col.row_count != end_col.row_count ||
        return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }

    const std::string lu = StringUtil::Lower(unit);
    int64_t unit_us = 0LL;
    bool tz_dependent = false;
    if (lu == "microsecond" || lu == "microseconds" || lu == "us" || lu == "usec" ||
        lu == "usecs" || lu == "usecond" || lu == "useconds") {
        unit_us = 1LL;
        tz_dependent = false;
    } else if (lu == "millisecond" || lu == "milliseconds" || lu == "ms" || lu == "msec" ||
               lu == "msecs" || lu == "msecond" || lu == "mseconds") {
        unit_us = 1000LL;
        tz_dependent = false;
    } else if (lu == "second" || lu == "seconds" || lu == "s" || lu == "sec" || lu == "secs") {
        unit_us = 1000000LL;
        tz_dependent = false;
    } else if (lu == "minute" || lu == "minutes" || lu == "min" || lu == "mins") {
        unit_us = 60000000LL;
        tz_dependent = true;
    } else if (lu == "hour" || lu == "hours" || lu == "h" || lu == "hr" || lu == "hrs") {
        unit_us = 3600000000LL;
        tz_dependent = true;
    } else if (lu == "day" || lu == "days" || lu == "d") {
        unit_us = 86400000000LL;
        tz_dependent = true;
    } else {
        return false;
    }

    const tqex_gpu_store::GpuColumnStoreAPI *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store || !store->eval_date_diff_units) return false;

    int64_t offset_us = 0LL;
    if (sid == LogicalTypeId::TIMESTAMP_TZ && tz_dependent && start_col.row_count > 0ULL) {
        if (!store->eval_i64_minmax) return false;
        int64_t s_min = 0LL, s_max = 0LL, e_min = 0LL, e_max = 0LL;
        uint8_t s_ok = 0u, e_ok = 0u;
        if (store->eval_i64_minmax(
                start_col.data.As<int64_t>(),
                start_col.has_nulls ? start_col.valid_bits.As<uint64_t>() : nullptr,
                start_col.row_count, &s_min, &s_max, &s_ok, state.device_id) != 0 ||
            store->eval_i64_minmax(
                end_col.data.As<int64_t>(),
                end_col.has_nulls ? end_col.valid_bits.As<uint64_t>() : nullptr,
                end_col.row_count, &e_min, &e_max, &e_ok, state.device_id) != 0) {
            return false;
        }
        if (s_ok != 0u || e_ok != 0u) {
            const int64_t lo =
                (s_ok != 0u && e_ok != 0u) ? std::min(s_min, e_min) : (s_ok ? s_min : e_min);
            const int64_t hi =
                (s_ok != 0u && e_ok != 0u) ? std::max(s_max, e_max) : (s_ok ? s_max : e_max);
            if (!ProbeConstantTimezoneOffsetUs(state.exec_ctx.client, lo, hi, offset_us)) {
                return false; // DST transition or >10yr span -> fail closed to DuckDB ICU.
            }
        }
    }

    TcrDeviceColumn res = AllocateDeviceColumn(return_type, TQEX_TCR_I64, start_col.row_count,
                                               0ULL, true, state.device_id);
    uint8_t has_nulls = 0u;
    const int rc = store->eval_date_diff_units(
        start_col.data.As<int64_t>(),
        (start_col.has_nulls && !start_col.valid_bits.Empty())
            ? start_col.valid_bits.As<uint64_t>()
            : nullptr,
        end_col.data.As<int64_t>(),
        (end_col.has_nulls && !end_col.valid_bits.Empty()) ? end_col.valid_bits.As<uint64_t>()
                                                           : nullptr,
        start_col.row_count, unit_us, offset_us, res.data.As<int64_t>(),
        res.valid_bits.As<uint64_t>(), &has_nulls, state.device_id);
    if (rc != 0) {
        return false; // Overflow -> fail closed to DuckDB exact error/handling.
    }
    res.has_nulls = (has_nulls != 0u);
    state.RecordKernelLaunch(1ULL);
    out_col = std::move(res);
    return true;
}

} // namespace tqex
} // namespace duckdb
