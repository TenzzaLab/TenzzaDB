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
#include "duckdb/planner/expression/bound_cast_expression.hpp"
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
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <thread>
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

bool EnsureTzdbColumnsInGpuStoreParallel(const TzdbTableHandle &tz, uint64_t table_hash,
                                         const std::vector<uint32_t> &raw_cols,
                                         const tqex_gpu_store::GpuColumnStoreAPI *store) {
    if (!store || raw_cols.empty()) return true;
    const uint64_t total_rows = tz.total_rows();
    if (total_rows == 0ULL || total_rows > (1ULL << 30)) return false;

    std::vector<uint32_t> uniq;
    uniq.reserve(raw_cols.size());
    std::vector<uint32_t> missing;
    missing.reserve(raw_cols.size());
    for (size_t i = 0; i < raw_cols.size(); ++i) {
        const uint32_t cidx = raw_cols[i];
        if (cidx >= tz.num_cols()) return false;
        if (std::find(uniq.begin(), uniq.end(), cidx) != uniq.end()) continue;
        uniq.push_back(cidx);
        const tqex_gpu_store::ColKey key{table_hash, total_rows, cidx, 0u};
        const int32_t cur = store->has_col(key);
        const bool is_var = (tz.col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR);
        const bool present =
            is_var ? (cur == tqex_gpu_store::COL_VARCHAR_NATIVE_COMP ||
                      cur == tqex_gpu_store::COL_VARCHAR_DICT ||
                      cur == tqex_gpu_store::COL_VARCHAR_FLAT ||
                      cur == tqex_gpu_store::COL_VARCHAR_COMP)
                   : (cur == tqex_gpu_store::COL_FIXED_COMP || cur == tqex_gpu_store::COL_FIXED);
        if (!present) {
            missing.push_back(cidx);
        }
    }

    if (missing.size() == 1u) {
        if (!EnsureTzdbColInGpuStore(tz, table_hash, missing[0], store)) return false;
    } else if (missing.size() > 1u) {
        const size_t nw = std::min<size_t>(missing.size(), 6u);
        std::atomic<size_t> next_idx(0u);
        std::atomic<bool> ok(true);
        std::vector<std::thread> threads;
        threads.reserve(nw);
        for (size_t w = 0; w < nw; ++w) {
            threads.emplace_back([&]() {
                for (;;) {
                    const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= missing.size()) break;
                    if (!EnsureTzdbColInGpuStore(tz, table_hash, missing[i], store)) {
                        ok.store(false, std::memory_order_release);
                    }
                }
            });
        }
        for (size_t w = 0; w < threads.size(); ++w) {
            threads[w].join();
        }
        if (!ok.load(std::memory_order_acquire)) return false;
    }

    // Refresh thread-local storage telemetry on the calling thread via fast-path hits.
    for (size_t i = 0; i < uniq.size(); ++i) {
        if (!EnsureTzdbColInGpuStore(tz, table_hash, uniq[i], store)) return false;
    }
    return true;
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
        // Upload ONLY filter columns first (in parallel; skipping payload columns if 0 rows match!).
        std::vector<uint32_t> filter_cols;
        filter_cols.reserve(flat_filters.size());
        for (size_t i = 0u; i < flat_filters.size(); ++i) {
            filter_cols.push_back(flat_filters[i].phys_col_idx);
        }
        if (!EnsureTzdbColumnsInGpuStoreParallel(*tz, table_hash, filter_cols, store)) {
            return false;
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
    std::vector<uint32_t> payload_cols;
    payload_cols.reserve(out_cols.size());
    for (size_t i = 0u; i < out_cols.size(); ++i) {
        payload_cols.push_back(out_cols[i].phys_col_idx);
    }
    if (!EnsureTzdbColumnsInGpuStoreParallel(*tz, table_hash, payload_cols, store)) {
        return false;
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

namespace {

bool ResolveBindingToTzdbPhysCol(const ColumnBinding &in_binding, const TcrExecNode *proj_node,
                                 const TcrExecNode &scan_node, const TzdbTableHandle &tz,
                                 uint32_t &out_cidx) {
    ColumnBinding b = in_binding;
    if (proj_node) {
        idx_t pos = 0;
        bool found = false;
        for (size_t i = 0; i < proj_node->output_bindings.size(); ++i) {
            if (proj_node->output_bindings[i] == b) {
                pos = i;
                found = true;
                break;
            }
        }
        if (!found || pos >= proj_node->expressions.size() || !proj_node->expressions[pos] ||
            proj_node->expressions[pos]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
            return false;
        }
        b = proj_node->expressions[pos]->Cast<BoundColumnRefExpression>().binding;
    }
    idx_t out_pos = 0;
    bool found_out = false;
    for (size_t i = 0; i < scan_node.output_bindings.size(); ++i) {
        if (scan_node.output_bindings[i] == b) {
            out_pos = i;
            found_out = true;
            break;
        }
    }
    if (!found_out) return false;
    const idx_t cid_slot =
        !scan_node.projection_ids.empty()
            ? ((out_pos < scan_node.projection_ids.size()) ? scan_node.projection_ids[out_pos]
                                                           : scan_node.column_ids.size())
            : out_pos;
    if (cid_slot >= scan_node.column_ids.size() ||
        scan_node.column_ids[cid_slot].IsVirtualColumn()) {
        return false;
    }
    const uint32_t cidx = static_cast<uint32_t>(scan_node.column_ids[cid_slot].GetPrimaryIndex());
    if (cidx >= tz.num_cols()) return false;
    out_cidx = cidx;
    return true;
}

bool MatchHourOfToTimestampDivI64(const Expression &expr, const TcrExecNode *proj_node,
                                  const TcrExecNode &scan_node, const TzdbTableHandle &tz,
                                  uint32_t &out_ts_cidx, double &out_div_scale) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        expr.return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }
    const auto &fn = expr.Cast<BoundFunctionExpression>();
    const std::string lname = StringUtil::Lower(fn.function.name);
    const Expression *ts_arg = nullptr;
    if (lname == "hour" && fn.children.size() == 1u) {
        ts_arg = fn.children[0].get();
    } else if ((lname == "date_part" || lname == "extract") && fn.children.size() == 2u &&
               fn.children[0]->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
        const auto &uv = fn.children[0]->Cast<BoundConstantExpression>().value;
        if (!uv.IsNull() && uv.type().id() == LogicalTypeId::VARCHAR) {
            const std::string lu = StringUtil::Lower(StringValue::Get(uv));
            if (lu == "hour" || lu == "hours") {
                ts_arg = fn.children[1].get();
            }
        }
    }
    if (!ts_arg || ts_arg->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION ||
        ts_arg->return_type.id() != LogicalTypeId::TIMESTAMP_TZ) {
        return false;
    }
    const auto &to_ts = ts_arg->Cast<BoundFunctionExpression>();
    if (StringUtil::Lower(to_ts.function.name) != "to_timestamp" || to_ts.children.size() != 1u ||
        to_ts.children[0]->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        return false;
    }
    const auto &div_fn = to_ts.children[0]->Cast<BoundFunctionExpression>();
    const std::string dname = StringUtil::Lower(div_fn.function.name);
    if ((dname != "/" && dname != "divide") || div_fn.children.size() != 2u ||
        div_fn.children[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
        return false;
    }
    const auto &dv = div_fn.children[1]->Cast<BoundConstantExpression>().value;
    if (dv.IsNull() || !dv.type().IsNumeric()) return false;
    const double div_scale = dv.DefaultCastAs(LogicalType::DOUBLE).GetValue<double>();
    if (!std::isfinite(div_scale) || !(div_scale > 0.0)) return false;

    const Expression *num_expr = div_fn.children[0].get();
    while (num_expr && num_expr->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &ce = num_expr->Cast<BoundCastExpression>();
        if (ce.try_cast) return false;
        num_expr = ce.child.get();
    }
    if (!num_expr || num_expr->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        num_expr->return_type.id() != LogicalTypeId::BIGINT) {
        return false;
    }
    uint32_t ts_cidx = 0u;
    if (!ResolveBindingToTzdbPhysCol(num_expr->Cast<BoundColumnRefExpression>().binding, proj_node,
                                     scan_node, tz, ts_cidx)) {
        return false;
    }
    if (tz.col_schema(ts_cidx).logical_type != TZDB_TYPE_INT64) return false;
    out_ts_cidx = ts_cidx;
    out_div_scale = div_scale;
    return true;
}

bool ComputeTzdbInt64ZoneMapRange(const TzdbTableHandle &tz, uint32_t cidx, int64_t &out_min,
                                  int64_t &out_max, bool &out_has_valid) {
    out_has_valid = false;
    out_min = std::numeric_limits<int64_t>::max();
    out_max = std::numeric_limits<int64_t>::min();
    if (cidx >= tz.num_cols() || tz.col_schema(cidx).logical_type != TZDB_TYPE_INT64) return false;
    for (uint32_t rg = 0u; rg < tz.rg_count(); ++rg) {
        const TzdbChunkDesc &cd = tz.chunk(cidx, rg);
        if (cd.row_count == 0u || cd.validity_mode == TZDB_VAL_ALL_NULL ||
            cd.zone_map.null_count >= cd.row_count) {
            continue;
        }
        if (!cd.zone_map.has_min_max || cd.zone_map.is_floating || cd.zone_map.is_unsigned) {
            return false;
        }
        if (!out_has_valid) {
            out_min = cd.zone_map.min_i64;
            out_max = cd.zone_map.max_i64;
            out_has_valid = true;
        } else {
            if (cd.zone_map.min_i64 < out_min) out_min = cd.zone_map.min_i64;
            if (cd.zone_map.max_i64 > out_max) out_max = cd.zone_map.max_i64;
        }
    }
    return true;
}

} // namespace

bool TryExecuteGpuFilteredResidentGroupedAgg(TcrExecRuntimeState &state, const TcrExecNode &node,
                                             TcrDeviceTable &out_table) {
#ifndef TQEX_PACKED_VARCHAR_130
    (void)state;
    (void)node;
    (void)out_table;
    return false;
#else
    if (!TqexGpuStoreEnabled() || state.device_id != 0) return false;
    if (node.kind != TcrExecNodeKind::AGGREGATE || node.groups.empty() ||
        node.groups.size() > 2u || node.expressions.empty() || node.expressions.size() > 4u ||
        node.children.size() != 1u || !node.children[0]) {
        return false;
    }

    const TcrExecNode *proj_node = nullptr;
    const TcrExecNode *scan_node = node.children[0].get();
    if (scan_node->kind == TcrExecNodeKind::PROJECTION) {
        if (scan_node->children.size() != 1u || !scan_node->children[0]) return false;
        proj_node = scan_node;
        scan_node = scan_node->children[0].get();
    }
    if (!scan_node || scan_node->kind != TcrExecNodeKind::SEQ_SCAN ||
        !scan_node->expressions.empty()) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz;
    uint64_t table_hash = 0ULL;
    if (!ResolveTzdbFromScanNode(state.exec_ctx.client, *scan_node, tz, table_hash)) {
        return false;
    }
    const uint64_t total_rows = tz->total_rows();
    if (total_rows == 0ULL || total_rows > (1ULL << 30)) return false;

    const tqex_gpu_store::GpuColumnStoreAPI *store = NativeAggregateBackend::FastGpuColumnStoreAPI();
    if (!store) return false;

    // Flatten pushed table_filters; require all-VARCHAR LOCAL_DICT-eligible filters (<= 6).
    std::vector<FlattenedColFilter> flat_filters;
    if (scan_node->table_filters && !scan_node->table_filters->filters.empty()) {
        for (const auto &kv : scan_node->table_filters->filters) {
            const idx_t slot = kv.first;
            if (!kv.second || slot >= scan_node->column_ids.size() ||
                scan_node->column_ids[slot].IsVirtualColumn()) {
                return false;
            }
            const uint32_t cidx =
                static_cast<uint32_t>(scan_node->column_ids[slot].GetPrimaryIndex());
            if (cidx >= tz->num_cols()) return false;
            if (!FlattenTableFilterForTzdb(*kv.second, cidx, tz->col_schema(cidx), flat_filters)) {
                return false;
            }
        }
    }
    if (flat_filters.size() > 6u) return false;
    for (size_t i = 0; i < flat_filters.size(); ++i) {
        if (!flat_filters[i].is_varchar) return false;
    }

    std::vector<tqex_gpu_store::ResDictFilterCond> dict_conds;
    std::vector<uint32_t> filter_cols;
    dict_conds.reserve(flat_filters.size());
    filter_cols.reserve(flat_filters.size());
    for (size_t i = 0; i < flat_filters.size(); ++i) {
        const FlattenedColFilter &ff = flat_filters[i];
        filter_cols.push_back(ff.phys_col_idx);
        tqex_gpu_store::ResDictFilterCond dc;
        dc.col_key = tqex_gpu_store::ColKey{table_hash, total_rows, ff.phys_col_idx, 0u};
        dc.op = ff.op;
        dc.num_lits = ff.lit_offs.empty() ? 0u : static_cast<uint32_t>(ff.lit_offs.size() - 1u);
        dc.lit_bytes = ff.lit_bytes.empty() ? nullptr : ff.lit_bytes.data();
        dc.lit_offs = ff.lit_offs.empty() ? nullptr : ff.lit_offs.data();
        dict_conds.push_back(dc);
    }

    // Validate all aggregate expressions have no FILTER / ORDER BY clauses.
    for (size_t i = 0; i < node.expressions.size(); ++i) {
        if (!node.expressions[i] ||
            node.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const auto &agg = node.expressions[i]->Cast<BoundAggregateExpression>();
        if (agg.filter || (agg.order_bys && !agg.order_bys->orders.empty())) return false;
    }

    // ------------------------------------------------------------------------
    // Path 1: GROUP BY (varchar_key, hour(to_timestamp(CAST(i64 AS DOUBLE)/scale))), COUNT(*)
    // ------------------------------------------------------------------------
    if (node.groups.size() == 2u && node.expressions.size() == 1u &&
        store->res_filtered_dict_hour_grouped_count) {
        const auto &agg0 = node.expressions[0]->Cast<BoundAggregateExpression>();
        const std::string fname = StringUtil::Lower(agg0.function.name);
        if (!agg0.IsDistinct() &&
            (fname == "count_star" || (fname == "count" && agg0.children.empty())) &&
            agg0.return_type.id() == LogicalTypeId::BIGINT) {
            int str_slot = -1;
            int hr_slot = -1;
            uint32_t key_cidx = 0u;
            uint32_t ts_cidx = 0u;
            double div_scale = 0.0;
            for (int g = 0; g < 2; ++g) {
                if (node.groups[g]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                    node.groups[g]->return_type.id() == LogicalTypeId::VARCHAR) {
                    uint32_t c = 0u;
                    if (ResolveBindingToTzdbPhysCol(
                            node.groups[g]->Cast<BoundColumnRefExpression>().binding, proj_node,
                            *scan_node, *tz, c) &&
                        tz->col_schema(c).logical_type == TZDB_TYPE_VARCHAR) {
                        str_slot = g;
                        key_cidx = c;
                    }
                } else if (MatchHourOfToTimestampDivI64(*node.groups[g], proj_node, *scan_node,
                                                        *tz, ts_cidx, div_scale)) {
                    hr_slot = g;
                }
            }
            if (str_slot >= 0 && hr_slot >= 0 && str_slot != hr_slot) {
                int64_t raw_min = 0LL, raw_max = 0LL;
                bool has_valid = false;
                if (ComputeTzdbInt64ZoneMapRange(*tz, ts_cidx, raw_min, raw_max, has_valid)) {
                    int64_t offset_us = 0LL;
                    bool tz_ok = true;
                    if (has_valid) {
                        const double lo_d = (static_cast<double>(raw_min) / div_scale) * 1000000.0;
                        const double hi_d = (static_cast<double>(raw_max) / div_scale) * 1000000.0;
                        if (!std::isfinite(lo_d) || !std::isfinite(hi_d) ||
                            lo_d < -9.0e18 || hi_d > 9.0e18) {
                            tz_ok = false;
                        } else {
                            tz_ok = ProbeConstantTimezoneOffsetUs(
                                state.exec_ctx.client, static_cast<int64_t>(std::llrint(lo_d)),
                                static_cast<int64_t>(std::llrint(hi_d)), offset_us);
                        }
                    }
                    std::vector<uint32_t> need_cols = filter_cols;
                    need_cols.push_back(key_cidx);
                    need_cols.push_back(ts_cidx);
                    if (tz_ok &&
                        EnsureTzdbColumnsInGpuStoreParallel(*tz, table_hash, need_cols, store)) {
                        struct HrEmitRow {
                            std::string key;
                            bool key_null;
                            int64_t hr;
                            bool hr_null;
                            uint64_t cnt;
                        };
                        struct HrEmitCtx {
                            std::vector<HrEmitRow> rows;
                        } ectx;
                        auto emit_cb = [](void *uc, const uint8_t *kb, uint32_t kl, int32_t kn,
                                          int64_t hv, int32_t hn, uint64_t c) -> int {
                            auto *ctx = reinterpret_cast<HrEmitCtx *>(uc);
                            HrEmitRow r;
                            r.key_null = (kn != 0);
                            r.hr = hv;
                            r.hr_null = (hn != 0);
                            r.cnt = c;
                            if (!r.key_null && kb && kl > 0u) {
                                r.key.assign(reinterpret_cast<const char *>(kb), kl);
                            }
                            ctx->rows.push_back(std::move(r));
                            return 0;
                        };
                        const tqex_gpu_store::ColKey kkey{table_hash, total_rows, key_cidx, 0u};
                        const tqex_gpu_store::ColKey tkey{table_hash, total_rows, ts_cidx, 0u};
                        const int rc = store->res_filtered_dict_hour_grouped_count(
                            kkey, tkey, div_scale, offset_us,
                            dict_conds.empty() ? nullptr : dict_conds.data(),
                            static_cast<uint32_t>(dict_conds.size()), emit_cb, &ectx,
                            state.device_id);
                        if (rc == 0) {
                            ColumnDataCollection coll(state.exec_ctx.client, node.output_types);
                            ColumnDataAppendState append_state;
                            coll.InitializeAppend(append_state);
                            DataChunk ch;
                            ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
                            size_t pos = 0u;
                            while (pos < ectx.rows.size()) {
                                const idx_t n = static_cast<idx_t>(std::min<size_t>(
                                    ectx.rows.size() - pos,
                                    static_cast<size_t>(STANDARD_VECTOR_SIZE)));
                                ch.Reset();
                                auto *s_data = FlatVector::GetData<string_t>(ch.data[str_slot]);
                                auto &s_val = FlatVector::Validity(ch.data[str_slot]);
                                s_val.SetAllValid(n);
                                auto *h_data = FlatVector::GetData<int64_t>(ch.data[hr_slot]);
                                auto &h_val = FlatVector::Validity(ch.data[hr_slot]);
                                h_val.SetAllValid(n);
                                auto *c_data = FlatVector::GetData<int64_t>(ch.data[2]);
                                FlatVector::Validity(ch.data[2]).SetAllValid(n);
                                for (idx_t i = 0; i < n; ++i) {
                                    const HrEmitRow &r = ectx.rows[pos + i];
                                    if (r.key_null) {
                                        s_val.SetInvalid(i);
                                    } else {
                                        s_data[i] = StringVector::AddString(
                                            ch.data[str_slot], r.key.data(), r.key.size());
                                    }
                                    if (r.hr_null) {
                                        h_val.SetInvalid(i);
                                        h_data[i] = 0LL;
                                    } else {
                                        h_data[i] = r.hr;
                                    }
                                    c_data[i] = static_cast<int64_t>(r.cnt);
                                }
                                ch.SetCardinality(n);
                                coll.Append(append_state, ch);
                                pos += static_cast<size_t>(n);
                            }
                            state.RecordVariant("agg.a4_global_hash", "tcr_grouped_aggregate_scan");
                            state.RecordKernelLaunch(1ULL);
                            out_table =
                                UploadCollectionToTcrTable(coll, node.output_bindings, state.device_id);
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    // Remaining paths require single VARCHAR group key.
    if (node.groups.size() != 1u ||
        node.groups[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        node.groups[0]->return_type.id() != LogicalTypeId::VARCHAR) {
        return false;
    }
    uint32_t key_cidx = 0u;
    if (!ResolveBindingToTzdbPhysCol(node.groups[0]->Cast<BoundColumnRefExpression>().binding,
                                     proj_node, *scan_node, *tz, key_cidx) ||
        tz->col_schema(key_cidx).logical_type != TZDB_TYPE_VARCHAR) {
        return false;
    }

    // ------------------------------------------------------------------------
    // Path 2: Low-card GROUP BY varchar_key, COUNT(*) [, COUNT(DISTINCT varchar_col)]
    // ------------------------------------------------------------------------
    if (node.expressions.size() <= 2u && store->res_filtered_dict_grouped_count_distinct) {
        int cstar_pos = -1;
        int dist_pos = -1;
        uint32_t dist_cidx = 0u;
        bool cd_match = true;
        for (size_t i = 0; i < node.expressions.size(); ++i) {
            const auto &agg = node.expressions[i]->Cast<BoundAggregateExpression>();
            const std::string fname = StringUtil::Lower(agg.function.name);
            if (agg.return_type.id() != LogicalTypeId::BIGINT) {
                cd_match = false;
                break;
            }
            if (!agg.IsDistinct() &&
                (fname == "count_star" || (fname == "count" && agg.children.empty())) &&
                cstar_pos < 0) {
                cstar_pos = static_cast<int>(i);
            } else if (agg.IsDistinct() && fname == "count" && agg.children.size() == 1u &&
                       agg.children[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                       agg.children[0]->return_type.id() == LogicalTypeId::VARCHAR &&
                       dist_pos < 0) {
                uint32_t dc = 0u;
                if (ResolveBindingToTzdbPhysCol(
                        agg.children[0]->Cast<BoundColumnRefExpression>().binding, proj_node,
                        *scan_node, *tz, dc) &&
                    tz->col_schema(dc).logical_type == TZDB_TYPE_VARCHAR) {
                    dist_pos = static_cast<int>(i);
                    dist_cidx = dc;
                } else {
                    cd_match = false;
                    break;
                }
            } else {
                cd_match = false;
                break;
            }
        }
        if (cd_match && (cstar_pos >= 0 || dist_pos >= 0)) {
            const bool has_dist = (dist_pos >= 0);
            std::vector<uint32_t> need_cols = filter_cols;
            need_cols.push_back(key_cidx);
            if (has_dist) need_cols.push_back(dist_cidx);
            if (EnsureTzdbColumnsInGpuStoreParallel(*tz, table_hash, need_cols, store)) {
                struct CdEmitRow {
                    std::string key;
                    bool key_null;
                    uint64_t cnt;
                    uint64_t dist;
                };
                struct CdEmitCtx {
                    std::vector<CdEmitRow> rows;
                } ectx;
                auto emit_cb = [](void *uc, const uint8_t *kb, uint32_t kl, int32_t kn,
                                  uint64_t c, uint64_t d) -> int {
                    auto *ctx = reinterpret_cast<CdEmitCtx *>(uc);
                    CdEmitRow r;
                    r.key_null = (kn != 0);
                    r.cnt = c;
                    r.dist = d;
                    if (!r.key_null && kb && kl > 0u) {
                        r.key.assign(reinterpret_cast<const char *>(kb), kl);
                    }
                    ctx->rows.push_back(std::move(r));
                    return 0;
                };
                const tqex_gpu_store::ColKey kkey{table_hash, total_rows, key_cidx, 0u};
                const tqex_gpu_store::ColKey dkey{table_hash, total_rows,
                                                  has_dist ? dist_cidx : key_cidx, 0u};
                const int rc = store->res_filtered_dict_grouped_count_distinct(
                    kkey, dkey, has_dist ? 1 : 0,
                    dict_conds.empty() ? nullptr : dict_conds.data(),
                    static_cast<uint32_t>(dict_conds.size()), emit_cb, &ectx, state.device_id);
                if (rc == 0) {
                    ColumnDataCollection coll(state.exec_ctx.client, node.output_types);
                    ColumnDataAppendState append_state;
                    coll.InitializeAppend(append_state);
                    DataChunk ch;
                    ch.Initialize(Allocator::Get(state.exec_ctx.client), node.output_types);
                    size_t pos = 0u;
                    while (pos < ectx.rows.size()) {
                        const idx_t n = static_cast<idx_t>(std::min<size_t>(
                            ectx.rows.size() - pos, static_cast<size_t>(STANDARD_VECTOR_SIZE)));
                        ch.Reset();
                        auto *k_data = FlatVector::GetData<string_t>(ch.data[0]);
                        auto &k_val = FlatVector::Validity(ch.data[0]);
                        k_val.SetAllValid(n);
                        for (size_t a = 0; a < node.expressions.size(); ++a) {
                            FlatVector::Validity(ch.data[1 + a]).SetAllValid(n);
                        }
                        for (idx_t i = 0; i < n; ++i) {
                            const CdEmitRow &r = ectx.rows[pos + i];
                            if (r.key_null) {
                                k_val.SetInvalid(i);
                            } else {
                                k_data[i] =
                                    StringVector::AddString(ch.data[0], r.key.data(), r.key.size());
                            }
                            if (cstar_pos >= 0) {
                                FlatVector::GetData<int64_t>(ch.data[1 + cstar_pos])[i] =
                                    static_cast<int64_t>(r.cnt);
                            }
                            if (dist_pos >= 0) {
                                FlatVector::GetData<int64_t>(ch.data[1 + dist_pos])[i] =
                                    static_cast<int64_t>(r.dist);
                            }
                        }
                        ch.SetCardinality(n);
                        coll.Append(append_state, ch);
                        pos += static_cast<size_t>(n);
                    }
                    state.RecordVariant("agg.a4_global_hash", "tcr_grouped_aggregate_scan");
                    state.RecordKernelLaunch(1ULL);
                    out_table =
                        UploadCollectionToTcrTable(coll, node.output_bindings, state.device_id);
                    return true;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Path 3: High-card GROUP BY varchar_key, MIN/MAX/COUNT(i64) (stays 100% in VRAM!)
    // ------------------------------------------------------------------------
    if (store->res_filtered_highcard_dict_minmax) {
        enum HcAggSlotKind { HC_MIN = 0, HC_MAX = 1, HC_CSTAR = 2, HC_CVAL = 3 };
        std::vector<HcAggSlotKind> slot_kinds;
        slot_kinds.reserve(node.expressions.size());
        uint32_t agg_mask = 0u;
        bool has_val_col = false;
        uint32_t val_cidx = 0u;
        bool hc_ok = true;

        for (size_t i = 0; i < node.expressions.size(); ++i) {
            const auto &agg = node.expressions[i]->Cast<BoundAggregateExpression>();
            if (agg.IsDistinct() || agg.return_type.id() != LogicalTypeId::BIGINT) {
                hc_ok = false;
                break;
            }
            const std::string fname = StringUtil::Lower(agg.function.name);
            if (fname == "count_star" || (fname == "count" && agg.children.empty())) {
                if (agg_mask & 4u) {
                    hc_ok = false;
                    break;
                }
                agg_mask |= 4u;
                slot_kinds.push_back(HC_CSTAR);
            } else if ((fname == "min" || fname == "max" || fname == "count") &&
                       agg.children.size() == 1u &&
                       agg.children[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                       agg.children[0]->return_type.id() == LogicalTypeId::BIGINT) {
                uint32_t vc = 0u;
                if (!ResolveBindingToTzdbPhysCol(
                        agg.children[0]->Cast<BoundColumnRefExpression>().binding, proj_node,
                        *scan_node, *tz, vc) ||
                    tz->col_schema(vc).logical_type != TZDB_TYPE_INT64) {
                    hc_ok = false;
                    break;
                }
                if (has_val_col && val_cidx != vc) {
                    hc_ok = false;
                    break;
                }
                has_val_col = true;
                val_cidx = vc;
                if (fname == "min") {
                    if (agg_mask & 1u) { hc_ok = false; break; }
                    agg_mask |= 1u;
                    slot_kinds.push_back(HC_MIN);
                } else if (fname == "max") {
                    if (agg_mask & 2u) { hc_ok = false; break; }
                    agg_mask |= 2u;
                    slot_kinds.push_back(HC_MAX);
                } else {
                    if (agg_mask & 8u) { hc_ok = false; break; }
                    agg_mask |= 8u;
                    slot_kinds.push_back(HC_CVAL);
                }
            } else {
                hc_ok = false;
                break;
            }
        }

        std::vector<uint32_t> need_cols = filter_cols;
        need_cols.push_back(key_cidx);
        if (has_val_col) need_cols.push_back(val_cidx);
        if (hc_ok && agg_mask != 0u &&
            EnsureTzdbColumnsInGpuStoreParallel(*tz, table_hash, need_cols, store)) {
            tqex_gpu_store::ResHighCardDictAggOut res_out;
            std::memset(&res_out, 0, sizeof(res_out));
            const tqex_gpu_store::ColKey kkey{table_hash, total_rows, key_cidx, 0u};
            const tqex_gpu_store::ColKey vkey{table_hash, total_rows,
                                              has_val_col ? val_cidx : key_cidx, 0u};
            const int rc = store->res_filtered_highcard_dict_minmax(
                kkey, vkey, has_val_col ? 1 : 0, agg_mask,
                dict_conds.empty() ? nullptr : dict_conds.data(),
                static_cast<uint32_t>(dict_conds.size()), &res_out, state.device_id);
            if (rc == 0) {
                if (res_out.num_groups == 0ULL) {
                    out_table =
                        MakeEmptyTcrTable(node.output_types, node.output_bindings, state.device_id);
                    state.RecordVariant("agg.a4_global_hash", "tcr_grouped_aggregate_scan");
                    state.RecordKernelLaunch(1ULL);
                    return true;
                }

                const uint64_t ng = res_out.num_groups;
                const uint64_t vbytes = BitmaskWordCount(ng) * sizeof(uint64_t);

                TcrDeviceTable tbl;
                tbl.row_count = ng;
                tbl.device_id = state.device_id;
                tbl.bindings = node.output_bindings;
                tbl.columns.reserve(node.output_types.size());

                // Column 0: VARCHAR group key adopted directly from pooled TCR VRAM buffers.
                TcrDeviceColumn kcol;
                kcol.logical_type = node.output_types[0];
                kcol.dtype = TQEX_TCR_VARCHAR;
                kcol.row_count = ng;
                kcol.byte_count = res_out.key_total_bytes;
                kcol.has_nulls = (res_out.key_has_nulls != 0u);
                kcol.device_id = state.device_id;
                kcol.data.Adopt(res_out.d_key_bytes,
                                std::max<uint64_t>(res_out.key_total_bytes, 16ULL),
                                state.device_id);
                kcol.offsets.Adopt(res_out.d_key_offsets, (ng + 1ULL) * sizeof(uint32_t),
                                   state.device_id);
                kcol.lengths.Adopt(res_out.d_key_lengths, ng * sizeof(uint32_t), state.device_id);
                kcol.valid_bits.Adopt(res_out.d_key_valid_bits, vbytes, state.device_id);
                tbl.columns.push_back(std::move(kcol));

                // Prepare shared agg validity bitmask (adopted by first MIN/MAX, copied for second).
                TcrDeviceBuffer agg_vbits_holder;
                if (res_out.d_agg_valid_bits) {
                    agg_vbits_holder.Adopt(res_out.d_agg_valid_bits, vbytes, state.device_id);
                }
                bool agg_vbits_adopted = false;
                std::vector<uint64_t> h_agg_vbits_copy;

                for (size_t i = 0; i < slot_kinds.size(); ++i) {
                    TcrDeviceColumn acol;
                    acol.logical_type = node.output_types[1 + i];
                    acol.dtype = TQEX_TCR_I64;
                    acol.row_count = ng;
                    acol.byte_count = ng * sizeof(int64_t);
                    acol.device_id = state.device_id;
                    if (slot_kinds[i] == HC_MIN || slot_kinds[i] == HC_MAX) {
                        void *raw_v =
                            (slot_kinds[i] == HC_MIN) ? res_out.d_min_vals : res_out.d_max_vals;
                        acol.data.Adopt(raw_v, ng * sizeof(int64_t), state.device_id);
                        acol.has_nulls = (res_out.agg_has_nulls != 0u);
                        if (!agg_vbits_adopted) {
                            if (res_out.agg_has_nulls && (agg_mask & 1u) && (agg_mask & 2u)) {
                                h_agg_vbits_copy.resize(BitmaskWordCount(ng), ~0ULL);
                                agg_vbits_holder.CopyToHost(h_agg_vbits_copy.data(), vbytes);
                            }
                            acol.valid_bits = std::move(agg_vbits_holder);
                            agg_vbits_adopted = true;
                        } else {
                            acol.valid_bits.Allocate(vbytes, state.device_id);
                            if (res_out.agg_has_nulls && !h_agg_vbits_copy.empty()) {
                                acol.valid_bits.CopyFromHost(h_agg_vbits_copy.data(), vbytes);
                            } else {
                                acol.valid_bits.Memset(0xFF, vbytes);
                            }
                        }
                    } else {
                        void *raw_c =
                            (slot_kinds[i] == HC_CSTAR) ? res_out.d_count_star : res_out.d_count_val;
                        acol.data.Adopt(raw_c, ng * sizeof(int64_t), state.device_id);
                        acol.has_nulls = false;
                        acol.valid_bits.Allocate(vbytes, state.device_id);
                        acol.valid_bits.Memset(0xFF, vbytes);
                    }
                    tbl.columns.push_back(std::move(acol));
                }

                state.RecordVariant("agg.a4_global_hash", "tcr_grouped_aggregate_scan");
                state.RecordKernelLaunch(4ULL);
                out_table = std::move(tbl);
                return true;
            }
        }
    }

    return false;
#endif
}

} // namespace tqex
} // namespace duckdb
