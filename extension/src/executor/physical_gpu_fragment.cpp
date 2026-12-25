// SPDX-License-Identifier: Apache-2.0
// Unified LogicalGpuFragment, PhysicalGpuFragmentSource (childless, native_physical_children == 0),
// and PhysicalGpuFragmentOperator (non-leaf sink/source ingesting DuckDB DataChunks).
// SC-18c: <500us zero-allocation VRAM pre-check, typed GpuVramBudgetExceeded handling (auto 0-leak
// CPU fallback / strict clear diagnostic error), capped DictionaryVector telemetry, and direct
// DataChunk emission + streaming H2D morsel intake. Strict -std=c++11.
#include "executor/physical_gpu_fragment.hpp"

#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "common/config_flags.hpp"
#include "common/error_and_cancel.hpp"
#include "executor/explain_analyze.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/fragment_subtree_multi_agg.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/table_cache_invalidation.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "tenzza_execution_mode.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/selection_vector.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/execution/executor.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/execution/operator/helper/physical_execute.hpp"
#include "duckdb/execution/operator/helper/physical_prepare.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/client_data.hpp"
#include "duckdb/main/prepared_statement_data.hpp"
#include "duckdb/main/query_profiler.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/storage/data_table.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

namespace {

bool IsTruthyEnvValue(const char *raw) {
    if (!raw || raw[0] == '\0') return false;
    if (raw[0] == '1' && raw[1] == '\0') return true;
    const string s = StringUtil::Lower(string(raw));
    return s == "true" || s == "yes" || s == "on";
}

const char *OwnershipModeLabel(const shared_ptr<FragmentPlan> &plan, idx_t phys_children) {
    if (!plan) return phys_children == 0 ? "leaf_source" : "streaming_operator";
    if (plan->ownership_mode == FragmentOwnershipMode::WHOLE_QUERY_ROOT) return "whole_query_root";
    if (plan->ownership_mode == FragmentOwnershipMode::LEAF_SOURCE) return "leaf_source";
    if (plan->ownership_mode == FragmentOwnershipMode::STREAMING_OPERATOR) return "streaming_operator";
    return "unknown";
}

const char *BackendLabel(const shared_ptr<FragmentPlan> &plan) {
    return (!plan || plan->backend == FragmentExecutionBackend::FAST_GPU_NATIVE) ? "fast_gpu_native" : "unknown";
}

StorageBackendKind PlanStorageBackend(const shared_ptr<FragmentPlan> &plan,
                                      const shared_ptr<const FragmentLeafSourceSpec> &leaf_spec) {
    return leaf_spec ? leaf_spec->storage_backend
                     : ((plan && plan->root) ? plan->root->storage_backend : StorageBackendKind::DUCKDB);
}

uint64_t HashValueTuple(const std::vector<Value> &vals) {
    uint64_t seed = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint64_t h = vals[i].IsNull() ? 0x517CC1B727220A95ULL : static_cast<uint64_t>(vals[i].Hash());
        seed ^= h + 0x9E3779B97F4A7C15ULL + (seed << 6) + (seed >> 2);
    }
    return seed;
}

bool ValueTupleNotDistinct(const std::vector<Value> &a, const std::vector<Value> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (!Value::NotDistinctFrom(a[i], b[i])) return false;
    return true;
}

__int128 HugeintToI128(const hugeint_t &hv) {
    return static_cast<__int128>((static_cast<unsigned __int128>(static_cast<uint64_t>(hv.upper)) << 64) | hv.lower);
}

hugeint_t I128ToHugeint(__int128 v) {
    const unsigned __int128 u = static_cast<unsigned __int128>(v);
    hugeint_t h; h.lower = static_cast<uint64_t>(u); h.upper = static_cast<int64_t>(u >> 64); return h;
}

bool ValueToInt128(const Value &v, __int128 &out) {
    if (v.IsNull()) return false;
    switch (v.type().id()) {
    case LogicalTypeId::TINYINT: out = v.GetValue<int8_t>(); return true;
    case LogicalTypeId::SMALLINT: out = v.GetValue<int16_t>(); return true;
    case LogicalTypeId::INTEGER: out = v.GetValue<int32_t>(); return true;
    case LogicalTypeId::BIGINT: out = v.GetValue<int64_t>(); return true;
    case LogicalTypeId::UTINYINT: out = v.GetValue<uint8_t>(); return true;
    case LogicalTypeId::USMALLINT: out = v.GetValue<uint16_t>(); return true;
    case LogicalTypeId::UINTEGER: out = v.GetValue<uint32_t>(); return true;
    case LogicalTypeId::UBIGINT: out = v.GetValue<uint64_t>(); return true;
    case LogicalTypeId::HUGEINT: out = HugeintToI128(v.GetValue<hugeint_t>()); return true;
    case LogicalTypeId::DECIMAL: {
        const PhysicalType p = v.type().InternalType();
        if (p == PhysicalType::INT16) { out = v.GetValueUnsafe<int16_t>(); return true; }
        if (p == PhysicalType::INT32) { out = v.GetValueUnsafe<int32_t>(); return true; }
        if (p == PhysicalType::INT64) { out = v.GetValueUnsafe<int64_t>(); return true; }
        if (p == PhysicalType::INT128) { out = HugeintToI128(v.GetValueUnsafe<hugeint_t>()); return true; }
        return false;
    }
    default: return false;
    }
}

Value Int128ToTypedValue(__int128 sum, const LogicalType &t) {
    switch (t.id()) {
    case LogicalTypeId::HUGEINT: return Value::HUGEINT(I128ToHugeint(sum));
    case LogicalTypeId::BIGINT: return Value::BIGINT(static_cast<int64_t>(sum));
    case LogicalTypeId::INTEGER: return Value::INTEGER(static_cast<int32_t>(sum));
    case LogicalTypeId::SMALLINT: return Value::SMALLINT(static_cast<int16_t>(sum));
    case LogicalTypeId::TINYINT: return Value::TINYINT(static_cast<int8_t>(sum));
    case LogicalTypeId::DOUBLE: return Value::DOUBLE(static_cast<double>(sum));
    case LogicalTypeId::FLOAT: return Value::FLOAT(static_cast<float>(sum));
    case LogicalTypeId::DECIMAL: return Value::DECIMAL(I128ToHugeint(sum), DecimalType::GetWidth(t), DecimalType::GetScale(t));
    default: return Value::HUGEINT(I128ToHugeint(sum)).DefaultCastAs(t);
    }
}

struct StreamingAggAccumulator {
    StreamingAggKind kind;
    LogicalType output_type;
    int64_t count;
    __int128 sum_i128;
    double sum_f64;
    bool use_f64, has_minmax;
    Value minmax_val;
    std::unordered_map<uint64_t, std::vector<Value>> distinct_buckets;

    StreamingAggAccumulator(StreamingAggKind k, const LogicalType &out_t)
        : kind(k), output_type(out_t), count(0), sum_i128(0), sum_f64(0.0),
          use_f64(out_t.id() == LogicalTypeId::DOUBLE || out_t.id() == LogicalTypeId::FLOAT), has_minmax(false) {}

    void Update(const Value &val) {
        if (kind == StreamingAggKind::COUNT_STAR) { ++count; return; }
        if (val.IsNull()) return;
        if (kind == StreamingAggKind::COUNT_COL) { ++count; return; }
        if (kind == StreamingAggKind::COUNT_DISTINCT) {
            auto &b = distinct_buckets[static_cast<uint64_t>(val.Hash())];
            for (size_t i = 0; i < b.size(); ++i) if (Value::NotDistinctFrom(b[i], val)) return;
            b.push_back(val.Copy()); ++count; return;
        }
        ++count;
        if (kind == StreamingAggKind::SUM) {
            __int128 i128 = 0;
            if (!use_f64 && ValueToInt128(val, i128)) sum_i128 += i128;
            else { if (!use_f64) { use_f64 = true; sum_f64 = static_cast<double>(sum_i128); } sum_f64 += val.GetValue<double>(); }
        } else if (kind == StreamingAggKind::AVG) {
            __int128 i128 = 0; sum_f64 += ValueToInt128(val, i128) ? static_cast<double>(i128) : val.GetValue<double>();
        } else if (kind == StreamingAggKind::MIN && (!has_minmax || val < minmax_val)) {
            minmax_val = val.Copy(); has_minmax = true;
        } else if (kind == StreamingAggKind::MAX && (!has_minmax || minmax_val < val)) {
            minmax_val = val.Copy(); has_minmax = true;
        }
    }

    Value Finalize() const {
        if (kind == StreamingAggKind::COUNT_STAR || kind == StreamingAggKind::COUNT_COL ||
            kind == StreamingAggKind::COUNT_DISTINCT) return Value::BIGINT(count);
        if (kind == StreamingAggKind::SUM) {
            if (count == 0) return Value(output_type);
            if (use_f64) return output_type.id() == LogicalTypeId::FLOAT ? Value::FLOAT(static_cast<float>(sum_f64)) : Value::DOUBLE(sum_f64);
            return Int128ToTypedValue(sum_i128, output_type);
        }
        if (kind == StreamingAggKind::AVG) return count == 0 ? Value(output_type) : Value::DOUBLE(sum_f64 / static_cast<double>(count));
        if (!has_minmax) return Value(output_type);
        return minmax_val.type() == output_type ? minmax_val.Copy() : minmax_val.DefaultCastAs(output_type);
    }
};

void CopyCollection(const ColumnDataCollection &src, ColumnDataCollection &dst) {
    ColumnDataScanState ss; src.InitializeScan(ss);
    DataChunk ch; src.InitializeScanChunk(ch);
    while (src.Scan(ss, ch)) if (ch.size() > 0) dst.Append(ch);
}

void ExecuteFilterStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    vector<unique_ptr<ExpressionExecutor>> pex;
    for (size_t p = 0; p < st.predicates.size(); ++p) pex.push_back(make_uniq<ExpressionExecutor>(ctx, *st.predicates[p]));
    ColumnDataScanState ss; in.InitializeScan(ss);
    DataChunk ic, oc; in.InitializeScanChunk(ic); oc.Initialize(ctx, st.output_types);
    SelectionVector sa(STANDARD_VECTOR_SIZE), sb(STANDARD_VECTOR_SIZE);
    while (in.Scan(ss, ic)) {
        idx_t n = ic.size(); if (n == 0) continue;
        SelectionVector *cur = nullptr, *nxt = &sa;
        for (size_t p = 0; p < pex.size() && n > 0; ++p) {
            n = pex[p]->SelectExpression(ic, *nxt, optional_ptr<SelectionVector>(cur), n);
            cur = nxt; nxt = (nxt == &sa) ? &sb : &sa;
        }
        if (n == 0) continue;
        oc.Reset();
        const idx_t nc = !st.projection_map.empty() ? st.projection_map.size() : ic.ColumnCount();
        for (idx_t c = 0; c < nc; ++c) {
            const idx_t sc = !st.projection_map.empty() ? st.projection_map[c] : c;
            if (cur) oc.data[c].Slice(ic.data[sc], *cur, n); else oc.data[c].Reference(ic.data[sc]);
        }
        oc.SetCardinality(n); oc.Flatten(); out.Append(oc);
    }
}

void ExecuteProjectionStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    ExpressionExecutor ex(ctx, st.projections);
    ColumnDataScanState ss; in.InitializeScan(ss);
    DataChunk ic, oc; in.InitializeScanChunk(ic); oc.Initialize(ctx, st.output_types);
    while (in.Scan(ss, ic)) {
        if (ic.size() == 0) continue;
        oc.Reset(); ex.Execute(ic, oc); oc.Flatten(); out.Append(oc);
    }
}

void ExecuteLimitStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    const idx_t skip = st.offset > 0 ? static_cast<idx_t>(st.offset) : 0;
    const bool has_lim = st.limit >= 0;
    const idx_t max_e = has_lim ? static_cast<idx_t>(st.limit) : 0;
    if (has_lim && max_e == 0) return;
    ColumnDataScanState ss; in.InitializeScan(ss);
    DataChunk ic, oc; in.InitializeScanChunk(ic); oc.Initialize(ctx, st.output_types);
    idx_t seen = 0, emitted = 0;
    while (in.Scan(ss, ic)) {
        const idx_t n = ic.size(); if (n == 0) continue;
        if (seen + n <= skip) { seen += n; continue; }
        const idx_t start = seen < skip ? (skip - seen) : 0;
        idx_t take = n - start;
        if (has_lim && emitted + take > max_e) take = max_e - emitted;
        seen += n; if (take == 0) break;
        oc.Reset();
        if (start == 0 && take == n) { for (idx_t c = 0; c < ic.ColumnCount(); ++c) oc.data[c].Reference(ic.data[c]); }
        else {
            SelectionVector sel(take); for (idx_t i = 0; i < take; ++i) sel.set_index(i, start + i);
            for (idx_t c = 0; c < ic.ColumnCount(); ++c) oc.data[c].Slice(ic.data[c], sel, take);
        }
        oc.SetCardinality(take); oc.Flatten(); out.Append(oc);
        if (has_lim && (emitted += take) >= max_e) break;
    }
}

void ExecuteDistinctStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    const bool ht = !st.distinct_targets.empty();
    unique_ptr<ExpressionExecutor> tex; vector<LogicalType> tt;
    if (ht) { tex = make_uniq<ExpressionExecutor>(ctx, st.distinct_targets); for (size_t i = 0; i < st.distinct_targets.size(); ++i) tt.push_back(st.distinct_targets[i]->return_type); }
    ColumnDataScanState ss; in.InitializeScan(ss);
    DataChunk ic, kc, oc; in.InitializeScanChunk(ic); if (ht) kc.Initialize(ctx, tt); oc.Initialize(ctx, st.output_types);
    std::vector<std::vector<Value>> seen; std::unordered_map<uint64_t, std::vector<size_t>> buckets;
    SelectionVector keep(STANDARD_VECTOR_SIZE);
    while (in.Scan(ss, ic)) {
        const idx_t n = ic.size(); if (n == 0) continue;
        DataChunk *ksrc = &ic;
        if (ht) { kc.Reset(); tex->Execute(ic, kc); ksrc = &kc; }
        idx_t kn = 0;
        for (idx_t r = 0; r < n; ++r) {
            std::vector<Value> tup; tup.reserve(ksrc->ColumnCount());
            for (idx_t c = 0; c < ksrc->ColumnCount(); ++c) tup.push_back(ksrc->GetValue(c, r));
            auto &b = buckets[HashValueTuple(tup)]; bool dup = false;
            for (size_t j = 0; j < b.size(); ++j) if (ValueTupleNotDistinct(seen[b[j]], tup)) { dup = true; break; }
            if (!dup) { b.push_back(seen.size()); seen.push_back(std::move(tup)); keep.set_index(kn++, r); }
        }
        if (kn > 0) {
            oc.Reset();
            for (idx_t c = 0; c < ic.ColumnCount(); ++c) oc.data[c].Slice(ic.data[c], keep, kn);
            oc.SetCardinality(kn); oc.Flatten(); out.Append(oc);
        }
    }
}

void ExecuteOrderOrTopNStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    const size_t no = st.orders.size(); vector<LogicalType> kt; ExpressionExecutor kex(ctx);
    for (size_t i = 0; i < no; ++i) { kex.AddExpression(*st.orders[i].expression); kt.push_back(st.orders[i].expression->return_type); }
    ColumnDataScanState ss; in.InitializeScan(ss);
    DataChunk ic, kc; in.InitializeScanChunk(ic); if (no > 0) kc.Initialize(ctx, kt);
    std::vector<std::vector<Value>> rows, keys;
    const bool hp = !st.order_projections.empty();
    const idx_t ocols = hp ? st.order_projections.size() : in.ColumnCount();
    while (in.Scan(ss, ic)) {
        if (ic.size() == 0) continue;
        if (no > 0) { kc.Reset(); kex.Execute(ic, kc); }
        for (idx_t r = 0; r < ic.size(); ++r) {
            std::vector<Value> row, kr;
            for (idx_t c = 0; c < ocols; ++c) row.push_back(ic.GetValue(hp ? st.order_projections[c] : c, r));
            for (size_t k = 0; k < no; ++k) kr.push_back(kc.GetValue(k, r));
            rows.push_back(std::move(row)); keys.push_back(std::move(kr));
        }
    }
    if (rows.empty()) return;
    std::vector<size_t> ord(rows.size()); std::iota(ord.begin(), ord.end(), static_cast<size_t>(0));
    if (no > 0) {
        std::stable_sort(ord.begin(), ord.end(), [&](size_t l, size_t r) {
            for (size_t k = 0; k < no; ++k) {
                const Value &a = keys[l][k], &b = keys[r][k];
                const bool an = a.IsNull(), bn = b.IsNull();
                if (an || bn) { if (an && bn) continue; return (st.orders[k].null_order == OrderByNullType::NULLS_FIRST) ? an : bn; }
                if (a == b) continue;
                return (st.orders[k].type == OrderType::DESCENDING) ? (b < a) : (a < b);
            }
            return false;
        });
    }
    const size_t start = st.offset > 0 ? static_cast<size_t>(st.offset) : 0;
    if (start >= rows.size()) return;
    const size_t end = (st.limit >= 0 && static_cast<size_t>(st.limit) < rows.size() - start) ? (start + st.limit) : rows.size();
    DataChunk oc; oc.Initialize(ctx, st.output_types);
    for (size_t pos = start; pos < end;) {
        const idx_t b = static_cast<idx_t>(std::min<size_t>(STANDARD_VECTOR_SIZE, end - pos));
        oc.Reset();
        for (idx_t r = 0; r < b; ++r) {
            const auto &row = rows[ord[pos + r]];
            for (idx_t c = 0; c < ocols; ++c) oc.SetValue(c, r, row[c]);
        }
        oc.SetCardinality(b); out.Append(oc); pos += b;
    }
}

void ExecuteAggregateStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    const size_t ng = st.group_exprs.size(), na = st.aggregates.size();
    unique_ptr<ExpressionExecutor> gex; vector<LogicalType> gt, ait;
    if (ng > 0) { gex = make_uniq<ExpressionExecutor>(ctx, st.group_exprs); for (size_t g = 0; g < ng; ++g) gt.push_back(st.group_exprs[g]->return_type); }
    vector<unique_ptr<ExpressionExecutor>> aex;
    for (size_t a = 0; a < na; ++a) {
        if (st.aggregates[a].input_expr) { aex.push_back(make_uniq<ExpressionExecutor>(ctx, *st.aggregates[a].input_expr)); ait.push_back(st.aggregates[a].input_expr->return_type); }
        else { aex.push_back(unique_ptr<ExpressionExecutor>()); ait.push_back(LogicalType::SQLNULL); }
    }
    struct GE { std::vector<Value> keys; std::vector<StreamingAggAccumulator> accs; };
    std::vector<GE> groups; std::unordered_map<uint64_t, std::vector<size_t>> buckets;
    auto mk = [&](const std::vector<Value> &ks) -> size_t {
        groups.emplace_back(); groups.back().keys = ks;
        for (size_t a = 0; a < na; ++a) groups.back().accs.emplace_back(st.aggregates[a].kind, st.aggregates[a].output_type);
        return groups.size() - 1;
    };
    if (ng == 0) mk(std::vector<Value>());
    ColumnDataScanState ss; in.InitializeScan(ss);
    DataChunk ic, gc; in.InitializeScanChunk(ic); if (ng > 0) gc.Initialize(ctx, gt);
    vector<unique_ptr<Vector>> avecs(na);
    while (in.Scan(ss, ic)) {
        if (ic.size() == 0) continue;
        if (ng > 0) { gc.Reset(); gex->Execute(ic, gc); }
        for (size_t a = 0; a < na; ++a) if (aex[a]) { avecs[a] = make_uniq<Vector>(ait[a]); aex[a]->ExecuteExpression(ic, *avecs[a]); }
        for (idx_t r = 0; r < ic.size(); ++r) {
            size_t gi = 0;
            if (ng > 0) {
                std::vector<Value> kr; for (size_t g = 0; g < ng; ++g) kr.push_back(gc.GetValue(g, r));
                auto &b = buckets[HashValueTuple(kr)]; bool found = false;
                for (size_t j = 0; j < b.size(); ++j) if (ValueTupleNotDistinct(groups[b[j]].keys, kr)) { gi = b[j]; found = true; break; }
                if (!found) { gi = mk(kr); b.push_back(gi); }
            }
            for (size_t a = 0; a < na; ++a) {
                groups[gi].accs[a].Update(st.aggregates[a].kind == StreamingAggKind::COUNT_STAR ? Value() : avecs[a]->GetValue(r));
            }
        }
    }
    DataChunk oc; oc.Initialize(ctx, st.output_types);
    for (size_t pos = 0; pos < groups.size();) {
        const idx_t b = static_cast<idx_t>(std::min<size_t>(STANDARD_VECTOR_SIZE, groups.size() - pos));
        oc.Reset();
        for (idx_t r = 0; r < b; ++r) {
            const GE &e = groups[pos + r];
            for (size_t g = 0; g < ng; ++g) oc.SetValue(g, r, e.keys[g]);
            for (size_t a = 0; a < na; ++a) oc.SetValue(ng + a, r, e.accs[a].Finalize());
        }
        oc.SetCardinality(b); out.Append(oc); pos += b;
    }
}

void ExecuteStreamingStages(ClientContext &ctx, const ColumnDataCollection &in,
                            const vector<FragmentStreamingStage> &stages, ColumnDataCollection &final_out) {
    if (stages.empty()) { CopyCollection(in, final_out); return; }
    const ColumnDataCollection *cur = &in;
    unique_ptr<ColumnDataCollection> mid;
    for (size_t i = 0; i < stages.size(); ++i) {
        unique_ptr<ColumnDataCollection> nxt;
        ColumnDataCollection *dst = &final_out;
        if (i + 1 < stages.size()) { nxt = make_uniq<ColumnDataCollection>(ctx, stages[i].output_types); dst = nxt.get(); }
        switch (stages[i].kind) {
        case StreamingStageKind::PASSTHROUGH: CopyCollection(*cur, *dst); break;
        case StreamingStageKind::FILTER: ExecuteFilterStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::PROJECTION: ExecuteProjectionStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::AGGREGATE: ExecuteAggregateStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::ORDER:
        case StreamingStageKind::TOP_N: ExecuteOrderOrTopNStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::LIMIT: ExecuteLimitStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::DISTINCT: ExecuteDistinctStage(ctx, *cur, stages[i], *dst); break;
        default: throw InternalException("Unsupported FragmentStreamingStage kind");
        }
        if (nxt) { mid = std::move(nxt); cur = mid.get(); }
    }
}

void ScanLeafSourceIntoCollection(ExecutionContext &exec_ctx, const FragmentLeafSourceSpec &leaf_spec,
                                  ColumnDataCollection &out_collection) {
    if (!leaf_spec.table_function.function) throw InternalException("PhysicalGpuFragmentSource missing table scan function");
    unique_ptr<GlobalTableFunctionState> gs; unique_ptr<LocalTableFunctionState> ls;
    TableFunctionInitInput init_in(leaf_spec.bind_data.get(), leaf_spec.column_ids, leaf_spec.projection_ids, leaf_spec.table_filters.get());
    if (leaf_spec.table_function.init_global) gs = leaf_spec.table_function.init_global(exec_ctx.client, init_in);
    if (leaf_spec.table_function.init_local) ls = leaf_spec.table_function.init_local(exec_ctx, init_in, gs.get());
    DataChunk ch; ch.Initialize(exec_ctx.client, leaf_spec.scan_types);
    for (;;) {
        ch.Reset();
        TableFunctionInput tf_in(leaf_spec.bind_data.get(), ls.get(), gs.get());
        leaf_spec.table_function.function(exec_ctx.client, tf_in, ch);
        if (ch.size() == 0) break;
        ch.Flatten(); out_collection.Append(ch);
    }
}

void ResolveStageExpressions(ColumnBindingResolver &res, FragmentStreamingStage &st) {
    for (size_t i = 0; i < st.predicates.size(); ++i) res.VisitExpression(&st.predicates[i]);
    for (size_t i = 0; i < st.projections.size(); ++i) res.VisitExpression(&st.projections[i]);
    for (size_t i = 0; i < st.group_exprs.size(); ++i) res.VisitExpression(&st.group_exprs[i]);
    for (size_t i = 0; i < st.aggregates.size(); ++i) if (st.aggregates[i].input_expr) res.VisitExpression(&st.aggregates[i].input_expr);
    for (size_t i = 0; i < st.orders.size(); ++i) res.VisitExpression(&st.orders[i].expression);
    for (size_t i = 0; i < st.distinct_targets.size(); ++i) res.VisitExpression(&st.distinct_targets[i]);
}

// ============================================================================
// SC-18c Zero-Allocation <500us VRAM Pre-Check, Typed GpuVramBudgetExceeded &
// Direct DictionaryVector Profile Telemetry
// ============================================================================

uint64_t QueryLiveVramBudgetZeroAlloc(int32_t device_id, uint64_t &live_bytes_out) {
    live_bytes_out = 0ULL;
    uint64_t budget = 0ULL;
    if (const char *raw = std::getenv("TENZZA_VRAM_BUDGET_MB")) {
        char *endp = nullptr;
        const unsigned long long mb = std::strtoull(raw, &endp, 10);
        if (endp && endp != raw && mb > 0ULL) budget = static_cast<uint64_t>(mb) * (1ULL << 20);
    }
    if (IsPrimitivesEngineLoadedNow()) {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (papi.mem_arbitrator_stats) {
            TenzzaMemoryArbitratorStats st; std::memset(&st, 0, sizeof(st));
            if (papi.mem_arbitrator_stats(device_id, &st) == TENZZA_PRIM_OK) {
                live_bytes_out = st.store_live_bytes + st.query_live_bytes + st.scratch_live_bytes;
                if (st.effective_budget_bytes > 0ULL && (budget == 0ULL || st.effective_budget_bytes < budget)) {
                    budget = st.effective_budget_bytes;
                }
            }
        }
    }
    return budget;
}

uint64_t EstimateTypesRowBytes(const vector<LogicalType> &types) {
    uint64_t rb = 0ULL;
    for (size_t i = 0u; i < types.size(); ++i) {
        const LogicalTypeId id = types[i].id();
        rb += (id == LogicalTypeId::BOOLEAN || id == LogicalTypeId::TINYINT || id == LogicalTypeId::UTINYINT) ? 1ULL
              : (id == LogicalTypeId::SMALLINT || id == LogicalTypeId::USMALLINT) ? 2ULL
              : (id == LogicalTypeId::INTEGER || id == LogicalTypeId::UINTEGER || id == LogicalTypeId::FLOAT || id == LogicalTypeId::DATE) ? 4ULL
              : (id == LogicalTypeId::HUGEINT || id == LogicalTypeId::UHUGEINT || id == LogicalTypeId::UUID) ? 16ULL
              : (id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BLOB) ? 36ULL : 8ULL;
    }
    return std::max<uint64_t>(8ULL, rb);
}

uint64_t EstimateNodeInputRowsZeroAlloc(const ExecNode &node, int depth) {
    if (depth > 32) return node.est_stats.est_rows;
    uint64_t est = node.est_stats.est_rows;
    if (node.has_estimated_cardinality && node.estimated_cardinality > est) est = node.estimated_cardinality;
    if (node.kind == ExecNodeKind::SEQ_SCAN && node.bind_data) {
        const bool has_scan_filter =
            !node.expressions.empty() || (node.table_filters && !node.table_filters->filters.empty());
        if (!has_scan_filter || est == 0ULL) {
            if (const auto *ts = dynamic_cast<const TableScanBindData *>(node.bind_data.get())) {
                if (ts->table.IsDuckTable()) {
                    est = std::max<uint64_t>(est, static_cast<uint64_t>(
                        const_cast<TableCatalogEntry &>(ts->table).Cast<DuckTableEntry>().GetStorage().GetTotalRows()));
                }
            }
        }
        return est;
    }
    if (node.kind == ExecNodeKind::CHUNK_GET) return node.inline_collection ? static_cast<uint64_t>(node.inline_collection->Count()) : est;
    if ((node.kind == ExecNodeKind::FILTER || node.kind == ExecNodeKind::PROJECTION ||
         node.kind == ExecNodeKind::ORDER_BY || node.kind == ExecNodeKind::WINDOW) &&
        !node.children.empty() && node.children[0]) {
        const uint64_t cr = EstimateNodeInputRowsZeroAlloc(*node.children[0], depth + 1);
        if (est == 0ULL || (node.kind != ExecNodeKind::FILTER && cr > est)) est = cr;
        return est;
    }
    if ((node.kind == ExecNodeKind::LIMIT || node.kind == ExecNodeKind::TOP_N) && node.has_limit && node.limit_val >= 0 &&
        (est == 0ULL || static_cast<uint64_t>(node.limit_val) < est)) return static_cast<uint64_t>(node.limit_val);
    if (node.kind == ExecNodeKind::CROSS_PRODUCT && node.children.size() >= 2u && node.children[0] && node.children[1]) {
        const uint64_t l = EstimateNodeInputRowsZeroAlloc(*node.children[0], depth + 1);
        const uint64_t r = EstimateNodeInputRowsZeroAlloc(*node.children[1], depth + 1);
        if (l > 0ULL && r > 0ULL) est = std::max<uint64_t>(est, (l > UINT64_MAX / r) ? UINT64_MAX : (l * r));
    }
    return est;
}

bool IsIndivisibleBreakerNode(const ExecNode &node) {
    if (node.kind == ExecNodeKind::ORDER_BY || node.kind == ExecNodeKind::CROSS_PRODUCT ||
        node.kind == ExecNodeKind::SET_OP || node.kind == ExecNodeKind::DELIM_JOIN ||
        node.kind == ExecNodeKind::ANY_JOIN || node.kind == ExecNodeKind::ASOF_JOIN) return true;
    if (node.kind == ExecNodeKind::WINDOW && !node.has_qualify_topk) {
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (node.expressions[i] && node.expressions[i]->expression_class == ExpressionClass::BOUND_WINDOW &&
                !node.expressions[i]->Cast<BoundWindowExpression>().partitions.empty()) return false;
        }
        return !node.expressions.empty();
    }
    return false;
}

bool SubtreeHasSelectiveReduction(const ExecNode &node, int depth) {
    if (depth > 32) return false;
    if (node.kind == ExecNodeKind::FILTER || node.kind == ExecNodeKind::AGGREGATE ||
        node.kind == ExecNodeKind::DISTINCT || node.kind == ExecNodeKind::LIMIT ||
        node.kind == ExecNodeKind::TOP_N) return true;
    if (node.kind == ExecNodeKind::SEQ_SCAN || node.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        if (!node.expressions.empty() || (node.table_filters && !node.table_filters->filters.empty())) return true;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && SubtreeHasSelectiveReduction(*node.children[i], depth + 1)) return true;
    }
    return false;
}

bool InspectIndivisibleBreakerPrecheckRecursive(const ExecNode &node, uint64_t budget, bool under_limit,
                                                int depth, uint64_t &req_out, std::string &reason_out) {
    if (depth > 48) return false;
    if (node.phys_plan.skip_gpu_over_vram) {
        req_out = std::max<uint64_t>(std::max<uint64_t>(node.phys_plan.estimated_vram_bytes, node.est_stats.est_vram_bytes), budget + 1ULL);
        reason_out = "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET (selector skip_gpu_over_vram)";
        return true;
    }
    const bool next_under_limit =
        under_limit || ((node.kind == ExecNodeKind::LIMIT || node.kind == ExecNodeKind::TOP_N) &&
                        node.has_limit && node.limit_val >= 0);
    if (budget > 0ULL && IsIndivisibleBreakerNode(node)) {
        const bool skip_check =
            (node.kind == ExecNodeKind::ORDER_BY && under_limit) ||
            SubtreeHasSelectiveReduction(node, 0);
        if (!skip_check) {
            uint64_t est = std::max<uint64_t>(node.phys_plan.estimated_vram_bytes, node.est_stats.est_vram_bytes);
            const uint64_t rows = EstimateNodeInputRowsZeroAlloc(node, 0);
            const uint64_t mul = EstimateTypesRowBytes(node.output_types) * 3ULL;
            if (rows > 0ULL) est = std::max<uint64_t>(est, (rows > UINT64_MAX / mul) ? UINT64_MAX : (rows * mul));
            if (est > budget) {
                req_out = est;
                reason_out = "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET: required=" + std::to_string(est) +
                             " bytes, budget=" + std::to_string(budget) + " bytes";
                return true;
            }
        }
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && InspectIndivisibleBreakerPrecheckRecursive(*node.children[i], budget, next_under_limit, depth + 1, req_out, reason_out)) {
            return true;
        }
    }
    return false;
}

bool HasPrecheckCandidateRecursive(const ExecNode &node, bool under_limit, int depth) {
    if (depth > 48) return false;
    if (node.phys_plan.skip_gpu_over_vram) return true;
    const bool next_under_limit =
        under_limit || ((node.kind == ExecNodeKind::LIMIT || node.kind == ExecNodeKind::TOP_N) &&
                        node.has_limit && node.limit_val >= 0);
    if (IsIndivisibleBreakerNode(node)) {
        const bool skip_check =
            (node.kind == ExecNodeKind::ORDER_BY && under_limit) ||
            SubtreeHasSelectiveReduction(node, 0);
        if (!skip_check) return true;
    }
    for (size_t i = 0u; i < node.children.size(); ++i) {
        if (node.children[i] && HasPrecheckCandidateRecursive(*node.children[i], next_under_limit, depth + 1)) {
            return true;
        }
    }
    return false;
}

bool CheckIndivisibleBreakerVramPrecheck(const ExecNode &root, int32_t device_id, uint64_t &req_out,
                                         uint64_t &budget_out, std::string &reason_out, uint64_t &planning_us_out) {
    req_out = 0ULL; budget_out = 0ULL; reason_out.clear(); planning_us_out = 0ULL;
    if (!HasPrecheckCandidateRecursive(root, false, 0)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t live = 0ULL;
    budget_out = QueryLiveVramBudgetZeroAlloc(device_id, live);
    const bool skip = InspectIndivisibleBreakerPrecheckRecursive(root, budget_out, false, 0, req_out, reason_out);
    planning_us_out = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
    return skip;
}

GpuVramBudgetExceeded MakeTypedVramBudgetExceeded(int32_t device_id, const std::string &raw_msg) {
    uint64_t live = 0ULL;
    const uint64_t budget = QueryLiveVramBudgetZeroAlloc(device_id, live);
    std::string msg = raw_msg;
    if (msg.find("GpuVramBudgetExceeded") == std::string::npos) msg = "GpuVramBudgetExceeded: " + msg;
    if (msg.find("GPU_VRAM_OOM") == std::string::npos) msg = "GPU_VRAM_OOM / " + msg;
    return GpuVramBudgetExceeded(std::max<uint64_t>(live + 1ULL, budget + 1ULL), budget, msg);
}

GpuProfileSnapshot BuildSingleNodeProfileSnapshot(const char *op_name, const char *variant,
                                                  const char *fb_reason, double elapsed_ms,
                                                  uint64_t rows_in, uint64_t rows_out,
                                                  const shared_ptr<TenzzaStorageStatsState> &ss,
                                                  bool precheck_skip = false, uint64_t planning_us = 0ULL) {
    GpuProfileSnapshot snap; snap.valid = true; snap.total_ms = elapsed_ms;
    snap.plan_telemetry.vram_precheck_skipped = precheck_skip;
    snap.plan_telemetry.vram_precheck_us = planning_us;
    snap.plan_telemetry.planning_us = planning_us;
    TenzzaProfilerNodeRecord nr; std::memset(&nr, 0, sizeof(nr));
    nr.node_id = 1u; nr.host_ms = elapsed_ms; nr.rows_in = rows_in; nr.rows_out = rows_out;
    std::snprintf(nr.op_name, sizeof(nr.op_name), "%s", op_name);
    std::snprintf(nr.chosen_variant, sizeof(nr.chosen_variant), "%s", variant);
    if (fb_reason && fb_reason[0] != '\0') std::snprintf(nr.fallback_or_miss_reason, sizeof(nr.fallback_or_miss_reason), "%s", fb_reason);
    if (ss) {
        const int64_t pr = ss->rg_pruned.load(std::memory_order_relaxed), ld = ss->rg_loaded.load(std::memory_order_relaxed);
        nr.rg_pruned = pr > 0 ? static_cast<uint32_t>(pr) : 0u;
        nr.rg_total = (pr + ld) > 0 ? static_cast<uint32_t>(pr + ld) : 0u;
    }
    snap.nodes.push_back(nr);
    snap.json = FormatGpuProfileJson(snap);
    snap.text = FormatGpuProfileText(snap);
    snap.compact_tree = FormatGpuProfileCompactSummary(snap);
    return snap;
}

TenzzaClientContextState *ResolveEffectiveHookState(ClientContext &ctx,
                                                    const shared_ptr<TenzzaClientContextState> &member_hs,
                                                    shared_ptr<TenzzaClientContextState> &pin_out) {
    if (member_hs) return member_hs.get();
    if (ctx.registered_state) {
        pin_out = ctx.registered_state->Get<TenzzaClientContextState>("tenzza_optimizer_hook");
        return pin_out.get();
    }
    return nullptr;
}

void PublishSc18cTelemetryToProfile(TenzzaClientContextState *hs, const DictVectorEmitTelemetry &dt,
                                    bool precheck_skip, uint64_t planning_us, double elapsed_ms,
                                    uint64_t rows_out, bool oom_fb, const char *fb_reason,
                                    const string &cur_json, const string &cur_text, string &compact_out) {
    if (!hs) return;
    string pj = cur_json, pt = cur_text;
    const bool has_ev = precheck_skip || oom_fb || dt.dict_vector_cols_emitted > 0ULL || dt.dict_vector_overcap_fallbacks > 0ULL;
    if (pj.empty() && !has_ev) return;
    if (pj.empty()) {
        auto snap = BuildSingleNodeProfileSnapshot((precheck_skip || oom_fb) ? "CPU_FALLBACK" : "GPU_EMIT",
                                                   (precheck_skip || oom_fb) ? "cpu_fallback" : "direct_emit",
                                                   fb_reason, elapsed_ms, 0ULL, rows_out,
                                                   shared_ptr<TenzzaStorageStatsState>(), precheck_skip, planning_us);
        pj = std::move(snap.json); pt = std::move(snap.text); compact_out = std::move(snap.compact_tree);
    }
    const size_t cpos = pj.rfind('}');
    if (cpos != string::npos) {
        string extra;
        if (pj.find("\"dict_vector_cols_emitted\"") == string::npos) {
            extra += ",\"dict_vector_cols_emitted\":" + std::to_string(dt.dict_vector_cols_emitted);
            extra += ",\"dict_vector_overcap_fallbacks\":" + std::to_string(dt.dict_vector_overcap_fallbacks);
        }
        if (pj.find("\"vram_precheck_skipped\"") == string::npos) {
            extra += ",\"vram_precheck_skipped\":" + string(precheck_skip ? "true" : "false");
        }
        if (pj.find("\"planning_us\"") == string::npos) {
            extra += ",\"planning_us\":" + std::to_string(planning_us);
        }
        if (!extra.empty()) pj.insert(cpos, extra);
        hs->SetLastProfile(std::move(pj), std::move(pt));
    }
}

void RecordVramRejectOrFallbackHook(TenzzaClientContextState *hs, TenzzaExecutionMode mode, bool fallback,
                                    bool from_precheck, const string &what, idx_t phys_children) {
    if (!hs) return;
    if (fallback) {
        hs->RecordCpuFallbackExecution();
        hs->RecordSupportDecision(mode, "duckdb",
                                  TenzzaSupportDecision(false, TenzzaSupportCode::MEMORY_ADMISSION_REJECTED,
                                                        string(from_precheck ? "VRAM_PRECHECK CPU fallback: "
                                                                             : "GpuVramBudgetExceeded CPU fallback: ") + what),
                                  phys_children);
        hs->RecordExecutionPath("duckdb_fallback", from_precheck ? "vram_precheck_cpu_fallback" : "gpu_oom_cpu_fallback");
        hs->RecordPhysicalVariant("cpu_fallback");
    } else {
        hs->RecordSupportDecision(mode, "none",
                                  TenzzaSupportDecision(false, TenzzaSupportCode::MEMORY_ADMISSION_REJECTED, what),
                                  phys_children);
        hs->RecordNativeError(what);
    }
}

struct GpuFragmentLeafGlobalSourceState : public GlobalSourceState {
    GpuFragmentLeafGlobalSourceState(ClientContext &ctx, const vector<LogicalType> &types)
        : init_done(false), used_cpu_fallback(false), use_direct_emit_cursor(false), output(ctx, types) {}
    ~GpuFragmentLeafGlobalSourceState() override { direct_emit_cursor.Reset(); }
    idx_t MaxThreads() override { return 1; }
    std::mutex init_mu, emit_mu;
    std::atomic<bool> init_done;
    std::exception_ptr init_error;
    bool used_cpu_fallback, use_direct_emit_cursor;
    DirectResultEmitCursor direct_emit_cursor;
    ColumnDataCollection output;
    ColumnDataScanState scan_state;
};

struct GpuFragmentOperatorGlobalSinkState : public GlobalSinkState {
    GpuFragmentOperatorGlobalSinkState(ClientContext &ctx, const vector<LogicalType> &in_t, const vector<LogicalType> &out_t)
        : input_collection(ctx, in_t), output_collection(ctx, out_t), ingested_rows(0),
          morsel_batches_ingested(0), finalized(false), used_cpu_fallback(false), use_direct_emit_cursor(false) {}
    ~GpuFragmentOperatorGlobalSinkState() override { direct_emit_cursor.Reset(); }
    std::mutex mu;
    ColumnDataCollection input_collection, output_collection;
    DirectResultEmitCursor direct_emit_cursor;
    idx_t ingested_rows;
    uint64_t morsel_batches_ingested;
    bool finalized, used_cpu_fallback, use_direct_emit_cursor;
};

struct GpuFragmentOperatorLocalSinkState : public LocalSinkState {
    GpuFragmentOperatorLocalSinkState(ClientContext &ctx, const vector<LogicalType> &in_t)
        : local_input(ctx, in_t), pending_morsel_rows(0ULL) {}
    ColumnDataCollection local_input;
    uint64_t pending_morsel_rows;
};

struct GpuFragmentOperatorGlobalSourceState : public GlobalSourceState {
    GpuFragmentOperatorGlobalSourceState() : scan_initialized(false) {}
    idx_t MaxThreads() override { return 1; }
    bool scan_initialized;
    ColumnDataScanState scan_state;
};

} // namespace

bool IsFragmentForceCpuFallbackEnabled() {
    return IsTruthyEnvValue(std::getenv("FORCE_CPU_FALLBACK")) ||
           IsTruthyEnvValue(std::getenv("TENZZA_GPU_SUBTREE_FORCE_CPU_FALLBACK"));
}

// ============================================================================
// LogicalGpuFragment
// ============================================================================

LogicalGpuFragment::LogicalGpuFragment(vector<ColumnBinding> ob, vector<LogicalType> ot, idx_t er,
                                       shared_ptr<FragmentPlan> fp, shared_ptr<FragmentLeafSourceSpec> ls,
                                       shared_ptr<TenzzaClientContextState> hs)
    : output_bindings(std::move(ob)), output_types(std::move(ot)), estimated_rows(er),
      fragment_plan(std::move(fp)), leaf_spec(std::move(ls)), hook_state(std::move(hs)) {
    types = output_types; has_estimated_cardinality = true; estimated_cardinality = estimated_rows;
}

LogicalGpuFragment::LogicalGpuFragment(vector<ColumnBinding> ob, vector<LogicalType> ot, idx_t er,
                                       shared_ptr<FragmentPlan> fp, shared_ptr<FragmentStreamingOpSpec> ss,
                                       unique_ptr<LogicalOperator> ch, shared_ptr<TenzzaClientContextState> hs)
    : output_bindings(std::move(ob)), output_types(std::move(ot)), estimated_rows(er),
      fragment_plan(std::move(fp)), streaming_spec(std::move(ss)), hook_state(std::move(hs)) {
    types = output_types; has_estimated_cardinality = true; estimated_cardinality = estimated_rows;
    if (ch) children.push_back(std::move(ch));
}

PhysicalOperator &LogicalGpuFragment::CreatePlan(ClientContext &ctx, PhysicalPlanGenerator &planner) {
    const PhysicalFragmentFactory *f = GetPhysicalFragmentFactory();
    if (!f) throw InternalException("Tenzza PhysicalFragmentFactory not registered");
    return f->CreatePhysicalFragment(ctx, planner, *this);
}

vector<ColumnBinding> LogicalGpuFragment::GetColumnBindings() { return output_bindings; }

void LogicalGpuFragment::ResolveColumnBindings(ColumnBindingResolver &res, vector<ColumnBinding> &bindings) {
    if (!children.empty()) {
        for (size_t i = 0; i < children.size(); ++i) res.VisitOperator(*children[i]);
        if (streaming_spec && !streaming_spec->stages.empty()) ResolveStageExpressions(res, streaming_spec->stages[0]);
    }
    bindings = output_bindings;
}

vector<idx_t> LogicalGpuFragment::GetTableIndex() const {
    vector<idx_t> res;
    for (size_t i = 0; i < output_bindings.size(); ++i) {
        if (std::find(res.begin(), res.end(), output_bindings[i].table_index) == res.end()) {
            res.push_back(output_bindings[i].table_index);
        }
    }
    return res;
}

idx_t LogicalGpuFragment::EstimateCardinality(ClientContext & /*ctx*/) { return estimated_rows; }
string LogicalGpuFragment::GetName() const {
    if (!children.empty()) return "TENZZA_GPU_FRAGMENT_OPERATOR";
    return (fragment_plan && fragment_plan->IsWholeQuery()) ? "TENZZA_GPU_FRAGMENT_ROOT" : "TENZZA_GPU_FRAGMENT_SOURCE";
}
string LogicalGpuFragment::GetExtensionName() const { return "tenzza"; }
void LogicalGpuFragment::ResolveTypes() { types = output_types; }

InsertionOrderPreservingMap<string> LogicalGpuFragment::ParamsToString() const {
    InsertionOrderPreservingMap<string> r;
    r["mode"] = OwnershipModeLabel(fragment_plan, children.size());
    r["backend"] = BackendLabel(fragment_plan);
    r["children"] = std::to_string(children.size());
    if (fragment_plan) {
        r["nodes"] = std::to_string(fragment_plan->NodeCount());
        if (!fragment_plan->selected_variant.empty()) r["variant"] = fragment_plan->selected_variant;
    }
    FormatLogicalFragmentExplainParams(planning_telemetry, r);
    SetParamsEstimatedCardinality(r);
    return r;
}

// ============================================================================
// PhysicalGpuFragmentSource (Childless Source: native_physical_children == 0)
// ============================================================================

class PhysicalFallbackCollectionSink : public PhysicalOperator {
public:
    PhysicalFallbackCollectionSink(PhysicalOperator &child_plan, ColumnDataCollection &target_p)
        : PhysicalOperator(PhysicalOperatorType::EXTENSION, child_plan.GetTypes(), 0), target(target_p) {
        children.push_back(child_plan);
    }
    bool IsSink() const override { return true; }
    bool ParallelSink() const override { return false; }
    bool IsSource() const override { return true; }
    bool ParallelSource() const override { return false; }
    SinkResultType Sink(ExecutionContext &ctx, DataChunk &ch, OperatorSinkInput & /*in*/) const override {
        if (ctx.client.interrupted) throw InterruptException();
        if (ch.size() > 0) target.Append(ch);
        return SinkResultType::NEED_MORE_INPUT;
    }
    SinkCombineResultType Combine(ExecutionContext &, OperatorSinkCombineInput &) const override { return SinkCombineResultType::FINISHED; }
    SinkFinalizeType Finalize(Pipeline &, Event &, ClientContext &, OperatorSinkFinalizeInput &) const override { return SinkFinalizeType::READY; }
    SourceResultType GetData(ExecutionContext &, DataChunk &ch, OperatorSourceInput &) const override { ch.SetCardinality(0); return SourceResultType::FINISHED; }
private:
    ColumnDataCollection &target;
};

struct ScopedFallbackProfilerGuard {
    ClientData &cd; shared_ptr<QueryProfiler> saved;
    explicit ScopedFallbackProfilerGuard(ClientContext &ctx) : cd(ClientData::Get(ctx)), saved(cd.profiler) {
        cd.profiler = make_shared_ptr<QueryProfiler>(ctx);
    }
    ~ScopedFallbackProfilerGuard() { cd.profiler = saved; }
};

void ExecuteCpuFallbackPlan(ClientContext &ctx, unique_ptr<LogicalOperator> &lplan,
                            unique_ptr<PhysicalPlan> &cached_pplan, std::mutex &pmu,
                            ColumnDataCollection &out_coll) {
    if (ctx.interrupted) throw InterruptException();
    PhysicalOperator *root_op = nullptr;
    {
        std::lock_guard<std::mutex> lk(pmu);
        if (!cached_pplan) {
            if (!lplan) throw InternalException("CPU fallback logical plan unavailable");
            PhysicalPlanGenerator gen(ctx);
            cached_pplan = gen.Plan(std::move(lplan));
        }
        root_op = &cached_pplan->Root();
    }
    ScopedFallbackProfilerGuard pguard(ctx);
    PhysicalFallbackCollectionSink sink(*root_op, out_coll);
    Executor fb_exec(ctx);
    fb_exec.Initialize(sink);
    try {
        while (!fb_exec.ExecutionIsFinished()) {
            if (ctx.interrupted) { fb_exec.CancelTasks(); throw InterruptException(); }
            const auto res = fb_exec.ExecuteTask();
            if (res == PendingExecutionResult::EXECUTION_ERROR) fb_exec.ThrowException();
            if (res == PendingExecutionResult::BLOCKED || res == PendingExecutionResult::NO_TASKS_AVAILABLE) fb_exec.WaitForTask();
        }
        if (fb_exec.HasError()) fb_exec.ThrowException();
    } catch (...) { fb_exec.CancelTasks(); fb_exec.Reset(); throw; }
    fb_exec.Reset();
}

string FormatMs3(double ms) { char b[48]; std::snprintf(b, sizeof(b), "%.3f", ms); return string(b); }

const char *ExplainNodeKindName(ExecNodeKind k) {
    static const char *const kN[] = {"SEQ_SCAN","DIRECT_STORAGE_SCAN","CHUNK_GET","DUMMY_SCAN","EMPTY_RESULT",
        "FILTER","PROJECTION","AGGREGATE","COMPARISON_JOIN","ANY_JOIN","CROSS_PRODUCT","DELIM_JOIN","DELIM_GET",
        "MATERIALIZED_CTE","CTE_REF","ORDER_BY","TOP_N","LIMIT","DISTINCT","WINDOW","SET_OP","EXPRESSION_GET","ASOF_JOIN"};
    return (static_cast<size_t>(k) < sizeof(kN) / sizeof(kN[0])) ? kN[static_cast<size_t>(k)] : "OP";
}
const char *ExplainExprTierLabel(ExprExecTier t, const std::string &var) {
    return (t == ExprExecTier::AotCompiled) ? "AOT" : ((t == ExprExecTier::E5WholeStageJit) ? "E5" : ((var == "expr.e4_microtile") ? "E4" : "E3"));
}
const char *ExplainPhysicalStrategyName(const ExecNode &n) {
    static const char *const kAgg[] = {"UngroupedFast","HashGroupedGlobal","HashGroupedPartitioned","DictLiftedGrouped","SubtreeMultiAgg","TwoStageCompressed","RollupFromCachedProducer","ChunkedVarcharGrouped"};
    static const char *const kJoin[] = {"HashJoinMaterialized","HashJoinZeroMatStar","HashJoinPartitioned","HashJoinSipPushdown","NestedLoopOrRangeJoin","AsofJoin","DelimJoin"};
    static const char *const kSort[] = {"FullRadixOrMergeSort","TopNHeapOrPartial","TinyAluFusedTopN","ChunkedVarcharTopN"};
    static const char *const kWin[] = {"GeneralPartitioned","QualifyTopK","BoundedRowsFrame","ScratchPartitioned"};
    static const char *const kScan[] = {"DuckDbChunkUpload","DuckDbResidentCompressed","DirectStorageGpuResident","DirectStorageCpuDecode","TzdbNativeCpuOrGpu"};
    const PhysicalNodePlan &p = n.phys_plan;
    if (n.kind == ExecNodeKind::AGGREGATE || n.kind == ExecNodeKind::DISTINCT) return kAgg[static_cast<size_t>(p.agg_strategy) % 8u];
    if (n.kind == ExecNodeKind::COMPARISON_JOIN || n.kind == ExecNodeKind::ANY_JOIN || n.kind == ExecNodeKind::CROSS_PRODUCT || n.kind == ExecNodeKind::DELIM_JOIN || n.kind == ExecNodeKind::ASOF_JOIN) return kJoin[static_cast<size_t>(p.join_strategy) % 7u];
    if (n.kind == ExecNodeKind::TOP_N || n.kind == ExecNodeKind::ORDER_BY) return kSort[static_cast<size_t>(p.sort_strategy) % 4u];
    if (n.kind == ExecNodeKind::WINDOW) return kWin[static_cast<size_t>(p.window_strategy) % 4u];
    if (n.kind == ExecNodeKind::SEQ_SCAN || n.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) return kScan[static_cast<size_t>(p.scan_strategy) % 5u];
    return ExplainExprTierLabel(p.expr_tier, p.selected_variant);
}
void CollectExecWhiteBoxRecursive(const ExecNode &n, int depth, std::string &strats_out, const ExecNode *&primary_out, int &best_score) {
    if (depth > 64) return;
    const PhysicalNodePlan &p = n.phys_plan;
    if (p.cost_selected) {
        if (!strats_out.empty()) strats_out.append("; ");
        strats_out.append(ExplainNodeKindName(n.kind)).append(":").append(ExplainPhysicalStrategyName(n))
            .append("(").append(p.selected_variant.empty() ? "default" : p.selected_variant)
            .append("|").append(ExplainExprTierLabel(p.expr_tier, p.selected_variant)).append(")");
        const bool has_cost = p.unified_cost_selected_ms > 0.0 || p.unified_cost_alt_ms > 0.0 || !p.unified_cost_alt_strategy.empty();
        const bool is_br = (n.kind == ExecNodeKind::AGGREGATE || n.kind == ExecNodeKind::COMPARISON_JOIN ||
                            n.kind == ExecNodeKind::TOP_N || n.kind == ExecNodeKind::ORDER_BY || n.kind == ExecNodeKind::WINDOW || n.kind == ExecNodeKind::DISTINCT);
        const int score = (has_cost ? 100 : 0) + (is_br ? 20 : 0) + (n.kind == ExecNodeKind::AGGREGATE ? 4 : 0) +
                          (!p.distribution_policy.empty() ? 5 : 0) + (!p.shape_encoding_policy.empty() ? 3 : 0);
        if (score > best_score) { best_score = score; primary_out = &n; }
    }
    for (size_t i = 0u; i < n.children.size(); ++i) if (n.children[i]) CollectExecWhiteBoxRecursive(*n.children[i], depth + 1, strats_out, primary_out, best_score);
}
void AppendWhiteBoxExplainParams(const shared_ptr<FragmentPlan> &plan, const shared_ptr<TenzzaClientContextState> &hs,
                                 ExecutionTier compiled_tier, const std::string &compiled_disabled_rules,
                                 bool executed, InsertionOrderPreservingMap<string> &r) {
    PlanningTelemetry pt;
    const bool has_pt = hs && hs->TryGetPlanningTelemetry(plan.get(), pt);
    pt.execution_tier = compiled_tier;
    if (!has_pt || (pt.disabled_rules.empty() && !compiled_disabled_rules.empty())) pt.disabled_rules = compiled_disabled_rules;
    FormatLogicalFragmentExplainParams(pt, r);
    if (plan && plan->exec_root) {
        std::string strats; const ExecNode *primary = nullptr; int best_score = -1;
        CollectExecWhiteBoxRecursive(*plan->exec_root, 0, strats, primary, best_score);
        if (!strats.empty()) r["physical_strategies"] = strats;
        if (primary != nullptr) {
            const PhysicalNodePlan &pp = primary->phys_plan;
            if (!pp.shape_encoding_policy.empty()) r["shape_encoding_policy"] = pp.shape_encoding_policy;
            if (!pp.distribution_policy.empty()) r["distribution_policy"] = pp.distribution_policy;
            if (pp.unified_cost_selected_ms > 0.0 || pp.unified_cost_alt_ms > 0.0 || !pp.unified_cost_alt_strategy.empty()) {
                r["unified_cost_selected_ms"] = FormatMs3(pp.unified_cost_selected_ms);
                if (pp.unified_cost_alt_ms > 0.0 || !pp.unified_cost_alt_strategy.empty()) r["unified_cost_alt_ms"] = FormatMs3(pp.unified_cost_alt_ms);
                if (!pp.unified_cost_alt_strategy.empty()) r["unified_cost_alt_strategy"] = pp.unified_cost_alt_strategy;
            }
        }
    }
    std::vector<AqeTriggerRecord> aqe = pt.aqe_triggers; std::vector<std::string> fb = pt.host_fallback_reasons;
    if (executed && hs) {
        std::vector<AqeTriggerRecord> ra; std::vector<std::string> rf; hs->GetLastRuntimeAqeTelemetry(ra, rf);
        aqe.insert(aqe.end(), ra.begin(), ra.end());
        for (size_t i = 0u; i < rf.size(); ++i) if (std::find(fb.begin(), fb.end(), rf[i]) == fb.end()) fb.push_back(rf[i]);
    }
    if (!aqe.empty()) {
        std::string s;
        for (size_t i = 0u; i < aqe.size(); ++i) {
            if (i > 0u) s.append("; ");
            s.append("S" + std::to_string(aqe[i].stage_id) + ":" + aqe[i].trigger_kind + "(" + aqe[i].from_strategy + "->" + aqe[i].to_strategy + ")");
        }
        r["aqe_triggers"] = s;
    }
    if (r.find("host_fallback_reason") == r.end() && !fb.empty()) {
        std::string joined; for (size_t i = 0u; i < fb.size(); ++i) { if (i > 0u) joined.append("; "); joined.append(fb[i]); }
        r["host_fallback_reason"] = joined;
    }
}

PhysicalGpuFragmentSource::PhysicalGpuFragmentSource(
    vector<LogicalType> tp, idx_t ec, shared_ptr<FragmentPlan> fp,
    shared_ptr<const FragmentLeafSourceSpec> ls, shared_ptr<TenzzaClientContextState> hs,
    ExecutionTier ct, std::string cdr)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(tp), ec),
      fragment_plan(std::move(fp)), leaf_spec(std::move(ls)), hook_state(std::move(hs)),
      compiled_tier(ct), compiled_disabled_rules(std::move(cdr)) {
    if (fragment_plan) fragment_plan->native_physical_children = 0;
}

PhysicalGpuFragmentSource::~PhysicalGpuFragmentSource() {}

string PhysicalGpuFragmentSource::GetName() const {
    return (fragment_plan && fragment_plan->IsWholeQuery()) ? "TENZZA_GPU_FRAGMENT_ROOT" : "TENZZA_GPU_FRAGMENT_SOURCE";
}

InsertionOrderPreservingMap<string> PhysicalGpuFragmentSource::ParamsToString() const {
    GpuFragmentRuntimeTelemetry tel;
    { std::lock_guard<std::mutex> lk(telemetry_mu); tel = runtime_telemetry; }
    InsertionOrderPreservingMap<string> r;
    r["operator"] = GetName();
    r["engine"] = (tel.oom_cpu_fallback || tel.used_cpu_fallback) ? "TenzzaDB CPU Fallback" : "TenzzaDB GPU";
    r["mode"] = OwnershipModeLabel(fragment_plan, 0);
    r["backend"] = BackendLabel(fragment_plan);
    r["children"] = "0";
    if (fragment_plan) {
        r["nodes"] = std::to_string(fragment_plan->NodeCount());
        const string &fam = !tel.executed_family.empty() ? tel.executed_family : fragment_plan->operator_family;
        if (!fam.empty()) r["operator_family"] = fam;
        const string &var = !tel.executed_variant.empty() ? tel.executed_variant : fragment_plan->selected_variant;
        if (!var.empty()) r["variant"] = var;
    }
    r["storage"] = !tel.storage_backend.empty() ? tel.storage_backend
                                                : string(StorageBackendKindToName(PlanStorageBackend(fragment_plan, leaf_spec)));
    AppendWhiteBoxExplainParams(fragment_plan, hook_state, compiled_tier, compiled_disabled_rules,
                                tel.executed, r);
    if (tel.executed) {
        r["gpu_kernels"] = std::to_string(tel.gpu_kernels);
        r["gpu_time_ms"] = FormatMs3(tel.gpu_time_ms);
        if (tel.rg_pruned > 0 || tel.rg_loaded > 0) { r["rg_pruned"] = std::to_string(tel.rg_pruned); r["rg_loaded"] = std::to_string(tel.rg_loaded); }
        if (tel.peak_scratch_bytes > 0ULL) r["peak_scratch_bytes"] = std::to_string(tel.peak_scratch_bytes);
        if (tel.spill_bytes > 0ULL) r["spill_bytes"] = std::to_string(tel.spill_bytes);
        if (!tel.profile_compact_tree.empty()) r["gpu_profile"] = tel.profile_compact_tree;
        if (tel.oom_cpu_fallback) r["oom_cpu_fallback"] = "true";
    }
    return r;
}

InsertionOrderPreservingMap<string>
PhysicalGpuFragmentSource::ExtraSourceParams(GlobalSourceState &, LocalSourceState &) const { return ParamsToString(); }

unique_ptr<GlobalSourceState> PhysicalGpuFragmentSource::GetGlobalSourceState(ClientContext &ctx) const {
    if (hook_state && IsNativeTier1BaseThreadActive()) hook_state->SetCallerTier1Base(true);
    auto ss = hook_state ? hook_state->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext sg(ss.get());
    tenzza::ResetStorageStats();
    tenzza::SetStorageBackend(StorageBackendKindToName(PlanStorageBackend(fragment_plan, leaf_spec)));
    return make_uniq<GpuFragmentLeafGlobalSourceState>(ctx, types);
}

unique_ptr<LocalSourceState>
PhysicalGpuFragmentSource::GetLocalSourceState(ExecutionContext &, GlobalSourceState &) const {
    auto ss = hook_state ? hook_state->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext sg(ss.get());
    return make_uniq<LocalSourceState>();
}

SourceResultType PhysicalGpuFragmentSource::GetData(ExecutionContext &context, DataChunk &chunk,
                                                    OperatorSourceInput &input) const {
    if (context.client.interrupted) throw InterruptException();
    auto stats_state = hook_state ? hook_state->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext stats_guard(stats_state.get());
    auto &gstate = input.global_state.Cast<GpuFragmentLeafGlobalSourceState>();
    if (!gstate.init_done.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(gstate.init_mu);
        if (!gstate.init_done.load(std::memory_order_relaxed)) {
            try {
                if (context.client.interrupted) throw InterruptException();
                const auto t0 = std::chrono::steady_clock::now();
                if (fragment_plan && fragment_plan->exec_root) {
                    shared_ptr<TenzzaClientContextState> hs_pin;
                    TenzzaClientContextState *eff_hs = ResolveEffectiveHookState(context.client, hook_state, hs_pin);
                    ExecutionStats exec_stats;
                    DictVectorEmitTelemetry dict_tel;
                    bool oom_fb = false, pre_skip = false;
                    uint64_t planning_us = 0ULL;
                    string fb_tag;
                    const TenzzaExecutionMode cur_mode = GetTenzzaExecutionMode(context.client);
                    const bool allow_fb = (cur_mode == TenzzaExecutionMode::AUTO &&
                                           !IsTenzzaRequired(context.client) &&
                                           fragment_plan->forced_variant_id.empty());

                    auto handle_vram = [&](const GpuVramBudgetExceeded &vex, bool from_pre) {
                        if (context.client.interrupted) throw InterruptException();
                        gstate.direct_emit_cursor.Reset(); gstate.use_direct_emit_cursor = false;
                        if (allow_fb && (fragment_plan->cpu_fallback_logical_plan || cached_fallback_plan)) {
                            gstate.output.Reset();
                            ExecuteCpuFallbackPlan(context.client, fragment_plan->cpu_fallback_logical_plan,
                                                   cached_fallback_plan, fallback_plan_mu, gstate.output);
                            oom_fb = true; pre_skip = from_pre; gstate.used_cpu_fallback = true;
                            fb_tag = from_pre ? "VRAM_PRECHECK_BREAKER_EXCEEDS_BUDGET" : "GpuVramBudgetExceeded";
                            RecordVramRejectOrFallbackHook(eff_hs, cur_mode, true, from_pre, vex.what(), 0);
                            return;
                        }
                        RecordVramRejectOrFallbackHook(eff_hs, cur_mode, false, from_pre, vex.what(), 0);
                        throw vex;
                    };

                    uint64_t pre_req = 0ULL, pre_budget = 0ULL; std::string pre_reason;
                    if (CheckIndivisibleBreakerVramPrecheck(*fragment_plan->exec_root, fragment_plan->gpu_device_id,
                                                            pre_req, pre_budget, pre_reason, planning_us)) {
                        handle_vram(GpuVramBudgetExceeded(pre_req, pre_budget,
                                                          "GpuVramBudgetExceeded / GPU_VRAM_OOM: " + pre_reason), true);
                    } else {
                        ScopedDictVectorEmitObserver dict_obs(&dict_tel);
                        auto run_once = [&]() {
                            gstate.output.Reset(); gstate.direct_emit_cursor.Reset(); gstate.use_direct_emit_cursor = false;
                            exec_stats = ExecutionStats();
                            dict_tel = DictVectorEmitTelemetry();
                            ScopedDirectEmitCursorTarget cursor_target(&gstate.direct_emit_cursor,
                                                                       &gstate.use_direct_emit_cursor);
                            ExecuteExecTreeOnGpu(context, *fragment_plan->exec_root, fragment_plan->forced_variant_id,
                                                 fragment_plan->gpu_device_id, gstate.output, exec_stats, eff_hs);
                        };
                        try {
                            try { run_once(); }
                            catch (const OutOfMemoryException &) {
                                if (context.client.interrupted) throw InterruptException();
                                if (EvictGpuResidentCacheForOom(256ULL << 20) > 0ULL && !context.client.interrupted) run_once();
                                else throw;
                            }
                        } catch (const InterruptException &) { gstate.direct_emit_cursor.Reset(); throw; }
                        catch (const GpuVramBudgetExceeded &vex) { handle_vram(vex, false); }
                        catch (const OutOfMemoryException &oex) {
                            handle_vram(MakeTypedVramBudgetExceeded(fragment_plan->gpu_device_id, oex.what()), false);
                        } catch (const std::exception &ex) {
                            gstate.direct_emit_cursor.Reset();
                            if (context.client.interrupted) throw InterruptException();
                            if (eff_hs) {
                                const string em(ex.what());
                                if (em.find("INELIGIBLE_FORCED_VARIANT") != string::npos || em.find("UNKNOWN_PHYSICAL_VARIANT") != string::npos)
                                    eff_hs->RecordForcedVariantFailure(cur_mode, em, true);
                                else eff_hs->RecordNativeError(em);
                            }
                            throw;
                        }
                    }

                    if (!gstate.use_direct_emit_cursor) gstate.output.InitializeScan(gstate.scan_state);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    const string fam = oom_fb ? string(pre_skip ? "vram_precheck_cpu_fallback" : "gpu_oom_cpu_fallback")
                                              : (exec_stats.primary_operator_family.empty() ? string("native_stage_graph") : exec_stats.primary_operator_family);
                    const string var = oom_fb ? string("cpu_fallback")
                                              : (exec_stats.primary_variant.empty() ? string("fast_gpu_native") : exec_stats.primary_variant);
                    if (!oom_fb && eff_hs) {
                        string hw;
                        if (exec_stats.host_scalar_rows || exec_stats.host_projection_rows || exec_stats.host_sort_rows) {
                            hw = " [host_scalar_rows=" + std::to_string(exec_stats.host_scalar_rows) +
                                 " host_projection_rows=" + std::to_string(exec_stats.host_projection_rows) +
                                 " host_sort_rows=" + std::to_string(exec_stats.host_sort_rows) + "]";
                        }
                        eff_hs->RecordFragmentExecution("fused", fam, var, std::move(hw));
                    }
                    string ctree = exec_stats.profile_compact_tree;
                    const uint64_t total_rows_out =
                        gstate.use_direct_emit_cursor ? gstate.direct_emit_cursor.total_rows
                                                      : static_cast<uint64_t>(gstate.output.Count());
                    PublishSc18cTelemetryToProfile(eff_hs, dict_tel, pre_skip, planning_us, ms,
                                                   total_rows_out, oom_fb,
                                                   fb_tag.empty() ? nullptr : fb_tag.c_str(),
                                                   exec_stats.profile_json, exec_stats.profile_text, ctree);
                    std::lock_guard<std::mutex> tlk(telemetry_mu);
                    runtime_telemetry.executed = true; runtime_telemetry.oom_cpu_fallback = oom_fb;
                    runtime_telemetry.used_cpu_fallback = oom_fb;
                    runtime_telemetry.gpu_kernels = oom_fb ? 0ULL : exec_stats.gpu_kernel_launches;
                    runtime_telemetry.gpu_time_ms = ms; runtime_telemetry.executed_family = fam;
                    runtime_telemetry.executed_variant = var;
                    runtime_telemetry.storage_backend = StorageBackendKindToName(exec_stats.storage_backend);
                    runtime_telemetry.peak_scratch_bytes = exec_stats.peak_scratch_bytes;
                    runtime_telemetry.spill_bytes = exec_stats.spill_bytes;
                    runtime_telemetry.profile_compact_tree = ctree;
                    if (stats_state) {
                        runtime_telemetry.rg_pruned = stats_state->rg_pruned.load(std::memory_order_relaxed);
                        runtime_telemetry.rg_loaded = stats_state->rg_loaded.load(std::memory_order_relaxed);
                    }
                } else if (fragment_plan && fragment_plan->subtree_multi_agg_spec) {
                    bool fb = false;
                    ExecuteFragmentSubtreeMultiAgg(context, *fragment_plan->subtree_multi_agg_spec, gstate.output, fb, hook_state.get());
                    gstate.used_cpu_fallback = fb; gstate.output.InitializeScan(gstate.scan_state);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    std::lock_guard<std::mutex> tlk(telemetry_mu);
                    runtime_telemetry.executed = true; runtime_telemetry.used_cpu_fallback = fb;
                    runtime_telemetry.gpu_kernels = fb ? 0ULL : 1ULL; runtime_telemetry.gpu_time_ms = ms;
                    runtime_telemetry.executed_family = fb ? string("subtree_cpu_fallback") : fragment_plan->operator_family;
                    runtime_telemetry.executed_variant = fb ? string("cpu_fallback") : fragment_plan->selected_variant;
                    runtime_telemetry.storage_backend = "duckdb";
                    if (ShouldProfileQueryExecution(context.client)) {
                        auto snap = BuildSingleNodeProfileSnapshot("SUBTREE_MULTI_AGG",
                                                                   fb ? "cpu_fallback" : fragment_plan->selected_variant.c_str(),
                                                                   fb ? "subtree_cpu_fallback" : nullptr, ms, 0ULL,
                                                                   static_cast<uint64_t>(gstate.output.Count()), stats_state);
                        if (hook_state) hook_state->SetLastProfile(snap.json, snap.text);
                        runtime_telemetry.profile_compact_tree = snap.compact_tree;
                    }
                    if (stats_state) {
                        runtime_telemetry.rg_pruned = stats_state->rg_pruned.load(std::memory_order_relaxed);
                        runtime_telemetry.rg_loaded = stats_state->rg_loaded.load(std::memory_order_relaxed);
                    }
                } else if (leaf_spec) {
                    const bool fcpu = IsFragmentForceCpuFallbackEnabled();
                    gstate.used_cpu_fallback = fcpu;
                    ColumnDataCollection scanned(context.client, leaf_spec->scan_types);
                    ScanLeafSourceIntoCollection(context, *leaf_spec, scanned);
                    ExecuteStreamingStages(context.client, scanned, leaf_spec->stages, gstate.output);
                    gstate.output.InitializeScan(gstate.scan_state);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    {
                        std::lock_guard<std::mutex> tlk(telemetry_mu);
                        runtime_telemetry.executed = true; runtime_telemetry.used_cpu_fallback = fcpu;
                        runtime_telemetry.gpu_time_ms = ms;
                        runtime_telemetry.storage_backend = StorageBackendKindToName(leaf_spec->storage_backend);
                        if (ShouldProfileQueryExecution(context.client)) {
                            auto snap = BuildSingleNodeProfileSnapshot("LEAF_SOURCE", fcpu ? "cpu_fallback" : "leaf_source",
                                                                       nullptr, ms, static_cast<uint64_t>(scanned.Count()),
                                                                       static_cast<uint64_t>(gstate.output.Count()), shared_ptr<TenzzaStorageStatsState>());
                            if (hook_state) hook_state->SetLastProfile(snap.json, snap.text);
                            runtime_telemetry.profile_compact_tree = snap.compact_tree;
                        }
                    }
                    if (hook_state) {
                        if (fcpu) { hook_state->RecordCpuFallbackExecution(); hook_state->RecordExecutionPath("duckdb_fallback", "subtree_cpu_fallback"); }
                        else {
                            hook_state->RecordSupportDecision((fragment_plan && fragment_plan->IsWholeQuery()) ? TenzzaExecutionMode::GPU : TenzzaExecutionMode::AUTO,
                                                              "tenzza", TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED, "GPU fragment leaf source"), 0);
                            const string fam = (fragment_plan && !fragment_plan->operator_family.empty()) ? fragment_plan->operator_family : string("subtree_grouped_fixed_multi_agg");
                            const string var = (fragment_plan && !fragment_plan->selected_variant.empty()) ? fragment_plan->selected_variant : KernelRegistry::Instance().DefaultVariantForLegacyFamily(fam);
                            hook_state->RecordFragmentExecution("fused", fam, var.empty() ? fam : var, string());
                        }
                    }
                } else throw InternalException("PhysicalGpuFragmentSource missing native root and leaf spec");
            } catch (...) { gstate.direct_emit_cursor.Reset(); gstate.init_error = std::current_exception(); }
            gstate.init_done.store(true, std::memory_order_release);
        }
    }
    if (gstate.init_error) std::rethrow_exception(gstate.init_error);
    if (context.client.interrupted) {
        std::lock_guard<std::mutex> elk(gstate.emit_mu);
        gstate.direct_emit_cursor.Reset(); gstate.use_direct_emit_cursor = false;
        throw InterruptException();
    }
    if (gstate.use_direct_emit_cursor) {
        std::lock_guard<std::mutex> elk(gstate.emit_mu);
        try {
            if (!EmitDeviceTableMorselToDataChunk(context.client, gstate.direct_emit_cursor, chunk) || chunk.size() == 0) {
                gstate.direct_emit_cursor.Reset(); gstate.use_direct_emit_cursor = false;
                chunk.SetCardinality(0); return SourceResultType::FINISHED;
            }
            return SourceResultType::HAVE_MORE_OUTPUT;
        } catch (...) {
            gstate.direct_emit_cursor.Reset(); gstate.use_direct_emit_cursor = false;
            throw;
        }
    }
    if (!gstate.output.Scan(gstate.scan_state, chunk) || chunk.size() == 0) {
        chunk.SetCardinality(0); return SourceResultType::FINISHED;
    }
    return SourceResultType::HAVE_MORE_OUTPUT;
}

// ============================================================================
// PhysicalGpuFragmentOperator (Non-Leaf Sink/Source: native_physical_children >= 1)
// ============================================================================

PhysicalGpuFragmentOperator::PhysicalGpuFragmentOperator(
    vector<LogicalType> tp, idx_t ec, shared_ptr<FragmentPlan> fp,
    shared_ptr<const FragmentStreamingOpSpec> ss, shared_ptr<TenzzaClientContextState> hs,
    ExecutionTier ct, std::string cdr)
    : PhysicalOperator(PhysicalOperatorType::EXTENSION, std::move(tp), ec),
      fragment_plan(std::move(fp)), streaming_spec(std::move(ss)), hook_state(std::move(hs)),
      compiled_tier(ct), compiled_disabled_rules(std::move(cdr)) {}

string PhysicalGpuFragmentOperator::GetName() const { return "TENZZA_GPU_FRAGMENT_OPERATOR"; }

InsertionOrderPreservingMap<string> PhysicalGpuFragmentOperator::ParamsToString() const {
    InsertionOrderPreservingMap<string> r;
    r["operator"] = GetName(); r["engine"] = "TenzzaDB GPU";
    r["mode"] = OwnershipModeLabel(fragment_plan, children.size());
    r["backend"] = BackendLabel(fragment_plan); r["children"] = std::to_string(children.size());
    if (fragment_plan) {
        r["nodes"] = std::to_string(fragment_plan->NodeCount());
        if (!fragment_plan->selected_variant.empty()) r["variant"] = fragment_plan->selected_variant;
    }
    AppendWhiteBoxExplainParams(fragment_plan, hook_state, compiled_tier, compiled_disabled_rules,
                                false, r);
    return r;
}

InsertionOrderPreservingMap<string>
PhysicalGpuFragmentOperator::ExtraSourceParams(GlobalSourceState &, LocalSourceState &) const { return ParamsToString(); }

unique_ptr<GlobalSinkState> PhysicalGpuFragmentOperator::GetGlobalSinkState(ClientContext &ctx) const {
    auto ss = hook_state ? hook_state->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext sg(ss.get());
    const vector<LogicalType> &in_t = (streaming_spec && !streaming_spec->input_types.empty())
                                          ? streaming_spec->input_types : (!children.empty() ? children[0].get().GetTypes() : types);
    return make_uniq<GpuFragmentOperatorGlobalSinkState>(ctx, in_t, types);
}

unique_ptr<LocalSinkState> PhysicalGpuFragmentOperator::GetLocalSinkState(ExecutionContext &ctx) const {
    const vector<LogicalType> &in_t = (streaming_spec && !streaming_spec->input_types.empty())
                                          ? streaming_spec->input_types : (!children.empty() ? children[0].get().GetTypes() : types);
    return make_uniq<GpuFragmentOperatorLocalSinkState>(ctx.client, in_t);
}

SinkResultType PhysicalGpuFragmentOperator::Sink(ExecutionContext &ctx, DataChunk &ch, OperatorSinkInput &in) const {
    if (ctx.client.interrupted) throw InterruptException();
    auto ss = hook_state ? hook_state->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext sg(ss.get());
    if (ch.size() > 0) {
        auto &ls = in.local_state.Cast<GpuFragmentOperatorLocalSinkState>();
        ls.local_input.Append(ch);
        ls.pending_morsel_rows += ch.size();
        if (ls.pending_morsel_rows >= 2097152ULL) {
            auto &gs = in.global_state.Cast<GpuFragmentOperatorGlobalSinkState>();
            std::lock_guard<std::mutex> lk(gs.mu);
            gs.ingested_rows += ls.local_input.Count(); ++gs.morsel_batches_ingested;
            gs.input_collection.Combine(ls.local_input); ls.pending_morsel_rows = 0ULL;
        }
    }
    return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType PhysicalGpuFragmentOperator::Combine(ExecutionContext &ctx, OperatorSinkCombineInput &in) const {
    if (ctx.client.interrupted) throw InterruptException();
    auto ss = hook_state ? hook_state->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext sg(ss.get());
    auto &gs = in.global_state.Cast<GpuFragmentOperatorGlobalSinkState>();
    auto &ls = in.local_state.Cast<GpuFragmentOperatorLocalSinkState>();
    if (ls.local_input.Count() > 0) {
        std::lock_guard<std::mutex> lk(gs.mu);
        gs.ingested_rows += ls.local_input.Count(); ++gs.morsel_batches_ingested;
        gs.input_collection.Combine(ls.local_input); ls.pending_morsel_rows = 0ULL;
    }
    return SinkCombineResultType::FINISHED;
}

SinkFinalizeType PhysicalGpuFragmentOperator::Finalize(Pipeline &, Event &, ClientContext &ctx,
                                                       OperatorSinkFinalizeInput &in) const {
    if (ctx.interrupted) throw InterruptException();
    auto ss = hook_state ? hook_state->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext sg(ss.get());
    auto &gs = in.global_state.Cast<GpuFragmentOperatorGlobalSinkState>();
    gs.used_cpu_fallback = IsFragmentForceCpuFallbackEnabled();
    const int32_t dev_id = fragment_plan ? fragment_plan->gpu_device_id : 0;
    const TenzzaExecutionMode mode = GetTenzzaExecutionMode(ctx);
    const bool allow_fb = (mode == TenzzaExecutionMode::AUTO && !IsTenzzaRequired(ctx) &&
                           (!fragment_plan || fragment_plan->forced_variant_id.empty()));
    auto run_cpu = [&]() {
        gs.direct_emit_cursor.Reset(); gs.use_direct_emit_cursor = false; gs.output_collection.Reset();
        if (streaming_spec) ExecuteStreamingStages(ctx, gs.input_collection, streaming_spec->stages, gs.output_collection);
        else CopyCollection(gs.input_collection, gs.output_collection);
    };
    shared_ptr<TenzzaClientContextState> hs_pin;
    TenzzaClientContextState *eff_hs = ResolveEffectiveHookState(ctx, hook_state, hs_pin);
    bool vram_fallback_recorded = false;
    auto handle_vram = [&](const GpuVramBudgetExceeded &vex) {
        gs.direct_emit_cursor.Reset();
        if (allow_fb) {
            gs.used_cpu_fallback = true;
            vram_fallback_recorded = true;
            RecordVramRejectOrFallbackHook(eff_hs, mode, true, false, vex.what(), children.size());
            run_cpu();
            return;
        }
        RecordVramRejectOrFallbackHook(eff_hs, mode, false, false, vex.what(), children.size());
        throw vex;
    };
    try { run_cpu(); }
    catch (const InterruptException &) { gs.direct_emit_cursor.Reset(); throw; }
    catch (const GpuVramBudgetExceeded &vex) { handle_vram(vex); }
    catch (const OutOfMemoryException &oex) { handle_vram(MakeTypedVramBudgetExceeded(dev_id, oex.what())); }
    gs.finalized = true;
    if (!vram_fallback_recorded && eff_hs) {
        if (gs.used_cpu_fallback) {
            eff_hs->RecordCpuFallbackExecution();
            eff_hs->RecordSupportDecision(TenzzaExecutionMode::AUTO, "tenzza",
                                          TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED, "GPU streaming fragment CPU fallback"), children.size());
            eff_hs->RecordExecutionPath("duckdb_fallback", "subtree_cpu_fallback");
        } else {
            eff_hs->RecordSupportDecision(TenzzaExecutionMode::AUTO, "tenzza",
                                          TenzzaSupportDecision(true, TenzzaSupportCode::SUPPORTED, "GPU streaming fragment operator"), children.size());
            const string fam = (fragment_plan && !fragment_plan->operator_family.empty()) ? fragment_plan->operator_family : string("subtree_grouped_fixed_multi_agg");
            const string var = (fragment_plan && !fragment_plan->selected_variant.empty()) ? fragment_plan->selected_variant : KernelRegistry::Instance().DefaultVariantForLegacyFamily(fam);
            eff_hs->RecordFragmentExecution("fused", fam, var.empty() ? fam : var, string());
        }
    }
    return SinkFinalizeType::READY;
}

unique_ptr<GlobalSourceState> PhysicalGpuFragmentOperator::GetGlobalSourceState(ClientContext &) const {
    auto ss = hook_state ? hook_state->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext sg(ss.get());
    return make_uniq<GpuFragmentOperatorGlobalSourceState>();
}

SourceResultType PhysicalGpuFragmentOperator::GetData(ExecutionContext &ctx, DataChunk &ch, OperatorSourceInput &in) const {
    auto &sink = sink_state->Cast<GpuFragmentOperatorGlobalSinkState>();
    if (ctx.client.interrupted) {
        std::lock_guard<std::mutex> lk(sink.mu);
        sink.direct_emit_cursor.Reset(); sink.use_direct_emit_cursor = false;
        throw InterruptException();
    }
    auto ss = hook_state ? hook_state->GetOrCreateStorageStatsState() : shared_ptr<TenzzaStorageStatsState>();
    ScopedStorageStatsContext sg(ss.get());
    auto &sst = in.global_state.Cast<GpuFragmentOperatorGlobalSourceState>();
    if (sink.use_direct_emit_cursor) {
        std::lock_guard<std::mutex> lk(sink.mu);
        try {
            if (!EmitDeviceTableMorselToDataChunk(ctx.client, sink.direct_emit_cursor, ch) || ch.size() == 0) {
                sink.direct_emit_cursor.Reset(); sink.use_direct_emit_cursor = false;
                ch.SetCardinality(0); return SourceResultType::FINISHED;
            }
            return SourceResultType::HAVE_MORE_OUTPUT;
        } catch (...) {
            sink.direct_emit_cursor.Reset(); sink.use_direct_emit_cursor = false;
            throw;
        }
    }
    if (!sst.scan_initialized) { sink.output_collection.InitializeScan(sst.scan_state); sst.scan_initialized = true; }
    if (!sink.output_collection.Scan(sst.scan_state, ch) || ch.size() == 0) { ch.SetCardinality(0); return SourceResultType::FINISHED; }
    return SourceResultType::HAVE_MORE_OUTPUT;
}

// ============================================================================
// Default PhysicalFragmentFactory & Physical Plan Inspection Utilities
// ============================================================================

namespace {

template <typename Fn>
void WalkPhysicalTree(const PhysicalOperator &op, Fn &fn) {
    fn(op);
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &p = op.Cast<PhysicalPrepare>();
        if (p.prepared && p.prepared->physical_plan) WalkPhysicalTree(p.prepared->physical_plan->Root(), fn);
        return;
    }
    if (op.type == PhysicalOperatorType::EXECUTE) { WalkPhysicalTree(op.Cast<PhysicalExecute>().plan, fn); return; }
    const auto kids = op.GetChildren();
    for (size_t i = 0; i < kids.size(); ++i) WalkPhysicalTree(kids[i].get(), fn);
}

shared_ptr<FragmentPlan> GetSourceFragmentPlanImpl(const PhysicalOperator &op) {
    if (const auto *src = dynamic_cast<const PhysicalGpuFragmentSource *>(&op)) return src->GetFragmentPlan();
    if (op.type == PhysicalOperatorType::PREPARE) {
        const auto &p = op.Cast<PhysicalPrepare>();
        return (p.prepared && p.prepared->physical_plan) ? GetSourceFragmentPlanImpl(p.prepared->physical_plan->Root()) : shared_ptr<FragmentPlan>();
    }
    return (op.type == PhysicalOperatorType::EXECUTE) ? GetSourceFragmentPlanImpl(op.Cast<PhysicalExecute>().plan) : shared_ptr<FragmentPlan>();
}

class DefaultPhysicalFragmentFactory final : public PhysicalFragmentFactory {
public:
    PhysicalOperator &CreatePhysicalFragment(ClientContext &ctx, PhysicalPlanGenerator &planner, LogicalGpuFragment &lo) const override {
        EnsureAnalyticalKernelVariantsRegistered(KernelRegistry::Instance());
        const ExecutionTier ct =
            (ResolveTenzzaExecutionTier(ctx) == ExecutionTier::Tier1Base ||
             (lo.GetHookState() && lo.GetHookState()->IsCallerTier1BaseActive()))
                ? ExecutionTier::Tier1Base
                : ExecutionTier::Tier2Spec;
        const std::string cdr = FormatCanonicalDisabledRules(GetCanonicalDisabledRules(ctx));
        const shared_ptr<FragmentPlan> &plan = lo.GetFragmentPlan();
        if (lo.GetHookState() && plan) {
            lo.GetHookState()->RecordPlanningTelemetry(plan.get(), lo.planning_telemetry);
        }
        if (lo.children.empty()) {
            if (plan) plan->native_physical_children = 0;
            return planner.Make<PhysicalGpuFragmentSource>(lo.GetOutputTypes(), lo.GetEstimatedRows(), plan, lo.GetLeafSpec(), lo.GetHookState(), ct, cdr);
        }
        auto &op = planner.Make<PhysicalGpuFragmentOperator>(lo.GetOutputTypes(), lo.GetEstimatedRows(), plan, lo.GetStreamingSpec(), lo.GetHookState(), ct, cdr);
        for (size_t i = 0; i < lo.children.size(); ++i) op.children.push_back(planner.CreatePlan(*lo.children[i]));
        if (plan) plan->native_physical_children = op.children.size();
        return op;
    }
    bool PlanContainsGpuFragment(const PhysicalOperator &op) const override {
        bool f = false; auto v = [&](const PhysicalOperator &c) {
            if (!f && (dynamic_cast<const PhysicalGpuFragmentSource *>(&c) || dynamic_cast<const PhysicalGpuFragmentOperator *>(&c))) f = true;
        }; WalkPhysicalTree(op, v); return f;
    }
    bool PlanContainsGpuFragmentSource(const PhysicalOperator &op) const override {
        bool f = false; auto v = [&](const PhysicalOperator &c) {
            if (!f && dynamic_cast<const PhysicalGpuFragmentSource *>(&c)) f = true;
        }; WalkPhysicalTree(op, v); return f;
    }
    bool PlanContainsGpuFragmentOperator(const PhysicalOperator &op) const override {
        bool f = false; auto v = [&](const PhysicalOperator &c) {
            if (!f && dynamic_cast<const PhysicalGpuFragmentOperator *>(&c)) f = true;
        }; WalkPhysicalTree(op, v); return f;
    }
    idx_t CountPhysicalChildren(const PhysicalOperator &op) const override {
        idx_t t = 0; auto v = [&](const PhysicalOperator &c) {
            if (const auto *f = dynamic_cast<const PhysicalGpuFragmentOperator *>(&c)) t += f->NativePhysicalChildren();
        }; WalkPhysicalTree(op, v); return t;
    }
    bool PlanContainsSubtreeMultiAgg(const PhysicalOperator &op) const override {
        bool f = false; auto v = [&](const PhysicalOperator &c) {
            if (!f) if (const auto *s = dynamic_cast<const PhysicalGpuFragmentSource *>(&c))
                if (s->GetFragmentPlan() && s->GetFragmentPlan()->subtree_multi_agg_spec) f = true;
        }; WalkPhysicalTree(op, v); return f;
    }
    shared_ptr<FragmentPlan> GetSourceFragmentPlan(const PhysicalOperator &op) const override { return GetSourceFragmentPlanImpl(op); }
    bool PlanMatchesCompiledPolicy(const PhysicalOperator &op, ExecutionTier ct, const std::string &cdr) const override {
        bool ok = true; auto v = [&](const PhysicalOperator &c) {
            if (!ok) return;
            if (const auto *s = dynamic_cast<const PhysicalGpuFragmentSource *>(&c))
                if (s->GetCompiledTier() != ct || s->GetCompiledDisabledRules() != cdr) ok = false;
            if (const auto *f = dynamic_cast<const PhysicalGpuFragmentOperator *>(&c))
                if (f->GetCompiledTier() != ct || f->GetCompiledDisabledRules() != cdr) ok = false;
        }; WalkPhysicalTree(op, v); return ok;
    }
};

} // namespace

void RegisterDefaultPhysicalFragmentFactory() {
    static const DefaultPhysicalFragmentFactory kDefaultFactory;
    RegisterPhysicalFragmentFactory(&kDefaultFactory);
}
bool PhysicalPlanContainsGpuFragment(const PhysicalOperator &op) { const auto *f = GetPhysicalFragmentFactory(); return f ? f->PlanContainsGpuFragment(op) : false; }
bool PhysicalPlanContainsGpuFragmentSource(const PhysicalOperator &op) { const auto *f = GetPhysicalFragmentFactory(); return f ? f->PlanContainsGpuFragmentSource(op) : false; }
bool PhysicalPlanContainsGpuFragmentOperator(const PhysicalOperator &op) { const auto *f = GetPhysicalFragmentFactory(); return f ? f->PlanContainsGpuFragmentOperator(op) : false; }
idx_t CountGpuFragmentPhysicalChildren(const PhysicalOperator &op) { const auto *f = GetPhysicalFragmentFactory(); return f ? f->CountPhysicalChildren(op) : 0; }
bool PhysicalPlanContainsGpuSubtreeMultiAgg(const PhysicalOperator &op) { const auto *f = GetPhysicalFragmentFactory(); return f ? f->PlanContainsSubtreeMultiAgg(op) : false; }
shared_ptr<FragmentPlan> GetGpuFragmentPlanIfSource(const PhysicalOperator &op) { const auto *f = GetPhysicalFragmentFactory(); return f ? f->GetSourceFragmentPlan(op) : shared_ptr<FragmentPlan>(); }
bool PhysicalPlanMatchesFragmentPolicy(const PhysicalOperator &op, ExecutionTier ct, const std::string &cdr) {
    const auto *f = GetPhysicalFragmentFactory(); return f ? f->PlanMatchesCompiledPolicy(op, ct, cdr) : true;
}

} // namespace tenzza
} // namespace duckdb
