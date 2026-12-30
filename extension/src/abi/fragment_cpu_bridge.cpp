// SPDX-License-Identifier: Apache-2.0
// Pure DuckDB CPU streaming stage fallback and fragment label helpers extracted
// from physical_gpu_fragment.cpp.
// Strict -std=c++11; ZERO executor/ or optimizer/ includes (SC-12).

#include "abi/fragment_cpu_bridge.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/selection_vector.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/execution/execution_context.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace fragment_cpu_bridge {

namespace {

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

__int128 HugeintToI128(const hugeint_t &hv) { return static_cast<__int128>((static_cast<unsigned __int128>(static_cast<uint64_t>(hv.upper)) << 64) | hv.lower); }
hugeint_t I128ToHugeint(__int128 v) { const unsigned __int128 u = static_cast<unsigned __int128>(v); hugeint_t h; h.lower = static_cast<uint64_t>(u); h.upper = static_cast<int64_t>(u >> 64); return h; }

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
    StreamingAggKind kind; LogicalType output_type; int64_t count; __int128 sum_i128; double sum_f64;
    bool use_f64, has_minmax; Value minmax_val; std::unordered_map<uint64_t, std::vector<Value>> distinct_buckets;
    StreamingAggAccumulator(StreamingAggKind k, const LogicalType &ot)
        : kind(k), output_type(ot), count(0), sum_i128(0), sum_f64(0.0),
          use_f64(ot.id() == LogicalTypeId::DOUBLE || ot.id() == LogicalTypeId::FLOAT), has_minmax(false) {}
    void Update(const Value &val) {
        if (kind == StreamingAggKind::COUNT_STAR) { ++count; return; }
        if (val.IsNull()) return;
        if (kind == StreamingAggKind::COUNT_COL) { ++count; return; }
        if (kind == StreamingAggKind::COUNT_DISTINCT) {
            auto &b = distinct_buckets[static_cast<uint64_t>(val.Hash())];
            for (size_t i = 0; i < b.size(); ++i) if (Value::NotDistinctFrom(b[i], val)) return;
            b.push_back(val.Copy()); ++count; return;
        }
        ++count; __int128 i128 = 0;
        if (kind == StreamingAggKind::SUM) {
            if (!use_f64 && ValueToInt128(val, i128)) sum_i128 += i128;
            else { if (!use_f64) { use_f64 = true; sum_f64 = static_cast<double>(sum_i128); } sum_f64 += val.GetValue<double>(); }
        } else if (kind == StreamingAggKind::AVG) sum_f64 += ValueToInt128(val, i128) ? static_cast<double>(i128) : val.GetValue<double>();
        else if (kind == StreamingAggKind::MIN && (!has_minmax || val < minmax_val)) { minmax_val = val.Copy(); has_minmax = true; }
        else if (kind == StreamingAggKind::MAX && (!has_minmax || minmax_val < val)) { minmax_val = val.Copy(); has_minmax = true; }
    }
    Value Finalize() const {
        if (kind == StreamingAggKind::COUNT_STAR || kind == StreamingAggKind::COUNT_COL || kind == StreamingAggKind::COUNT_DISTINCT) return Value::BIGINT(count);
        if (kind == StreamingAggKind::SUM) {
            if (!count) return Value(output_type);
            return use_f64 ? (output_type.id() == LogicalTypeId::FLOAT ? Value::FLOAT(static_cast<float>(sum_f64)) : Value::DOUBLE(sum_f64)) : Int128ToTypedValue(sum_i128, output_type);
        }
        if (kind == StreamingAggKind::AVG) return !count ? Value(output_type) : Value::DOUBLE(sum_f64 / static_cast<double>(count));
        if (!has_minmax) return Value(output_type);
        return minmax_val.type() == output_type ? minmax_val.Copy() : minmax_val.DefaultCastAs(output_type);
    }
};

void ExecuteFilterStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    vector<unique_ptr<ExpressionExecutor>> pex; for (size_t p = 0; p < st.predicates.size(); ++p) pex.push_back(make_uniq<ExpressionExecutor>(ctx, *st.predicates[p]));
    ColumnDataScanState ss; in.InitializeScan(ss); DataChunk ic, oc; in.InitializeScanChunk(ic); oc.Initialize(ctx, st.output_types);
    SelectionVector sa(STANDARD_VECTOR_SIZE), sb(STANDARD_VECTOR_SIZE);
    while (in.Scan(ss, ic)) {
        idx_t n = ic.size(); if (!n) continue;
        SelectionVector *cur = nullptr, *nxt = &sa;
        for (size_t p = 0; p < pex.size() && n > 0; ++p) { n = pex[p]->SelectExpression(ic, *nxt, optional_ptr<SelectionVector>(cur), n); cur = nxt; nxt = (nxt == &sa) ? &sb : &sa; }
        if (!n) continue;
        oc.Reset(); const idx_t nc = !st.projection_map.empty() ? st.projection_map.size() : ic.ColumnCount();
        for (idx_t c = 0; c < nc; ++c) { const idx_t sc = !st.projection_map.empty() ? st.projection_map[c] : c; if (cur) oc.data[c].Slice(ic.data[sc], *cur, n); else oc.data[c].Reference(ic.data[sc]); }
        oc.SetCardinality(n); oc.Flatten(); out.Append(oc);
    }
}

void ExecuteProjectionStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    ExpressionExecutor ex(ctx, st.projections); ColumnDataScanState ss; in.InitializeScan(ss); DataChunk ic, oc; in.InitializeScanChunk(ic); oc.Initialize(ctx, st.output_types);
    while (in.Scan(ss, ic)) if (ic.size() > 0) { oc.Reset(); ex.Execute(ic, oc); oc.Flatten(); out.Append(oc); }
}

void ExecuteLimitStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    const idx_t skip = st.offset > 0 ? static_cast<idx_t>(st.offset) : 0, max_e = st.limit >= 0 ? static_cast<idx_t>(st.limit) : 0;
    const bool hlim = st.limit >= 0; if (hlim && !max_e) return;
    ColumnDataScanState ss; in.InitializeScan(ss); DataChunk ic, oc; in.InitializeScanChunk(ic); oc.Initialize(ctx, st.output_types);
    idx_t seen = 0, em = 0;
    while (in.Scan(ss, ic)) {
        const idx_t n = ic.size(); if (!n) continue;
        if (seen + n <= skip) { seen += n; continue; }
        const idx_t s0 = seen < skip ? (skip - seen) : 0; idx_t tk = n - s0;
        if (hlim && em + tk > max_e) { tk = max_e - em; } seen += n; if (!tk) break;
        oc.Reset();
        if (!s0 && tk == n) for (idx_t c = 0; c < ic.ColumnCount(); ++c) oc.data[c].Reference(ic.data[c]);
        else { SelectionVector sel(tk); for (idx_t i = 0; i < tk; ++i) sel.set_index(i, s0 + i); for (idx_t c = 0; c < ic.ColumnCount(); ++c) oc.data[c].Slice(ic.data[c], sel, tk); }
        oc.SetCardinality(tk); oc.Flatten(); out.Append(oc); if (hlim && (em += tk) >= max_e) break;
    }
}

void ExecuteDistinctStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    const bool ht = !st.distinct_targets.empty(); unique_ptr<ExpressionExecutor> tex; vector<LogicalType> tt;
    if (ht) { tex = make_uniq<ExpressionExecutor>(ctx, st.distinct_targets); for (size_t i = 0; i < st.distinct_targets.size(); ++i) tt.push_back(st.distinct_targets[i]->return_type); }
    ColumnDataScanState ss; in.InitializeScan(ss); DataChunk ic, kc, oc; in.InitializeScanChunk(ic); if (ht) kc.Initialize(ctx, tt); oc.Initialize(ctx, st.output_types);
    std::vector<std::vector<Value>> seen; std::unordered_map<uint64_t, std::vector<size_t>> buckets; SelectionVector keep(STANDARD_VECTOR_SIZE);
    while (in.Scan(ss, ic)) {
        const idx_t n = ic.size(); if (!n) continue;
        DataChunk *ks = &ic; if (ht) { kc.Reset(); tex->Execute(ic, kc); ks = &kc; }
        idx_t kn = 0;
        for (idx_t r = 0; r < n; ++r) {
            std::vector<Value> tup; tup.reserve(ks->ColumnCount()); for (idx_t c = 0; c < ks->ColumnCount(); ++c) tup.push_back(ks->GetValue(c, r));
            auto &b = buckets[HashValueTuple(tup)]; bool dup = false;
            for (size_t j = 0; j < b.size(); ++j) if (ValueTupleNotDistinct(seen[b[j]], tup)) { dup = true; break; }
            if (!dup) { b.push_back(seen.size()); seen.push_back(std::move(tup)); keep.set_index(kn++, r); }
        }
        if (kn) { oc.Reset(); for (idx_t c = 0; c < ic.ColumnCount(); ++c) oc.data[c].Slice(ic.data[c], keep, kn); oc.SetCardinality(kn); oc.Flatten(); out.Append(oc); }
    }
}

void ExecuteOrderOrTopNStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    const size_t no = st.orders.size(); vector<LogicalType> kt; ExpressionExecutor kex(ctx);
    for (size_t i = 0; i < no; ++i) { kex.AddExpression(*st.orders[i].expression); kt.push_back(st.orders[i].expression->return_type); }
    ColumnDataScanState ss; in.InitializeScan(ss); DataChunk ic, kc; in.InitializeScanChunk(ic); if (no) kc.Initialize(ctx, kt);
    std::vector<std::vector<Value>> rows, keys; const bool hp = !st.order_projections.empty(); const idx_t ocols = hp ? st.order_projections.size() : in.ColumnCount();
    while (in.Scan(ss, ic)) {
        if (!ic.size()) { continue; } if (no) { kc.Reset(); kex.Execute(ic, kc); }
        for (idx_t r = 0; r < ic.size(); ++r) {
            std::vector<Value> row, kr;
            for (idx_t c = 0; c < ocols; ++c) row.push_back(ic.GetValue(hp ? st.order_projections[c] : c, r));
            for (size_t k = 0; k < no; ++k) kr.push_back(kc.GetValue(k, r));
            rows.push_back(std::move(row)); keys.push_back(std::move(kr));
        }
    }
    if (rows.empty()) return;
    std::vector<size_t> ord(rows.size()); std::iota(ord.begin(), ord.end(), static_cast<size_t>(0));
    if (no) {
        std::stable_sort(ord.begin(), ord.end(), [&](size_t l, size_t r) {
            for (size_t k = 0; k < no; ++k) {
                const Value &a = keys[l][k], &b = keys[r][k]; const bool an = a.IsNull(), bn = b.IsNull();
                if (an || bn) { if (an && bn) continue; return (st.orders[k].null_order == OrderByNullType::NULLS_FIRST) ? an : bn; }
                if (a == b) { continue; } return (st.orders[k].type == OrderType::DESCENDING) ? (b < a) : (a < b);
            }
            return false;
        });
    }
    const size_t s0 = st.offset > 0 ? static_cast<size_t>(st.offset) : 0; if (s0 >= rows.size()) return;
    const size_t e0 = (st.limit >= 0 && static_cast<size_t>(st.limit) < rows.size() - s0) ? (s0 + st.limit) : rows.size();
    DataChunk oc; oc.Initialize(ctx, st.output_types);
    for (size_t pos = s0; pos < e0;) {
        const idx_t b = static_cast<idx_t>(std::min<size_t>(STANDARD_VECTOR_SIZE, e0 - pos)); oc.Reset();
        for (idx_t r = 0; r < b; ++r) { const auto &row = rows[ord[pos + r]]; for (idx_t c = 0; c < ocols; ++c) oc.SetValue(c, r, row[c]); }
        oc.SetCardinality(b); out.Append(oc); pos += b;
    }
}

void ExecuteAggregateStage(ClientContext &ctx, const ColumnDataCollection &in, const FragmentStreamingStage &st, ColumnDataCollection &out) {
    const size_t ng = st.group_exprs.size(), na = st.aggregates.size(); unique_ptr<ExpressionExecutor> gex; vector<LogicalType> gt, ait;
    if (ng) { gex = make_uniq<ExpressionExecutor>(ctx, st.group_exprs); for (size_t g = 0; g < ng; ++g) gt.push_back(st.group_exprs[g]->return_type); }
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
    if (!ng) mk({});
    ColumnDataScanState ss; in.InitializeScan(ss); DataChunk ic, gc; in.InitializeScanChunk(ic); if (ng) gc.Initialize(ctx, gt);
    vector<unique_ptr<Vector>> av(na);
    while (in.Scan(ss, ic)) {
        if (!ic.size()) continue;
        if (ng) { gc.Reset(); gex->Execute(ic, gc); }
        for (size_t a = 0; a < na; ++a) if (aex[a]) { av[a] = make_uniq<Vector>(ait[a]); aex[a]->ExecuteExpression(ic, *av[a]); }
        for (idx_t r = 0; r < ic.size(); ++r) {
            size_t gi = 0;
            if (ng) {
                std::vector<Value> kr; for (size_t g = 0; g < ng; ++g) kr.push_back(gc.GetValue(g, r));
                auto &b = buckets[HashValueTuple(kr)]; bool fd = false;
                for (size_t j = 0; j < b.size(); ++j) if (ValueTupleNotDistinct(groups[b[j]].keys, kr)) { gi = b[j]; fd = true; break; }
                if (!fd) { gi = mk(kr); b.push_back(gi); }
            }
            for (size_t a = 0; a < na; ++a) groups[gi].accs[a].Update(st.aggregates[a].kind == StreamingAggKind::COUNT_STAR ? Value() : av[a]->GetValue(r));
        }
    }
    DataChunk oc; oc.Initialize(ctx, st.output_types);
    for (size_t pos = 0; pos < groups.size();) {
        const idx_t b = static_cast<idx_t>(std::min<size_t>(STANDARD_VECTOR_SIZE, groups.size() - pos)); oc.Reset();
        for (idx_t r = 0; r < b; ++r) {
            const GE &e = groups[pos + r];
            for (size_t g = 0; g < ng; ++g) oc.SetValue(g, r, e.keys[g]);
            for (size_t a = 0; a < na; ++a) oc.SetValue(ng + a, r, e.accs[a].Finalize());
        }
        oc.SetCardinality(b); out.Append(oc); pos += b;
    }
}

} // namespace

bool IsTruthyEnvValue(const char *raw) {
    if (!raw || !raw[0]) return false;
    if (raw[0] == '1' && !raw[1]) return true;
    const string s = StringUtil::Lower(string(raw));
    return s == "true" || s == "yes" || s == "on";
}

const char *OwnershipModeLabel(const shared_ptr<FragmentPlan> &plan, idx_t phys_children) {
    if (!plan) return phys_children == 0 ? "leaf_source" : "streaming_operator";
    return plan->ownership_mode == FragmentOwnershipMode::WHOLE_QUERY_ROOT ? "whole_query_root"
         : (plan->ownership_mode == FragmentOwnershipMode::LEAF_SOURCE ? "leaf_source"
            : (plan->ownership_mode == FragmentOwnershipMode::STREAMING_OPERATOR ? "streaming_operator" : "unknown"));
}

const char *BackendLabel(const shared_ptr<FragmentPlan> &plan) {
    return (!plan || plan->backend == FragmentExecutionBackend::FAST_GPU_NATIVE) ? "fast_gpu_native" : "unknown";
}

StorageBackendKind PlanStorageBackend(const shared_ptr<FragmentPlan> &plan, const shared_ptr<const FragmentLeafSourceSpec> &ls) {
    return ls ? ls->storage_backend : ((plan && plan->root) ? plan->root->storage_backend : StorageBackendKind::DUCKDB);
}

void CopyCollection(const ColumnDataCollection &src, ColumnDataCollection &dst) {
    ColumnDataScanState ss; src.InitializeScan(ss); DataChunk ch; src.InitializeScanChunk(ch);
    while (src.Scan(ss, ch)) if (ch.size() > 0) dst.Append(ch);
}

void ExecuteStreamingStages(ClientContext &ctx, const ColumnDataCollection &in, const vector<FragmentStreamingStage> &stages, ColumnDataCollection &final_out) {
    if (stages.empty()) { CopyCollection(in, final_out); return; }
    const ColumnDataCollection *cur = &in; unique_ptr<ColumnDataCollection> mid;
    for (size_t i = 0; i < stages.size(); ++i) {
        unique_ptr<ColumnDataCollection> nxt; ColumnDataCollection *dst = &final_out;
        if (i + 1 < stages.size()) { nxt = make_uniq<ColumnDataCollection>(ctx, stages[i].output_types); dst = nxt.get(); }
        switch (stages[i].kind) {
        case StreamingStageKind::PASSTHROUGH: CopyCollection(*cur, *dst); break;
        case StreamingStageKind::FILTER: ExecuteFilterStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::PROJECTION: ExecuteProjectionStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::AGGREGATE: ExecuteAggregateStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::ORDER: case StreamingStageKind::TOP_N: ExecuteOrderOrTopNStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::LIMIT: ExecuteLimitStage(ctx, *cur, stages[i], *dst); break;
        case StreamingStageKind::DISTINCT: ExecuteDistinctStage(ctx, *cur, stages[i], *dst); break;
        default: throw InternalException("Unsupported FragmentStreamingStage kind");
        }
        if (nxt) { mid = std::move(nxt); cur = mid.get(); }
    }
}

void ScanLeafSourceIntoCollection(ExecutionContext &exec_ctx, const FragmentLeafSourceSpec &ls, ColumnDataCollection &out) {
    if (!ls.table_function.function) throw InternalException("PhysicalGpuFragmentSource missing table scan function");
    unique_ptr<GlobalTableFunctionState> gs; unique_ptr<LocalTableFunctionState> lss;
    TableFunctionInitInput ii(ls.bind_data.get(), ls.column_ids, ls.projection_ids, ls.table_filters.get());
    if (ls.table_function.init_global) gs = ls.table_function.init_global(exec_ctx.client, ii);
    if (ls.table_function.init_local) lss = ls.table_function.init_local(exec_ctx, ii, gs.get());
    DataChunk ch; ch.Initialize(exec_ctx.client, ls.scan_types);
    for (;;) { ch.Reset(); TableFunctionInput ti(ls.bind_data.get(), lss.get(), gs.get()); ls.table_function.function(exec_ctx.client, ti, ch); if (!ch.size()) break; ch.Flatten(); out.Append(ch); }
}

void ResolveStageExpressions(ColumnBindingResolver &res, FragmentStreamingStage &st) {
    for (size_t i = 0; i < st.predicates.size(); ++i) res.VisitExpression(&st.predicates[i]);
    for (size_t i = 0; i < st.projections.size(); ++i) res.VisitExpression(&st.projections[i]);
    for (size_t i = 0; i < st.group_exprs.size(); ++i) res.VisitExpression(&st.group_exprs[i]);
    for (size_t i = 0; i < st.aggregates.size(); ++i) if (st.aggregates[i].input_expr) res.VisitExpression(&st.aggregates[i].input_expr);
    for (size_t i = 0; i < st.orders.size(); ++i) res.VisitExpression(&st.orders[i].expression);
    for (size_t i = 0; i < st.distinct_targets.size(); ++i) res.VisitExpression(&st.distinct_targets[i]);
}

} // namespace fragment_cpu_bridge
} // namespace tenzza
} // namespace duckdb
