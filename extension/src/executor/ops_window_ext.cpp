// SPDX-License-Identifier: Apache-2.0
// Native GPU Extended Window Execution: bounded ROWS frames, FIRST/LAST_VALUE,
// QUALIFY Top-K (`tenzza_window_qualify_topk`), lazy-payload QUALIFY, and
// memory-bounded partitioned execution (zero TLS, explicit partition_depth).
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 violations.

#include "executor/ops_window_ext.hpp"
#include "executor/ops_window_distinct.hpp"
#include "executor/ops_window_framed_distinct.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "executor/ops_m4_general.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"

#include "plan/memory_bounded_policy.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/scalar_value.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/ops_pruner_helpers.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace window_sort_setop_detail;

void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

namespace {

bool TryExtractConstI64Win(const Expression &expr, int64_t &out_val) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) return false;
    switch (c.return_type.id()) {
    case LogicalTypeId::TINYINT: out_val = TinyIntValue::Get(c.value); return true;
    case LogicalTypeId::SMALLINT: out_val = SmallIntValue::Get(c.value); return true;
    case LogicalTypeId::INTEGER: out_val = IntegerValue::Get(c.value); return true;
    case LogicalTypeId::BIGINT: out_val = BigIntValue::Get(c.value); return true;
    case LogicalTypeId::UTINYINT: out_val = static_cast<int64_t>(UTinyIntValue::Get(c.value)); return true;
    case LogicalTypeId::USMALLINT: out_val = static_cast<int64_t>(USmallIntValue::Get(c.value)); return true;
    case LogicalTypeId::UINTEGER: out_val = static_cast<int64_t>(UIntegerValue::Get(c.value)); return true;
    case LogicalTypeId::UBIGINT: {
        const uint64_t u = UBigIntValue::Get(c.value);
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        out_val = static_cast<int64_t>(u); return true;
    }
    default: return false;
    }
}

bool TryExtractWinDefaultBits(const Expression &expr, const LogicalType &vt, TenzzaDType vdt, int64_t &bits) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const BoundConstantExpression &c = expr.Cast<BoundConstantExpression>();
    if (c.value.IsNull()) return false;
    Value v = (c.value.type() != vt) ? c.value.DefaultCastAs(vt) : c.value;
    uint64_t hi = 0;
    return vdt != TENZZA_DTYPE_I128 && vdt != TENZZA_DTYPE_VARCHAR && ExtractFixedConstant(v, bits, hi);
}

inline uint32_t EncodeWinOrd(const BoundOrderByNode &ord) { return EncodeSortOrderFlags(ord.type, ord.null_order); }

void PopulateWindowKeyColumns(ExecRuntimeState &state, const DeviceTable &input, const BoundWindowExpression &wexpr,
                              DeviceTable &work, TenzzaWindowSpec &spec) {
    auto bind_keys = [&](bool ordered) -> uint32_t {
        const CompositeKeyLayout layout(ordered ? wexpr.orders.size() : wexpr.partitions.size());
        uint32_t *slots = ordered ? spec.order_col_idxs : spec.partition_col_idxs;
        auto col_at = [&](size_t i) -> DeviceColumn {
            DeviceColumn col = EvaluateExprOnGpu(state, input, ordered ? *wexpr.orders[i].expression : *wexpr.partitions[i], ExprLoweringSite::PROJECTION);
            if (col.logical_type.id() == LogicalTypeId::INTERVAL || col.logical_type.id() == LogicalTypeId::TIME_TZ)
                return MakeTemporalComparisonKey(state, col);
            return col;
        };
        auto fl_at = [&](size_t i) -> uint32_t { return ordered ? EncodeWinOrd(wexpr.orders[i]) : 0u; };
        for (size_t i = 0u; i < layout.Size(); ++i) {
            slots[i] = static_cast<uint32_t>(work.columns.size());
            if (ordered) spec.order_flags[i] = layout.Flags(i, fl_at(layout.Begin(i)));
            work.columns.push_back(ProjectCompositeKey(state, input.row_count, layout, i, col_at, fl_at));
        }
        return static_cast<uint32_t>(layout.Size());
    };
    spec.num_partition_keys = bind_keys(false); spec.num_order_keys = bind_keys(true);
}

void EnsureWindowWorkTableReady(DeviceTable &work, int32_t dev, bool require_all_flat) {
    for (size_t c = 0u; c < work.columns.size(); ++c) {
        if (work.columns[c].IsNativeNested()) work.columns[c] = EncodeNativeNestedSortKeyOnGpu(work.columns[c], dev);
        else if (work.columns[c].IsTransientDict()) EnsureFlatOnGpu(work.columns[c], dev);
    }
    if (require_all_flat || dev != 0) { EnsureTableFlatOnGpu(work, dev); return; }
    for (size_t c = 0u; c < work.columns.size(); ++c) {
        DeviceColumn &col = work.columns[c];
        if (!col.IsStoreRef()) continue;
        if (col.IsIndexedStoreRef()) { if (!col.CanUseIndexedFlexStr()) EnsureFlatOnGpu(col, dev); }
        else if (col.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && (col.dtype == TENZZA_DTYPE_I128 || col.dtype == TENZZA_DTYPE_VARCHAR))
            EnsureFlatOnGpu(col, dev);
    }
}

TenzzaTableDesc BuildWinTableDescIndexed(const DeviceTable &work, std::vector<TenzzaColumnView> &views) {
    views.clear(); views.reserve(work.columns.size());
    for (size_t c = 0u; c < work.columns.size(); ++c) views.push_back(work.columns[c].MakeViewAllowIndexed());
    TenzzaTableDesc d{}; d.num_cols = static_cast<uint32_t>(views.size()); d.row_count = work.row_count;
    d.cols = views.empty() ? nullptr : &views[0]; return d;
}

DeviceColumn RunBoundedWindowEvalOnGpu(ExecRuntimeState &state, const DeviceTable &work, const TenzzaWindowSpec &spec,
                                       const TenzzaWindowBoundedFrameSpec *bounds, const LogicalType &rt,
                                       TenzzaDType kdt, uint64_t init_vcap) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasWindowBounded()) throw NotImplementedException("Native GPU bounded window symbol is unavailable");
    std::vector<TenzzaColumnView> wv; const TenzzaTableDesc wdesc = BuildWinTableDescIndexed(work, wv);
    if (kdt != TENZZA_DTYPE_VARCHAR) {
        DeviceColumn dst = AllocateDeviceColumn(rt, kdt, work.row_count, 0ULL, true, state.device_id);
        TenzzaColumnView dv = dst.MakeMutableView();
        DispatchWindowBounded(wdesc, spec, bounds, dv, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window"); state.RecordKernelLaunch(1ULL);
        dst.row_count = dv.row_count; dst.has_nulls = (dv.has_nulls != 0u); return dst;
    }
    uint64_t bcap = std::max<uint64_t>(64ULL, init_vcap);
    DeviceColumn dst = AllocateDeviceColumn(rt, TENZZA_DTYPE_VARCHAR, work.row_count, bcap, true, state.device_id);
    for (int att = 0; att < 2; ++att) {
        TenzzaColumnView dv = dst.MakeMutableView(); dv.byte_count = bcap;
        const int32_t rc = api.window_eval_bounded(&wdesc, &spec, bounds, &dv, state.device_id);
        if (rc == TENZZA_WIN_ERR_BUFFER_TOO_SMALL && att == 0) {
            if (dv.byte_count > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) ThrowOnWindowStatus(rc);
            bcap = std::max<uint64_t>(64ULL, dv.byte_count); dst.data.Allocate(bcap, state.device_id); dst.byte_count = bcap; continue;
        }
        ThrowOnWindowStatus(rc);
        state.RecordVariant("window.native_gpu", "native_window"); state.RecordKernelLaunch(1ULL);
        dst.row_count = dv.row_count; dst.byte_count = dv.byte_count; dst.has_nulls = (dv.has_nulls != 0u); return dst;
    }
    throw InternalException("Bounded VARCHAR window evaluation exhausted buffer retry attempts");
}

void CollectExprBindsWin(const Expression &e, std::unordered_set<uint64_t> &ob, std::unordered_set<idx_t> &orr) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = e.Cast<BoundColumnRefExpression>(); if (cr.depth == 0) ob.insert(PackBindingKey(cr.binding)); return;
    }
    if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) { orr.insert(e.Cast<BoundReferenceExpression>().index); return; }
    ExpressionIterator::EnumerateChildren(e, [&](const Expression &ch) { CollectExprBindsWin(ch, ob, orr); });
}

void FlattenAndConjunctsWin(const Expression &e, std::vector<const Expression *> &out) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION &&
        e.Cast<BoundConjunctionExpression>().type == ExpressionType::CONJUNCTION_AND) {
        const auto &conj = e.Cast<BoundConjunctionExpression>();
        for (size_t i = 0u; i < conj.children.size(); ++i) if (conj.children[i]) FlattenAndConjunctsWin(*conj.children[i], out);
        return;
    }
    out.push_back(&e);
}

bool ResolveWinColThroughProjs(const Expression &ce, const std::vector<const ExecNode *> &projs, const ExecNode &wn, idx_t &widx_out) {
    const Expression *cur = &ce;
    for (size_t p = 0u; p < projs.size() && cur != nullptr; ++p) {
        const ExecNode *pr = projs[p]; const Expression *nxt = nullptr;
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &cr = cur->Cast<BoundColumnRefExpression>();
            for (size_t i = 0u; i < pr->output_bindings.size() && i < pr->expressions.size(); ++i)
                if (pr->output_bindings[i] == cr.binding) { nxt = pr->expressions[i].get(); break; }
        } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
            if (idx < pr->expressions.size()) nxt = pr->expressions[idx].get();
        }
        cur = nxt;
    }
    if (!cur) return false;
    const size_t nw = wn.expressions.size(), bc = (wn.output_bindings.size() >= nw) ? (wn.output_bindings.size() - nw) : 0u;
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &b = cur->Cast<BoundColumnRefExpression>().binding;
        if (b.table_index == wn.window_index && b.column_index < nw) { widx_out = b.column_index; return true; }
    } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = cur->Cast<BoundReferenceExpression>().index;
        if (idx >= bc && (idx - bc) < nw) { widx_out = idx - bc; return true; }
    }
    return false;
}

bool ExtractPeelableIntConstWin(const Expression &expr, int64_t &val) {
    const Expression *e = &expr;
    while (e && e->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &c = e->Cast<BoundCastExpression>();
        if (c.try_cast || !c.child || !e->return_type.IsIntegral() || !c.child->return_type.IsIntegral()) return false;
        e = c.child.get();
    }
    return e != nullptr && e->return_type.IsIntegral() && TryExtractConstI64Win(*e, val);
}

bool MatchQualifyCmp(const BoundComparisonExpression &cmp, const std::vector<const ExecNode *> &projs, const ExecNode &wn,
                     idx_t &wi_out, ExpressionType &nc_out, int64_t &kv_out) {
    if (!cmp.left || !cmp.right) return false;
    const Expression *cs = nullptr; nc_out = cmp.type;
    if (ResolveWinColThroughProjs(*cmp.left, projs, wn, wi_out)) cs = cmp.right.get();
    else if (ResolveWinColThroughProjs(*cmp.right, projs, wn, wi_out)) { cs = cmp.left.get(); nc_out = pruner_helpers::FlipComparisonTypeLocal(nc_out); }
    else return false;
    return ExtractPeelableIntConstWin(*cs, kv_out);
}

bool QualifyConjunctSatisfiedByTopK(const Expression &expr, const std::vector<const ExecNode *> &projs,
                                    const ExecNode &wn, idx_t qw, int64_t qk, bool slt) {
    if (qk <= 0LL || (slt && qk <= 1LL)) return true;
    const int64_t hi = slt ? (qk - 1LL) : qk;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        idx_t wi = 0; ExpressionType nc = ExpressionType::INVALID; int64_t kv = 0LL;
        if (!MatchQualifyCmp(expr.Cast<BoundComparisonExpression>(), projs, wn, wi, nc, kv) || wi != qw) return false;
        if (nc == ExpressionType::COMPARE_LESSTHANOREQUALTO) return kv >= hi;
        if (nc == ExpressionType::COMPARE_LESSTHAN) return kv > hi;
        if (nc == ExpressionType::COMPARE_GREATERTHANOREQUALTO) return kv <= 1LL;
        if (nc == ExpressionType::COMPARE_GREATERTHAN) return kv <= 0LL;
        return (nc == ExpressionType::COMPARE_EQUAL && hi == 1LL && kv == 1LL);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_BETWEEN) {
        const auto &b = expr.Cast<BoundBetweenExpression>(); idx_t wi = 0; int64_t lo = 0LL, up = 0LL;
        if (!b.input || !b.lower || !b.upper || !ResolveWinColThroughProjs(*b.input, projs, wn, wi) || wi != qw ||
            !ExtractPeelableIntConstWin(*b.lower, lo) || !ExtractPeelableIntConstWin(*b.upper, up)) return false;
        return ((b.lower_inclusive && lo <= 1LL) || (!b.lower_inclusive && lo <= 0LL)) &&
               ((b.upper_inclusive && up >= hi) || (!b.upper_inclusive && up > hi));
    }
    return false;
}

bool TryDetectVacuousQualifyTopK(const ExecNode &fn, const std::vector<const ExecNode *> &projs, const ExecNode &wn,
                                 idx_t &wi_out, idx_t &fi_out, TenzzaWindowFunc &fk_out, int64_t &k_out, bool &slt_out) {
    for (size_t fi = 0u; fi < fn.expressions.size(); ++fi) {
        if (!fn.expressions[fi]) continue;
        std::vector<const Expression *> flat; FlattenAndConjunctsWin(*fn.expressions[fi], flat);
        for (size_t ci = 0u; ci < flat.size(); ++ci) {
            if (!flat[ci] || flat[ci]->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) continue;
            idx_t wi = 0; ExpressionType nc = ExpressionType::INVALID; int64_t kv = 0LL;
            if (!MatchQualifyCmp(flat[ci]->Cast<BoundComparisonExpression>(), projs, wn, wi, nc, kv)) continue;
            if ((nc != ExpressionType::COMPARE_LESSTHANOREQUALTO && nc != ExpressionType::COMPARE_LESSTHAN && nc != ExpressionType::COMPARE_EQUAL) ||
                !(kv <= 0LL || (nc == ExpressionType::COMPARE_LESSTHAN && kv <= 1LL))) continue;
            if (!wn.expressions[wi] || wn.expressions[wi]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) continue;
            const auto &we = wn.expressions[wi]->Cast<BoundWindowExpression>();
            TenzzaWindowFunc fk = TENZZA_WIN_ROW_NUMBER; std::string fr;
            if (!TryMapWindowFunctionKind(we, fk, fr) ||
                (fk != TENZZA_WIN_ROW_NUMBER && fk != TENZZA_WIN_RANK && fk != TENZZA_WIN_DENSE_RANK) ||
                ClassifyWindowFrame(we, fr) == TENZZA_WIN_FRAME_UNSUPPORTED) continue;
            wi_out = wi; fi_out = static_cast<idx_t>(fi); fk_out = fk; k_out = kv;
            slt_out = (nc == ExpressionType::COMPARE_LESSTHAN); return true;
        }
    }
    return false;
}

void CollectWinExprRefs(const BoundWindowExpression &w, std::unordered_set<uint64_t> &b, std::unordered_set<idx_t> &r) {
    for (size_t i = 0u; i < w.children.size(); ++i) if (w.children[i]) CollectExprBindsWin(*w.children[i], b, r);
    for (size_t i = 0u; i < w.partitions.size(); ++i) if (w.partitions[i]) CollectExprBindsWin(*w.partitions[i], b, r);
    for (size_t i = 0u; i < w.orders.size(); ++i) if (w.orders[i].expression) CollectExprBindsWin(*w.orders[i].expression, b, r);
    for (size_t i = 0u; i < w.arg_orders.size(); ++i) if (w.arg_orders[i].expression) CollectExprBindsWin(*w.arg_orders[i].expression, b, r);
    if (w.filter_expr) CollectExprBindsWin(*w.filter_expr, b, r);
    if (w.start_expr) CollectExprBindsWin(*w.start_expr, b, r);
    if (w.end_expr) CollectExprBindsWin(*w.end_expr, b, r);
    if (w.offset_expr) CollectExprBindsWin(*w.offset_expr, b, r);
    if (w.default_expr) CollectExprBindsWin(*w.default_expr, b, r);
}

inline bool SameWinInput(const Expression &a, const Expression &b) {
    return a.return_type == b.return_type && !a.IsVolatile() && !b.IsVolatile() &&
           !a.HasParameter() && !b.HasParameter() && !a.HasSubquery() && !b.HasSubquery() &&
           !ExprContainsErrorFunction(a) && !ExprContainsErrorFunction(b) && a.Equals(b);
}
bool SameWinKeys(const BoundWindowExpression &a, const BoundWindowExpression &b) {
    if (a.partitions.size() != b.partitions.size() || a.orders.size() != b.orders.size()) return false;
    for (size_t i = 0u; i < a.partitions.size(); ++i) if (!SameWinInput(*a.partitions[i], *b.partitions[i])) return false;
    for (size_t i = 0u; i < a.orders.size(); ++i)
        if (EncodeWinOrd(a.orders[i]) != EncodeWinOrd(b.orders[i]) || !SameWinInput(*a.orders[i].expression, *b.orders[i].expression)) return false;
    return true;
}

void AppendWinOut(ExecRuntimeState &state, DeviceTable &out, DeviceColumn dst, const LogicalType &rt, uint8_t post_scale) {
    if (post_scale > 0u) dst = ScaleDecimalF64OnGpu(state, dst, post_scale);
    TenzzaDType edt = dst.dtype;
    if (!TryMapLogicalTypeToBridgeDType(rt, edt)) throw NotImplementedException("Unsupported GPU window result type: " + rt.ToString());
    if (dst.dtype != edt) {
        dst = CastColumnOnGpu(state, dst, rt);
        if (dst.dtype != edt) throw InternalException("GPU window output has incompatible storage for " + rt.ToString());
    }
    dst.logical_type = rt; out.columns.push_back(std::move(dst));
}

inline bool WinUsesValCol(int32_t fn) {
    return fn != TENZZA_WIN_ROW_NUMBER && fn != TENZZA_WIN_RANK && fn != TENZZA_WIN_DENSE_RANK &&
           fn != TENZZA_WIN_PERCENT_RANK && fn != TENZZA_WIN_CUME_DIST && fn != TENZZA_WIN_COUNT_STAR;
}

struct WindowBatch {
    DeviceTable work;
    std::vector<TenzzaWindowSpec> specs;
    std::vector<TenzzaWindowBoundedFrameSpec> bounds;
    std::vector<DeviceColumn> outputs;
    std::vector<const BoundWindowExpression *> exprs;
    std::vector<uint8_t> scales;
    uint64_t val_bytes = 0; bool use_frames = false;

    const DeviceColumn *SharedVal(const Expression &expr) const {
        for (size_t i = 0u; i < specs.size(); ++i)
            if (WinUsesValCol(specs[i].func_kind) && work.columns[specs[i].value_col_idx].logical_type == expr.return_type &&
                SameWinInput(expr, *exprs[i]->children[0])) return &work.columns[specs[i].value_col_idx];
        return nullptr;
    }
    bool CanAppend(const BoundWindowExpression &expr) const {
        if (exprs.empty() || !GetNativeAnalyticalApi().window_eval_batch) return false;
        std::string ig;
        if (expr.distinct || exprs.front()->distinct || IsWholePartitionAggViaGroupedExec(expr, ig) ||
            IsWholePartitionAggViaGroupedExec(*exprs.front(), ig) ||
            ShouldExecuteViaFramedWindowOnGpu(expr, ig) || ShouldExecuteViaFramedWindowOnGpu(*exprs.front(), ig)) return false;
        if (!expr.children.empty()) {
            TenzzaDType dt = TENZZA_DTYPE_I64;
            if (!expr.children[0] || !TryMapLogicalTypeToBridgeDType(expr.children[0]->return_type, dt) ||
                (val_bytes + DTypeElementBytes(dt) > 2u * sizeof(uint64_t) && !SharedVal(*expr.children[0]))) return false;
        }
        return SameWinKeys(*exprs.front(), expr);
    }
    void ShareKeys(DeviceTable &target, TenzzaWindowSpec &spec) const {
        const auto &src = specs.front();
        spec.num_partition_keys = src.num_partition_keys; spec.num_order_keys = src.num_order_keys;
        for (uint32_t i = 0u; i < src.num_partition_keys; ++i) spec.partition_col_idxs[i] = src.partition_col_idxs[i];
        for (uint32_t i = 0u; i < src.num_order_keys; ++i) { spec.order_col_idxs[i] = src.order_col_idxs[i]; spec.order_flags[i] = src.order_flags[i]; }
        for (uint32_t i = 0u; i < src.num_partition_keys + src.num_order_keys; ++i) target.columns.push_back(ShareColumn(work.columns[i]));
    }
    void Append(DeviceTable &source, TenzzaWindowSpec spec, bool needs_val, DeviceColumn output,
                const BoundWindowExpression &expr, uint8_t scale, const TenzzaWindowBoundedFrameSpec &frame, bool ext) {
        if (specs.empty()) { work = std::move(source); if (needs_val) val_bytes = DTypeElementBytes(work.columns[spec.value_col_idx].dtype); }
        else if (needs_val) {
            auto &val = source.columns[spec.value_col_idx]; size_t idx = work.columns.size();
            for (size_t i = 0u; i < specs.size(); ++i)
                if (WinUsesValCol(specs[i].func_kind) && work.columns[specs[i].value_col_idx].dtype == val.dtype &&
                    work.columns[specs[i].value_col_idx].logical_type == val.logical_type &&
                    SameWinInput(*expr.children[0], *exprs[i]->children[0])) { idx = specs[i].value_col_idx; break; }
            if (idx == work.columns.size()) { val_bytes += DTypeElementBytes(val.dtype); work.columns.push_back(std::move(val)); }
            spec.value_col_idx = static_cast<uint32_t>(idx);
        }
        specs.push_back(spec); bounds.push_back(frame); use_frames = use_frames || ext;
        outputs.push_back(std::move(output)); exprs.push_back(&expr); scales.push_back(scale);
    }
    void Flush(ExecRuntimeState &state, DeviceTable &out) {
        if (specs.empty()) return;
        EnsureWindowWorkTableReady(work, state.device_id, !use_frames);
        std::vector<TenzzaColumnView> ins;
        const auto desc = use_frames ? BuildWinTableDescIndexed(work, ins) : work.BuildTableDesc(ins);
        std::vector<TenzzaColumnView> dest; dest.reserve(outputs.size());
        for (auto &c : outputs) dest.push_back(c.MakeMutableView());
        if (use_frames) ThrowOnWindowStatus(GetNativeAnalyticalApi().window_eval_frames(&desc, specs.data(), bounds.data(), static_cast<uint32_t>(specs.size()), dest.data(), state.device_id));
        else if (specs.size() == 1u) DispatchWindow(desc, specs[0], dest[0], state.device_id);
        else ThrowOnWindowStatus(GetNativeAnalyticalApi().window_eval_batch(&desc, specs.data(), static_cast<uint32_t>(specs.size()), dest.data(), state.device_id));
        state.RecordVariant("window.native_gpu", "native_window"); state.RecordKernelLaunch(1ULL);
        for (size_t i = 0u; i < outputs.size(); ++i) {
            outputs[i].row_count = dest[i].row_count; outputs[i].has_nulls = dest[i].has_nulls != 0;
            AppendWinOut(state, out, std::move(outputs[i]), exprs[i]->return_type, scales[i]);
        }
        work = DeviceTable(); specs.clear(); bounds.clear(); outputs.clear(); exprs.clear(); scales.clear();
        val_bytes = 0; use_frames = false;
    }
};

void ResolveLazyMaskActiveIds(ExecRuntimeState &state, DeviceTable &base_in, const char *tag,
                              DeviceBuffer &d_active_owned, const uint32_t *&d_active_ptr, uint64_t &active_rows) {
    active_rows = base_in.row_count; d_active_ptr = nullptr;
    if (!base_in.has_filter_bitmask) return;
    if (base_in.has_filter_surviving_count && base_in.filter_surviving_count == 0ULL) { active_rows = 0ULL; return; }
    const bool reuse = base_in.device_id == state.device_id && base_in.has_filter_surviving_count &&
                       !base_in.filter_surviving_row_ids.Empty() && base_in.filter_surviving_count <= base_in.row_count &&
                       base_in.filter_surviving_count * sizeof(uint32_t) <= base_in.filter_surviving_row_ids.SizeBytes();
    if (reuse) { d_active_ptr = base_in.filter_surviving_row_ids.As<uint32_t>(); active_rows = base_in.filter_surviving_count; return; }
    const uint64_t cap = (base_in.has_filter_surviving_count && base_in.filter_surviving_count <= base_in.row_count)
                             ? base_in.filter_surviving_count : base_in.row_count;
    d_active_owned.Allocate(std::max<uint64_t>(1ULL, cap) * sizeof(uint32_t), state.device_id);
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, base_in.filter_bitmask.As<uint64_t>(), base_in.row_count,
                                                      d_active_owned.As<uint32_t>(), &active_rows, state.device_id), tag);
    state.RecordKernelLaunch(1ULL); d_active_ptr = d_active_owned.As<uint32_t>();
}

DeviceBuffer MapLazyIdsToBaseWin(ExecRuntimeState &state, const DeviceTable &base_in, const DeviceBuffer &d_act_owned,
                                 uint64_t act_rows, const int32_t *sel_ids, uint64_t out_n) {
    DeviceColumn ac; ac.logical_type = LogicalType::UINTEGER; ac.dtype = TENZZA_DTYPE_U32;
    ac.row_count = act_rows; ac.device_id = state.device_id;
    ac.data = d_act_owned.Empty() ? base_in.filter_surviving_row_ids.Share() : d_act_owned.Share();
    DeviceColumn m = GatherColumn(ac, sel_ids, out_n, false, state.device_id);
    state.RecordKernelLaunch(1ULL);
    return std::move(m.data);
}

void EvalPeeledProjsWin(ExecRuntimeState &state, DeviceTable &stage, const std::vector<const ExecNode *> &peeled_projs,
                        const std::vector<std::vector<uint8_t>> &need_mask, bool fill_null) {
    for (size_t p = peeled_projs.size(); p > 0u; --p) {
        const size_t pi = p - 1u; const ExecNode *pr = peeled_projs[pi];
        ScopedWssActivePlanGuard pguard(state, pr->phys_plan.cost_selected ? &pr->phys_plan : nullptr);
        DeviceTable nxt; nxt.row_count = stage.row_count; nxt.device_id = state.device_id;
        nxt.bindings = pr->output_bindings; nxt.columns.resize(pr->expressions.size());
        for (size_t i = 0u; i < pr->expressions.size(); ++i) {
            if (!need_mask[pi][i]) {
                if (fill_null) nxt.columns[i] = MakeAllNullColumnOnGpu((i < pr->output_types.size()) ? pr->output_types[i] : pr->expressions[i]->return_type, stage.row_count, state.device_id);
                continue;
            }
            CheckNonBinaryCollationOrThrow(*pr->expressions[i]);
            DeviceColumn ec = EvaluateExprOnGpu(state, stage, *pr->expressions[i], ExprLoweringSite::PROJECTION);
            if (i < pr->output_types.size() && ec.logical_type != pr->output_types[i]) ec = CastColumnOnGpu(state, ec, pr->output_types[i]);
            nxt.columns[i] = std::move(ec);
        }
        stage = std::move(nxt);
    }
}

bool PropagateQualifyDemand(const ExecNode &filter_node, const std::vector<const ExecNode *> &projs,
                            const ExecNode &win_node, size_t base_cnt, size_t n_win,
                            const std::unordered_set<uint64_t> &top_binds, const std::unordered_set<idx_t> &top_refs,
                            bool use_proj_map, std::vector<std::vector<uint8_t>> &p_need,
                            std::vector<uint8_t> &b_need, std::vector<uint8_t> &w_need) {
    const size_t np = projs.size();
    auto mark_from = [&](const std::unordered_set<uint64_t> &lb, const std::unordered_set<idx_t> &lr,
                         const vector<ColumnBinding> &binds, size_t offset, size_t cnt, std::vector<uint8_t> &dst) {
        for (size_t i = 0u; i < cnt; ++i)
            if (lr.find(static_cast<idx_t>(offset + i)) != lr.end() || lb.find(PackBindingKey(binds[offset + i])) != lb.end()) dst[i] = 1u;
    };
    if (np > 0u) {
        for (size_t p = 0u; p < np; ++p) p_need[p].assign(projs[p]->expressions.size(), 0u);
        const size_t n0 = projs[0]->expressions.size();
        if (use_proj_map) {
            if (filter_node.projection_map.empty()) p_need[0].assign(n0, 1u);
            else for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
                if (filter_node.projection_map[i] >= n0) return false;
                p_need[0][filter_node.projection_map[i]] = 1u;
            }
        }
        mark_from(top_binds, top_refs, projs[0]->output_bindings, 0u, n0, p_need[0]);
        for (size_t p = 0u; p < np; ++p) {
            std::unordered_set<uint64_t> lb; std::unordered_set<idx_t> lr;
            for (size_t i = 0u; i < projs[p]->expressions.size(); ++i) if (p_need[p][i]) CollectExprBindsWin(*projs[p]->expressions[i], lb, lr);
            if (p + 1u < np) mark_from(lb, lr, projs[p + 1u]->output_bindings, 0u, projs[p + 1u]->expressions.size(), p_need[p + 1u]);
            else { mark_from(lb, lr, win_node.output_bindings, 0u, base_cnt, b_need); mark_from(lb, lr, win_node.output_bindings, base_cnt, n_win, w_need); }
        }
        return true;
    }
    if (use_proj_map) {
        if (filter_node.projection_map.empty()) { b_need.assign(base_cnt, 1u); w_need.assign(n_win, 1u); }
        else for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) {
            const idx_t s = filter_node.projection_map[i];
            if (s < base_cnt) b_need[s] = 1u; else if (s - base_cnt < n_win) w_need[s - base_cnt] = 1u; else return false;
        }
    }
    mark_from(top_binds, top_refs, win_node.output_bindings, 0u, base_cnt, b_need);
    mark_from(top_binds, top_refs, win_node.output_bindings, base_cnt, n_win, w_need);
    return true;
}

DeviceTable ProjectStageByFilterMap(DeviceTable &&stage, const ExecNode &filter_node, int32_t dev) {
    if (filter_node.projection_map.empty()) { stage.bindings = filter_node.output_bindings; return std::move(stage); }
    DeviceTable res; res.row_count = stage.row_count; res.device_id = dev; res.bindings = filter_node.output_bindings;
    for (size_t i = 0u; i < filter_node.projection_map.size(); ++i) res.columns.push_back(ShareColumn(stage.columns[filter_node.projection_map[i]]));
    return res;
}

DeviceTable ExecuteWindowExtOnPreparedInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                                            const std::vector<uint8_t> *win_needed, bool share_input_cols,
                                            int partition_depth = 0) {
    {
        DeviceTable part_out;
        auto run_slice = [&](DeviceTable &slice_in, int next_depth) -> DeviceTable {
            return ExecuteWindowExtOnPreparedInput(state, node, slice_in, win_needed, false, next_depth);
        };
        if (ops_detail::TryExecutePartitionedWindowOnPreparedInput(state, node, input, win_needed, share_input_cols, run_slice, part_out, partition_depth))
            return part_out;
    }
    DeviceTable out; out.row_count = input.row_count; out.device_id = state.device_id;
    if (share_input_cols) {
        out.bindings = node.output_bindings; out.columns.reserve(input.columns.size() + node.expressions.size());
        for (size_t c = 0u; c < input.columns.size(); ++c) out.columns.push_back(ShareColumn(input.columns[c]));
    } else out.columns.reserve(node.expressions.size());

    const bool has_pre = (node.window_lowering.frame_kinds.size() == node.expressions.size() &&
                          node.window_lowering.bounded_frame_specs.size() == node.expressions.size() &&
                          node.window_lowering.has_bounded_frames.size() == node.expressions.size());
    const bool has_pre_ext = (node.window_lowering.ext_frame_specs.size() == node.expressions.size() &&
                              node.window_lowering.has_ext_frames.size() == node.expressions.size());
    const bool has_bounded_api = GetNativeAnalyticalApi().HasWindowBounded();
    const bool has_frame_batch = GetNativeAnalyticalApi().window_eval_frames != nullptr;
    const bool force_m4 = (state.forced_variant == "window.general_t1");

    WindowBatch batch;
    for (size_t w = 0u; w < node.expressions.size(); ++w) {
        if (win_needed != nullptr && w < win_needed->size() && !(*win_needed)[w]) { batch.Flush(state, out); out.columns.push_back(DeviceColumn()); continue; }
        if (!node.expressions[w] || node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW)
            throw InternalException("Non-window expression inside WINDOW node");
        const BoundWindowExpression &wexpr = node.expressions[w]->Cast<BoundWindowExpression>();
        CheckNonBinaryCollationOrThrow(wexpr);
        if (wexpr.filter_expr) CheckNonBinaryCollationOrThrow(*wexpr.filter_expr);

        std::string wp_fail;
        if (IsWholePartitionAggViaGroupedExec(wexpr, wp_fail)) { batch.Flush(state, out); out.columns.push_back(ExecuteWholePartitionDistinctWindowOnGpu(state, input, wexpr)); continue; }
        if (ShouldExecuteViaFramedWindowOnGpu(wexpr, wp_fail)) { batch.Flush(state, out); out.columns.push_back(ExecuteFramedWindowOnGpu(state, input, wexpr)); continue; }
        if (NeedsM4GeneralWindow(wexpr) || (has_pre_ext && node.window_lowering.has_ext_frames[w] != 0u) || (force_m4 && !wexpr.distinct)) {
            std::string fr; TenzzaWindowFrameKind fk = TENZZA_WIN_FRAME_UNSUPPORTED; TenzzaWindowExtFrameSpec ext{};
            if (has_pre && has_pre_ext && node.window_lowering.has_ext_frames[w] != 0u) { fk = node.window_lowering.frame_kinds[w]; ext = node.window_lowering.ext_frame_specs[w]; }
            else if (!ClassifyM4GeneralWindowFrame(wexpr, fk, ext, fr)) throw NotImplementedException("Unsupported M4 GPU window frame: " + fr);
            TenzzaWindowFunc fnk = TENZZA_WIN_ROW_NUMBER;
            if (!TryMapWindowFunctionKind(wexpr, fnk, fr)) throw NotImplementedException("Unsupported GPU window function: " + fr);
            batch.Flush(state, out); out.columns.push_back(ExecuteM4GeneralWindowExprOnGpu(state, input, wexpr, fnk, fk, ext)); continue;
        }

        std::string fr; TenzzaWindowBoundedFrameSpec bounds{}; bool has_bounded = false;
        TenzzaWindowFrameKind fk = has_pre ? node.window_lowering.frame_kinds[w] : ClassifyWindowFrame(wexpr, bounds, has_bounded, fr);
        if (has_pre) { bounds = node.window_lowering.bounded_frame_specs[w]; has_bounded = (node.window_lowering.has_bounded_frames[w] != 0u); }
        if (fk == TENZZA_WIN_FRAME_UNSUPPORTED) throw NotImplementedException("Unsupported GPU window frame: " + fr);
        TenzzaWindowFunc fnk = TENZZA_WIN_ROW_NUMBER;
        if (!TryMapWindowFunctionKind(wexpr, fnk, fr)) throw NotImplementedException("Unsupported GPU window function: " + fr);
        if (input.row_count == 0ULL) {
            TenzzaDType odt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(wexpr.return_type, odt)) throw NotImplementedException("Unsupported window output type: " + wexpr.return_type.ToString());
            out.columns.push_back(AllocateDeviceColumn(wexpr.return_type, odt, 0ULL, 0ULL, true, state.device_id)); continue;
        }
        if (wexpr.distinct && fnk != TENZZA_WIN_MIN && fnk != TENZZA_WIN_MAX) { batch.Flush(state, out); out.columns.push_back(ExecuteWholePartitionDistinctWindowOnGpu(state, input, wexpr)); continue; }

        DeviceTable work; work.row_count = input.row_count; work.device_id = state.device_id;
        TenzzaWindowSpec spec{}; spec.func_kind = static_cast<int32_t>(fnk); spec.frame_kind = static_cast<int32_t>(fk);
        if (batch.CanAppend(wexpr)) batch.ShareKeys(work, spec);
        else { batch.Flush(state, out); PopulateWindowKeyColumns(state, input, wexpr, work, spec); }

        const bool needs_val = WinUsesValCol(fnk);
        uint8_t dec_scale = 0u; TenzzaDType vdt = TENZZA_DTYPE_I64; LogicalType vlt = LogicalType::BIGINT;
        uint64_t init_vcap = 0ULL; DeviceColumn indirect; bool select_src = false;
        auto make_arange_payload = [&]() {
            DeviceColumn ar; ar.logical_type = LogicalType::INTEGER; ar.dtype = TENZZA_DTYPE_I32; ar.row_count = input.row_count; ar.device_id = state.device_id;
            ar.data = MakeArangeI32OnGpu(0LL, input.row_count, state.device_id); state.RecordKernelLaunch(1ULL);
            spec.has_default_value = 1u; spec.default_i64_or_bits = -1LL; return ar;
        };
        if (needs_val) {
            if (wexpr.children.empty() || !wexpr.children[0]) throw InternalException("Window function missing required input child");
            const DeviceColumn *sh = batch.SharedVal(*wexpr.children[0]);
            DeviceColumn vc = sh ? ShareColumn(*sh) : EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
            vlt = wexpr.children[0]->return_type;
            if (vlt.id() == LogicalTypeId::SQLNULL &&
                (fnk == TENZZA_WIN_FIRST_VALUE || fnk == TENZZA_WIN_LAST_VALUE || fnk == TENZZA_WIN_MIN ||
                 fnk == TENZZA_WIN_MAX || fnk == TENZZA_WIN_SUM_I128 || fnk == TENZZA_WIN_SUM_F64 || fnk == TENZZA_WIN_AVG)) {
                batch.Flush(state, out); state.RecordVariant("window.native_gpu", "native_window");
                out.columns.push_back(MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id)); continue;
            }
            if (vlt.id() == LogicalTypeId::DECIMAL) {
                const uint8_t ds = DecimalType::GetScale(vlt);
                if (fnk == TENZZA_WIN_AVG && ds > 0u) dec_scale = ds;
                else if (fnk == TENZZA_WIN_SUM_F64 && ds > 0u) { vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE); vlt = LogicalType::DOUBLE; }
            }
            vdt = vc.dtype;
            if (vdt == TENZZA_DTYPE_VARCHAR)
                init_vcap = vc.IsFlat() ? std::max<uint64_t>(256ULL, vc.byte_count * 2ULL) : std::max<uint64_t>(256ULL, input.row_count * 16ULL);

            if (fnk == TENZZA_WIN_NTH_ROW_ID) {
                select_src = true; indirect = std::move(vc); vc = EvaluateExprOnGpu(state, input, *wexpr.children[1], ExprLoweringSite::PROJECTION);
            } else if (fnk == TENZZA_WIN_LAG || fnk == TENZZA_WIN_LEAD) {
                spec.lag_lead_offset = 1LL;
                if (wexpr.offset_expr && wexpr.offset_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                    wexpr.offset_expr->Cast<BoundConstantExpression>().value.IsNull()) {
                    batch.Flush(state, out); state.RecordVariant("window.native_gpu", "native_window");
                    out.columns.push_back(MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id)); continue;
                }
                const bool dyn = wexpr.offset_expr && !TryExtractConstI64Win(*wexpr.offset_expr, spec.lag_lead_offset);
                const bool ndef = !wexpr.default_expr || (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                                                          wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
                int64_t bits = 0;
                if (dyn) {
                    DeviceColumn offs = EvaluateExprOnGpu(state, input, *wexpr.offset_expr, ExprLoweringSite::PROJECTION);
                    if (offs.logical_type != LogicalType::BIGINT) offs = CastColumnOnGpu(state, offs, LogicalType::BIGINT);
                    spec.func_kind = (fnk == TENZZA_WIN_LAG) ? TENZZA_WIN_LAG_ROW_ID : TENZZA_WIN_LEAD_ROW_ID;
                    select_src = true; indirect = std::move(vc); vc = std::move(offs);
                } else if (vdt != TENZZA_DTYPE_VARCHAR && !vc.IsNativeNested() && (ndef || TryExtractWinDefaultBits(*wexpr.default_expr, vlt, vdt, bits))) {
                    spec.has_default_value = ndef ? 0u : 1u; spec.default_i64_or_bits = bits;
                } else { select_src = true; indirect = std::move(vc); vc = make_arange_payload(); }
            } else if ((fnk == TENZZA_WIN_MIN || fnk == TENZZA_WIN_MAX) && (vlt.id() == LogicalTypeId::INTERVAL || vc.IsNativeNested())) {
                select_src = true; indirect = std::move(vc);
                vc = (vlt.id() == LogicalTypeId::INTERVAL) ? MakeTemporalComparisonKey(state, indirect) : EncodeNativeNestedSortKeyOnGpu(indirect, state.device_id);
                spec.func_kind = (fnk == TENZZA_WIN_MIN) ? TENZZA_WIN_MIN_ROW_ID : TENZZA_WIN_MAX_ROW_ID;
            } else if ((fnk == TENZZA_WIN_FIRST_VALUE || fnk == TENZZA_WIN_LAST_VALUE) &&
                       (vc.IsNativeNested() || (vc.dtype == TENZZA_DTYPE_VARCHAR && vc.IsGpuColumnStoreRef() && !wexpr.ignore_nulls &&
                                                input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())))) {
                select_src = true; indirect = std::move(vc); vc = make_arange_payload();
            }
            spec.value_col_idx = static_cast<uint32_t>(work.columns.size()); work.columns.push_back(std::move(vc));
        }
        if (work.columns.empty()) work.columns.push_back(MakeConstantColumnOnGpu(Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));

        if (select_src) {
            batch.Flush(state, out); EnsureWindowWorkTableReady(work, state.device_id, true);
            DeviceColumn sr = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, input.row_count, 0ULL, true, state.device_id);
            std::vector<TenzzaColumnView> wv; const TenzzaTableDesc wd = work.BuildTableDesc(wv); TenzzaColumnView rv = sr.MakeMutableView();
            if (has_bounded_api && (fk == TENZZA_WIN_FRAME_ROWS_BOUNDED || spec.func_kind != fnk || fnk == TENZZA_WIN_NTH_ROW_ID ||
                                    fnk == TENZZA_WIN_FIRST_VALUE || fnk == TENZZA_WIN_LAST_VALUE))
                DispatchWindowBounded(wd, spec, (fk == TENZZA_WIN_FRAME_ROWS_BOUNDED) ? &bounds : nullptr, rv, state.device_id);
            else DispatchWindow(wd, spec, rv, state.device_id);
            state.RecordVariant("window.native_gpu", "native_window"); state.RecordKernelLaunch(1ULL);
            sr.row_count = rv.row_count; sr.has_nulls = (rv.has_nulls != 0u);

            DeviceColumn er; const int32_t *gids = sr.data.As<int32_t>();
            if (sr.has_nulls && !sr.valid_bits.Empty()) {
                DeviceColumn neg1 = MakeConstantColumnOnGpu(Value::INTEGER(-1), LogicalType::INTEGER, input.row_count, state.device_id);
                TenzzaExprProgramDesc cp{}; cp.num_instructions = 3u; cp.output_reg = 2u; cp.output_dtype = TENZZA_DTYPE_I32; cp.num_inputs = 2u; cp.max_live_regs = 3u;
                SetJoinInstr(cp.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I32);
                SetJoinInstr(cp.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_I32);
                SetJoinInstr(cp.instructions[2], TENZZA_EOP_COALESCE, 2, 0, 1, 0, TENZZA_DTYPE_I32);
                std::vector<const DeviceColumn *> ci(2u); ci[0] = &sr; ci[1] = &neg1;
                er = RunCompiledProgramOnGpu(state, cp, ci, LogicalType::INTEGER); gids = er.data.As<int32_t>();
            }
            DeviceColumn gath = GatherColumn(indirect, gids, input.row_count, true, state.device_id); state.RecordKernelLaunch(1ULL);
            const bool def_null = !wexpr.default_expr || (wexpr.default_expr->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
                                                          wexpr.default_expr->Cast<BoundConstantExpression>().value.IsNull());
            DeviceColumn dst;
            if (def_null) dst = std::move(gath);
            else {
                DeviceColumn dc = EvaluateExprOnGpu(state, input, *wexpr.default_expr, ExprLoweringSite::PROJECTION);
                if (dc.logical_type != gath.logical_type) dc = CastColumnOnGpu(state, dc, gath.logical_type);
                if (dc.IsStoreRef()) EnsureFlatOnGpu(dc, state.device_id);
                if (gath.IsStoreRef()) EnsureFlatOnGpu(gath, state.device_id);
                TenzzaExprProgramDesc ip{}; ip.num_instructions = 3u; ip.output_reg = 2u; ip.output_dtype = TENZZA_DTYPE_BOOL; ip.num_inputs = 1u; ip.max_live_regs = 3u;
                SetJoinInstr(ip.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_I32);
                SetJoinInstr(ip.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_I32, -1LL);
                SetJoinInstr(ip.instructions[2], TENZZA_EOP_NOT_EQUAL, 2, 0, 1, 0, TENZZA_DTYPE_BOOL);
                DeviceColumn inb = RunCompiledProgramOnGpu(state, ip, std::vector<const DeviceColumn *>(1u, &sr), LogicalType::BOOLEAN);
                dst = MuxColumnsOnBoolOnGpu(state, inb, gath, dc, gath.logical_type);
            }
            AppendWinOut(state, out, std::move(dst), wexpr.return_type, 0u); continue;
        }

        TenzzaDType kdt = TENZZA_DTYPE_I64;
        switch (fnk) {
        case TENZZA_WIN_ROW_NUMBER: case TENZZA_WIN_RANK: case TENZZA_WIN_DENSE_RANK:
        case TENZZA_WIN_NTILE: case TENZZA_WIN_COUNT: case TENZZA_WIN_COUNT_STAR: kdt = TENZZA_DTYPE_I64; break;
        case TENZZA_WIN_SUM_I128: kdt = TENZZA_DTYPE_I128; break;
        case TENZZA_WIN_PERCENT_RANK: case TENZZA_WIN_CUME_DIST: kdt = TENZZA_DTYPE_F64; break;
        case TENZZA_WIN_SUM_F64: case TENZZA_WIN_AVG:
            kdt = (wexpr.return_type.id() == LogicalTypeId::TIME || wexpr.return_type.id() == LogicalTypeId::TIMESTAMP ||
                   wexpr.return_type.id() == LogicalTypeId::TIMESTAMP_TZ) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_F64;
            break;
        case TENZZA_WIN_LAG: case TENZZA_WIN_LEAD: case TENZZA_WIN_AVG_TIME_TZ: case TENZZA_WIN_AVG_INTERVAL:
        case TENZZA_WIN_MIN: case TENZZA_WIN_MAX: case TENZZA_WIN_FIRST_VALUE: case TENZZA_WIN_LAST_VALUE: kdt = vdt; break;
        default: throw NotImplementedException("Unsupported window function kind");
        }
        const bool needs_ext = fk == TENZZA_WIN_FRAME_ROWS_BOUNDED || has_bounded || fnk == TENZZA_WIN_FIRST_VALUE ||
                               fnk == TENZZA_WIN_LAST_VALUE || fnk == TENZZA_WIN_AVG_TIME_TZ || fnk == TENZZA_WIN_AVG_INTERVAL;
        const bool unord_fp = has_frame_batch && spec.num_order_keys == 0u && fk == TENZZA_WIN_FRAME_FULL_PARTITION &&
                              (fnk == TENZZA_WIN_COUNT_STAR || fnk == TENZZA_WIN_COUNT || fnk == TENZZA_WIN_SUM_I128 ||
                               fnk == TENZZA_WIN_SUM_F64 || fnk == TENZZA_WIN_AVG || fnk == TENZZA_WIN_MIN || fnk == TENZZA_WIN_MAX);
        const bool use_bnd = has_bounded_api && (needs_ext || unord_fp || ((fnk == TENZZA_WIN_MIN || fnk == TENZZA_WIN_MAX || fnk == TENZZA_WIN_COUNT) && vdt == TENZZA_DTYPE_VARCHAR));
        if (use_bnd && (!has_frame_batch || kdt == TENZZA_DTYPE_VARCHAR)) {
            batch.Flush(state, out); EnsureWindowWorkTableReady(work, state.device_id, false);
            AppendWinOut(state, out, RunBoundedWindowEvalOnGpu(state, work, spec, (fk == TENZZA_WIN_FRAME_ROWS_BOUNDED) ? &bounds : nullptr,
                                                               wexpr.return_type, kdt, init_vcap), wexpr.return_type, dec_scale);
        } else {
            if (needs_ext && !has_frame_batch) throw NotImplementedException("Extended native GPU window evaluator is unavailable");
            DeviceColumn dst = AllocateDeviceColumn(wexpr.return_type, kdt, input.row_count, 0ULL, true, state.device_id);
            const bool rr = has_frame_batch && (fnk == TENZZA_WIN_ROW_NUMBER || fnk == TENZZA_WIN_RANK || fnk == TENZZA_WIN_DENSE_RANK);
            batch.Append(work, spec, needs_val, std::move(dst), wexpr, dec_scale, bounds, use_bnd || needs_ext || rr);
        }
    }
    batch.Flush(state, out); return out;
}

bool TryExecuteQualifyLazyPayloadFilter(ExecRuntimeState &state, const ExecNode &filter_node,
                                        const std::vector<const ExecNode *> &peeled_projs,
                                        const ExecNode &win_node, DeviceTable &out_table,
                                        DeviceTable *pre_exec_base_in = nullptr) {
    if (filter_node.expressions.empty()) return false;
    const size_t n_win = win_node.expressions.size();
    if (win_node.output_bindings.size() < n_win) return false;
    const size_t base_cnt = win_node.output_bindings.size() - n_win, np = peeled_projs.size();

    std::unordered_set<uint64_t> fbinds, ebinds; std::unordered_set<idx_t> frefs, erefs;
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (!filter_node.expressions[fi]) continue;
        if (ExprContainsErrorFunction(*filter_node.expressions[fi])) return false;
        CheckNonBinaryCollationOrThrow(*filter_node.expressions[fi]);
        CollectExprBindsWin(*filter_node.expressions[fi], fbinds, frefs);
    }

    std::vector<std::vector<uint8_t>> p_flt(np), p_out(np);
    std::vector<uint8_t> b_flt(base_cnt, 0u), b_out(base_cnt, 0u), w_flt(n_win, 0u), w_out(n_win, 0u);
    if (!PropagateQualifyDemand(filter_node, peeled_projs, win_node, base_cnt, n_win, fbinds, frefs, false, p_flt, b_flt, w_flt) ||
        !PropagateQualifyDemand(filter_node, peeled_projs, win_node, base_cnt, n_win, ebinds, erefs, true, p_out, b_out, w_out)) return false;
    for (size_t p = 0u; p < np; ++p)
        for (size_t i = 0u; i < peeled_projs[p]->expressions.size(); ++i)
            if (p_out[p][i] && !p_flt[p][i] && !pruner_helpers::IsNonThrowingPayloadExpr(*peeled_projs[p]->expressions[i])) return false;

    std::vector<uint8_t> w_need(n_win, 0u); std::unordered_set<uint64_t> wb; std::unordered_set<idx_t> wr;
    for (size_t w = 0u; w < n_win; ++w) {
        if (w_flt[w] || w_out[w]) {
            w_need[w] = 1u;
            if (!win_node.expressions[w] || win_node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) return false;
            CollectWinExprRefs(win_node.expressions[w]->Cast<BoundWindowExpression>(), wb, wr);
        }
    }
    std::vector<uint8_t> early_b(base_cnt, 0u);
    for (size_t c = 0u; c < base_cnt; ++c)
        if (b_flt[c] || wr.find(static_cast<idx_t>(c)) != wr.end() || wb.find(PackBindingKey(win_node.output_bindings[c])) != wb.end()) early_b[c] = 1u;

    DeviceTable base_in = pre_exec_base_in ? std::move(*pre_exec_base_in) : ExecuteWssChildNode(state, *win_node.children[0]);
    EnsureHostTableUploadedToGpu(state, base_in);
    if (base_in.columns.size() != base_cnt) return false;
    if (base_in.row_count == 0ULL) { out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id); return true; }

    DeviceBuffer d_act_owned; const uint32_t *d_act_ptr = nullptr; uint64_t act_rows = base_in.row_count; bool used_lazy = false;
    ResolveLazyMaskActiveIds(state, base_in, "TryExecuteQualifyLazyPayloadFilter:lazy_mask_select_nonzero", d_act_owned, d_act_ptr, act_rows);
    if (act_rows == 0ULL) { out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id); return true; }

    DeviceTable slim_in; slim_in.row_count = act_rows; slim_in.device_id = state.device_id; slim_in.bindings = base_in.bindings; slim_in.columns.resize(base_cnt);
    if (base_in.has_filter_bitmask && act_rows < base_in.row_count) {
        used_lazy = true;
        for (size_t c = 0u; c < base_cnt; ++c) if (early_b[c]) slim_in.columns[c] = GatherColumn(base_in.columns[c], reinterpret_cast<const int32_t *>(d_act_ptr), act_rows, false, state.device_id);
    } else {
        base_in.has_filter_bitmask = false; base_in.filter_bitmask.Reset();
        for (size_t c = 0u; c < base_cnt; ++c) if (early_b[c]) slim_in.columns[c] = ShareColumn(base_in.columns[c]);
    }

    DeviceTable win_only;
    { ScopedWssActivePlanGuard wp(state, nullptr); win_only = ExecuteWindowExtOnPreparedInput(state, win_node, slim_in, &w_need, false, 0); }
    DeviceTable eval_stage; eval_stage.row_count = act_rows; eval_stage.device_id = state.device_id;
    eval_stage.bindings = win_node.output_bindings; eval_stage.columns.resize(base_cnt + n_win);
    for (size_t c = 0u; c < base_cnt; ++c) if (early_b[c]) eval_stage.columns[c] = ShareColumn(slim_in.columns[c]);
    for (size_t w = 0u; w < n_win; ++w) if (w_need[w]) eval_stage.columns[base_cnt + w] = ShareColumn(win_only.columns[w]);
    EvalPeeledProjsWin(state, eval_stage, peeled_projs, p_flt, false);

    DeviceColumn pred = EvaluateConjunctionOnGpu(state, eval_stage, filter_node.expressions, ExprLoweringSite::WHERE_FILTER);
    DeviceBuffer d_qids;
    const uint64_t final_n = SelectNonZeroRowIds(state, pred, act_rows, d_qids, "TryExecuteQualifyLazyPayloadFilter:qualify_select_nonzero");
    if (final_n == 0ULL) { out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id); return true; }

    DeviceBuffer d_bsurv; const int32_t *bsurv_ptr = d_qids.As<int32_t>();
    if (used_lazy) { d_bsurv = MapLazyIdsToBaseWin(state, base_in, d_act_owned, act_rows, d_qids.As<int32_t>(), final_n); bsurv_ptr = d_bsurv.As<int32_t>(); }
    auto gather_slot = [&](idx_t s) -> DeviceColumn {
        if (s < base_cnt) return early_b[s] ? GatherColumn(slim_in.columns[s], d_qids.As<int32_t>(), final_n, false, state.device_id)
                                            : GatherColumn(base_in.columns[s], bsurv_ptr, final_n, false, state.device_id);
        return GatherColumn(win_only.columns[s - base_cnt], d_qids.As<int32_t>(), final_n, false, state.device_id);
    };
    if (np == 0u) {
        DeviceTable res; res.row_count = final_n; res.device_id = state.device_id; res.bindings = filter_node.output_bindings;
        const size_t nout = filter_node.projection_map.empty() ? (base_cnt + n_win) : filter_node.projection_map.size();
        res.columns.reserve(nout);
        for (size_t i = 0u; i < nout; ++i) res.columns.push_back(gather_slot(filter_node.projection_map.empty() ? static_cast<idx_t>(i) : filter_node.projection_map[i]));
        out_table = std::move(res); return true;
    }
    DeviceTable surv; surv.row_count = final_n; surv.device_id = state.device_id; surv.bindings = win_node.output_bindings; surv.columns.resize(base_cnt + n_win);
    for (size_t c = 0u; c < base_cnt; ++c) if (b_out[c]) surv.columns[c] = gather_slot(static_cast<idx_t>(c));
    for (size_t w = 0u; w < n_win; ++w) if (w_out[w]) surv.columns[base_cnt + w] = gather_slot(static_cast<idx_t>(base_cnt + w));
    EvalPeeledProjsWin(state, surv, peeled_projs, p_out, false);
    out_table = ProjectStageByFilterMap(std::move(surv), filter_node, state.device_id); return true;
}

} // namespace

DeviceTable ExecuteWindowExtNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input) {
    EnsureHostTableUploadedToGpu(state, input); EnsureCompactedOnGpu(input, state.device_id);
    return ExecuteWindowExtOnPreparedInput(state, node, input, nullptr, true, 0);
}

DeviceTable ExecuteWindowExtNode(ExecRuntimeState &state, const ExecNode &node) {
    DeviceTable input = ExecuteWssChildNode(state, *node.children[0]);
    return ExecuteWindowExtNodeWithInput(state, node, input);
}

bool TryExecuteQualifyTopKFilter(ExecRuntimeState &state, const ExecNode &filter_node, DeviceTable &out_table) {
    if (filter_node.kind != ExecNodeKind::FILTER || filter_node.children.size() != 1u || !filter_node.children[0]) return false;
    std::vector<const ExecNode *> peeled_projs; const ExecNode *cur = filter_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && peeled_projs.size() < 4u) {
        if ((state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(*cur) != nullptr) ||
            cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (size_t i = 0u; i < cur->expressions.size(); ++i)
            if (!cur->expressions[i] || cur->expressions[i]->IsVolatile() || cur->expressions[i]->HasSubquery() || ExprContainsErrorFunction(*cur->expressions[i])) return false;
        peeled_projs.push_back(cur); cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::WINDOW || (state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(*cur) != nullptr)) return false;

    const ExecNode &win_node = *cur;
    const bool tier1 = IsWssTier1Base(state, &filter_node.phys_plan) || IsWssTier1Base(state, &win_node.phys_plan);
    const bool tier2_qualify_allowed = !tier1;
    if (!tier2_qualify_allowed && state.forced_variant.empty()) {
        if (plan::MemoryBoundedPolicy::ShouldPrecheckPartitionedQualify(QueryLiveArbitratorHeadroomBytes(state.device_id), tier2_qualify_allowed)) {
            auto run_part = [&](DeviceTable &slice_in, int next_depth) -> DeviceTable {
                ScopedWssActivePlanGuard wp(state, nullptr);
                return ExecuteWindowExtOnPreparedInput(state, win_node, slice_in, nullptr, true, next_depth);
            };
            if (ops_detail::TryExecutePartitionedQualifyFilter(state, filter_node, peeled_projs, win_node, run_part, out_table, 0)) return true;
        }
        return false;
    }
    if (tier1 || (!state.forced_variant.empty() && state.forced_variant != "window.native_gpu" && state.forced_variant != "window.general_t1")) return false;
    if (win_node.children.size() != 1u || !win_node.children[0] || win_node.expressions.empty()) return false;

    auto lazy_fallback = [&]() -> bool { return TryExecuteQualifyLazyPayloadFilter(state, filter_node, peeled_projs, win_node, out_table); };
    if (!GetNativeAnalyticalApi().HasWindowQualifyTopK() || state.forced_variant == "window.general_t1") return lazy_fallback();

    idx_t qw = filter_node.qualify_window_expr_idx, qf = filter_node.qualify_filter_expr_idx;
    TenzzaWindowFunc qfn = filter_node.qualify_func_kind; int64_t qk = filter_node.qualify_k; bool qslt = filter_node.qualify_strict_lt;
    if (!filter_node.has_qualify_topk && !TryDetectVacuousQualifyTopK(filter_node, peeled_projs, win_node, qw, qf, qfn, qk, qslt)) return lazy_fallback();
    if (qw >= win_node.expressions.size() || qf >= filter_node.expressions.size() || !win_node.expressions[qw] ||
        win_node.expressions[qw]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) return lazy_fallback();

    const BoundWindowExpression &wexpr = win_node.expressions[qw]->Cast<BoundWindowExpression>();
    if (NeedsM4GeneralWindow(wexpr) || (qfn != TENZZA_WIN_ROW_NUMBER && qfn != TENZZA_WIN_RANK && qfn != TENZZA_WIN_DENSE_RANK)) return lazy_fallback();
    CheckNonBinaryCollationOrThrow(wexpr);
    std::string fr; const TenzzaWindowFrameKind fkind = ClassifyWindowFrame(wexpr, fr);
    if (fkind == TENZZA_WIN_FRAME_UNSUPPORTED) throw NotImplementedException("Unsupported GPU window frame: " + fr);

    const size_t n_win = win_node.expressions.size();
    if (win_node.output_bindings.size() < n_win) return false;
    const size_t base_cnt = win_node.output_bindings.size() - n_win, np = peeled_projs.size();
    if (win_node.output_bindings[base_cnt + qw] != ColumnBinding(win_node.window_index, qw)) return lazy_fallback();

    vector<unique_ptr<Expression>> residual; std::unordered_set<uint64_t> rb; std::unordered_set<idx_t> rr;
    for (size_t fi = 0u; fi < filter_node.expressions.size(); ++fi) {
        if (!filter_node.expressions[fi]) continue;
        std::vector<const Expression *> flat; FlattenAndConjunctsWin(*filter_node.expressions[fi], flat);
        for (size_t ci = 0u; ci < flat.size(); ++ci) {
            if (!flat[ci]) continue;
            if (ExprContainsErrorFunction(*flat[ci])) return false;
            if (QualifyConjunctSatisfiedByTopK(*flat[ci], peeled_projs, win_node, qw, qk, qslt)) continue;
            CollectExprBindsWin(*flat[ci], rb, rr); residual.push_back(flat[ci]->Copy());
        }
    }
    const bool has_res = !residual.empty();

    std::vector<std::vector<uint8_t>> p_need(np);
    std::vector<uint8_t> b_need(base_cnt, np == 0u ? 1u : 0u), w_need(n_win, 0u);
    if (!PropagateQualifyDemand(filter_node, peeled_projs, win_node, base_cnt, n_win, rb, rr, true, p_need, b_need, w_need)) return false;

    bool need_rank = false;
    for (size_t w = 0u; w < n_win; ++w) {
        if (w != static_cast<size_t>(qw)) {
            const auto &sib = win_node.expressions[w];
            if (!sib || sib->IsVolatile() || ExprContainsErrorFunction(*sib)) return false;
            if (w_need[w] && (sib->GetExpressionClass() != ExpressionClass::BOUND_WINDOW ||
                              !SameWinInput(*sib, wexpr) || !SameWinKeys(sib->Cast<BoundWindowExpression>(), wexpr))) return lazy_fallback();
        }
        need_rank = need_rank || (w_need[w] != 0u);
    }

    DeviceTable base_in = ExecuteWssChildNode(state, *win_node.children[0]); EnsureHostTableUploadedToGpu(state, base_in);
    if (base_in.columns.size() != base_cnt) return false;
    if (base_in.row_count == 0ULL) { state.RecordVariant("window.native_gpu", "native_window"); out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id); return true; }

    DeviceBuffer d_act_owned; const uint32_t *d_act_ptr = nullptr; uint64_t act_rows = base_in.row_count;
    bool used_lazy = false; DeviceTable key_src_st; const DeviceTable *key_src = &base_in;
    ResolveLazyMaskActiveIds(state, base_in, "TryExecuteQualifyTopKFilter:lazy_mask_select_nonzero", d_act_owned, d_act_ptr, act_rows);
    if (act_rows == 0ULL) { state.RecordVariant("window.native_gpu", "native_window"); out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id); return true; }
    if (state.forced_variant.empty() &&
        plan::MemoryBoundedPolicy::ShouldPartitionWindowScratch(QueryLiveArbitratorHeadroomBytes(state.device_id), act_rows, act_rows * 48ULL) &&
        TryExecuteQualifyLazyPayloadFilter(state, filter_node, peeled_projs, win_node, out_table, &base_in)) return true;

    if (base_in.has_filter_bitmask && act_rows < base_in.row_count) {
        std::unordered_set<uint64_t> kb; std::unordered_set<idx_t> kr;
        for (size_t p = 0u; p < wexpr.partitions.size(); ++p) if (wexpr.partitions[p]) CollectExprBindsWin(*wexpr.partitions[p], kb, kr);
        for (size_t o = 0u; o < wexpr.orders.size(); ++o) if (wexpr.orders[o].expression) CollectExprBindsWin(*wexpr.orders[o].expression, kb, kr);
        key_src_st.row_count = act_rows; key_src_st.device_id = state.device_id; key_src_st.bindings = base_in.bindings; key_src_st.columns.resize(base_in.columns.size());
        for (size_t c = 0u; c < base_in.columns.size(); ++c) {
            if (kr.find(static_cast<idx_t>(c)) != kr.end() || (c < base_in.bindings.size() && kb.find(PackBindingKey(base_in.bindings[c])) != kb.end())) {
                key_src_st.columns[c] = GatherColumn(base_in.columns[c], reinterpret_cast<const int32_t *>(d_act_ptr), act_rows, false, state.device_id);
                state.RecordKernelLaunch(1ULL);
            }
        }
        key_src = &key_src_st; used_lazy = true;
    } else if (base_in.has_filter_bitmask) { base_in.has_filter_bitmask = false; base_in.filter_bitmask.Reset(); }

    DeviceTable work; work.row_count = act_rows; work.device_id = state.device_id;
    TenzzaWindowSpec spec{}; spec.func_kind = static_cast<int32_t>(qfn); spec.frame_kind = static_cast<int32_t>(fkind);
    { ScopedWssActivePlanGuard wp(state, nullptr); PopulateWindowKeyColumns(state, *key_src, wexpr, work, spec); }
    if (work.columns.empty()) work.columns.push_back(MakeConstantColumnOnGpu(Value::TINYINT(0), LogicalType::TINYINT, act_rows, state.device_id));
    EnsureWindowWorkTableReady(work, state.device_id, false);
    std::vector<TenzzaColumnView> wv; const TenzzaTableDesc wdesc = BuildWinTableDescIndexed(work, wv);

    DeviceBuffer d_out_rids(act_rows * sizeof(uint32_t), state.device_id); uint64_t surv = 0ULL;
    const bool const_r1 = need_rank && ((qk == 1LL && !qslt) || (qk == 2LL && qslt)), emit_rank = need_rank && !const_r1;
    DeviceColumn rank_col; TenzzaColumnView rview{};
    if (emit_rank) {
        TenzzaDType m = TENZZA_DTYPE_I64, rdt = TENZZA_DTYPE_I64;
        if (TryMapLogicalTypeToBridgeDType(wexpr.return_type, m) && (m == TENZZA_DTYPE_I64 || m == TENZZA_DTYPE_U64 || m == TENZZA_DTYPE_I32 || m == TENZZA_DTYPE_U32)) rdt = m;
        rank_col = AllocateDeviceColumn(wexpr.return_type, rdt, act_rows, 0ULL, false, state.device_id); rview = rank_col.MakeMutableView();
    }
    DispatchWindowQualifyTopK(wdesc, spec, qk, qslt ? 1u : 0u, d_out_rids.As<uint32_t>(), &surv, emit_rank ? &rview : nullptr, state.device_id);
    state.RecordVariant("window.native_gpu", "native_window"); state.RecordKernelLaunch(1ULL);
    if (surv == 0ULL) { out_table = MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id); return true; }
    if (used_lazy) d_out_rids = MapLazyIdsToBaseWin(state, base_in, d_act_owned, act_rows, d_out_rids.As<int32_t>(), surv);
    if (const_r1) rank_col = MakeConstantColumnOnGpu(Value::BIGINT(1), wexpr.return_type, surv, state.device_id);
    else if (emit_rank) {
        rank_col.row_count = surv; rank_col.has_nulls = false;
        TenzzaDType edt = rank_col.dtype; TryMapLogicalTypeToBridgeDType(wexpr.return_type, edt);
        if (rank_col.dtype != edt) rank_col = CastColumnOnGpu(state, rank_col, wexpr.return_type); else rank_col.logical_type = wexpr.return_type;
    }

    if (np == 0u && !has_res) {
        DeviceTable res; res.row_count = surv; res.device_id = state.device_id; res.bindings = filter_node.output_bindings;
        const size_t nout = filter_node.projection_map.empty() ? (base_cnt + n_win) : filter_node.projection_map.size();
        res.columns.reserve(nout);
        for (size_t i = 0u; i < nout; ++i) {
            const idx_t s = filter_node.projection_map.empty() ? static_cast<idx_t>(i) : filter_node.projection_map[i];
            if (s < base_cnt) res.columns.push_back(GatherColumn(base_in.columns[s], d_out_rids.As<int32_t>(), surv, false, state.device_id));
            else if (s - base_cnt < n_win && (filter_node.projection_map.empty() || w_need[s - base_cnt])) res.columns.push_back(ShareColumn(rank_col));
            else throw InternalException("TryExecuteQualifyTopKFilter encountered unexpected sibling window slot");
        }
        out_table = std::move(res); return true;
    }

    DeviceTable cur_surv; cur_surv.row_count = surv; cur_surv.device_id = state.device_id; cur_surv.bindings = win_node.output_bindings;
    cur_surv.columns.reserve(base_cnt + n_win);
    for (size_t c = 0u; c < base_cnt; ++c)
        cur_surv.columns.push_back((np == 0u || b_need[c]) ? GatherColumn(base_in.columns[c], d_out_rids.As<int32_t>(), surv, false, state.device_id)
                                                           : MakeAllNullColumnOnGpu(base_in.columns[c].logical_type, surv, state.device_id));
    for (size_t w = 0u; w < n_win; ++w) {
        const LogicalType &wt = (base_cnt + w < win_node.output_types.size()) ? win_node.output_types[base_cnt + w] : win_node.expressions[w]->return_type;
        cur_surv.columns.push_back(w_need[w] ? ShareColumn(rank_col) : MakeAllNullColumnOnGpu(wt, surv, state.device_id));
    }
    EvalPeeledProjsWin(state, cur_surv, peeled_projs, p_need, true);
    if (!has_res) { out_table = ProjectStageByFilterMap(std::move(cur_surv), filter_node, state.device_id); return true; }

    DeviceColumn pred = EvaluateConjunctionOnGpu(state, cur_surv, residual, ExprLoweringSite::WHERE_FILTER);
    DeviceBuffer d_fids;
    const uint64_t fn = SelectNonZeroRowIds(state, pred, cur_surv.row_count, d_fids,
        np > 0u ? "TryExecuteQualifyTopKFilter:peeled_proj_residual_select" : "TryExecuteQualifyTopKFilter:residual_select_nonzero");
    out_table = (fn == 0ULL) ? MakeEmptyTableFromSchema(filter_node.output_types, filter_node.output_bindings, state.device_id)
                             : GatherProjectedTable(cur_surv, d_fids.As<int32_t>(), fn, filter_node.projection_map, filter_node.output_bindings, state.device_id);
    return true;
}

} // namespace tenzza
} // namespace duckdb
