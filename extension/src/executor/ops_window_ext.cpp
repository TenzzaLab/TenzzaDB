// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Window status handling: MITNAR-1.0, TenzzaLab 2026.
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
#include "executor/gpu_micro_ops.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include <cstring>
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
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>
namespace duckdb {
namespace tenzza {
using namespace ops_detail;
using namespace window_sort_setop_detail;
using namespace gpu_micro;
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);

// Carry DuckDB's bound binary64 scale on the local value view. The kernel
// divides the integer sum by (count * scale) before rounding to binary64.
void BindWindowAverageScale(const DeviceTable &work, const TenzzaWindowSpec &spec,
                            std::vector<TenzzaColumnView> &views) {
    if (spec.func_kind != TENZZA_WIN_AVG) return;
    const auto &type = work.columns.at(spec.value_col_idx).logical_type;
    if (type.id() != LogicalTypeId::DECIMAL) return;
    const double scale = Hugeint::Cast<double>(Hugeint::POWERS_OF_TEN[DecimalType::GetScale(type)]);
    std::memcpy(&views.at(spec.value_col_idx)._reserved_m2, &scale, sizeof(scale));
}

namespace {

inline bool IsNullConst(const unique_ptr<Expression> &e) {
    return e && e->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && e->Cast<BoundConstantExpression>().value.IsNull();
}
bool ExtractConstI64(const Expression &expr, int64_t &out) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return false;
    const auto &c = expr.Cast<BoundConstantExpression>(); const LogicalTypeId id = c.return_type.id();
    if (c.value.IsNull() || !c.return_type.IsIntegral() || id == LogicalTypeId::HUGEINT || id == LogicalTypeId::UHUGEINT ||
        (id == LogicalTypeId::UBIGINT && UBigIntValue::Get(c.value) > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))) return false;
    uint64_t hi = 0ULL; return ExtractFixedConstant(c.value, out, hi);
}
bool ExtractWinDefBits(const Expression &expr, const LogicalType &vt, TenzzaDType vdt, int64_t &bits) {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT || vdt == TENZZA_DTYPE_I128 || vdt == TENZZA_DTYPE_VARCHAR) return false;
    const auto &c = expr.Cast<BoundConstantExpression>(); if (c.value.IsNull()) return false;
    uint64_t hi = 0ULL; return ExtractFixedConstant((c.value.type() != vt) ? c.value.DefaultCastAs(vt) : c.value, bits, hi);
}
inline uint32_t WinOrdFlags(const BoundOrderByNode &ord) { return EncodeSortOrderFlags(ord.type, ord.null_order); }

void PopulateWindowKeyColumns(ExecRuntimeState &st, const DeviceTable &in, const BoundWindowExpression &w, DeviceTable &work, TenzzaWindowSpec &spec) {
    auto bind = [&](bool ord) -> uint32_t {
        const CompositeKeyLayout lay(ord ? w.orders.size() : w.partitions.size()); uint32_t *slots = ord ? spec.order_col_idxs : spec.partition_col_idxs;
        auto col_at = [&](size_t i) -> DeviceColumn {
            DeviceColumn c = EvaluateExprOnGpu(st, in, ord ? *w.orders[i].expression : *w.partitions[i], ExprLoweringSite::PROJECTION);
            return (c.logical_type.id() == LogicalTypeId::INTERVAL || c.logical_type.id() == LogicalTypeId::TIME_TZ) ? MakeTemporalComparisonKey(st, c) : std::move(c);
        };
        auto fl_at = [&](size_t i) -> uint32_t { return ord ? WinOrdFlags(w.orders[i]) : 0u; };
        for (size_t i = 0u; i < lay.Size(); ++i) {
            slots[i] = static_cast<uint32_t>(work.columns.size()); if (ord) spec.order_flags[i] = lay.Flags(i, fl_at(lay.Begin(i)));
            work.columns.push_back(ProjectCompositeKey(st, in.row_count, lay, i, col_at, fl_at));
        }
        return static_cast<uint32_t>(lay.Size());
    };
    spec.num_partition_keys = bind(false); spec.num_order_keys = bind(true);
}
void PrepWinWork(DeviceTable &work, int32_t dev, bool all_flat) {
    for (auto &c : work.columns) { if (c.IsNativeNested()) c = EncodeNativeNestedSortKeyOnGpu(c, dev); else if (c.IsTransientDict()) EnsureFlatOnGpu(c, dev); }
    if (all_flat || dev != 0) { EnsureTableFlatOnGpu(work, dev); return; }
    for (auto &c : work.columns)
        if (c.IsStoreRef() && ((c.IsIndexedStoreRef() && !c.CanUseIndexedFlexStr()) ||
            (c.storage_kind == TENZZA_STORAGE_FIXED_COMP_REF && (c.dtype == TENZZA_DTYPE_I128 || c.dtype == TENZZA_DTYPE_VARCHAR)))) EnsureFlatOnGpu(c, dev);
}
TenzzaTableDesc WinDescIndexed(const DeviceTable &work, std::vector<TenzzaColumnView> &v) {
    v.clear(); v.reserve(work.columns.size()); for (const auto &c : work.columns) v.push_back(c.MakeViewAllowIndexed());
    TenzzaTableDesc d{}; d.num_cols = static_cast<uint32_t>(v.size()); d.row_count = work.row_count; d.cols = v.empty() ? nullptr : v.data(); return d;
}
DeviceColumn RunBoundedWin(ExecRuntimeState &st, const DeviceTable &work, const TenzzaWindowSpec &spec,
                           const TenzzaWindowBoundedFrameSpec *bnds, const LogicalType &rt, TenzzaDType kdt, uint64_t vcap) {
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasWindowBounded()) throw NotImplementedException("Native GPU bounded window symbol is unavailable");
    std::vector<TenzzaColumnView> wv; const TenzzaTableDesc wd = WinDescIndexed(work, wv);
    BindWindowAverageScale(work, spec, wv);
    if (kdt != TENZZA_DTYPE_VARCHAR) {
        DeviceColumn dst = AllocateDeviceColumn(rt, kdt, work.row_count, 0ULL, true, st.device_id); TenzzaColumnView dv = dst.MakeMutableView();
        DispatchWindowBounded(wd, spec, bnds, dv, st.device_id); st.RecordVariant("window.native_gpu", "native_window"); st.RecordKernelLaunch(1ULL);
        dst.row_count = dv.row_count; dst.has_nulls = (dv.has_nulls != 0u); return dst;
    }
    uint64_t cap = std::max<uint64_t>(64ULL, vcap); DeviceColumn dst = AllocateDeviceColumn(rt, TENZZA_DTYPE_VARCHAR, work.row_count, cap, true, st.device_id);
    for (int att = 0; att < 2; ++att) {
        TenzzaColumnView dv = dst.MakeMutableView(); dv.byte_count = cap; const int32_t rc = api.window_eval_bounded(&wd, &spec, bnds, &dv, st.device_id);
        if (rc == TENZZA_WIN_ERR_BUFFER_TOO_SMALL && att == 0) {
            if (dv.byte_count > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) ThrowOnWindowStatus(rc, &spec);
            cap = std::max<uint64_t>(64ULL, dv.byte_count); dst.data.Allocate(cap, st.device_id); dst.byte_count = cap; continue;
        }
        ThrowOnWindowStatus(rc, &spec); st.RecordVariant("window.native_gpu", "native_window"); st.RecordKernelLaunch(1ULL);
        dst.row_count = dv.row_count; dst.byte_count = dv.byte_count; dst.has_nulls = (dv.has_nulls != 0u); return dst;
    }
    throw InternalException("Bounded VARCHAR window evaluation exhausted buffer retry attempts");
}

void FlattenAnd(const Expression &e, std::vector<const Expression *> &out) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION && e.Cast<BoundConjunctionExpression>().type == ExpressionType::CONJUNCTION_AND) {
        for (const auto &ch : e.Cast<BoundConjunctionExpression>().children) if (ch) FlattenAnd(*ch, out);
        return;
    }
    out.push_back(&e);
}
bool ResolveWinCol(const Expression &ce, const std::vector<const ExecNode *> &projs, const ExecNode &wn, idx_t &wi) {
    const Expression *cur = &ce;
    for (size_t p = 0u; p < projs.size() && cur; ++p) {
        const ExecNode *pr = projs[p]; const Expression *nxt = nullptr;
        if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const auto &b = cur->Cast<BoundColumnRefExpression>().binding;
            for (size_t i = 0u; i < pr->output_bindings.size() && i < pr->expressions.size(); ++i) if (pr->output_bindings[i] == b) { nxt = pr->expressions[i].get(); break; }
        } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t idx = cur->Cast<BoundReferenceExpression>().index; if (idx < pr->expressions.size()) nxt = pr->expressions[idx].get();
        }
        cur = nxt;
    }
    if (!cur) return false;
    const size_t nw = wn.expressions.size(), bc = (wn.output_bindings.size() >= nw) ? (wn.output_bindings.size() - nw) : 0u;
    if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &b = cur->Cast<BoundColumnRefExpression>().binding; if (b.table_index == wn.window_index && b.column_index < nw) { wi = b.column_index; return true; }
    } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = cur->Cast<BoundReferenceExpression>().index; if (idx >= bc && (idx - bc) < nw) { wi = idx - bc; return true; }
    }
    return false;
}
bool PeelIntConst(const Expression &expr, int64_t &val) {
    const Expression *e = &expr;
    while (e && e->GetExpressionClass() == ExpressionClass::BOUND_CAST) {
        const auto &c = e->Cast<BoundCastExpression>(); if (c.try_cast || !c.child || !e->return_type.IsIntegral() || !c.child->return_type.IsIntegral()) return false;
        e = c.child.get();
    }
    return e && e->return_type.IsIntegral() && ExtractConstI64(*e, val);
}
bool MatchQualifyCmp(const BoundComparisonExpression &cmp, const std::vector<const ExecNode *> &projs, const ExecNode &wn, idx_t &wi, ExpressionType &nc, int64_t &kv) {
    if (!cmp.left || !cmp.right) return false;
    const Expression *cs = nullptr; nc = cmp.type;
    if (ResolveWinCol(*cmp.left, projs, wn, wi)) cs = cmp.right.get();
    else if (ResolveWinCol(*cmp.right, projs, wn, wi)) { cs = cmp.left.get(); nc = pruner_helpers::FlipComparisonTypeLocal(nc); }
    else return false;
    return PeelIntConst(*cs, kv);
}
bool QualifySatisfied(const Expression &expr, const std::vector<const ExecNode *> &projs, const ExecNode &wn, idx_t qw, int64_t qk, bool slt) {
    if (qk <= 0LL || (slt && qk <= 1LL)) return true;
    const int64_t hi = slt ? (qk - 1LL) : qk; idx_t wi = 0;
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COMPARISON) {
        ExpressionType nc = ExpressionType::INVALID; int64_t kv = 0LL;
        if (!MatchQualifyCmp(expr.Cast<BoundComparisonExpression>(), projs, wn, wi, nc, kv) || wi != qw) return false;
        return (nc == ExpressionType::COMPARE_LESSTHANOREQUALTO && kv >= hi) || (nc == ExpressionType::COMPARE_LESSTHAN && kv > hi) ||
               (nc == ExpressionType::COMPARE_GREATERTHANOREQUALTO && kv <= 1LL) || (nc == ExpressionType::COMPARE_GREATERTHAN && kv <= 0LL) ||
               (nc == ExpressionType::COMPARE_EQUAL && hi == 1LL && kv == 1LL);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_BETWEEN) {
        const auto &b = expr.Cast<BoundBetweenExpression>(); int64_t lo = 0LL, up = 0LL;
        if (!b.input || !b.lower || !b.upper || !ResolveWinCol(*b.input, projs, wn, wi) || wi != qw || !PeelIntConst(*b.lower, lo) || !PeelIntConst(*b.upper, up)) return false;
        return ((b.lower_inclusive && lo <= 1LL) || (!b.lower_inclusive && lo <= 0LL)) && ((b.upper_inclusive && up >= hi) || (!b.upper_inclusive && up > hi));
    }
    return false;
}
bool DetectVacuousTopK(const ExecNode &fn, const std::vector<const ExecNode *> &projs, const ExecNode &wn,
                       idx_t &wi_out, idx_t &fi_out, TenzzaWindowFunc &fk_out, int64_t &k_out, bool &slt_out) {
    for (size_t fi = 0u; fi < fn.expressions.size(); ++fi) {
        if (!fn.expressions[fi]) continue;
        std::vector<const Expression *> flat; FlattenAnd(*fn.expressions[fi], flat);
        for (const Expression *ce : flat) {
            if (!ce || ce->GetExpressionClass() != ExpressionClass::BOUND_COMPARISON) continue;
            idx_t wi = 0; ExpressionType nc = ExpressionType::INVALID; int64_t kv = 0LL;
            if (!MatchQualifyCmp(ce->Cast<BoundComparisonExpression>(), projs, wn, wi, nc, kv) ||
                (nc != ExpressionType::COMPARE_LESSTHANOREQUALTO && nc != ExpressionType::COMPARE_LESSTHAN && nc != ExpressionType::COMPARE_EQUAL) ||
                !(kv <= 0LL || (nc == ExpressionType::COMPARE_LESSTHAN && kv <= 1LL)) ||
                !wn.expressions[wi] || wn.expressions[wi]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) continue;
            const auto &we = wn.expressions[wi]->Cast<BoundWindowExpression>(); TenzzaWindowFunc fk = TENZZA_WIN_ROW_NUMBER; std::string fr;
            if (!TryMapWindowFunctionKind(we, fk, fr) || (fk != TENZZA_WIN_ROW_NUMBER && fk != TENZZA_WIN_RANK && fk != TENZZA_WIN_DENSE_RANK) ||
                ClassifyWindowFrame(we, fr) == TENZZA_WIN_FRAME_UNSUPPORTED) continue;
            wi_out = wi; fi_out = static_cast<idx_t>(fi); fk_out = fk; k_out = kv; slt_out = (nc == ExpressionType::COMPARE_LESSTHAN); return true;
        }
    }
    return false;
}
inline bool SameWinInput(const Expression &a, const Expression &b) {
    return a.return_type == b.return_type && !a.IsVolatile() && !b.IsVolatile() && !a.HasParameter() && !b.HasParameter() &&
           !a.HasSubquery() && !b.HasSubquery() && !ExprContainsErrorFunction(a) && !ExprContainsErrorFunction(b) && a.Equals(b);
}
bool SameWinKeys(const BoundWindowExpression &a, const BoundWindowExpression &b) {
    if (a.partitions.size() != b.partitions.size() || a.orders.size() != b.orders.size()) return false;
    for (size_t i = 0u; i < a.partitions.size(); ++i) if (!SameWinInput(*a.partitions[i], *b.partitions[i])) return false;
    for (size_t i = 0u; i < a.orders.size(); ++i)
        if (WinOrdFlags(a.orders[i]) != WinOrdFlags(b.orders[i]) || !SameWinInput(*a.orders[i].expression, *b.orders[i].expression)) return false;
    return true;
}
void AppendWinOut(ExecRuntimeState &st, DeviceTable &out, DeviceColumn dst, const LogicalType &rt) {
    TenzzaDType edt = dst.dtype;
    if (!TryMapLogicalTypeToBridgeDType(rt, edt)) throw NotImplementedException("Unsupported GPU window result type: " + rt.ToString());
    if (dst.dtype != edt) { dst = CastColumnOnGpu(st, dst, rt); if (dst.dtype != edt) throw InternalException("GPU window output has incompatible storage for " + rt.ToString()); }
    dst.logical_type = rt; out.columns.push_back(std::move(dst));
}
inline bool WinUsesVal(int32_t fn) {
    return fn != TENZZA_WIN_ROW_NUMBER && fn != TENZZA_WIN_RANK && fn != TENZZA_WIN_DENSE_RANK &&
           fn != TENZZA_WIN_PERCENT_RANK && fn != TENZZA_WIN_CUME_DIST && fn != TENZZA_WIN_COUNT_STAR;
}

struct WindowBatch {
    DeviceTable work; std::vector<TenzzaWindowSpec> specs; std::vector<TenzzaWindowBoundedFrameSpec> bounds;
    std::vector<DeviceColumn> outputs; std::vector<const BoundWindowExpression *> exprs;
    uint64_t val_bytes = 0ULL; bool use_frames = false;
    size_t SharedIdx(const Expression &expr, const TenzzaDType *dt = nullptr) const {
        for (size_t i = 0u; i < specs.size(); ++i) {
            if (!WinUsesVal(specs[i].func_kind)) continue;
            const DeviceColumn &c = work.columns[specs[i].value_col_idx];
            if (c.logical_type == expr.return_type && (!dt || c.dtype == *dt) && SameWinInput(expr, *exprs[i]->children[0])) return specs[i].value_col_idx;
        }
        return work.columns.size();
    }
    const DeviceColumn *SharedVal(const Expression &e) const { size_t i = SharedIdx(e); return (i < work.columns.size()) ? &work.columns[i] : nullptr; }
    bool CanAppend(const BoundWindowExpression &e) const {
        if (exprs.empty() || !GetNativeAnalyticalApi().window_eval_batch) return false;
        std::string ig;
        if (e.distinct || exprs.front()->distinct || IsWholePartitionAggViaGroupedExec(e, ig) ||
            IsWholePartitionAggViaGroupedExec(*exprs.front(), ig) || ShouldExecuteViaFramedWindowOnGpu(e, ig) ||
            ShouldExecuteViaFramedWindowOnGpu(*exprs.front(), ig)) return false;
        if (!e.children.empty()) {
            TenzzaDType dt = TENZZA_DTYPE_I64;
            if (!e.children[0] || !TryMapLogicalTypeToBridgeDType(e.children[0]->return_type, dt) ||
                (val_bytes + DTypeElementBytes(dt) > 2u * sizeof(uint64_t) && !SharedVal(*e.children[0]))) return false;
        }
        return SameWinKeys(*exprs.front(), e);
    }
    void ShareKeys(DeviceTable &target, TenzzaWindowSpec &spec) const {
        const auto &src = specs.front(); spec.num_partition_keys = src.num_partition_keys; spec.num_order_keys = src.num_order_keys;
        for (uint32_t i = 0u; i < src.num_partition_keys; ++i) spec.partition_col_idxs[i] = src.partition_col_idxs[i];
        for (uint32_t i = 0u; i < src.num_order_keys; ++i) { spec.order_col_idxs[i] = src.order_col_idxs[i]; spec.order_flags[i] = src.order_flags[i]; }
        for (uint32_t i = 0u; i < src.num_partition_keys + src.num_order_keys; ++i) target.columns.push_back(ShareColumn(work.columns[i]));
    }
    void Append(DeviceTable &src, TenzzaWindowSpec sp, bool nv, DeviceColumn out, const BoundWindowExpression &e, const TenzzaWindowBoundedFrameSpec &fr, bool ext) {
        if (specs.empty()) { work = std::move(src); if (nv) val_bytes = DTypeElementBytes(work.columns[sp.value_col_idx].dtype); }
        else if (nv) {
            auto &v = src.columns[sp.value_col_idx]; const size_t idx = SharedIdx(*e.children[0], &v.dtype);
            if (idx == work.columns.size()) { val_bytes += DTypeElementBytes(v.dtype); work.columns.push_back(std::move(v)); }
            sp.value_col_idx = static_cast<uint32_t>(idx);
        }
        specs.push_back(sp); bounds.push_back(fr); use_frames = use_frames || ext; outputs.push_back(std::move(out)); exprs.push_back(&e);
    }
    void Flush(ExecRuntimeState &st, DeviceTable &out) {
        if (specs.empty()) return;
        if (!use_frames && GetNativeAnalyticalApi().window_eval_frames != nullptr) {
            for (const auto &c : work.columns) {
                if (c.IsGpuColumnStoreRef()) { use_frames = true; break; }
            }
        }
        PrepWinWork(work, st.device_id, !use_frames);
        std::vector<TenzzaColumnView> ins, dest; dest.reserve(outputs.size());
        const auto desc = use_frames ? WinDescIndexed(work, ins) : work.BuildTableDesc(ins);
        for (const auto &spec : specs) BindWindowAverageScale(work, spec, ins);
        for (auto &c : outputs) dest.push_back(c.MakeMutableView());
        if (!use_frames && specs.size() == 1u) DispatchWindow(desc, specs[0], dest[0], st.device_id);
        else {
            const uint32_t count = static_cast<uint32_t>(specs.size());
            const auto &api = GetNativeAnalyticalApi();
            const int32_t rc = use_frames
                ? api.window_eval_frames(&desc, specs.data(), bounds.data(), count, dest.data(), st.device_id)
                : api.window_eval_batch(&desc, specs.data(), count, dest.data(), st.device_id);
            ThrowOnWindowStatus(rc, specs.data(), count);
        }
        st.RecordVariant("window.native_gpu", "native_window"); st.RecordKernelLaunch(1ULL);
        for (size_t i = 0u; i < outputs.size(); ++i) { outputs[i].row_count = dest[i].row_count; outputs[i].has_nulls = dest[i].has_nulls != 0; AppendWinOut(st, out, std::move(outputs[i]), exprs[i]->return_type); }
        work = DeviceTable(); specs.clear(); bounds.clear(); outputs.clear(); exprs.clear(); val_bytes = 0ULL; use_frames = false;
    }
};

struct LazyQualifyMask {
    DeviceBuffer owned; const uint32_t *ptr = nullptr; uint64_t act_rows = 0ULL; bool used_lazy = false;
    void Resolve(ExecRuntimeState &st, DeviceTable &base_in, const char *tag) {
        act_rows = base_in.row_count; ptr = nullptr; used_lazy = false;
        if (!base_in.has_filter_bitmask) return;
        if (base_in.has_filter_surviving_count && base_in.filter_surviving_count == 0ULL) { act_rows = 0ULL; return; }
        const bool reuse = base_in.device_id == st.device_id && base_in.has_filter_surviving_count && !base_in.filter_surviving_row_ids.Empty() &&
                           base_in.filter_surviving_count <= base_in.row_count && base_in.filter_surviving_count * sizeof(uint32_t) <= base_in.filter_surviving_row_ids.SizeBytes();
        if (reuse) { ptr = base_in.filter_surviving_row_ids.As<uint32_t>(); act_rows = base_in.filter_surviving_count; return; }
        const uint64_t cap = (base_in.has_filter_surviving_count && base_in.filter_surviving_count <= base_in.row_count) ? base_in.filter_surviving_count : base_in.row_count;
        owned.Allocate(std::max<uint64_t>(1ULL, cap) * sizeof(uint32_t), st.device_id);
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, base_in.filter_bitmask.As<uint64_t>(), base_in.row_count, owned.As<uint32_t>(), &act_rows, st.device_id), tag);
        st.RecordKernelLaunch(1ULL); ptr = owned.As<uint32_t>();
    }
    DeviceBuffer MapToBase(ExecRuntimeState &st, const DeviceTable &base_in, const int32_t *sel, uint64_t n) const {
        DeviceColumn ac; ac.logical_type = LogicalType::UINTEGER; ac.dtype = TENZZA_DTYPE_U32; ac.row_count = act_rows; ac.device_id = st.device_id;
        ac.data = owned.Empty() ? base_in.filter_surviving_row_ids.Share() : owned.Share();
        DeviceColumn m = GatherColumn(ac, sel, n, false, st.device_id); st.RecordKernelLaunch(1ULL); return std::move(m.data);
    }
    void GatherSubset(ExecRuntimeState &st, DeviceTable &base_in, const std::vector<uint8_t> &mask, DeviceTable &dst, bool rec_launch) {
        dst.row_count = act_rows; dst.device_id = st.device_id; dst.bindings = base_in.bindings; dst.columns.resize(base_in.columns.size());
        if (base_in.has_filter_bitmask && act_rows < base_in.row_count) {
            used_lazy = true;
            for (size_t c = 0u; c < mask.size(); ++c) if (mask[c]) { dst.columns[c] = GatherColumn(base_in.columns[c], reinterpret_cast<const int32_t *>(ptr), act_rows, false, st.device_id); if (rec_launch) st.RecordKernelLaunch(1ULL); }
        } else {
            base_in.has_filter_bitmask = false; base_in.filter_bitmask.Reset();
            for (size_t c = 0u; c < mask.size(); ++c) if (mask[c]) dst.columns[c] = ShareColumn(base_in.columns[c]);
        }
    }
};

void EvalPeeledProjs(ExecRuntimeState &st, DeviceTable &stage, const std::vector<const ExecNode *> &projs, const std::vector<std::vector<uint8_t>> &need, bool fill_null) {
    for (size_t p = projs.size(); p > 0u; --p) {
        const size_t pi = p - 1u; const ExecNode *pr = projs[pi];
        ScopedWssActivePlanGuard pg(st, pr->phys_plan.cost_selected ? &pr->phys_plan : nullptr);
        DeviceTable nxt; nxt.row_count = stage.row_count; nxt.device_id = st.device_id; nxt.bindings = pr->output_bindings; nxt.columns.resize(pr->expressions.size());
        for (size_t i = 0u; i < pr->expressions.size(); ++i) {
            if (!need[pi][i]) { if (fill_null) nxt.columns[i] = MakeAllNullColumnOnGpu((i < pr->output_types.size()) ? pr->output_types[i] : pr->expressions[i]->return_type, stage.row_count, st.device_id); continue; }
            CheckNonBinaryCollationOrThrow(*pr->expressions[i]);
            DeviceColumn ec = EvaluateExprOnGpu(st, stage, *pr->expressions[i], ExprLoweringSite::PROJECTION);
            if (i < pr->output_types.size() && ec.logical_type != pr->output_types[i]) ec = CastColumnOnGpu(st, ec, pr->output_types[i]);
            nxt.columns[i] = std::move(ec);
        }
        stage = std::move(nxt);
    }
}
bool PropagateDemand(const ExecNode &fn, const std::vector<const ExecNode *> &projs, const ExecNode &wn, size_t bc, size_t nw,
                     const std::unordered_set<uint64_t> &tb, const std::unordered_set<idx_t> &tr, bool use_pm,
                     std::vector<std::vector<uint8_t>> &pn, std::vector<uint8_t> &bn, std::vector<uint8_t> &wn_out) {
    const size_t np = projs.size();
    auto mark = [&](const std::unordered_set<uint64_t> &lb, const std::unordered_set<idx_t> &lr, const vector<ColumnBinding> &binds, size_t off, size_t cnt, std::vector<uint8_t> &dst) {
        for (size_t i = 0u; i < cnt; ++i) if (lr.count(static_cast<idx_t>(off + i)) || lb.count(PackBindingKey(binds[off + i]))) dst[i] = 1u;
    };
    if (np > 0u) {
        for (size_t p = 0u; p < np; ++p) pn[p].assign(projs[p]->expressions.size(), 0u);
        const size_t n0 = projs[0]->expressions.size();
        if (use_pm) { if (fn.projection_map.empty()) pn[0].assign(n0, 1u); else for (idx_t pm : fn.projection_map) { if (pm >= n0) return false; pn[0][pm] = 1u; } }
        mark(tb, tr, projs[0]->output_bindings, 0u, n0, pn[0]);
        for (size_t p = 0u; p < np; ++p) {
            std::unordered_set<uint64_t> lb; std::unordered_set<idx_t> lr;
            for (size_t i = 0u; i < projs[p]->expressions.size(); ++i) if (pn[p][i]) CollectBindsQualLocal(*projs[p]->expressions[i], lb, lr);
            if (p + 1u < np) mark(lb, lr, projs[p + 1u]->output_bindings, 0u, projs[p + 1u]->expressions.size(), pn[p + 1u]);
            else { mark(lb, lr, wn.output_bindings, 0u, bc, bn); mark(lb, lr, wn.output_bindings, bc, nw, wn_out); }
        }
        return true;
    }
    if (use_pm) {
        if (fn.projection_map.empty()) { bn.assign(bc, 1u); wn_out.assign(nw, 1u); }
        else for (idx_t s : fn.projection_map) { if (s < bc) bn[s] = 1u; else if (s - bc < nw) wn_out[s - bc] = 1u; else return false; }
    }
    mark(tb, tr, wn.output_bindings, 0u, bc, bn); mark(tb, tr, wn.output_bindings, bc, nw, wn_out);
    return true;
}
DeviceTable ProjectByFilterMap(DeviceTable &&stage, const ExecNode &fn, int32_t dev) {
    if (fn.projection_map.empty()) { stage.bindings = fn.output_bindings; return std::move(stage); }
    DeviceTable res; res.row_count = stage.row_count; res.device_id = dev; res.bindings = fn.output_bindings;
    for (idx_t pm : fn.projection_map) res.columns.push_back(ShareColumn(stage.columns[pm]));
    return res;
}

DeviceTable ExecuteWindowBatch(ExecRuntimeState &, const ExecNode &, DeviceTable &, const std::vector<uint8_t> *, bool);

DeviceTable ExecuteWindowExtOnPreparedInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                                            const std::vector<uint8_t> *win_needed, bool share_input_cols,
                                            int partition_depth = 0, const PhysicalNodePlan *plan_opt = nullptr,
                                            bool force_partitioned = false) {
    ops_detail::ScopedStoreRefPinGuard win_pin_guard(input, nullptr);
    DeviceTable part_out;
    auto run_slice = [&](DeviceTable &si, int depth) -> DeviceTable { return ExecuteWindowExtOnPreparedInput(state, node, si, win_needed, false, depth, plan_opt, false); };
    auto partition = [&](bool retry) -> bool {
        return ops_detail::ExecutePartitionedWindowOnPreparedInput(state, node, input, win_needed, share_input_cols, run_slice, part_out, partition_depth, retry, plan_opt, force_partitioned);
    };
    if (partition(false)) return part_out;
    if (partition_depth == 0 && node.expressions.size() > 1u && input.row_count >= 4096ULL) {
        const size_t ne0 = node.expressions.size(); std::vector<std::vector<size_t>> pgroups; bool any_pg = false;
        for (size_t w = 0u; w < ne0; ++w) {
            if (win_needed && w < win_needed->size() && !(*win_needed)[w]) continue;
            if (!node.expressions[w] || node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) { pgroups.clear(); break; }
            const auto &we = node.expressions[w]->Cast<BoundWindowExpression>(); any_pg = any_pg || !we.partitions.empty();
            size_t mg = pgroups.size();
            for (size_t g = 0u; g < pgroups.size(); ++g) {
                const auto &rep = node.expressions[pgroups[g][0]]->Cast<BoundWindowExpression>();
                if (rep.partitions.size() != we.partitions.size()) continue;
                bool eq = true; for (size_t p = 0u; eq && p < rep.partitions.size(); ++p) eq = rep.partitions[p] && we.partitions[p] && rep.partitions[p]->Equals(*we.partitions[p]);
                if (eq) { mg = g; break; }
            }
            if (mg == pgroups.size()) pgroups.push_back(std::vector<size_t>(1u, w)); else pgroups[mg].push_back(w);
        }
        if (any_pg && pgroups.size() >= 2u) {
            DeviceTable out; out.row_count = input.row_count; out.device_id = state.device_id;
            const size_t boff = share_input_cols ? input.columns.size() : 0u;
            if (share_input_cols) { out.bindings = node.output_bindings; out.columns.reserve(boff + ne0); for (const auto &c : input.columns) out.columns.push_back(ShareColumn(c)); }
            out.columns.resize(boff + ne0);
            for (size_t g = 0u; g < pgroups.size(); ++g) {
                std::vector<uint8_t> gn(ne0, 0u); for (size_t idx : pgroups[g]) gn[idx] = 1u;
                DeviceTable gout = ExecuteWindowExtOnPreparedInput(state, node, input, &gn, false, 0, plan_opt, force_partitioned);
                for (size_t idx : pgroups[g]) out.columns[boff + idx] = std::move(gout.columns[idx]);
            }
            return out;
        }
    }
    // Release batch outputs before retrying with the general sort footprint.
    try { return ExecuteWindowBatch(state, node, input, win_needed, share_input_cols); }
    catch (const OutOfMemoryException &) {
        if (partition_depth || !state.forced_variant.empty()) throw;
        for (size_t w = 0; w < node.expressions.size(); ++w) {
            if (win_needed && w < win_needed->size() && !(*win_needed)[w]) continue;
            const auto &e = node.expressions[w];
            if (!e || e->IsVolatile() || e->GetExpressionClass() != ExpressionClass::BOUND_WINDOW ||
                !e->Cast<BoundWindowExpression>().orders.empty()) throw;
        }
        if (!partition(true)) throw;
        return part_out;
    }
}

DeviceTable ExecuteWindowBatch(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input,
                               const std::vector<uint8_t> *win_needed, bool share_input_cols) {
    DeviceTable out; out.row_count = input.row_count; out.device_id = state.device_id;
    if (share_input_cols) { out.bindings = node.output_bindings; out.columns.reserve(input.columns.size() + node.expressions.size()); for (const auto &c : input.columns) out.columns.push_back(ShareColumn(c)); }
    else out.columns.reserve(node.expressions.size());
    const size_t ne = node.expressions.size();
    const bool has_pre = (node.window_lowering.frame_kinds.size() == ne && node.window_lowering.bounded_frame_specs.size() == ne && node.window_lowering.has_bounded_frames.size() == ne);
    const bool has_pre_ext = (node.window_lowering.ext_frame_specs.size() == ne && node.window_lowering.has_ext_frames.size() == ne);
    const bool has_bnd = GetNativeAnalyticalApi().HasWindowBounded(), has_fbatch = GetNativeAnalyticalApi().window_eval_frames != nullptr, force_m4 = (state.forced_variant == "window.general_t1");

    WindowBatch batch;
    for (size_t w = 0u; w < ne; ++w) {
        if (win_needed && w < win_needed->size() && !(*win_needed)[w]) { batch.Flush(state, out); out.columns.push_back(DeviceColumn()); continue; }
        if (!node.expressions[w] || node.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) throw InternalException("Non-window expression inside WINDOW node");
        const BoundWindowExpression &wexpr = node.expressions[w]->Cast<BoundWindowExpression>();
        CheckNonBinaryCollationOrThrow(wexpr); if (wexpr.filter_expr) CheckNonBinaryCollationOrThrow(*wexpr.filter_expr);

        std::string fr;
        if (IsWholePartitionAggViaGroupedExec(wexpr, fr)) { batch.Flush(state, out); out.columns.push_back(ExecuteWholePartitionDistinctWindowOnGpu(state, input, wexpr)); continue; }
        if (ShouldExecuteViaFramedWindowOnGpu(wexpr, fr)) { batch.Flush(state, out); out.columns.push_back(ExecuteFramedWindowOnGpu(state, input, wexpr)); continue; }
        if (NeedsM4GeneralWindow(wexpr) || (has_pre_ext && node.window_lowering.has_ext_frames[w] != 0u) || (force_m4 && !wexpr.distinct)) {
            TenzzaWindowFrameKind fk = TENZZA_WIN_FRAME_UNSUPPORTED; TenzzaWindowExtFrameSpec ext{};
            if (has_pre && has_pre_ext && node.window_lowering.has_ext_frames[w] != 0u) { fk = node.window_lowering.frame_kinds[w]; ext = node.window_lowering.ext_frame_specs[w]; }
            else if (!ClassifyM4GeneralWindowFrame(wexpr, fk, ext, fr)) throw NotImplementedException("Unsupported M4 GPU window frame: " + fr);
            TenzzaWindowFunc fnk = TENZZA_WIN_ROW_NUMBER; if (!TryMapWindowFunctionKind(wexpr, fnk, fr)) throw NotImplementedException("Unsupported GPU window function: " + fr);
            batch.Flush(state, out); out.columns.push_back(ExecuteM4GeneralWindowExprOnGpu(state, input, wexpr, fnk, fk, ext)); continue;
        }
        TenzzaWindowBoundedFrameSpec bounds{}; bool has_bounded = false;
        TenzzaWindowFrameKind fk = has_pre ? node.window_lowering.frame_kinds[w] : ClassifyWindowFrame(wexpr, bounds, has_bounded, fr);
        if (has_pre) { bounds = node.window_lowering.bounded_frame_specs[w]; has_bounded = (node.window_lowering.has_bounded_frames[w] != 0u); }
        if (fk == TENZZA_WIN_FRAME_UNSUPPORTED) throw NotImplementedException("Unsupported GPU window frame: " + fr);
        TenzzaWindowFunc fnk = TENZZA_WIN_ROW_NUMBER; if (!TryMapWindowFunctionKind(wexpr, fnk, fr)) throw NotImplementedException("Unsupported GPU window function: " + fr);
        if (input.row_count == 0ULL) { out.columns.push_back(MakeEmptyColumn(wexpr.return_type, state.device_id, true)); continue; }
        if (wexpr.distinct && fnk != TENZZA_WIN_MIN && fnk != TENZZA_WIN_MAX) { batch.Flush(state, out); out.columns.push_back(ExecuteWholePartitionDistinctWindowOnGpu(state, input, wexpr)); continue; }

        DeviceTable work; work.row_count = input.row_count; work.device_id = state.device_id;
        TenzzaWindowSpec spec{}; spec.func_kind = static_cast<int32_t>(fnk); spec.frame_kind = static_cast<int32_t>(fk);
        if (batch.CanAppend(wexpr)) batch.ShareKeys(work, spec); else { batch.Flush(state, out); PopulateWindowKeyColumns(state, input, wexpr, work, spec); }

        const bool needs_val = WinUsesVal(fnk);
        TenzzaDType vdt = TENZZA_DTYPE_I64; LogicalType vlt = LogicalType::BIGINT;
        uint64_t init_vcap = 0ULL; DeviceColumn indirect; bool select_src = false;
        auto set_arange = [&]() { spec.has_default_value = 1u; spec.default_i64_or_bits = -1LL; return MakeArangeI32(state, input.row_count); };
        auto emit_null = [&]() { batch.Flush(state, out); state.RecordVariant("window.native_gpu", "native_window"); out.columns.push_back(MakeAllNullColumnOnGpu(wexpr.return_type, input.row_count, state.device_id)); };
        if (needs_val) {
            if (wexpr.children.empty() || !wexpr.children[0]) throw InternalException("Window function missing required input child");
            const DeviceColumn *sh = batch.SharedVal(*wexpr.children[0]);
            DeviceColumn vc = sh ? ShareColumn(*sh) : EvaluateExprOnGpu(state, input, *wexpr.children[0], ExprLoweringSite::AGG_INPUT);
            vlt = wexpr.children[0]->return_type;
            if (vlt.id() == LogicalTypeId::SQLNULL &&
                (fnk == TENZZA_WIN_FIRST_VALUE || fnk == TENZZA_WIN_LAST_VALUE || fnk == TENZZA_WIN_MIN ||
                 fnk == TENZZA_WIN_MAX || fnk == TENZZA_WIN_SUM_I128 || fnk == TENZZA_WIN_SUM_F64 || fnk == TENZZA_WIN_AVG)) { emit_null(); continue; }
            if (vlt.id() == LogicalTypeId::DECIMAL) {
                const uint8_t ds = DecimalType::GetScale(vlt);
                if (fnk == TENZZA_WIN_SUM_F64 && ds > 0u) { vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE); vlt = LogicalType::DOUBLE; }
            }
            vdt = vc.dtype;
            if (vdt == TENZZA_DTYPE_VARCHAR) init_vcap = vc.IsFlat() ? std::max<uint64_t>(256ULL, vc.byte_count * 2ULL) : std::max<uint64_t>(256ULL, input.row_count * 16ULL);
            if (fnk == TENZZA_WIN_NTH_ROW_ID) { select_src = true; indirect = std::move(vc); vc = EvaluateExprOnGpu(state, input, *wexpr.children[1], ExprLoweringSite::PROJECTION); }
            else if (fnk == TENZZA_WIN_LAG || fnk == TENZZA_WIN_LEAD) {
                spec.lag_lead_offset = 1LL;
                if (IsNullConst(wexpr.offset_expr)) { emit_null(); continue; }
                const bool dyn = wexpr.offset_expr && !ExtractConstI64(*wexpr.offset_expr, spec.lag_lead_offset);
                const bool ndef = !wexpr.default_expr || IsNullConst(wexpr.default_expr); int64_t bits = 0;
                if (dyn) {
                    DeviceColumn offs = EvaluateExprOnGpu(state, input, *wexpr.offset_expr, ExprLoweringSite::PROJECTION);
                    if (offs.logical_type != LogicalType::BIGINT) offs = CastColumnOnGpu(state, offs, LogicalType::BIGINT);
                    spec.func_kind = (fnk == TENZZA_WIN_LAG) ? TENZZA_WIN_LAG_ROW_ID : TENZZA_WIN_LEAD_ROW_ID;
                    select_src = true; indirect = std::move(vc); vc = std::move(offs);
                } else if (vdt != TENZZA_DTYPE_VARCHAR && !vc.IsNativeNested() && (ndef || ExtractWinDefBits(*wexpr.default_expr, vlt, vdt, bits))) {
                    spec.has_default_value = ndef ? 0u : 1u; spec.default_i64_or_bits = bits;
                } else { select_src = true; indirect = std::move(vc); vc = set_arange(); }
            } else if ((fnk == TENZZA_WIN_MIN || fnk == TENZZA_WIN_MAX) && (vlt.id() == LogicalTypeId::INTERVAL || vc.IsNativeNested())) {
                select_src = true; indirect = std::move(vc);
                vc = (vlt.id() == LogicalTypeId::INTERVAL) ? MakeTemporalComparisonKey(state, indirect) : EncodeNativeNestedSortKeyOnGpu(indirect, state.device_id);
                spec.func_kind = (fnk == TENZZA_WIN_MIN) ? TENZZA_WIN_MIN_ROW_ID : TENZZA_WIN_MAX_ROW_ID;
            } else if ((fnk == TENZZA_WIN_FIRST_VALUE || fnk == TENZZA_WIN_LAST_VALUE) &&
                       (vc.IsNativeNested() || (vc.dtype == TENZZA_DTYPE_VARCHAR && vc.IsGpuColumnStoreRef() && !wexpr.ignore_nulls && input.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())))) {
                select_src = true; indirect = std::move(vc); vc = set_arange();
            }
            spec.value_col_idx = static_cast<uint32_t>(work.columns.size()); work.columns.push_back(std::move(vc));
        }
        if (work.columns.empty()) work.columns.push_back(MakeConstantColumnOnGpu(Value::TINYINT(0), LogicalType::TINYINT, input.row_count, state.device_id));

        if (select_src) {
            batch.Flush(state, out);
            const bool use_bnd_sel = has_bnd && (fk != TENZZA_WIN_FRAME_UNSUPPORTED);
            PrepWinWork(work, state.device_id, !use_bnd_sel);
            DeviceColumn sr = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, input.row_count, 0ULL, true, state.device_id);
            std::vector<TenzzaColumnView> wv;
            const TenzzaTableDesc wd = use_bnd_sel ? WinDescIndexed(work, wv) : work.BuildTableDesc(wv);
            TenzzaColumnView rv = sr.MakeMutableView();
            if (use_bnd_sel)
                DispatchWindowBounded(wd, spec, (fk == TENZZA_WIN_FRAME_ROWS_BOUNDED) ? &bounds : nullptr, rv, state.device_id);
            else DispatchWindow(wd, spec, rv, state.device_id);
            state.RecordVariant("window.native_gpu", "native_window"); state.RecordKernelLaunch(1ULL);
            sr.row_count = rv.row_count; sr.has_nulls = (rv.has_nulls != 0u);
            DeviceColumn er = (sr.has_nulls && !sr.valid_bits.Empty()) ? CoalesceNullToNegOneI32(state, sr) : ShareColumn(sr);
            DeviceColumn gath = GatherColumn(indirect, er.data.As<int32_t>(), input.row_count, true, state.device_id); state.RecordKernelLaunch(1ULL);
            DeviceColumn dst;
            if (!wexpr.default_expr || IsNullConst(wexpr.default_expr)) dst = std::move(gath);
            else {
                DeviceColumn dc = EvaluateExprOnGpu(state, input, *wexpr.default_expr, ExprLoweringSite::PROJECTION);
                if (dc.logical_type != gath.logical_type) dc = CastColumnOnGpu(state, dc, gath.logical_type);
                EnsureFlatIfRef(dc, state.device_id); EnsureFlatIfRef(gath, state.device_id);
                dst = MuxColumnsOnBoolOnGpu(state, EvalConstOrCastOp(state, sr, TENZZA_EOP_NOT_EQUAL, TENZZA_DTYPE_I32, -1LL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN), gath, dc, gath.logical_type);
            }
            AppendWinOut(state, out, std::move(dst), wexpr.return_type); continue;
        }

        const LogicalTypeId rtid = wexpr.return_type.id();
        const TenzzaDType kdt = (fnk == TENZZA_WIN_SUM_I128) ? TENZZA_DTYPE_I128
            : (fnk == TENZZA_WIN_PERCENT_RANK || fnk == TENZZA_WIN_CUME_DIST) ? TENZZA_DTYPE_F64
            : (fnk == TENZZA_WIN_SUM_F64 || fnk == TENZZA_WIN_AVG) ? ((rtid == LogicalTypeId::TIME || rtid == LogicalTypeId::TIMESTAMP || rtid == LogicalTypeId::TIMESTAMP_TZ) ? TENZZA_DTYPE_I64 : TENZZA_DTYPE_F64)
            : (fnk == TENZZA_WIN_LAG || fnk == TENZZA_WIN_LEAD || fnk == TENZZA_WIN_AVG_TIME_TZ || fnk == TENZZA_WIN_AVG_INTERVAL ||
               fnk == TENZZA_WIN_MIN || fnk == TENZZA_WIN_MAX || fnk == TENZZA_WIN_FIRST_VALUE || fnk == TENZZA_WIN_LAST_VALUE) ? vdt : TENZZA_DTYPE_I64;
        const bool exact_avg = fnk == TENZZA_WIN_AVG && (vlt.id() == LogicalTypeId::DECIMAL || vlt.IsIntegral());
        const bool needs_ext = exact_avg || fk == TENZZA_WIN_FRAME_ROWS_BOUNDED || has_bounded || fnk == TENZZA_WIN_FIRST_VALUE || fnk == TENZZA_WIN_LAST_VALUE || fnk == TENZZA_WIN_AVG_TIME_TZ || fnk == TENZZA_WIN_AVG_INTERVAL;
        const bool unord_fp = has_fbatch && spec.num_order_keys == 0u && fk == TENZZA_WIN_FRAME_FULL_PARTITION &&
                              (fnk == TENZZA_WIN_COUNT_STAR || fnk == TENZZA_WIN_COUNT || fnk == TENZZA_WIN_SUM_I128 || fnk == TENZZA_WIN_SUM_F64 || fnk == TENZZA_WIN_AVG || fnk == TENZZA_WIN_MIN || fnk == TENZZA_WIN_MAX);
        const bool use_bnd = has_bnd && (needs_ext || unord_fp || ((fnk == TENZZA_WIN_MIN || fnk == TENZZA_WIN_MAX || fnk == TENZZA_WIN_COUNT) && vdt == TENZZA_DTYPE_VARCHAR));
        if (use_bnd && (!has_fbatch || kdt == TENZZA_DTYPE_VARCHAR)) {
            batch.Flush(state, out); PrepWinWork(work, state.device_id, false);
            AppendWinOut(state, out, RunBoundedWin(state, work, spec, (fk == TENZZA_WIN_FRAME_ROWS_BOUNDED) ? &bounds : nullptr, wexpr.return_type, kdt, init_vcap), wexpr.return_type);
        } else {
            if (needs_ext && !has_fbatch) throw NotImplementedException("Extended native GPU window evaluator is unavailable");
            DeviceColumn dst = AllocateDeviceColumn(wexpr.return_type, kdt, input.row_count, 0ULL, true, state.device_id);
            const bool rr = has_fbatch && (fnk == TENZZA_WIN_ROW_NUMBER || fnk == TENZZA_WIN_RANK || fnk == TENZZA_WIN_DENSE_RANK);
            batch.Append(work, spec, needs_val, std::move(dst), wexpr, bounds, use_bnd || needs_ext || rr);
        }
    }
    batch.Flush(state, out); return out;
}

bool ExecuteQualifyLazyPayloadFilter(ExecRuntimeState &state, const ExecNode &fn, const std::vector<const ExecNode *> &projs,
                                        const ExecNode &wn, DeviceTable &out_table, DeviceTable *pre_in = nullptr) {
    if (fn.expressions.empty() || wn.output_bindings.size() < wn.expressions.size()) return false;
    const size_t nw = wn.expressions.size(), bc = wn.output_bindings.size() - nw, np = projs.size();
    std::unordered_set<uint64_t> fb, eb; std::unordered_set<idx_t> fr, er;
    for (const auto &fe : fn.expressions) { if (!fe) continue; if (ExprContainsErrorFunction(*fe)) return false; CheckNonBinaryCollationOrThrow(*fe); CollectBindsQualLocal(*fe, fb, fr); }
    std::vector<std::vector<uint8_t>> pf(np), po(np);
    std::vector<uint8_t> bf(bc, 0u), bo(bc, 0u), wf(nw, 0u), wo(nw, 0u), wneed(nw, 0u), early(bc, 0u);
    if (!PropagateDemand(fn, projs, wn, bc, nw, fb, fr, false, pf, bf, wf) || !PropagateDemand(fn, projs, wn, bc, nw, eb, er, true, po, bo, wo)) return false;
    for (size_t p = 0u; p < np; ++p) for (size_t i = 0u; i < projs[p]->expressions.size(); ++i)
        if (po[p][i] && !pf[p][i] && !pruner_helpers::IsNonThrowingPayloadExpr(*projs[p]->expressions[i])) return false;

    std::unordered_set<uint64_t> wb; std::unordered_set<idx_t> wr;
    for (size_t w = 0u; w < nw; ++w) if (wf[w] || wo[w]) {
        wneed[w] = 1u;
        if (!wn.expressions[w] || wn.expressions[w]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) return false;
        const auto &we = wn.expressions[w]->Cast<BoundWindowExpression>();
        for (const auto &c : we.children) if (c) CollectBindsQualLocal(*c, wb, wr);
        for (const auto &p : we.partitions) if (p) CollectBindsQualLocal(*p, wb, wr);
        for (const auto &o : we.orders) if (o.expression) CollectBindsQualLocal(*o.expression, wb, wr);
        for (const auto &o : we.arg_orders) if (o.expression) CollectBindsQualLocal(*o.expression, wb, wr);
        const unique_ptr<Expression> *opt_e[5] = {&we.filter_expr, &we.start_expr, &we.end_expr, &we.offset_expr, &we.default_expr};
        for (int k = 0; k < 5; ++k) if (*opt_e[k]) CollectBindsQualLocal(**opt_e[k], wb, wr);
    }
    for (size_t c = 0u; c < bc; ++c) if (bf[c] || wr.count(static_cast<idx_t>(c)) || wb.count(PackBindingKey(wn.output_bindings[c]))) early[c] = 1u;

    DeviceTable base_in = pre_in ? std::move(*pre_in) : ExecuteWssChildNode(state, *wn.children[0]); EnsureHostTableUploadedToGpu(state, base_in);
    ops_detail::ScopedStoreRefPinGuard qpin_lazy(base_in, nullptr);
    if (base_in.columns.size() != bc) return false;
    auto empty = [&]() { out_table = MakeEmptyTableFromSchema(fn.output_types, fn.output_bindings, state.device_id); return true; };
    if (base_in.row_count == 0ULL) return empty();
    LazyQualifyMask lm; lm.Resolve(state, base_in, "ExecuteQualifyLazyPayloadFilter:lazy_mask_select_nonzero");
    if (lm.act_rows == 0ULL) return empty();

    DeviceTable slim; lm.GatherSubset(state, base_in, early, slim, false);
    DeviceTable win_only; { ScopedWssActivePlanGuard wp(state, nullptr); win_only = ExecuteWindowExtOnPreparedInput(state, wn, slim, &wneed, false, 0); }
    DeviceTable ev; ev.row_count = lm.act_rows; ev.device_id = state.device_id; ev.bindings = wn.output_bindings; ev.columns.resize(bc + nw);
    for (size_t c = 0u; c < bc; ++c) if (early[c]) ev.columns[c] = ShareColumn(slim.columns[c]);
    for (size_t w = 0u; w < nw; ++w) if (wneed[w]) ev.columns[bc + w] = ShareColumn(win_only.columns[w]);
    EvalPeeledProjs(state, ev, projs, pf, false);

    DeviceColumn pred = EvaluateConjunctionOnGpu(state, ev, fn.expressions, ExprLoweringSite::WHERE_FILTER);
    DeviceBuffer qids; const uint64_t fcnt = SelectNonZeroRowIds(state, pred, lm.act_rows, qids, "ExecuteQualifyLazyPayloadFilter:qualify_select_nonzero");
    if (fcnt == 0ULL) return empty();
    DeviceBuffer bsurv; const int32_t *bp = qids.As<int32_t>();
    if (lm.used_lazy) { bsurv = lm.MapToBase(state, base_in, qids.As<int32_t>(), fcnt); bp = bsurv.As<int32_t>(); }
    auto gslot = [&](idx_t s) -> DeviceColumn {
        if (s < bc) return early[s] ? GatherColumn(slim.columns[s], qids.As<int32_t>(), fcnt, false, state.device_id) : GatherColumn(base_in.columns[s], bp, fcnt, false, state.device_id);
        return GatherColumn(win_only.columns[s - bc], qids.As<int32_t>(), fcnt, false, state.device_id);
    };
    if (np == 0u) {
        out_table = DeviceTable(); out_table.row_count = fcnt; out_table.device_id = state.device_id; out_table.bindings = fn.output_bindings;
        const size_t nout = fn.projection_map.empty() ? (bc + nw) : fn.projection_map.size(); out_table.columns.reserve(nout);
        for (size_t i = 0u; i < nout; ++i) out_table.columns.push_back(gslot(fn.projection_map.empty() ? static_cast<idx_t>(i) : fn.projection_map[i]));
        return true;
    }
    DeviceTable surv; surv.row_count = fcnt; surv.device_id = state.device_id; surv.bindings = wn.output_bindings; surv.columns.resize(bc + nw);
    for (size_t c = 0u; c < bc; ++c) if (bo[c]) surv.columns[c] = gslot(static_cast<idx_t>(c));
    for (size_t w = 0u; w < nw; ++w) if (wo[w]) surv.columns[bc + w] = gslot(static_cast<idx_t>(bc + w));
    EvalPeeledProjs(state, surv, projs, po, false);
    out_table = ProjectByFilterMap(std::move(surv), fn, state.device_id); return true;
}

} // namespace

DeviceTable ExecuteWindowExtNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input, const PhysicalNodePlan *plan_opt, bool force_partitioned) {
    EnsureHostTableUploadedToGpu(state, input); EnsureCompactedOnGpu(input, state.device_id); return ExecuteWindowExtOnPreparedInput(state, node, input, nullptr, true, 0, plan_opt, force_partitioned);
}
DeviceTable ExecuteWindowExtNode(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan *plan_opt) {
    DeviceTable input = ExecuteWssChildNode(state, *node.children[0]); return ExecuteWindowExtNodeWithInput(state, node, input, plan_opt);
}

bool ExecuteQualifyTopKFilter(ExecRuntimeState &state, const ExecNode &fn, DeviceTable &out_table, const PhysicalNodePlan *plan_opt) {
    if (fn.kind != ExecNodeKind::FILTER || fn.children.size() != 1u || !fn.children[0]) return false;
    std::vector<const ExecNode *> projs; const ExecNode *cur = fn.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION && projs.size() < 4u) {
        if ((state.dag_cte_cache && state.dag_cte_cache->FindBinding(*cur)) || cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (const auto &pe : cur->expressions) if (!pe || pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe)) return false;
        projs.push_back(cur); cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::WINDOW || (state.dag_cte_cache && state.dag_cte_cache->FindBinding(*cur))) return false;
    const ExecNode &wn = *cur;
    const PhysicalNodePlan &fplan = plan_opt ? *plan_opt : fn.phys_plan;
    const bool tier1 = IsWssTier1Base(state, &fplan) || IsWssTier1Base(state, &wn.phys_plan);
    if (tier1 && state.forced_variant.empty()) {
        if (plan::MemoryBoundedPolicy::ShouldPrecheckPartitionedQualify(QueryLiveArbitratorHeadroomBytes(state.device_id), false)) {
            auto rp = [&](DeviceTable &si, int d) -> DeviceTable { ScopedWssActivePlanGuard wp(state, nullptr); return ExecuteWindowExtOnPreparedInput(state, wn, si, nullptr, true, d); };
            if (ops_detail::ExecutePartitionedQualifyFilter(state, fn, projs, wn, rp, out_table, 0)) return true;
        }
        return false;
    }
    if (tier1 || (!state.forced_variant.empty() && state.forced_variant != "window.native_gpu" && state.forced_variant != "window.general_t1")) return false;
    if (wn.children.size() != 1u || !wn.children[0] || wn.expressions.empty()) return false;

    auto lazy_fb = [&]() -> bool { return ExecuteQualifyLazyPayloadFilter(state, fn, projs, wn, out_table); };
    if (!GetNativeAnalyticalApi().HasWindowQualifyTopK() || state.forced_variant == "window.general_t1") return lazy_fb();

    idx_t qw = fn.qualify_window_expr_idx, qf = fn.qualify_filter_expr_idx;
    TenzzaWindowFunc qfn = fn.qualify_func_kind; int64_t qk = fn.qualify_k; bool qslt = fn.qualify_strict_lt;
    if (!fn.has_qualify_topk && !DetectVacuousTopK(fn, projs, wn, qw, qf, qfn, qk, qslt)) return lazy_fb();
    if (qw >= wn.expressions.size() || qf >= fn.expressions.size() || !wn.expressions[qw] || wn.expressions[qw]->GetExpressionClass() != ExpressionClass::BOUND_WINDOW) return lazy_fb();

    const BoundWindowExpression &wexpr = wn.expressions[qw]->Cast<BoundWindowExpression>();
    if (NeedsM4GeneralWindow(wexpr) || (qfn != TENZZA_WIN_ROW_NUMBER && qfn != TENZZA_WIN_RANK && qfn != TENZZA_WIN_DENSE_RANK)) return lazy_fb();
    CheckNonBinaryCollationOrThrow(wexpr);
    std::string fr; const TenzzaWindowFrameKind fkind = ClassifyWindowFrame(wexpr, fr);
    if (fkind == TENZZA_WIN_FRAME_UNSUPPORTED) throw NotImplementedException("Unsupported GPU window frame: " + fr);

    const size_t nw = wn.expressions.size(), np = projs.size();
    if (wn.output_bindings.size() < nw) return false;
    const size_t bc = wn.output_bindings.size() - nw;
    if (wn.output_bindings[bc + qw] != ColumnBinding(wn.window_index, qw)) return lazy_fb();

    vector<unique_ptr<Expression>> residual; std::unordered_set<uint64_t> rb; std::unordered_set<idx_t> rr;
    for (const auto &fe : fn.expressions) {
        if (!fe) continue;
        std::vector<const Expression *> flat; FlattenAnd(*fe, flat);
        for (const Expression *ce : flat) {
            if (!ce) continue;
            if (ExprContainsErrorFunction(*ce)) return false;
            if (QualifySatisfied(*ce, projs, wn, qw, qk, qslt)) continue;
            CollectBindsQualLocal(*ce, rb, rr); residual.push_back(ce->Copy());
        }
    }
    const bool has_res = !residual.empty();
    std::vector<std::vector<uint8_t>> pneed(np); std::vector<uint8_t> bneed(bc, np == 0u ? 1u : 0u), wneed(nw, 0u);
    if (!PropagateDemand(fn, projs, wn, bc, nw, rb, rr, true, pneed, bneed, wneed)) return false;

    bool need_rank = false;
    for (size_t w = 0u; w < nw; ++w) {
        if (w != static_cast<size_t>(qw)) {
            const auto &sib = wn.expressions[w]; if (!sib || sib->IsVolatile() || ExprContainsErrorFunction(*sib)) return false;
            if (wneed[w] && (sib->GetExpressionClass() != ExpressionClass::BOUND_WINDOW || !SameWinInput(*sib, wexpr) || !SameWinKeys(sib->Cast<BoundWindowExpression>(), wexpr))) return lazy_fb();
        }
        need_rank = need_rank || (wneed[w] != 0u);
    }

    DeviceTable base_in = ExecuteWssChildNode(state, *wn.children[0]); EnsureHostTableUploadedToGpu(state, base_in);
    ops_detail::ScopedStoreRefPinGuard qpin_topk(base_in, nullptr);
    if (base_in.columns.size() != bc) return false;
    auto empty = [&](bool rec) { if (rec) state.RecordVariant("window.native_gpu", "native_window"); out_table = MakeEmptyTableFromSchema(fn.output_types, fn.output_bindings, state.device_id); return true; };
    if (base_in.row_count == 0ULL) return empty(true);
    LazyQualifyMask lm; lm.Resolve(state, base_in, "ExecuteQualifyTopKFilter:lazy_mask_select_nonzero");
    if (lm.act_rows == 0ULL) return empty(true);
    auto exec_qualify_topk_core = [&](const DeviceTable &ksrc, uint64_t rows_n, DeviceBuffer &rids_out, DeviceColumn &rcol_out, uint64_t &surv_out) {
        DeviceTable sw; sw.row_count = rows_n; sw.device_id = state.device_id;
        TenzzaWindowSpec sspec{}; sspec.func_kind = static_cast<int32_t>(qfn); sspec.frame_kind = static_cast<int32_t>(fkind);
        { ScopedWssActivePlanGuard wp(state, nullptr); PopulateWindowKeyColumns(state, ksrc, wexpr, sw, sspec); }
        if (sw.columns.empty()) sw.columns.push_back(MakeConstantColumnOnGpu(Value::TINYINT(0), LogicalType::TINYINT, rows_n, state.device_id));
        PrepWinWork(sw, state.device_id, false);
        std::vector<TenzzaColumnView> swv; const TenzzaTableDesc swd = WinDescIndexed(sw, swv);
        rids_out.Allocate(rows_n * sizeof(uint32_t), state.device_id); surv_out = 0ULL;
        const bool c1 = need_rank && ((qk == 1LL && !qslt) || (qk == 2LL && qslt)), emit_r = need_rank && !c1;
        TenzzaColumnView rview{};
        if (emit_r) {
            TenzzaDType m = TENZZA_DTYPE_I64, rdt = TENZZA_DTYPE_I64;
            if (TryMapLogicalTypeToBridgeDType(wexpr.return_type, m) && (m == TENZZA_DTYPE_I64 || m == TENZZA_DTYPE_U64 || m == TENZZA_DTYPE_I32 || m == TENZZA_DTYPE_U32)) rdt = m;
            rcol_out = AllocateDeviceColumn(wexpr.return_type, rdt, rows_n, 0ULL, false, state.device_id); rview = rcol_out.MakeMutableView();
        }
        DispatchWindowQualifyTopK(swd, sspec, qk, qslt ? 1u : 0u, rids_out.As<uint32_t>(), &surv_out, emit_r ? &rview : nullptr, state.device_id);
        state.RecordVariant("window.native_gpu", "native_window"); state.RecordKernelLaunch(1ULL);
        if (!surv_out) return;
        if (c1) rcol_out = MakeConstantColumnOnGpu(Value::BIGINT(1), wexpr.return_type, surv_out, state.device_id);
        else if (emit_r) {
            rcol_out.row_count = surv_out; rcol_out.has_nulls = false; TenzzaDType edt = rcol_out.dtype; TryMapLogicalTypeToBridgeDType(wexpr.return_type, edt);
            if (rcol_out.dtype != edt) rcol_out = CastColumnOnGpu(state, rcol_out, wexpr.return_type); else rcol_out.logical_type = wexpr.return_type;
        }
    };
    const bool is_top1 = qfn == TENZZA_WIN_ROW_NUMBER && ((qk == 1LL && !qslt) || (qk == 2LL && qslt));
    auto partition = [&](bool retry) -> bool {
        if (!state.forced_variant.empty()) return false;
        const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
        const uint64_t est_sc = ops_detail::EstimateWindowScratchBytes(wn, &base_in, nullptr, lm.act_rows, is_top1, tier1);
        if (retry || plan::MemoryBoundedPolicy::ShouldPartitionWindowScratch(hr, lm.act_rows, est_sc)) {
            if (np == 0u && !has_res && nw == 1u) {
                auto rq = [&](DeviceTable &si, int) -> DeviceTable {
                    if (!si.row_count) return MakeEmptyTableFromSchema(fn.output_types, fn.output_bindings, state.device_id);
                    DeviceBuffer srids; DeviceColumn srcol; uint64_t ssurv = 0ULL;
                    exec_qualify_topk_core(si, si.row_count, srids, srcol, ssurv);
                    if (!ssurv) return MakeEmptyTableFromSchema(fn.output_types, fn.output_bindings, state.device_id);
                    DeviceTable sout; sout.row_count = ssurv; sout.device_id = state.device_id; sout.bindings = fn.output_bindings;
                    const size_t nout = fn.projection_map.empty() ? (bc + nw) : fn.projection_map.size(); sout.columns.reserve(nout);
                    for (size_t i = 0u; i < nout; ++i) {
                        const idx_t s = fn.projection_map.empty() ? static_cast<idx_t>(i) : fn.projection_map[i];
                        sout.columns.push_back((s < bc) ? GatherColumn(si.columns[s], srids.As<int32_t>(), ssurv, false, state.device_id) : ShareColumn(srcol));
                    }
                    return sout;
                };
                if (ops_detail::ExecutePartitionedQualifyFilter(state, fn, projs, wn, rq, out_table, 0, &base_in, true, retry)) return true;
            }
            auto rp = [&](DeviceTable &si, int d) -> DeviceTable { ScopedWssActivePlanGuard wp(state, nullptr); return ExecuteWindowExtOnPreparedInput(state, wn, si, nullptr, true, d); };
            return ops_detail::ExecutePartitionedQualifyFilter(state, fn, projs, wn, rp, out_table, 0, &base_in, false, retry);
        }
        return false;
    };
    if (partition(false)) return true;

    DeviceTable ks_st; const DeviceTable *ks = &base_in;
    if (base_in.has_filter_bitmask && lm.act_rows < base_in.row_count) {
        std::unordered_set<uint64_t> kb; std::unordered_set<idx_t> kr;
        for (const auto &p : wexpr.partitions) if (p) CollectBindsQualLocal(*p, kb, kr);
        for (const auto &o : wexpr.orders) if (o.expression) CollectBindsQualLocal(*o.expression, kb, kr);
        std::vector<uint8_t> km(base_in.columns.size(), 0u);
        for (size_t c = 0u; c < km.size(); ++c) if (kr.count(static_cast<idx_t>(c)) || (c < base_in.bindings.size() && kb.count(PackBindingKey(base_in.bindings[c])))) km[c] = 1u;
        lm.GatherSubset(state, base_in, km, ks_st, true); ks = &ks_st;
    } else if (base_in.has_filter_bitmask) { base_in.has_filter_bitmask = false; base_in.filter_bitmask.Reset(); }

    DeviceBuffer rids; DeviceColumn rcol; uint64_t surv = 0ULL;
    try { exec_qualify_topk_core(*ks, lm.act_rows, rids, rcol, surv); }
    catch (const OutOfMemoryException &) {
        if (!is_top1 || wexpr.partitions.empty() || wexpr.IsVolatile()) throw;
        rids.Reset(); rcol = DeviceColumn(); ks_st = DeviceTable(); lm.owned.Reset();
        if (!partition(true)) throw;
        return true;
    }
    if (surv == 0ULL) return empty(false);
    if (lm.used_lazy) rids = lm.MapToBase(state, base_in, rids.As<int32_t>(), surv);

    if (np == 0u && !has_res) {
        out_table = DeviceTable(); out_table.row_count = surv; out_table.device_id = state.device_id; out_table.bindings = fn.output_bindings;
        const size_t nout = fn.projection_map.empty() ? (bc + nw) : fn.projection_map.size(); out_table.columns.reserve(nout);
        for (size_t i = 0u; i < nout; ++i) {
            const idx_t s = fn.projection_map.empty() ? static_cast<idx_t>(i) : fn.projection_map[i];
            if (s < bc) out_table.columns.push_back(GatherColumn(base_in.columns[s], rids.As<int32_t>(), surv, false, state.device_id));
            else if (s - bc < nw && (fn.projection_map.empty() || wneed[s - bc])) out_table.columns.push_back(ShareColumn(rcol));
            else throw InternalException("[OWNER:EXECUTOR_EXEC] ExecuteQualifyTopKFilter encountered unexpected sibling window slot");
        }
        return true;
    }
    DeviceTable cs; cs.row_count = surv; cs.device_id = state.device_id; cs.bindings = wn.output_bindings; cs.columns.reserve(bc + nw);
    for (size_t c = 0u; c < bc; ++c) cs.columns.push_back((np == 0u || bneed[c]) ? GatherColumn(base_in.columns[c], rids.As<int32_t>(), surv, false, state.device_id) : MakeAllNullColumnOnGpu(base_in.columns[c].logical_type, surv, state.device_id));
    for (size_t w = 0u; w < nw; ++w) cs.columns.push_back(wneed[w] ? ShareColumn(rcol) : MakeAllNullColumnOnGpu((bc + w < wn.output_types.size()) ? wn.output_types[bc + w] : wn.expressions[w]->return_type, surv, state.device_id));
    EvalPeeledProjs(state, cs, projs, pneed, true);
    if (!has_res) { out_table = ProjectByFilterMap(std::move(cs), fn, state.device_id); return true; }
    DeviceColumn pred = EvaluateConjunctionOnGpu(state, cs, residual, ExprLoweringSite::WHERE_FILTER); DeviceBuffer fids;
    const uint64_t fcnt = SelectNonZeroRowIds(state, pred, cs.row_count, fids, np > 0u ? "ExecuteQualifyTopKFilter:peeled_proj_residual_select" : "ExecuteQualifyTopKFilter:residual_select_nonzero");
    out_table = (fcnt == 0ULL) ? MakeEmptyTableFromSchema(fn.output_types, fn.output_bindings, state.device_id) : GatherProjectedTable(cs, fids.As<int32_t>(), fcnt, fn.projection_map, fn.output_bindings, state.device_id);
    return true;
}

} // namespace tenzza
} // namespace duckdb
