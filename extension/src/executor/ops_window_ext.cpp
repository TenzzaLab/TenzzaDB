// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Window status handling: MITNAR-1.0, TenzzaLab 2026.
// Native GPU Extended Window Execution: bounded ROWS frames, FIRST/LAST_VALUE,
// and memory-bounded partitioned execution (zero TLS, explicit partition_depth).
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
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_window_expression.hpp"
#include <algorithm>
#include <limits>
#include <string>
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
            const uint64_t val_cap = (work.row_count <= 262144ULL && QueryLiveArbitratorHeadroomBytes(work.device_id) >= (128ULL << 20)) ? (8u * sizeof(uint64_t)) : (2u * sizeof(uint64_t));
            if (!e.children[0] || !TryMapLogicalTypeToBridgeDType(e.children[0]->return_type, dt) ||
                (val_bytes + DTypeElementBytes(dt) > val_cap && !SharedVal(*e.children[0]))) return false;
        }
        if (exprs.front()->orders.empty() && specs.size() >= 8u) return false;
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

} // namespace

DeviceTable ExecuteWindowExtNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input, const PhysicalNodePlan *plan_opt, bool force_partitioned) {
    EnsureHostTableUploadedToGpu(state, input); EnsureCompactedOnGpu(input, state.device_id); return ExecuteWindowExtOnPreparedInput(state, node, input, nullptr, true, 0, plan_opt, force_partitioned);
}

bool ExecutePartitionedQualifyFilterNode(ExecRuntimeState &state, const ExecNode &fn, DeviceTable &out_table,
                                         const PhysicalNodePlan *plan_opt) {
    if (fn.kind != ExecNodeKind::FILTER || fn.children.size() != 1u || !fn.children[0] || !state.forced_variant.empty()) return false;
    std::vector<const ExecNode *> projs;
    const ExecNode *cur = fn.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION && projs.size() < 4u) {
        if ((state.dag_cte_cache && state.dag_cte_cache->FindBinding(*cur)) || cur->children.size() != 1u ||
            !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (const auto &pe : cur->expressions)
            if (!pe || pe->IsVolatile() || pe->HasSubquery() || ExprContainsErrorFunction(*pe)) return false;
        projs.push_back(cur);
        cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::WINDOW || (state.dag_cte_cache && state.dag_cte_cache->FindBinding(*cur))) return false;
    const ExecNode &wn = *cur;
    if (wn.children.size() != 1u || !wn.children[0] || wn.expressions.empty()) return false;
    if (!plan::MemoryBoundedPolicy::ShouldPrecheckPartitionedQualify(
            QueryLiveArbitratorHeadroomBytes(state.device_id), !IsWssTier1Base(state, plan_opt))) return false;
    auto rp = [&](DeviceTable &si, int d) -> DeviceTable {
        ScopedWssActivePlanGuard wp(state, nullptr);
        return ExecuteWindowExtOnPreparedInput(state, wn, si, nullptr, true, d, &wn.phys_plan);
    };
    try {
        return ops_detail::ExecutePartitionedQualifyFilter(state, fn, projs, wn, rp, out_table, 0);
    } catch (const OutOfMemoryException &) {
        if (ops_detail::ExecutePartitionedQualifyFilter(state, fn, projs, wn, rp, out_table, 0, nullptr, false, true)) return true;
        throw;
    }
}

} // namespace tenzza
} // namespace duckdb
