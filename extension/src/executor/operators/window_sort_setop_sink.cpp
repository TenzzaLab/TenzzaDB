// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Relational key and representative changes: MITNAR-1.0, TenzzaLab 2026.
// 3-Facet GPU Sort/TopN, Limit, Distinct, Window, and SetOp Sinks with Single
// `switch (<op>_dispatch)`, `IAqeAdaptable`, & Shared Store-Scan Late-Materialization.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO stream-0 syncs; ZERO TLS;
// ZERO mutable statics; ZERO static estimates (SC-19b); ZERO Try* defs (SC-19a).

#include "executor/operators/window_sort_setop_sink.hpp"

#include "abi/nested_column_bridge.hpp"
#include "abi/string_expr_loader.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/composite_keys.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/dict_propagation.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_agg_partitioned_distinct.hpp"
#include "executor/ops_distinct_limit_stream.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_relational_ext.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/gpu_cost_model.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace window_sort_setop_detail;

namespace ops_detail {
#ifdef TENZZA_PACKED_VARCHAR_130
bool ExecuteOrderedDistinctOnOverStoreScan(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table);
bool ExecuteTopNOrLimitOverOrderedDistinctOn(ExecRuntimeState &state, const ExecNode &top_node, DeviceTable &out_table);
#endif
bool ExecuteOrderedDistinctOnAsArgMinMax(ExecRuntimeState &state, const ExecNode &node, DeviceTable &input, DeviceTable &out_table);
} // namespace ops_detail

namespace window_sort_setop_detail {

DeviceTable GatherProjectedTable(const DeviceTable &in, const int32_t *gids, uint64_t cnt, const vector<idx_t> &pm,
                                 const vector<ColumnBinding> &ob, int32_t dev) {
    DeviceTable out; out.row_count = cnt; out.device_id = dev; out.bindings = ob;
    const size_t n = pm.empty() ? in.columns.size() : pm.size(); out.columns.reserve(n);
    for (size_t i = 0u; i < n; ++i) out.columns.push_back(GatherColumn(in.columns[pm.empty() ? static_cast<idx_t>(i) : pm[i]], gids, cnt, false, dev));
    return out;
}

uint64_t SelectNonZeroRowIds(ExecRuntimeState &state, DeviceColumn &pred, uint64_t rows, DeviceBuffer &d_ids, const char *tag) {
    if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state.device_id);
    if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
    d_ids.Allocate(std::max<uint64_t>(1ULL, rows) * sizeof(uint32_t), state.device_id); uint64_t cnt = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr, rows, d_ids.As<uint32_t>(), &cnt, state.device_id), tag);
    state.RecordKernelLaunch(1ULL); return cnt;
}

DeviceColumn MuxColumnsOnBoolOnGpu(ExecRuntimeState &state, const DeviceColumn &cond, const DeviceColumn &tc,
                                   const DeviceColumn &fc, const LogicalType &ot) {
    return tc.IsNativeNested() ? MuxNativeNestedColumnsOnGpu(cond, tc, fc, state.device_id) : gpu_micro::EvalSelectOp(state, cond, tc, fc, ot);
}

void MarkUncondProjRefs(const Expression &expr, const std::unordered_map<uint64_t, size_t> &bmap, std::vector<uint8_t> &used) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) { auto it = bmap.find(PackBindingKey(cr.binding)); if (it != bmap.end() && it->second < used.size()) used[it->second] = 1u; }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) { const idx_t i = expr.Cast<BoundReferenceExpression>().index; if (i < used.size()) used[static_cast<size_t>(i)] = 1u; return; }
    if (cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_CONJUNCTION ||
        (cls == ExpressionClass::BOUND_OPERATOR && expr.Cast<BoundOperatorExpression>().GetExpressionType() == ExpressionType::OPERATOR_COALESCE) ||
        (cls == ExpressionClass::BOUND_FUNCTION && CanonicalFuncName(expr.Cast<BoundFunctionExpression>()) == "nullif")) return;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { MarkUncondProjRefs(ch, bmap, used); });
}

bool InlineSingleProjLayer(unique_ptr<Expression> &expr_ptr, const ExecNode &pn, const std::unordered_map<uint64_t, size_t> &bmap, size_t &budget) {
    return ast_analysis::InlineSingleProjLayer(expr_ptr, pn, &bmap, nullptr, nullptr, &budget, false);
}

void MapLocalRowIdsThroughSelection(ExecRuntimeState &state, const DeviceBuffer &d_surv, uint64_t surv,
                                    const DeviceBuffer &d_loc, uint64_t ocnt, DeviceBuffer &d_base, const char *tag) {
    d_base.Allocate(ocnt * sizeof(uint32_t), state.device_id);
    TenzzaColumnView sv{}, mv{}; sv.d_data = d_surv.Data(); sv.row_count = surv; sv.dtype = TENZZA_DTYPE_U32; sv.storage_kind = TENZZA_STORAGE_FLAT;
    mv.d_data = d_base.Data(); mv.row_count = ocnt; mv.dtype = TENZZA_DTYPE_U32; mv.storage_kind = TENZZA_STORAGE_FLAT;
    CheckPrimStatus(GetPrimitivesApi().gather(&sv, d_loc.As<int32_t>(), ocnt, 0u, &mv, state.device_id), tag); state.RecordKernelLaunch(1ULL);
}

#ifdef TENZZA_PACKED_VARCHAR_130
bool NormalizeBaseBoundRefs(unique_ptr<Expression> &expr_ptr, const std::vector<StoreColSpec> &bspecs, const vector<ColumnBinding> &bbinds) {
    vector<LogicalType> ts; ts.reserve(bspecs.size());
    for (size_t i = 0u; i < bspecs.size(); ++i) ts.push_back(bspecs[i].logical_type);
    return ast_analysis::NormalizeBoundRefsToColRefs(expr_ptr, ts, bbinds);
}
bool PeelStoreScanProjFilterStack(ExecRuntimeState &state, const ExecNode *rc, bool rej_cte, StoreScanProjFilterStack &out) {
    out = StoreScanProjFilterStack();
    auto cached = [&](const ExecNode &n) { return rej_cte && state.dag_cte_cache && state.dag_cte_cache->FindBinding(n); };
    const ExecNode *cur = rc;
    while (cur && cur->kind == ExecNodeKind::PROJECTION && out.mid_projs.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size() || cached(*cur)) return false;
        out.mid_projs.push_back(cur); cur = cur->children[0].get();
    }
    if (cur && cur->kind == ExecNodeKind::FILTER) {
        if (cur->children.size() != 1u || !cur->children[0] || cached(*cur)) return false;
        out.mid_filter = cur; cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::SEQ_SCAN || cached(*cur)) return false;
    out.scan_node = cur;
    if (!ResolveStoreScanSource(state, *out.scan_node, out.src) || !ResolveScanOutputSpecs(out.src, *out.scan_node, out.scan_out_specs)) return false;
    const vector<ColumnBinding> *binds = out.mid_filter ? &out.mid_filter->output_bindings : &out.scan_node->output_bindings;
    if (out.mid_filter && !out.mid_filter->projection_map.empty()) {
        for (size_t i = 0u; i < out.mid_filter->projection_map.size(); ++i) {
            if (out.mid_filter->projection_map[i] >= out.scan_out_specs.size()) return false;
            out.base_specs.push_back(out.scan_out_specs[out.mid_filter->projection_map[i]]);
        }
    } else out.base_specs = out.scan_out_specs;
    if (out.base_specs.size() != binds->size()) return false;
    out.base_bindings = *binds; out.mid_bmaps.resize(out.mid_projs.size());
    for (size_t p = 0u; p < out.mid_projs.size(); ++p)
        for (size_t i = 0u; i < out.mid_projs[p]->output_bindings.size(); ++i) out.mid_bmaps[p][PackBindingKey(out.mid_projs[p]->output_bindings[i])] = i;
    for (size_t i = 0u; i < out.base_bindings.size(); ++i) out.base_bind_to_slot[PackBindingKey(out.base_bindings[i])] = i;
    return true;
}

bool ValidateMidProjsStrict(const StoreScanProjFilterStack &st, const std::vector<const Expression *> &top) {
    if (st.mid_projs.empty()) return true;
    std::vector<std::vector<uint8_t>> strict(st.mid_projs.size());
    for (size_t p = 0u; p < st.mid_projs.size(); ++p) strict[p].assign(st.mid_projs[p]->expressions.size(), 0u);
    for (size_t k = 0u; k < top.size(); ++k) { if (!top[k]) return false; MarkUncondProjRefs(*top[k], st.mid_bmaps[0], strict[0]); }
    for (size_t p = 0u; p + 1u < st.mid_projs.size(); ++p)
        for (size_t i = 0u; i < st.mid_projs[p]->expressions.size(); ++i)
            if (strict[p][i] && st.mid_projs[p]->expressions[i]) MarkUncondProjRefs(*st.mid_projs[p]->expressions[i], st.mid_bmaps[p + 1u], strict[p + 1u]);
    for (size_t p = 0u; p < st.mid_projs.size(); ++p)
        for (size_t i = 0u; i < st.mid_projs[p]->expressions.size(); ++i) {
            if (!st.mid_projs[p]->expressions[i]) return false;
            const Expression &pe = *st.mid_projs[p]->expressions[i]; CheckNonBinaryCollationOrThrow(pe);
            if (pe.IsVolatile() || pe.HasSubquery() || ExprContainsErrorFunction(pe) || (!ast_analysis::IsNonThrowingExpr(pe) && !strict[p][i])) return false;
        }
    return true;
}

bool InlineNormalizeStoreExpr(const StoreScanProjFilterStack &st, const Expression &expr, size_t max_b, unique_ptr<Expression> &out) {
    unique_ptr<Expression> cp = expr.Copy(); size_t b = max_b;
    for (size_t p = 0u; p < st.mid_projs.size(); ++p) if (!InlineSingleProjLayer(cp, *st.mid_projs[p], st.mid_bmaps[p], b)) return false;
    if (!NormalizeBaseBoundRefs(cp, st.base_specs, st.base_bindings) || cp->IsVolatile() || cp->HasSubquery()) return false;
    CheckNonBinaryCollationOrThrow(*cp); out = std::move(cp); return true;
}

bool EvalStoreScanFilterToLazyMaskOrIds(ExecRuntimeState &state, const StoreScanProjFilterStack &st, StoreScanFilterState &out) {
    out = StoreScanFilterState(); out.surviving = out.eff_rows = st.src.total_rows;
    if (!st.src.total_rows) { out.empty_result = true; return true; }
    DeviceColumn pcol; DeviceBuffer dbm;
    const bool hf = (st.scan_node->table_filters && !st.scan_node->table_filters->filters.empty()) || !st.scan_node->expressions.empty() || (st.mid_filter && !st.mid_filter->expressions.empty());
    if (!EvalStoreScanFiltersToSelection(state, st.src, *st.scan_node, st.mid_filter, st.scan_out_specs, out.resident_refs, out.has_sel, out.d_surv_ids, out.surviving, &pcol, hf, true, false, &dbm, nullptr)) return false;
    out.eff_rows = out.surviving;
    if (out.has_sel) {
        if (!dbm.Empty()) { out.d_filter_bits = std::move(dbm); out.use_lazy_filter_mask = true; }
        else if (pcol.row_count == st.src.total_rows && pcol.dtype == TENZZA_DTYPE_BOOL && out.d_surv_ids.Empty()) {
            out.d_filter_bits = PackBoolColumnToBitmaskOnGpu(pcol, state.device_id); state.RecordKernelLaunch(1ULL); out.use_lazy_filter_mask = true;
        }
        if (out.use_lazy_filter_mask) {
            uint64_t pop = 0ULL;
            if (CountBitmaskSetBitsOnGpu(state, out.d_filter_bits, st.src.total_rows, pop)) { out.eff_rows = pop; if (!pop) out.empty_result = true; }
            else out.eff_rows = st.src.total_rows;
        } else if (!out.surviving) out.empty_result = true;
    }
    return true;
}

bool CompactStoreScanLazyMask(ExecRuntimeState &state, const StoreScanProjFilterStack &st, StoreScanFilterState &fs, const char *tag) {
    if (!fs.use_lazy_filter_mask) return true;
    fs.d_surv_ids.Allocate(std::max<uint64_t>(1ULL, fs.eff_rows) * sizeof(uint32_t), state.device_id);
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, fs.d_filter_bits.As<uint64_t>(), st.src.total_rows, fs.d_surv_ids.As<uint32_t>(), &fs.surviving, state.device_id), tag);
    state.RecordKernelLaunch(1ULL); fs.use_lazy_filter_mask = false; fs.eff_rows = fs.surviving; if (!fs.surviving) fs.empty_result = true;
    return true;
}

bool MaterializeStoreWorkBase(ExecRuntimeState &state, const StoreScanProjFilterStack &st, StoreScanFilterState &fs,
                              const std::vector<StoreColSpec> &cs, const vector<ColumnBinding> &cb, bool comp, const char *ctag, DeviceTable &base) {
    if (comp && fs.use_lazy_filter_mask) { CompactStoreScanLazyMask(state, st, fs, ctag); if (fs.empty_result) return true; }
    const bool ur = fs.has_sel && !fs.use_lazy_filter_mask; std::vector<DeviceColumn> cols;
    if (!cs.empty() && !MaterializeSelectedStoreColsOnGpu(state, st.src, cs, ur ? fs.d_surv_ids.As<int32_t>() : nullptr, ur ? fs.surviving : st.src.total_rows, fs.resident_refs, cols, ur ? &fs.d_surv_ids : nullptr)) return false;
    base = DeviceTable(); base.row_count = ur ? fs.surviving : st.src.total_rows; base.device_id = state.device_id; base.bindings = cb; base.columns = std::move(cols);
    if (fs.use_lazy_filter_mask) { base.has_filter_bitmask = true; base.filter_bitmask = fs.d_filter_bits.Share(); base.has_filter_surviving_count = (fs.eff_rows <= st.src.total_rows); base.filter_surviving_count = fs.eff_rows; }
    return true;
}

bool LateMaterializeStoreRowsAndReplayProjs(ExecRuntimeState &state, const StoreScanProjFilterStack &st, StoreScanFilterState &fs,
                                            const int32_t *rp, const DeviceBuffer *rb, uint64_t ocnt, const vector<LogicalType> &ot,
                                            const vector<ColumnBinding> &ob, const char *tag, DeviceTable &out_table) {
    if (st.mid_projs.empty() && MaterializeTinyTzdbRowsToHostTable(state, st.src, st.base_specs, ot, ob, rp, ocnt, tag, out_table)) return true;
    std::vector<DeviceColumn> bc; if (!MaterializeSelectedStoreColsOnGpu(state, st.src, st.base_specs, rp, ocnt, fs.resident_refs, bc, rb)) return false;
    DeviceTable sg; sg.row_count = ocnt; sg.device_id = state.device_id; sg.bindings = st.base_bindings; sg.columns = std::move(bc);
    for (size_t p = st.mid_projs.size(); p > 0u; --p) sg = ExecuteWssProjWithInput(state, *st.mid_projs[p - 1u], std::move(sg));
    sg.bindings = ob; out_table = std::move(sg); return true;
}
#endif

void GpuMorselSinkBase::ConsumeMorsel(DeviceId device_id, TenzzaStream, uint32_t slot, GpuMorsel &&m) {
    last_stream_slot_ = slot; const int32_t dev = static_cast<int32_t>(device_id);
    DeviceTable t; t.device_id = dev; t.bindings = m.bindings.empty() ? node_.output_bindings : std::move(m.bindings); t.columns.reserve(m.columns.size());
    if ((m.has_filter_bitmask || m.has_row_ids) && m.surviving_rows == 0ULL) {
        t.row_count = 0ULL;
        for (size_t i = 0u; i < m.columns.size(); ++i) t.columns.push_back(AllocateDeviceColumn(m.columns[i].column.logical_type, m.columns[i].column.dtype, 0ULL, 0ULL, true, dev));
        morsels_.push_back(std::move(t)); return;
    }
    t.row_count = m.row_count; for (size_t i = 0u; i < m.columns.size(); ++i) t.columns.push_back(std::move(m.columns[i].column));
    if (m.has_filter_bitmask && !m.filter_bitmask.Empty()) {
        t.has_filter_bitmask = true; t.filter_bitmask = m.filter_bitmask.Buffer().Share();
        if (m.surviving_rows <= m.row_count) { t.has_filter_surviving_count = true; t.filter_surviving_count = m.surviving_rows; }
        if (m.has_row_ids && !m.row_ids.Empty()) t.filter_surviving_row_ids = m.row_ids.Buffer().Share();
    } else if (m.has_row_ids && !m.row_ids.Empty()) {
        DeviceTable c; c.row_count = m.surviving_rows; c.device_id = dev; c.bindings = std::move(t.bindings); c.columns.reserve(t.columns.size());
        for (size_t i = 0u; i < t.columns.size(); ++i) c.columns.push_back(GatherColumn(t.columns[i], m.row_ids.As<int32_t>(), m.surviving_rows, false, dev));
        morsels_.push_back(std::move(c)); return;
    }
    morsels_.push_back(std::move(t));
}
DeviceTable GpuMorselSinkBase::DrainMorselsToTable() {
    if (morsels_.empty()) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
    if (morsels_.size() == 1u) { DeviceTable t = std::move(morsels_[0]); morsels_.clear(); return t; }
    vector<LogicalType> ts; for (size_t c = 0u; c < morsels_[0].columns.size(); ++c) ts.push_back(morsels_[0].columns[c].logical_type);
    DeviceTable cat = ConcatDeviceTablesOnGpu(state_, morsels_, ts, morsels_[0].bindings); morsels_.clear(); return cat;
}
void GpuMorselSinkBase::PublishIfNeeded(DeviceId dev, DeviceTable &&out, PipelineBufferRegistry &reg) {
    if (!consumer_ref_count_) return;
    std::vector<StreamScopedDeviceBuf> eb; reg.Publish(buffer_id_, std::move(out), std::move(eb), consumer_ref_count_, dev, last_stream_slot_, 0ULL, stream_ctx_opt_);
}
static uint64_t MeasureTableApproxBytesWss(const DeviceTable &in) {
    uint64_t total = 0ULL;
    for (size_t c = 0u; c < in.columns.size(); ++c) {
        total = SaturatingAddU64(total, in.columns[c].data.SizeBytes());
        total = SaturatingAddU64(total, in.columns[c].offsets.SizeBytes());
        total = SaturatingAddU64(total, in.columns[c].lengths.SizeBytes());
    }
    return total;
}
static uint64_t ObserveEffectiveRowsWss(ExecRuntimeState &state, const DeviceTable &in) {
    if (!in.has_filter_bitmask) return in.row_count;
    if (in.has_filter_surviving_count && in.filter_surviving_count <= in.row_count) return in.filter_surviving_count;
    uint64_t cnt = 0ULL;
    if (in.row_count >= 65536ULL && !in.filter_bitmask.Empty() && CountBitmaskSetBitsOnGpu(state, in.filter_bitmask, in.row_count, cnt)) return std::min<uint64_t>(cnt, in.row_count);
    return in.row_count;
}
static AqeBreakerObservation MakeMeasuredBreakerObsWss(const ExecNode &node, const PhysicalNodePlan &plan, uint64_t rows, uint64_t bytes, uint64_t hr) {
    AqeBreakerObservation obs; obs.base.actual_rows = rows; obs.base.actual_bytes = bytes;
    obs.base.live_vram_headroom_bytes = hr; obs.live_free_vram_bytes = hr;
    obs.is_measured_actual = true; obs.current_morsel_rows = plan.initial_morsel_rows; obs.current_agg_strategy = plan.agg_strategy;
    if (node.est_stats.populated) { obs.table_hash = node.est_stats.source_table_hash; obs.committed_epoch = node.est_stats.source_committed_epoch; obs.stage_fingerprint = node.est_stats.stage_fingerprint; }
    return obs;
}
AqeBreakerObservation GpuMorselSinkBase::ObserveRuntime(const DeviceTable &in, uint64_t hr) const {
    return MakeMeasuredBreakerObsWss(node_, phys_plan_, ObserveEffectiveRowsWss(state_, in), MeasureTableApproxBytesWss(in), hr);
}
AqeBreakerObservation GpuMorselSinkBase::ObserveRuntimePair(const DeviceTable &l, const DeviceTable &r, uint64_t hr) const {
    return MakeMeasuredBreakerObsWss(node_, phys_plan_, SaturatingAddU64(l.row_count, r.row_count),
                                     SaturatingAddU64(MeasureTableApproxBytesWss(l), MeasureTableApproxBytesWss(r)), hr);
}
bool GpuMorselSinkBase::EvalAqeBreaker(const AqeBreakerObservation &obs, AqeRuntimeDriver *aqe_opt) {
    aqe_breaker_triggered_ = false;
    AqeRuntimeDriver *drv = aqe_opt ? aqe_opt : aqe_driver_opt_;
    if (!drv) return false;
    PipelineBreaker brk; brk.kind = AqeBreakerKind(); brk.producer_stage_id = phys_plan_.pipeline_stage_id;
    AqeReplanOutcome out;
    if (drv->EvaluateBreakerReplan(brk, phys_plan_.aqe_fallback, obs, out)) {
        const bool applied = ApplyAqeReplan(out);
        aqe_breaker_triggered_ = applied || !out.triggers.empty();
        return applied;
    }
    return false;
}

} // namespace window_sort_setop_detail

namespace {

bool PackShortStringKey128OnGpu(ExecRuntimeState &state, const PhysicalNodePlan &plan, const DeviceColumn &sc, DeviceColumn &hi_out, DeviceColumn &lo_out) {
    if (IsWssTier1Base(state, &plan) || sc.dtype != TENZZA_DTYPE_VARCHAR || !sc.row_count || sc.IsIndexedStoreRef() || sc.IsTransientDict()) return false;
    const auto pack_fn = GetStringPackShortKey128Fn(); if (!pack_fn) return false;
    CheckNonBinaryCollationInTypeOrThrow(sc.logical_type);
    if (!sc.IsStoreRef() && sc.byte_count > SaturatingMulU64(sc.row_count, 15ULL)) return false;
    DeviceColumn hi = AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64, sc.row_count, 0ULL, false, state.device_id);
    DeviceColumn lo = AllocateDeviceColumn(LogicalType::UBIGINT, TENZZA_DTYPE_U64, sc.row_count, 0ULL, false, state.device_id);
    const TenzzaColumnView sv = sc.MakeView(); uint8_t all_s = 0u;
    if (pack_fn(&sv, nullptr, hi.data.As<uint64_t>(), lo.data.As<uint64_t>(), &all_s, state.device_id) != TENZZA_OK || !all_s) return false;
    hi.has_nulls = lo.has_nulls = false; state.RecordVariant("str.short_key128", "string_short_key128"); state.RecordKernelLaunch(1ULL);
    hi_out = std::move(hi); lo_out = std::move(lo); return true;
}
const ExecNode *PeelUnaryProjFilter(const ExecNode *n) {
    for (size_t d = 0u; n && (n->kind == ExecNodeKind::PROJECTION || n->kind == ExecNodeKind::FILTER) && d < 6u; ++d)
        n = (n->children.size() == 1u) ? n->children[0].get() : nullptr;
    return n;
}
SortTopNDispatchKind ResolveSortDispatch(const ExecRuntimeState &s, const ExecNode &n, const PhysicalNodePlan &p) {
    if (s.forced_variant == "sort.v2_multi_key_gpu") return SortTopNDispatchKind::StandardSort;
    if (s.forced_variant == "sort.tiny_alu_topn") return SortTopNDispatchKind::FusedExprSortTopN;
    if (s.forced_variant == "sort.v2_topn_gpu" || s.forced_variant == "sort.radix_topn")
        return (n.kind == ExecNodeKind::TOP_N) ? SortTopNDispatchKind::RadixTopK : SortTopNDispatchKind::StandardSort;
    if (n.kind == ExecNodeKind::ORDER_BY) return SortTopNDispatchKind::StandardSort;
    if (p.cost_selected) return (IsWssTier1Base(s, &p) && p.sort_dispatch == SortTopNDispatchKind::FusedExprSortTopN) ? SortTopNDispatchKind::RadixTopK : p.sort_dispatch;
    return (n.kind == ExecNodeKind::TOP_N) ? SortTopNDispatchKind::RadixTopK : SortTopNDispatchKind::StandardSort;
}
DistinctDispatchKind ResolveDistinctDispatch(const ExecNode &n, const PhysicalNodePlan &p) {
    return p.cost_selected ? p.distinct_dispatch : (!n.orders.empty() ? DistinctDispatchKind::OrderedDistinctOn : DistinctDispatchKind::StandardDistinct);
}
WindowDispatchKind ResolveWindowDispatch(const ExecRuntimeState &s, const ExecNode &n, const PhysicalNodePlan &p) {
    if (n.kind == ExecNodeKind::FILTER) return WindowDispatchKind::QualifyTopK;
    if (!p.cost_selected) return WindowDispatchKind::StandardWindow;
    if (IsWssTier1Base(s, &p) && (p.window_dispatch == WindowDispatchKind::HashFastWindow || p.window_dispatch == WindowDispatchKind::QualifyTopK))
        return WindowDispatchKind::StandardWindow;
    return p.window_dispatch;
}
SetOpDispatchKind ResolveSetOpDispatch(const ExecRuntimeState &s, const PhysicalNodePlan &p, TenzzaSetOpKind k) {
    if (k == TENZZA_SETOP_UNION_ALL) return SetOpDispatchKind::UnionAllIndexedPreserve;
    const bool t1 = IsWssTier1Base(s, &p);
    if (!p.cost_selected) return t1 ? SetOpDispatchKind::StandardSetOp : SetOpDispatchKind::ZeroUnpackVNativeSetOp;
    if (p.setop_dispatch == SetOpDispatchKind::UnionAllIndexedPreserve || (t1 && p.setop_dispatch == SetOpDispatchKind::ZeroUnpackVNativeSetOp))
        return SetOpDispatchKind::StandardSetOp;
    return p.setop_dispatch;
}
bool ShouldUseTopKModeAqe(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan,
                          uint64_t eff, uint64_t lim, uint64_t off) {
    if (node.kind != ExecNodeKind::TOP_N || state.forced_variant == "sort.v2_multi_key_gpu") return false;
    if (state.forced_variant == "sort.v2_topn_gpu") return true;
    const uint64_t tk = SaturatingAddU64(off, lim);
    if (IsWssTier1Base(state, &plan)) return tk <= 65536ULL;
    if (eff <= 4096ULL) return false;
    return tk > 0ULL && tk < eff && tk <= std::min<uint64_t>(65536ULL, eff / 4ULL);
}

int32_t SelectDistinctVariantMeasured(ExecRuntimeState &state, const PhysicalNodePlan &plan, const DeviceTable &ktbl, uint64_t eff, bool force_part) {
    int32_t fh = TENZZA_AGG_VARIANT_AUTO;
    if (!state.forced_variant.empty()) return ParseForcedAggVariant(state.forced_variant, fh) ? fh : TENZZA_AGG_VARIANT_AUTO;
    const bool t1 = IsWssTier1Base(state, &plan); bool any_vc = false; uint64_t bpr = 24ULL;
    for (size_t c = 0u; c < ktbl.columns.size(); ++c) {
        const DeviceColumn &col = ktbl.columns[c];
        if (col.dtype == TENZZA_DTYPE_VARCHAR) { any_vc = true; bpr += ((col.IsFlat() && col.row_count && col.byte_count) ? std::max<uint64_t>(16ULL, col.byte_count / col.row_count) : 64ULL) + 16ULL; }
        else bpr += (col.dtype == TENZZA_DTYPE_I128) ? 16ULL : 8ULL;
    }
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const AqeAggModeDecision agg_dec = AqeRuntimeDriver::SelectAqeAggMode(eff, bpr, live_hr, false, 0ULL, plan.pipeline_stage_id, nullptr);
    const auto hw = QueryGpuHardwareCostProfile(state.device_id);
    const uint64_t hw_b = ((hw.total_vram_bytes > 0ULL) ? hw.total_vram_bytes : (4ULL << 30)) / 4ULL;
    const bool hr_known = (live_hr != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    const uint64_t budget = hr_known ? ((live_hr == 0ULL) ? 0ULL : std::min<uint64_t>(hw_b, live_hr / 2ULL)) : std::max<uint64_t>(256ULL << 20, hw_b);
    const uint64_t est = SaturatingMulU64(SaturatingMulU64(eff, bpr), 2ULL);
    if (!force_part && !agg_dec.use_radix_partition && !any_vc && eff <= 16000000ULL && est <= budget) return TENZZA_AGG_VARIANT_AUTO;
    if (force_part || agg_dec.use_radix_partition || (hr_known && live_hr == 0ULL) || est > budget || (any_vc && eff > 16000000ULL))
        return (!t1 && !any_vc && ktbl.columns.size() <= 4u) ? TENZZA_AGG_VARIANT_L2_RADIX : TENZZA_AGG_VARIANT_A5_RADIX_PARTITIONED;
    return TENZZA_AGG_VARIANT_AUTO;
}
inline void EmitDistinctVariantAqeTrigger(ExecRuntimeState &state, const PhysicalNodePlan &plan, int32_t h, uint64_t eff, bool emit_aqe) {
    if (emit_aqe && h != TENZZA_AGG_VARIANT_AUTO && state.forced_variant.empty())
        EmitWssAqeTrigger(state.profiler, plan.pipeline_stage_id, "LiveVramHeadroom", "StandardDistinct",
                          (h == TENZZA_AGG_VARIANT_L2_RADIX) ? "L2RadixDistinct" : "A5RadixPartitionedDistinct", eff, "AqeReason::LiveVramHeadroom (distinct_radix_partition)");
}
void RunDistinctAggWithAqeFallback(ExecRuntimeState &state, const PhysicalNodePlan &plan, DeviceTable &ktbl, const std::vector<TenzzaAggKeySpec> &ks,
                                   const std::vector<TenzzaAggSpec> &as, const std::vector<LogicalType> &at, const std::vector<TenzzaDType> &ad,
                                   const std::vector<uint64_t> &av, uint64_t eff, int32_t h, bool emit_aqe, DeviceBuffer &dr, std::vector<DeviceColumn> &ok,
                                   std::vector<DeviceColumn> &oa, TenzzaAggResultDesc &rd) {
    bool unsup = false;
    RunGroupedAggWithRetry(state, ktbl, ks, as, at, ad, av, h, false, nullptr, dr, ok, oa, rd, nullptr, nullptr, nullptr,
                           (h != TENZZA_AGG_VARIANT_AUTO && state.forced_variant.empty()) ? &unsup : nullptr);
    if (unsup) RunGroupedAggWithRetry(state, ktbl, ks, as, at, ad, av, TENZZA_AGG_VARIANT_AUTO, false, nullptr, dr, ok, oa, rd);
    else EmitDistinctVariantAqeTrigger(state, plan, h, eff, emit_aqe);
}

template <typename T> inline int CmpScalarHost(const Vector &v, idx_t a, idx_t b) { const T *d = FlatVector::GetData<T>(v); return (d[a] == d[b]) ? 0 : (d[a] < d[b] ? -1 : 1); }
template <typename F> inline int CmpFloatHost(const Vector &v, idx_t a, idx_t b) {
    const F fa = FlatVector::GetData<F>(v)[a], fb = FlatVector::GetData<F>(v)[b]; const bool an = std::isnan(fa), bn = std::isnan(fb);
    return (an || bn) ? ((an && bn) ? 0 : (an ? 1 : -1)) : ((fa < fb) ? -1 : ((fa > fb) ? 1 : 0));
}
template <typename H> inline int CmpHugeHost(const Vector &v, idx_t a, idx_t b) {
    const H *d = FlatVector::GetData<H>(v);
    return (d[a].upper != d[b].upper) ? (d[a].upper < d[b].upper ? -1 : 1) : ((d[a].lower == d[b].lower) ? 0 : (d[a].lower < d[b].lower ? -1 : 1));
}
int CompareHostFlatVectorElem(const Vector &v, idx_t a, idx_t b, bool &sup) {
    switch (v.GetType().InternalType()) {
    case PhysicalType::BOOL: return CmpScalarHost<bool>(v, a, b);
    case PhysicalType::INT8: return CmpScalarHost<int8_t>(v, a, b);
    case PhysicalType::INT16: return CmpScalarHost<int16_t>(v, a, b);
    case PhysicalType::INT32: return CmpScalarHost<int32_t>(v, a, b);
    case PhysicalType::INT64: return CmpScalarHost<int64_t>(v, a, b);
    case PhysicalType::INT128: return CmpHugeHost<hugeint_t>(v, a, b);
    case PhysicalType::UINT8: return CmpScalarHost<uint8_t>(v, a, b);
    case PhysicalType::UINT16: return CmpScalarHost<uint16_t>(v, a, b);
    case PhysicalType::UINT32: return CmpScalarHost<uint32_t>(v, a, b);
    case PhysicalType::UINT64: return CmpScalarHost<uint64_t>(v, a, b);
    case PhysicalType::UINT128: return CmpHugeHost<uhugeint_t>(v, a, b);
    case PhysicalType::FLOAT: return CmpFloatHost<float>(v, a, b);
    case PhysicalType::DOUBLE: return CmpFloatHost<double>(v, a, b);
    case PhysicalType::VARCHAR: {
        const string_t *d = FlatVector::GetData<string_t>(v); const idx_t la = d[a].GetSize(), lb = d[b].GetSize(), lm = std::min(la, lb);
        const int cmp = lm ? std::memcmp(d[a].GetData(), d[b].GetData(), static_cast<size_t>(lm)) : 0;
        return cmp ? (cmp < 0 ? -1 : 1) : ((la == lb) ? 0 : (la < lb ? -1 : 1));
    }
    default: sup = false; return 0;
    }
}

bool ExecuteTinyHostSortOrTopN(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &input, DeviceTable &out_table) {
    if (!IsHostBackedTable(input) || state.forced_variant == "sort.v2_multi_key_gpu" || state.forced_variant == "sort.v2_topn_gpu" || state.forced_variant == "sort.tiny_alu_topn") return false;
    shared_ptr<ColumnDataCollection> ic = GetHostBackedCollection(state, input);
    if (!ic || ic->ColumnCount() != input.bindings.size()) return false;
    const bool is_topn = (node.kind == ExecNodeKind::TOP_N); const uint64_t nrows = input.row_count;
    const uint64_t off = (is_topn && node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t lim = (is_topn && node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : nrows;
    if (!nrows || (is_topn && (off >= nrows || !lim))) { out_table = MakeHostBackedTable(state, make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, node.output_types), node.output_bindings); return true; }
    if (nrows > static_cast<uint64_t>(STANDARD_VECTOR_SIZE) || ic->ChunkCount() != 1u) return false;
    const auto &in_t = ic->Types(); vector<LogicalType> pt;
    if (node.projection_map.empty()) pt = in_t;
    else for (size_t i = 0u; i < node.projection_map.size(); ++i) { if (node.projection_map[i] >= in_t.size()) return false; pt.push_back(in_t[node.projection_map[i]]); }
    if (pt != node.output_types) return false;
    ColumnDataScanState ss; ic->InitializeScan(ss); DataChunk flat_in; ic->InitializeScanChunk(flat_in);
    if (!ic->Scan(ss, flat_in) || static_cast<uint64_t>(flat_in.size()) != nrows) return false;
    flat_in.Flatten();
    std::vector<uint32_t> oidx(static_cast<size_t>(nrows)); for (uint64_t i = 0ULL; i < nrows; ++i) oidx[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
    if (!node.orders.empty()) {
        std::unordered_map<idx_t, idx_t> c2s; std::vector<idx_t> used; vector<unique_ptr<Expression>> rew; vector<LogicalType> kt, ut;
        for (size_t i = 0u; i < node.orders.size(); ++i) {
            if (!node.orders[i].expression) return false;
            CheckNonBinaryCollationOrThrow(*node.orders[i].expression);
            const PhysicalType phy = node.orders[i].expression->return_type.InternalType();
            if (phy == PhysicalType::STRUCT || phy == PhysicalType::LIST || phy == PhysicalType::ARRAY || phy == PhysicalType::INTERVAL || phy == PhysicalType::INVALID || phy == PhysicalType::BIT) return false;
            unique_ptr<Expression> cp = node.orders[i].expression->Copy(); if (!RewriteExprForHostBatchSchema(cp, input.bindings, in_t, c2s, used)) return false;
            kt.push_back(node.orders[i].expression->return_type); rew.push_back(std::move(cp));
        }
        for (size_t i = 0u; i < used.size(); ++i) ut.push_back(in_t[used[i]]);
        DataChunk kin, kc; if (!ut.empty()) { kin.InitializeEmpty(ut); for (size_t i = 0u; i < used.size(); ++i) kin.data[i].Reference(flat_in.data[used[i]]); }
        kin.SetCardinality(static_cast<idx_t>(nrows)); ExpressionExecutor ex(state.exec_ctx.client);
        for (size_t i = 0u; i < rew.size(); ++i) ex.AddExpression(*rew[i]);
        kc.Initialize(Allocator::Get(state.exec_ctx.client), kt); ex.Execute(kin, kc); kc.Flatten();
        bool sup = true;
        std::stable_sort(oidx.begin(), oidx.end(), [&](uint32_t a, uint32_t b) -> bool {
            for (size_t k = 0u; k < node.orders.size(); ++k) {
                const Vector &kv = kc.data[k]; const auto &vm = FlatVector::Validity(kv);
                const bool an = !vm.RowIsValid(static_cast<idx_t>(a)), bn = !vm.RowIsValid(static_cast<idx_t>(b));
                if (an || bn) { if (an && bn) continue; return (node.orders[k].null_order == OrderByNullType::NULLS_FIRST) ? an : bn; }
                const int c = CompareHostFlatVectorElem(kv, static_cast<idx_t>(a), static_cast<idx_t>(b), sup);
                if (c) return (node.orders[k].type == OrderType::DESCENDING) ? (c > 0) : (c < 0);
            }
            return false;
        });
        if (!sup) return false;
    }
    const uint64_t on = is_topn ? std::min<uint64_t>(lim, nrows - off) : nrows; SelectionVector sel(static_cast<idx_t>(on));
    for (uint64_t i = 0ULL; i < on; ++i) sel.set_index(static_cast<idx_t>(i), static_cast<sel_t>(oidx[static_cast<size_t>(off + i)]));
    DataChunk oc; oc.InitializeEmpty(pt); for (size_t i = 0u; i < pt.size(); ++i) oc.data[i].Reference(flat_in.data[node.projection_map.empty() ? i : node.projection_map[i]]);
    oc.SetCardinality(static_cast<idx_t>(nrows)); oc.Slice(sel, static_cast<idx_t>(on)); oc.Flatten();
    auto coll = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, pt); coll->Append(oc); state.stats.host_sort_rows += nrows;
    out_table = MakeHostBackedTable(state, coll, node.output_bindings); return true;
}

bool ExecuteTinyAluTopNOnTable(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan,
                               const DeviceTable &input, DeviceTable &out_table) {
    if (IsWssTier1Base(state, &plan) || node.kind != ExecNodeKind::TOP_N || !node.has_limit || node.limit_val <= 0LL ||
        node.orders.empty() || node.orders.size() > TENZZA_SORT_MAX_KEYS || !input.row_count ||
        (!state.forced_variant.empty() && state.forced_variant != "sort.tiny_alu_topn") || !GetNativeAnalyticalApi().HasSortTinyAluTopN()) return false;
    const uint64_t off = (node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL, lim = static_cast<uint64_t>(node.limit_val);
    if (off >= input.row_count) { state.RecordVariant("sort.tiny_alu_topn", "sort_tiny_alu_topn"); out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }

    std::vector<idx_t> cslots; std::unordered_map<idx_t, uint32_t> s2c;
    auto add_col = [&](idx_t sc, uint32_t &oi) -> bool {
        if (sc >= input.columns.size()) return false;
        const DeviceColumn &col = input.columns[sc];
        if (col.IsNativeNested() || col.IsTransientDict() || col.IsIndexedStoreRef() || col.dtype > TENZZA_DTYPE_BOOL) return false;
        auto it = s2c.find(sc); if (it != s2c.end()) { oi = it->second; return true; }
        oi = static_cast<uint32_t>(cslots.size()); s2c[sc] = oi; cslots.push_back(sc); return true;
    };
    const size_t nkeys = node.orders.size();
    std::vector<TenzzaSortKeySpec> ksp(nkeys); std::vector<LoweredExprProgram> progs(nkeys); std::vector<uint8_t> is_ek(nkeys, 0u); bool any_ek = false;
    for (size_t k = 0u; k < nkeys; ++k) {
        const auto &ord = node.orders[k]; if (!ord.expression || ExprContainsErrorFunction(*ord.expression)) return false;
        CheckNonBinaryCollationOrThrow(*ord.expression);
        ksp[k] = TenzzaSortKeySpec{}; ksp[k].order_flags = gpu_micro::EncodeOrderFlags(ord.type, ord.null_order);
        const Expression &oe = *ord.expression;
        if (ast_analysis::IsBareColOrBoundRef(oe)) {
            idx_t fc = (oe.GetExpressionClass() == ExpressionClass::BOUND_REF) ? oe.Cast<BoundReferenceExpression>().index : 0;
            if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF && !input.FindColumnByBinding(oe.Cast<BoundColumnRefExpression>().binding, fc)) return false;
            if (!add_col(fc, ksp[k].col_idx)) return false;
        } else {
            ExprLoweringOptions lo; lo.site = ExprLoweringSite::PROJECTION; LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(oe, lo);
            if (!lp.ok || lp.uses_int128 || lp.produces_varchar || !lp.string_ops.empty() || lp.program.collation_is_non_binary ||
                !lp.program.num_instructions || lp.program.num_instructions > 48u || lp.program.max_live_regs > 8u ||
                lp.program.output_reg >= 8u || lp.program.output_dtype > TENZZA_DTYPE_BOOL || lp.inputs.size() > 8u) return false;
            std::vector<uint8_t> rm(lp.inputs.size(), 0u);
            for (size_t i = 0u; i < lp.inputs.size(); ++i) {
                idx_t sc = lp.inputs[i].is_bound_ref ? lp.inputs[i].ref_index : 0; uint32_t ci = 0u;
                if ((!lp.inputs[i].is_bound_ref && !input.FindColumnByBinding(lp.inputs[i].binding, sc)) || !add_col(sc, ci)) return false;
                rm[i] = static_cast<uint8_t>(ci);
            }
            for (uint16_t pc = 0u; pc < lp.program.num_instructions; ++pc) {
                TenzzaExprInstr &ins = lp.program.instructions[pc]; if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) return false;
                if (ins.opcode == TENZZA_EOP_COLUMN) { if (ins.src0_reg >= rm.size()) return false; ins.src0_reg = rm[ins.src0_reg]; }
            }
            progs[k] = std::move(lp); is_ek[k] = 1u; any_ek = true;
        }
    }
    if (cslots.empty() || cslots.size() > 16u) return false;
    std::vector<TenzzaColumnView> cv; cv.reserve(cslots.size()); for (size_t i = 0u; i < cslots.size(); ++i) cv.push_back(input.columns[cslots[i]].MakeView());
    std::vector<const TenzzaExprProgramDesc *> pp(nkeys, nullptr);
    for (size_t k = 0u; k < nkeys; ++k) if (is_ek[k]) { progs[k].program.num_inputs = static_cast<uint8_t>(cv.size()); pp[k] = &progs[k].program; }
    TenzzaTableDesc cd{}; cd.num_cols = static_cast<uint32_t>(cv.size()); cd.row_count = input.row_count; cd.cols = &cv[0];
    const uint64_t ocap = std::min<uint64_t>(lim, input.row_count - off);
    TenzzaSortPlanDesc pl{}; pl.num_keys = static_cast<uint32_t>(nkeys); pl.stable_tiebreak = 1u; pl.has_limit = 1u; pl.limit_k = ocap; pl.offset_m = off; pl.keys = &ksp[0];
    DeviceBuffer d_ids(std::max<uint64_t>(1ULL, ocap) * sizeof(uint32_t), state.device_id); uint64_t ocnt = 0ULL;
    const int32_t rc = TryDispatchSortTinyAluTopN(cd, pl, any_ek ? &pp[0] : nullptr, input.has_filter_bitmask ? input.filter_bitmask.As<uint64_t>() : nullptr, d_ids.As<uint32_t>(), &ocnt, state.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) return false;
    ThrowOnSortStatus(rc); state.RecordVariant("sort.tiny_alu_topn", "sort_tiny_alu_topn"); state.RecordKernelLaunch(1ULL);
    out_table = !ocnt ? MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id) : GatherProjectedTable(input, d_ids.As<int32_t>(), ocnt, node.projection_map, node.output_bindings, state.device_id);
    return true;
}

void EvalSortKeysIntoTable(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &in, DeviceTable &ktbl, std::vector<TenzzaSortKeySpec> &ksp) {
    ScopedWssActivePlanGuard kp_guard(state, nullptr);
    ktbl = DeviceTable(); ktbl.row_count = in.row_count; ktbl.device_id = state.device_id; ksp.clear();
    for (size_t i = 0u; i < node.orders.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*node.orders[i].expression);
        TenzzaSortKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size());
        ks.order_flags = gpu_micro::EncodeOrderFlags(node.orders[i].type, node.orders[i].null_order);
        ktbl.columns.push_back(EvaluateExprOnGpu(state, in, *node.orders[i].expression, ExprLoweringSite::PROJECTION)); ksp.push_back(ks);
    }
}

DeviceTable FinishSortGatherOutput(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &in, const DeviceBuffer &d_ids,
                                   uint64_t ocnt, bool is_topn, bool use_topn, uint64_t off, uint64_t lim) {
    state.RecordVariant(use_topn ? "sort.v2_topn_gpu" : "sort.v2_multi_key_gpu", use_topn ? "sort_v2_topn" : "sort_multi_key");
    state.RecordKernelLaunch(1ULL);
    const uint64_t goff = (is_topn && !use_topn) ? off : 0ULL;
    if (!ocnt || goff >= ocnt) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    const uint64_t gcnt = (is_topn && !use_topn) ? std::min<uint64_t>(lim, ocnt - goff) : ocnt;
    return !gcnt ? MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id) : GatherProjectedTable(in, d_ids.As<int32_t>() + goff, gcnt, node.projection_map, node.output_bindings, state.device_id);
}

bool ExecuteLimitOverAggregate(ExecRuntimeState &state, const ExecNode &ln, const PhysicalNodePlan &plan, DeviceTable &out_table) {
    if (IsWssTier1Base(state, &plan) || ln.kind != ExecNodeKind::LIMIT || !ln.has_limit || ln.limit_val < 0LL ||
        ln.children.size() != 1u || !ln.children[0] || (!state.forced_variant.empty() && state.forced_variant != "agg.a8_unordered_limit")) return false;
    std::vector<const ExecNode *> pc; const ExecNode *agg = ln.children[0].get();
    while (agg && agg->kind == ExecNodeKind::PROJECTION) { if (agg->children.size() != 1u || !agg->children[0]) return false; pc.push_back(agg); agg = agg->children[0].get(); }
    if (!agg || agg->kind != ExecNodeKind::AGGREGATE || agg->groups.empty() || agg->has_extended_aggs || agg->has_grouping_sets || agg->expressions.empty() || agg->expressions.size() > TENZZA_AGG_MAX_AGGS) return false;
    if (state.forced_variant.empty() && AggNodeHasDistinctExpr(*agg)) {
        const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
        if (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown && hr < plan::MemoryBoundedPolicy::kTightHeadroom7GiB) return false;
    }
    GroupedAggExecOptions a8{}; a8.has_limit = true; a8.limit_k = static_cast<uint64_t>(ln.limit_val);
    a8.offset_m = (ln.has_offset && ln.offset_val > 0LL) ? static_cast<uint64_t>(ln.offset_val) : 0ULL; a8.order_by_agg_idx = std::numeric_limits<uint32_t>::max();
    if (!a8.limit_k) { RecordEmptyGroupedAggVariant(state, &a8); out_table = MakeEmptyTableFromSchema(ln.output_types, ln.output_bindings, state.device_id); return true; }
    DeviceTable sg; { ScopedWssActivePlanGuard rp(state, nullptr); sg = ExecuteAggregateNodeImpl(state, *agg, &a8); }
    for (size_t p = pc.size(); p > 0u; --p) { ScopedWssActivePlanGuard pg(state, pc[p - 1u]->phys_plan.cost_selected ? &pc[p - 1u]->phys_plan : nullptr); sg = ApplyProjectionOnTable(state, *pc[p - 1u], sg); }
    out_table = std::move(sg); out_table.bindings = ln.output_bindings; return true;
}

bool ExecuteLimitOverOrderBy(ExecRuntimeState &state, const ExecNode &ln, const PhysicalNodePlan &plan,
                             const PipelineNodeExecCallback *ccb, DeviceTable &out_table) {
    if (ln.kind != ExecNodeKind::LIMIT || !ln.has_limit || ln.limit_val < 0LL || (ln.has_offset && ln.offset_val < 0LL) || ln.children.size() != 1u || !ln.children[0] ||
        (!state.forced_variant.empty() && state.forced_variant != "sort.v2_topn_gpu" && state.forced_variant != "sort.tiny_alu_topn")) return false;
    std::vector<const ExecNode *> pc; const ExecNode *cur = ln.children[0].get();
    while (cur && cur->kind == ExecNodeKind::PROJECTION && pc.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (size_t i = 0u; i < cur->expressions.size(); ++i) { if (!cur->expressions[i]) return false; CheckNonBinaryCollationOrThrow(*cur->expressions[i]); if (!ast_analysis::IsNonThrowingExpr(*cur->expressions[i])) return false; }
        pc.push_back(cur); cur = cur->children[0].get();
    }
    if (!cur || cur->kind != ExecNodeKind::ORDER_BY || cur->orders.empty() || cur->children.size() != 1u || !cur->children[0]) return false;
    ExecNode sy; sy.kind = ExecNodeKind::TOP_N; sy.original_type = LogicalOperatorType::LOGICAL_TOP_N; sy.output_bindings = cur->output_bindings; sy.output_types = cur->output_types;
    sy.projection_map = cur->projection_map; sy.children = cur->children; sy.has_limit = true; sy.limit_val = ln.limit_val;
    sy.has_offset = ln.has_offset; sy.offset_val = ln.has_offset ? ln.offset_val : 0LL; sy.phys_plan.execution_tier = EffectiveWssTier(state, &plan);
    for (size_t i = 0u; i < cur->orders.size(); ++i) { if (!cur->orders[i].expression) return false; ExecOrderSpec os; os.type = cur->orders[i].type; os.null_order = cur->orders[i].null_order; os.expression = cur->orders[i].expression->Copy(); sy.orders.push_back(std::move(os)); }
    DeviceTable sg = GpuSortTopNSink::ExecuteSortOrTopN(state, sy, ccb);
    for (size_t p = pc.size(); p > 0u; --p) {
        if (!sg.row_count) sg = MakeEmptyTableFromSchema(pc[p - 1u]->output_types, pc[p - 1u]->output_bindings, state.device_id);
        else { EnsureHostTableUploadedToGpu(state, sg); sg = ExecuteWssProjWithInput(state, *pc[p - 1u], std::move(sg)); }
    }
    sg.bindings = ln.output_bindings; out_table = std::move(sg); return true;
}

inline bool IsDistinctAggEligibleType(const LogicalType &t) { return t.id() != LogicalTypeId::INTERVAL && !t.IsNested(); }

bool ExecuteLocalDictTopNOverDistinct(ExecRuntimeState &state, const ExecNode &tn, const PhysicalNodePlan &plan, DeviceTable &out_table) {
#if defined(TENZZA_PACKED_VARCHAR_130) && !defined(_WIN32)
    if (IsWssTier1Base(state, &plan) || tn.kind != ExecNodeKind::TOP_N || !tn.has_limit || tn.limit_val < 0LL ||
        (tn.has_offset && tn.offset_val < 0LL) || tn.orders.size() != 1u || !tn.orders[0].expression ||
        !state.forced_variant.empty() || tn.children.size() != 1u || !tn.children[0]) return false;
    const uint64_t lim = static_cast<uint64_t>(tn.limit_val), off = (tn.has_offset && tn.offset_val > 0LL) ? static_cast<uint64_t>(tn.offset_val) : 0ULL;
    if (!lim) { out_table = MakeEmptyTableFromSchema(tn.output_types, tn.output_bindings, state.device_id); return true; }
    if (SaturatingAddU64(lim, off) > 4096ULL) return false;
    const ExecNode *cur = tn.children[0].get();
    if (!cur || cur->output_types.size() != 1u || cur->output_types[0].id() != LogicalTypeId::VARCHAR ||
        !ast_analysis::HasBinaryVarcharCollation(cur->output_types[0]) || cur->children.size() != 1u || !cur->children[0]) return false;
    const bool is_dist = (cur->kind == ExecNodeKind::DISTINCT && cur->orders.empty());
    const bool is_zagg = (cur->kind == ExecNodeKind::AGGREGATE && cur->groups.size() == 1u && cur->expressions.empty() && !cur->has_grouping_sets && !cur->has_extended_aggs);
    size_t sl = 0u;
    if ((!is_dist && !is_zagg) || !ast_analysis::ResolveExprColSlotAst(*tn.orders[0].expression, cur->output_bindings, 1u, sl) ||
        sl != 0u || tn.orders[0].expression->return_type != cur->output_types[0]) return false;
    const ExecNode *leaf_ptr = cur->children[0].get();
    if (leaf_ptr && leaf_ptr->kind == ExecNodeKind::PROJECTION && leaf_ptr->expressions.size() == 1u && leaf_ptr->expressions[0] &&
        leaf_ptr->output_types.size() == 1u && leaf_ptr->output_types[0] == cur->output_types[0] && leaf_ptr->children.size() == 1u && leaf_ptr->children[0]) {
        const ExecNode &gch = *leaf_ptr->children[0]; size_t psl = 0u;
        if (gch.kind == ExecNodeKind::SEQ_SCAN && gch.output_types.size() == 1u && gch.output_types[0] == cur->output_types[0] &&
            ast_analysis::ResolveExprColSlotAst(*leaf_ptr->expressions[0], gch.output_bindings, 1u, psl) && psl == 0u) leaf_ptr = &gch;
    }
    if (!leaf_ptr || leaf_ptr->kind != ExecNodeKind::SEQ_SCAN || leaf_ptr->output_types.size() != 1u || leaf_ptr->output_types[0] != cur->output_types[0] ||
        !leaf_ptr->expressions.empty() || (leaf_ptr->table_filters && !leaf_ptr->table_filters->filters.empty())) return false;
    const vector<ColumnBinding> &cb = cur->children[0]->output_bindings;
    if (is_dist && !cur->expressions.empty() && (cur->expressions.size() != 1u || !cur->expressions[0] || !ast_analysis::ResolveExprColSlotAst(*cur->expressions[0], cb, 1u, sl) || sl != 0u)) return false;
    if (is_zagg && (!cur->groups[0] || !ast_analysis::ResolveExprColSlotAst(*cur->groups[0], cb, 1u, sl) || sl != 0u)) return false;

    typedef int32_t (*PrepFn)(uint64_t, uint64_t, uint32_t, const uint64_t *, uint64_t, uint64_t, TenzzaLocalDictWeightsPlan *, void **, int32_t);
    typedef int32_t (*MatFn)(void *, void *, uint32_t *, uint32_t *, uint64_t *, int64_t *, int32_t);
    typedef void (*DestFn)(void *);
    void *dlh = nullptr; const TenzzaColumnStoreAPI *sa = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (sa && sa->has_col) { Dl_info info{}; void *fa = nullptr; std::memcpy(&fa, &sa->has_col, sizeof(fa)); if (dladdr(fa, &info) && info.dli_fname) dlh = dlopen(info.dli_fname, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD); }
    if (!dlh && GetPrimitivesApi().library_loaded && !GetPrimitivesApi().library_path.empty()) dlh = dlopen(GetPrimitivesApi().library_path.c_str(), RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
    if (!dlh) return false;
    struct DlCloseGuard { void *h; ~DlCloseGuard() { if (h) dlclose(h); } } dl_guard{dlh};
    PrepFn ld_prep = nullptr; MatFn ld_mat = nullptr; DestFn ld_dest = nullptr;
    void *p0 = dlsym(dlh, "tenzza_storage_local_dict_weights_prepare"), *p1 = dlsym(dlh, "tenzza_storage_local_dict_weights_materialize"), *p2 = dlsym(dlh, "tenzza_storage_local_dict_weights_destroy");
    if (!p0 || !p1 || !p2) return false;
    std::memcpy(&ld_prep, &p0, sizeof(ld_prep)); std::memcpy(&ld_mat, &p1, sizeof(ld_mat)); std::memcpy(&ld_dest, &p2, sizeof(ld_dest));

    DeviceTable scan_tbl; { ScopedWssActivePlanGuard rp(state, nullptr); scan_tbl = ExecuteExecNode(state, *leaf_ptr); }
    if (IsHostBackedTable(scan_tbl) || scan_tbl.has_filter_bitmask || !scan_tbl.filter_surviving_row_ids.Empty() || scan_tbl.columns.size() != 1u) return false;
    const DeviceColumn &col = scan_tbl.columns[0];
    if (!col.IsDirectStoreRef() || col.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF || col.row_count < 100000ULL || col.row_count != col.ref_table_rows || col.device_id != state.device_id) return false;
    TenzzaLocalDictWeightsPlan ldp{}; void *raw_h = nullptr;
    if (ld_prep(col.ref_table_hash, col.ref_table_rows, col.ref_col_idx, nullptr, col.row_count, std::min<uint64_t>(col.row_count, 262144ULL), &ldp, &raw_h, state.device_id) != 0) { if (raw_h) ld_dest(raw_h); return false; }
    struct HandleGuardLocal { void *h; DestFn fn; ~HandleGuardLocal() { if (h && fn) fn(h); } } hg{raw_h, ld_dest};
    if (!ldp.out_rows) { out_table = MakeEmptyTableFromSchema(tn.output_types, tn.output_bindings, state.device_id); return true; }
    if (ldp._pad[0] != 0u || ldp.out_rows > 262144ULL || ldp.out_bytes > (32ULL << 20)) return false;

    const LogicalType &vt = tn.output_types[0]; const bool hn = (ldp.out_has_nulls != 0u);
    DeviceColumn dstr = AllocateDeviceColumn(vt, TENZZA_DTYPE_VARCHAR, ldp.out_rows, ldp.out_bytes, hn, state.device_id); dstr.has_nulls = hn;
    DeviceColumn dw = AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, ldp.out_rows, 0ULL, false, state.device_id);
    if (ld_mat(hg.h, dstr.data.Data(), dstr.offsets.As<uint32_t>(), dstr.lengths.As<uint32_t>(), hn ? dstr.valid_bits.As<uint64_t>() : nullptr, dw.data.As<int64_t>(), state.device_id) != 0) return false;
    dw = DeviceColumn(); if (hg.h) { ld_dest(hg.h); hg.h = nullptr; }

    ExecNode ctn; ctn.kind = ExecNodeKind::TOP_N; ctn.has_limit = true; ctn.limit_val = static_cast<int64_t>(lim + off);
    ctn.output_types.push_back(vt); ctn.output_bindings = cur->output_bindings;
    { ExecOrderSpec os; os.type = tn.orders[0].type; os.null_order = tn.orders[0].null_order; os.expression = make_uniq<BoundReferenceExpression>(vt, 0u); ctn.orders.push_back(std::move(os)); }
    DeviceTable ct; ct.row_count = dstr.row_count; ct.device_id = state.device_id; ct.bindings = cur->output_bindings; ct.columns.push_back(std::move(dstr));
    DeviceTable raw_top = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, ctn, ShareTable(ct));
    DeviceTable comb = DedupKeyColsOnlyOnGpu(state, raw_top, ctn.output_types, cur->output_bindings);
    if (comb.row_count != raw_top.row_count) comb = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, ctn, DedupKeyColsOnlyOnGpu(state, ct, ctn.output_types, cur->output_bindings));
    if (!comb.row_count) { out_table = MakeEmptyTableFromSchema(tn.output_types, tn.output_bindings, state.device_id); return true; }
    out_table = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, tn, DedupKeyColsOnlyOnGpu(state, comb, cur->output_types, cur->output_bindings), &plan);
    return true;
#else
    (void)state; (void)tn; (void)plan; (void)out_table; return false;
#endif
}

bool ExecutePlainDistinctAsFusedAgg(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan, DeviceTable &out_table) {
    int32_t fa = TENZZA_AGG_VARIANT_AUTO;
    if (node.children.size() != 1u || !node.children[0] || (!state.forced_variant.empty() && !ParseForcedAggVariant(state.forced_variant, fa))) return false;
    const ExecNode &ch = *node.children[0]; const size_t nout = node.output_bindings.size();
    if (!nout || nout > TENZZA_AGG_MAX_KEYS || node.output_types.size() != nout || ch.output_bindings.size() != nout || ch.output_types.size() != nout) return false;
    for (size_t c = 0u; c < nout; ++c) { if (!IsDistinctAggEligibleType(node.output_types[c]) || node.output_types[c] != ch.output_types[c]) return false; CheckNonBinaryCollationInTypeOrThrow(node.output_types[c]); }
    if (!node.expressions.empty()) {
        if (node.expressions.size() != nout) return false;
        std::vector<uint8_t> cov(nout, 0u); size_t cc = 0u;
        for (size_t i = 0u; i < node.expressions.size(); ++i) {
            if (!node.expressions[i]) return false;
            const Expression &e = *node.expressions[i]; CheckNonBinaryCollationOrThrow(e); size_t sl = 0u;
            if (!ast_analysis::ResolveExprColSlotAst(e, ch.output_bindings, nout, sl) || cov[sl] || e.return_type != ch.output_types[sl]) return false;
            cov[sl] = 1u; ++cc;
        }
        if (cc != nout) return false;
    }
    const bool t1 = IsWssTier1Base(state, &plan);
    ExecNode agg; agg.kind = ExecNodeKind::AGGREGATE; agg.original_type = LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY;
    agg.children.push_back(node.children[0]); agg.output_bindings = node.output_bindings; agg.output_types = node.output_types;
    agg.est_stats = node.est_stats; agg.phys_plan.execution_tier = EffectiveWssTier(state, &plan);
    agg.opt_fusion_boundary = node.opt_fusion_boundary; agg.opt_dict_output_mask = node.opt_dict_output_mask;
    for (size_t c = 0u; c < nout; ++c) agg.groups.push_back(make_uniq<BoundColumnRefExpression>(ch.output_types[c], ch.output_bindings[c]));
    ScopedWssActivePlanGuard rp(state, nullptr); DeviceTable out;
    if (t1 || !ExecuteFusedExprAggregate(state, agg, nullptr, nullptr, out)) out = ExecuteAggregateNodeImpl(state, agg, nullptr);
    out.bindings = node.output_bindings; out_table = std::move(out); return true;
}

#ifdef TENZZA_PACKED_VARCHAR_130
bool ExecuteDistinctOnOverStoreScan(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan,
                                    bool force_part, DeviceTable &out_table) {
    int32_t fa = TENZZA_AGG_VARIANT_AUTO; StoreScanProjFilterStack stack;
    if (node.expressions.empty() || node.expressions.size() > TENZZA_AGG_MAX_KEYS ||
        node.children.size() != 1u || !node.children[0] || (!state.forced_variant.empty() && !ParseForcedAggVariant(state.forced_variant, fa)) ||
        !PeelStoreScanProjFilterStack(state, node.children[0].get(), true, stack)) return false;
    std::vector<const Expression *> te; for (size_t k = 0u; k < node.expressions.size(); ++k) te.push_back(node.expressions[k].get());
    if (!ValidateMidProjsStrict(stack, te)) return false;
    vector<unique_ptr<Expression>> ikeys; std::unordered_set<uint64_t> kb; std::unordered_set<idx_t> kr; bool bad = false, any_ek = false;
    for (size_t k = 0u; k < node.expressions.size(); ++k) {
        unique_ptr<Expression> cp;
        if (!InlineNormalizeStoreExpr(stack, *node.expressions[k], 256u, cp) || ExprContainsErrorFunction(*cp) || !IsDistinctAggEligibleType(cp->return_type) ||
            !ast_analysis::CollectExprRefsAst(*cp, kb, kr, bad) || bad || !kr.empty()) return false;
        if (cp->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) any_ek = true;
        else { auto bi = stack.base_bind_to_slot.find(PackBindingKey(cp->Cast<BoundColumnRefExpression>().binding)); if (bi == stack.base_bind_to_slot.end() || stack.base_specs[bi->second].logical_type != cp->return_type) any_ek = true; }
        ikeys.push_back(std::move(cp));
    }
    std::vector<StoreColSpec> ksp; vector<ColumnBinding> kbv;
    for (auto it = kb.begin(); it != kb.end(); ++it) { auto bi = stack.base_bind_to_slot.find(*it); if (bi == stack.base_bind_to_slot.end()) return false; ksp.push_back(stack.base_specs[bi->second]); kbv.push_back(stack.base_bindings[bi->second]); }
    if (ksp.size() >= stack.base_specs.size() && stack.mid_projs.empty()) return false;
    StoreScanFilterState fs; if (!EvalStoreScanFilterToLazyMaskOrIds(state, stack, fs)) return false;
    if (fs.empty_result) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceTable kbase; if (!MaterializeStoreWorkBase(state, stack, fs, ksp, kbv, false, "ExecuteDistinctOnOverStoreScan:compact_mask", kbase)) return false;

    std::vector<TenzzaAggSpec> as(1u); std::memset(&as[0], 0, sizeof(TenzzaAggSpec)); as[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> at(1u, LogicalType::BIGINT); std::vector<TenzzaDType> ad(1u, TENZZA_DTYPE_I64); std::vector<uint64_t> av(1u, 0ULL);
    const bool t1 = IsWssTier1Base(state, &plan);
    DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rdesc{}; bool ran_fused = false;
    if (!t1 && any_ek && GetNativeAnalyticalApi().HasGroupedAggFused() && kbase.columns.size() <= 255u) {
        const size_t nk = ikeys.size(); std::vector<TenzzaAggKeySpec> fks(nk); std::vector<LoweredExprProgram> kprogs(nk); std::vector<uint8_t> is_ek(nk, 0u);
        std::vector<LogicalType> fkt; std::vector<TenzzaDType> fkd; std::vector<std::vector<TenzzaColumnView>> pkv(nk); bool lok = true;
        for (size_t k = 0u; k < nk && lok; ++k) {
            fks[k] = TenzzaAggKeySpec{}; fkt.push_back(ikeys[k]->return_type); TenzzaDType kdt = TENZZA_DTYPE_I64;
            if (!TryMapLogicalTypeToBridgeDType(ikeys[k]->return_type, kdt)) { lok = false; break; } fkd.push_back(kdt); idx_t ds = 0;
            if (ikeys[k]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF && kbase.FindColumnByBinding(ikeys[k]->Cast<BoundColumnRefExpression>().binding, ds) &&
                ds < kbase.columns.size() && kbase.columns[ds].logical_type == ikeys[k]->return_type) { fks[k].col_idx = static_cast<uint32_t>(ds); continue; }
            ExprLoweringOptions lo; lo.site = ExprLoweringSite::GROUP_BY_KEY; LoweredExprProgram lp = ExprProgramLowerer::LowerExpression(*ikeys[k], lo);
            if (!lp.ok || lp.uses_int128 || lp.produces_varchar || !lp.string_ops.empty() || lp.program.collation_is_non_binary ||
                lp.program.output_dtype == TENZZA_DTYPE_I128 || lp.program.output_dtype == TENZZA_DTYPE_VARCHAR || !lp.program.num_instructions || lp.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) { lok = false; break; }
            for (size_t i = 0u; i < lp.inputs.size(); ++i) {
                idx_t cs = lp.inputs[i].is_bound_ref ? lp.inputs[i].ref_index : 0;
                if ((lp.inputs[i].is_bound_ref && cs >= kbase.columns.size()) || (!lp.inputs[i].is_bound_ref && !kbase.FindColumnByBinding(lp.inputs[i].binding, cs))) { lok = false; break; }
                DeviceColumn &ic = kbase.columns[cs]; if (ic.dtype == TENZZA_DTYPE_I128 || ic.dtype == TENZZA_DTYPE_VARCHAR || ic.IsNativeNested()) { lok = false; break; }
                if (ic.IsTransientDict() || ic.IsIndexedStoreRef()) EnsureFlatOnGpu(ic, state.device_id);
                pkv[k].push_back(ic.MakeView());
            }
            if (lok) { lp.program.num_inputs = static_cast<uint8_t>(pkv[k].size()); kprogs[k] = std::move(lp); is_ek[k] = 1u; fks[k].is_expr = 1u; }
        }
        if (lok) {
            std::vector<const TenzzaExprProgramDesc *> kp(nk, nullptr); std::vector<const TenzzaColumnView *> kv(nk, nullptr); std::vector<uint32_t> kc(nk, 0u);
            for (size_t k = 0u; k < nk; ++k) if (is_ek[k]) { kp[k] = &kprogs[k].program; kv[k] = pkv[k].empty() ? nullptr : &pkv[k][0]; kc[k] = static_cast<uint32_t>(pkv[k].size()); }
            TenzzaAggFusedExprInput fin{}; fin.key_progs_or_null = &kp[0]; fin.key_prog_cols_or_null = &kv[0]; fin.key_prog_num_cols_or_null = &kc[0]; bool unsup = false;
            const int32_t fv = SelectDistinctVariantMeasured(state, plan, kbase, fs.eff_rows, force_part);
            try { RunGroupedAggWithRetry(state, kbase, fks, as, at, ad, av, fv, false, nullptr, d_rep, ok, oa, rdesc, &fin, &fkt, &fkd, &unsup); if (!unsup) { ran_fused = true; EmitDistinctVariantAqeTrigger(state, plan, fv, fs.eff_rows, true); } }
            catch (const OutOfRangeException &) { if (!fs.use_lazy_filter_mask) throw; }
        }
    }
    if (!ran_fused) {
        DeviceTable ktbl; std::vector<TenzzaAggKeySpec> ksv;
        auto rcomp = [&](int pass) { return pass == 0 && fs.use_lazy_filter_mask && MaterializeStoreWorkBase(state, stack, fs, ksp, kbv, true, "ExecuteDistinctOnOverStoreScan:compact_mask", kbase); };
        for (int pass = 0; pass < 2; ++pass) {
            try {
                ktbl = DeviceTable(); ktbl.row_count = kbase.row_count; ktbl.device_id = state.device_id; ShareFilterBitmaskMeta(kbase, ktbl); ksv.clear();
                for (size_t k = 0u; k < ikeys.size(); ++k) { TenzzaAggKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size()); ktbl.columns.push_back(EvaluateExprOnGpu(state, kbase, *ikeys[k], ExprLoweringSite::GROUP_BY_KEY)); ksv.push_back(ks); }
                break;
            } catch (const OutOfRangeException &) { if (!rcomp(pass)) throw; if (fs.empty_result) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; } }
              catch (const ConversionException &) { if (!rcomp(pass)) throw; if (fs.empty_result) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; } }
        }
        RunDistinctAggWithAqeFallback(state, plan, ktbl, ksv, as, at, ad, av, fs.eff_rows, SelectDistinctVariantMeasured(state, plan, ktbl, fs.eff_rows, force_part), true, d_rep, ok, oa, rdesc);
    }
    const uint64_t og = rdesc.out_num_groups; if (!og) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceBuffer db; const int32_t *rp = d_rep.As<int32_t>(); const DeviceBuffer *rb = &d_rep;
    if (fs.has_sel && !fs.use_lazy_filter_mask) { MapLocalRowIdsThroughSelection(state, fs.d_surv_ids, fs.surviving, d_rep, og, db, "ExecuteDistinctOnOverStoreScan:map_rep_rids"); rp = db.As<int32_t>(); rb = &db; }
    return LateMaterializeStoreRowsAndReplayProjs(state, stack, fs, rp, rb, og, node.output_types, node.output_bindings, "ExecuteDistinctOnOverStoreScan:host_direct_d2h", out_table);
}
#endif

// Child-kind directed Top-N specialization dispatcher (replaces cascading blind Try* waterfall).
bool ExecuteTopNChildRoute(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan,
                           const PipelineNodeExecCallback *ccb, bool allow_fused_expr,
                           DeviceTable &out_table, DeviceTable &fb_child, bool &has_fb) {
    const bool t1 = IsWssTier1Base(state, &plan);
    const bool can_t2 = !t1 && state.forced_variant != "sort.tiny_alu_topn" && state.forced_variant != "str.short_key128";
    if (node.kind == ExecNodeKind::TOP_N && node.has_limit && node.limit_val >= 0LL && node.children.size() == 1u && node.children[0]) {
        const ExecNode *inner = PeelUnaryProjFilter(node.children[0].get());
        ScopedWssActivePlanGuard rp(state, nullptr);
        switch (inner ? inner->kind : ExecNodeKind::PROJECTION) {
        case ExecNodeKind::DISTINCT:
#ifdef TENZZA_PACKED_VARCHAR_130
            if (state.forced_variant.empty() && ExecuteTopNOrLimitOverOrderedDistinctOn(state, node, out_table)) return true;
#endif
            if (!t1 && state.forced_variant.empty() && ExecuteLocalDictTopNOverDistinct(state, node, plan, out_table)) return true;
            break;
        case ExecNodeKind::AGGREGATE:
            if (!t1 && state.forced_variant.empty() && ExecuteLocalDictTopNOverDistinct(state, node, plan, out_table)) return true;
            if (can_t2) { try { if (ExecuteTopNOverAggregate(state, node, out_table)) return true; } catch (const FlatVarcharOverflowException &) {} }
            if (ExecutePartitionedChunkedTopNOverAgg(state, node, out_table) || ExecutePartitionedTopNOverDistinctAgg(state, node, out_table)) return true;
            break;
        case ExecNodeKind::SEQ_SCAN:
#ifdef TENZZA_PACKED_VARCHAR_130
            if (can_t2) { try { if (ExecuteTopNOverStoreScan(state, node, out_table, nullptr)) return true; } catch (const FlatVarcharOverflowException &) {} }
#endif
            break;
        case ExecNodeKind::COMPARISON_JOIN: case ExecNodeKind::DELIM_JOIN: case ExecNodeKind::ASOF_JOIN:
            if (can_t2) { try { if (ExecuteTopNOverJoin(state, node, out_table)) return true; } catch (const FlatVarcharOverflowException &) {} }
            break;
        default: break;
        }
    }
    if (allow_fused_expr && !t1 && state.forced_variant != "sort.tiny_alu_topn") {
        ScopedWssActivePlanGuard rp(state, nullptr);
        try { if (ExecuteFusedExprSortTopN(state, node, out_table, &fb_child, &has_fb)) return true; } catch (const FlatVarcharOverflowException &) { has_fb = false; }
    }
    if (node.kind == ExecNodeKind::TOP_N && !has_fb && !node.children.empty() && node.children[0]) {
        std::vector<const ExecNode *> peeled; const ExecNode *bc = node.children[0].get();
        while (bc && bc->kind == ExecNodeKind::PROJECTION && peeled.size() < 4u && bc->children.size() == 1u && bc->children[0]) { peeled.push_back(bc); bc = bc->children[0].get(); }
        bool hvx = false;
        for (size_t p = 0u; !hvx && p < peeled.size(); ++p) for (size_t i = 0u; i < peeled[p]->expressions.size(); ++i) if (peeled[p]->expressions[i] && ExprHasComputedVarcharTransform(*peeled[p]->expressions[i], false)) { hvx = true; break; }
        for (size_t i = 0u; !hvx && i < node.orders.size(); ++i) if (node.orders[i].expression && ExprHasComputedVarcharTransform(*node.orders[i].expression, false)) hvx = true;
        if (hvx && bc) {
            DeviceTable btbl = ExecuteWssChildNode(state, *bc, ccb); EnsureHostTableUploadedToGpu(state, btbl);
            try {
                DeviceTable st = ShareTable(btbl); for (size_t p = peeled.size(); p > 0u; --p) st = ExecuteWssProjWithInput(state, *peeled[p - 1u], std::move(st));
                out_table = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, node, std::move(st), &plan); return true;
            } catch (const FlatVarcharOverflowException &) { ScopedWssActivePlanGuard rp(state, nullptr); if (ExecuteChunkedVarcharTopNOnBase(state, node, peeled, btbl, out_table)) return true; throw; }
        }
    }
    return false;
}

} // namespace

// --- 3-Facet GpuSortTopNSink ---
SortTopNOperatorDescriptor GpuSortTopNSink::Describe(const ExecNode &n) {
    SortTopNOperatorDescriptor d; d.dispatch = n.phys_plan.sort_dispatch; d.strategy = n.phys_plan.sort_strategy;
    d.aot_gate_class = n.phys_plan.aot_gate_class; d.data_feature_trust = n.phys_plan.data_feature_trust; return d;
}
bool GpuSortTopNSink::ApplyAqeReplan(const AqeReplanOutcome &o) {
    if (!o.decision.switch_to_partitioned) return false;
    aqe_decision_.use_partitioned = true; active_dispatch_ = SortTopNDispatchKind::StreamingChunkedTopK; return true;
}
AqePartitionModeDecision GpuSortTopNSink::SelectNextMode(const DeviceTable &in, uint64_t eff, uint64_t lim, uint64_t off, bool has_vc, uint64_t hr, AqeRuntimeDriver *aqe_opt) {
    aqe_decision_ = AqeRuntimeDriver::SelectAqeSortTopKMode(eff, SaturatingAddU64(off, lim), SaturatingMulU64(eff, has_vc ? 64ULL : 32ULL),
                                                            hr, node_.kind == ExecNodeKind::TOP_N && node_.has_limit, has_vc, phys_plan_.pipeline_stage_id, nullptr);
    EvalAqeBreaker(ObserveRuntime(in, hr), aqe_opt); return aqe_decision_;
}
DeviceTable GpuSortTopNSink::FinalizeToTable() { return ExecuteOnTable(DrainMorselsToTable()); }
void GpuSortTopNSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { PublishIfNeeded(dev, FinalizeToTable(), reg); }
DeviceTable GpuSortTopNSink::ExecuteOnTable(DeviceTable in) {
    ScopedWssActivePlanGuard plan_guard(state_, &phys_plan_);
    const bool t1 = IsWssTier1Base(state_, &phys_plan_);
    active_dispatch_ = ResolveSortDispatch(state_, node_, phys_plan_);
    if (IsHostBackedTable(in)) { DeviceTable hs; if (ExecuteTinyHostSortOrTopN(state_, node_, in, hs)) return hs; EnsureHostTableUploadedToGpu(state_, in); }
    ScopedStoreRefPinGuard sort_pin_guard(in, nullptr);
    const bool is_topn = (node_.kind == ExecNodeKind::TOP_N); const uint64_t eff = ObserveEffectiveRowsWss(state_, in);
    const uint64_t aoff = (is_topn && node_.has_offset && node_.offset_val > 0LL) ? static_cast<uint64_t>(node_.offset_val) : 0ULL;
    const uint64_t alim = (is_topn && node_.has_limit && node_.limit_val >= 0LL) ? static_cast<uint64_t>(node_.limit_val) : eff;
    const bool use_topn = ShouldUseTopKModeAqe(state_, node_, phys_plan_, eff, alim, aoff);
    const bool ptiny = !t1 && (active_dispatch_ == SortTopNDispatchKind::FusedExprSortTopN || phys_plan_.sort_strategy == SortStrategy::TinyAluFusedTopN || phys_plan_.aot_template == AotTemplateId::SortTinyAluTopN);
    if (!t1 && (ptiny || use_topn || state_.forced_variant == "sort.tiny_alu_topn")) { DeviceTable ts; if (ExecuteTinyAluTopNOnTable(state_, node_, phys_plan_, in, ts)) return ts; }
    if (!t1 && state_.forced_variant != "sort.v2_multi_key_gpu") { DeviceTable es; if (ExecuteFusedExprSortOnTable(state_, node_, in, es)) return es; }
    auto rec_emp = [&]() {
        if (!state_.forced_variant.empty()) {
            if (state_.forced_variant == "sort.v2_topn_gpu" && is_topn) state_.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
            else if (state_.forced_variant == "sort.v2_multi_key_gpu") state_.RecordVariant("sort.v2_multi_key_gpu", "sort_multi_key");
            return;
        }
        state_.RecordVariant(use_topn ? "sort.v2_topn_gpu" : "sort.v2_multi_key_gpu", use_topn ? "sort_v2_topn" : "sort_multi_key");
    };
    if (in.has_filter_bitmask && in.row_count > 0ULL && !node_.orders.empty() && node_.orders.size() <= TENZZA_SORT_MAX_KEYS) {
        const auto &fapi = GetSortV2FilteredApi(); bool any_err = false;
        for (size_t i = 0u; i < node_.orders.size(); ++i) if (node_.orders[i].expression && ExprContainsErrorFunction(*node_.orders[i].expression)) { any_err = true; break; }
        if (fapi.Available() && !any_err) {
            const uint64_t off = (is_topn && node_.has_offset && node_.offset_val > 0LL) ? static_cast<uint64_t>(node_.offset_val) : 0ULL;
            const uint64_t lim = (is_topn && node_.has_limit && node_.limit_val >= 0LL) ? static_cast<uint64_t>(node_.limit_val) : in.row_count;
            if (is_topn && (off >= in.row_count || !lim)) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
            DeviceTable ktbl; std::vector<TenzzaSortKeySpec> ksp; bool kok = true;
            try { EvalSortKeysIntoTable(state_, node_, in, ktbl, ksp); } catch (const OutOfRangeException &) { kok = false; } catch (const ConversionException &) { kok = false; }
            if (kok) {
                for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict() && !(ktbl.columns[c].dict_is_canonical && ktbl.columns[c].dict_is_sorted_lex)) EnsureLexSortedTransientDictOnGpu(ktbl.columns[c], state_.device_id);
                std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv);
                const uint64_t ocap = use_topn ? std::min<uint64_t>(lim, in.row_count - off) : in.row_count;
                TenzzaSortPlanDesc pl{}; pl.num_keys = static_cast<uint32_t>(ksp.size()); pl.stable_tiebreak = 1u; pl.has_limit = use_topn ? 1u : 0u; pl.limit_k = use_topn ? ocap : 0ULL; pl.offset_m = use_topn ? off : 0ULL; pl.keys = &ksp[0];
                DeviceBuffer d_ids(ocap * sizeof(uint32_t), state_.device_id); uint64_t ocnt = 0ULL;
                int32_t rc = fapi.multi_key_filtered(&kd, &pl, in.filter_bitmask.As<uint64_t>(), d_ids.As<uint32_t>(), &ocnt, state_.device_id);
                if (rc == TENZZA_SORT_ERR_UNSUPPORTED) {
                    bool had_td = false; for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) { EnsureFlatOnGpu(ktbl.columns[c], state_.device_id); had_td = true; }
                    if (had_td) { const TenzzaTableDesc fd = BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv); rc = fapi.multi_key_filtered(&fd, &pl, in.filter_bitmask.As<uint64_t>(), d_ids.As<uint32_t>(), &ocnt, state_.device_id); }
                }
                if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
                if (rc == TENZZA_SORT_OK) return FinishSortGatherOutput(state_, node_, in, d_ids, ocnt, is_topn, use_topn, off, lim);
            }
        }
    }
    EnsureCompactedOnGpu(in, state_.device_id);
    if (!in.row_count) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
    const uint64_t off = (is_topn && node_.has_offset && node_.offset_val > 0LL) ? static_cast<uint64_t>(node_.offset_val) : 0ULL;
    const uint64_t lim = (is_topn && node_.has_limit && node_.limit_val >= 0LL) ? static_cast<uint64_t>(node_.limit_val) : in.row_count;
    if (is_topn && (off >= in.row_count || !lim)) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
    if (node_.orders.empty()) { if (is_topn) return SliceTable(in, off, lim, state_.device_id); return in; }

    // Measured-only AQE Streaming Chunked Top-K when LIMIT+OFFSET > 65536 under live VRAM pressure (DS=0 & DS=1).
    const uint64_t tk = SaturatingAddU64(off, lim); bool has_vc_ord = false;
    for (size_t i = 0u; !has_vc_ord && i < node_.orders.size(); ++i) if (node_.orders[i].expression && node_.orders[i].expression->return_type.id() == LogicalTypeId::VARCHAR) has_vc_ord = true;
    if (is_topn && (!use_topn || tk > 65536ULL) && state_.forced_variant.empty() && lim <= (1ULL << 20) && off <= (1ULL << 20) &&
        tk > 0ULL && SaturatingMulU64(tk, 4ULL) < in.row_count && in.row_count <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state_.device_id); const PrimitivesApiTable &papi = GetPrimitivesApi();
        const SortTopNDispatchKind prev_dispatch = active_dispatch_;
        const AqePartitionModeDecision sdec = SelectNextMode(in, in.row_count, lim, off, has_vc_ord, hr, aqe_driver_opt_);
        const bool pressure = sdec.use_partitioned || (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown && (hr == 0ULL || SaturatingMulU64(in.row_count, 32ULL) > hr));
        if (pressure && papi.library_loaded) {
            const uint64_t eff_hr = (hr == plan::MemoryBoundedPolicy::kHeadroomUnknown) ? (4ULL << 30) : hr;
            const uint64_t chunk_n = (eff_hr < (1ULL << 30))
                ? std::max<uint64_t>(std::max<uint64_t>(524288ULL, SaturatingMulU64(tk, 2ULL)), std::min<uint64_t>(4194304ULL, eff_hr / 96ULL))
                : std::max<uint64_t>(std::max<uint64_t>(4194304ULL, SaturatingMulU64(tk, 4ULL)), std::min<uint64_t>(16777216ULL, eff_hr / 96ULL));
            if (!aqe_breaker_triggered_ && prev_dispatch != SortTopNDispatchKind::StreamingChunkedTopK)
                EmitWssAqeTrigger(state_.profiler, phys_plan_.pipeline_stage_id, "LiveVramHeadroom", ToString(prev_dispatch), "StreamingChunkedTopK", in.row_count, "AqeReason::LiveVramHeadroom (chunk_rows=" + std::to_string(chunk_n) + ")");
            std::vector<uint8_t> kused(in.columns.size(), 0u);
            for (size_t i = 0u; i < node_.orders.size(); ++i) if (node_.orders[i].expression) CollectWinInputColsLocal(in, *node_.orders[i].expression, kused);
            DeviceBuffer best_rids; uint64_t best_n = 0ULL;
            for (uint64_t pos = 0ULL; pos < in.row_count; pos += chunk_n) {
                CheckQueryCancelled(state_.exec_ctx.client);
                const uint64_t cn = std::min<uint64_t>(chunk_n, in.row_count - pos), cand_n = best_n + cn;
                DeviceBuffer cand_rids(cand_n * sizeof(int32_t), state_.device_id), ar = MakeArangeI32OnGpu(static_cast<int64_t>(pos), cn, state_.device_id);
                if (best_n) CheckPrimStatus(DeviceMemcpyD2D(papi, cand_rids.Data(), best_rids.Data(), best_n * sizeof(int32_t), state_.device_id), "StreamTopK:copy_best");
                CheckPrimStatus(DeviceMemcpyD2D(papi, cand_rids.As<int32_t>() + best_n, ar.Data(), cn * sizeof(int32_t), state_.device_id), "StreamTopK:copy_chunk"); ar.Reset();
                DeviceTable ct = GatherPartitionSliceTableOnGpu(in, kused, cand_rids.As<int32_t>(), cand_n, state_.device_id), ktbl; std::vector<TenzzaSortKeySpec> ksp;
                EvalSortKeysIntoTable(state_, node_, ct, ktbl, ksp); CompactWideSortKeys(state_, ktbl, ksp); ct = DeviceTable();
                for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) EnsureFlatOnGpu(ktbl.columns[c], state_.device_id);
                std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv);
                TenzzaSortPlanDesc pl{}; pl.num_keys = static_cast<uint32_t>(ksp.size()); pl.stable_tiebreak = 1u; pl.keys = &ksp[0];
                DeviceBuffer sids(cand_n * sizeof(uint32_t), state_.device_id); uint64_t sn = 0ULL;
                DispatchSortMultiKey(kd, pl, sids.As<uint32_t>(), &sn, state_.device_id); state_.RecordKernelLaunch(1ULL);
                const uint64_t keep = std::min<uint64_t>(tk, sn);
                best_rids = std::move(GatherColumn(gpu_micro::WrapI32Buf(std::move(cand_rids), cand_n, state_.device_id), sids.As<int32_t>(), keep, false, state_.device_id).data); best_n = keep;
            }
            const uint64_t out_n = (best_n > off) ? std::min<uint64_t>(lim, best_n - off) : 0ULL;
            if (!out_n) { rec_emp(); return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
            DeviceBuffer fr(out_n * sizeof(int32_t), state_.device_id);
            CheckPrimStatus(DeviceMemcpyD2D(papi, fr.Data(), best_rids.As<int32_t>() + off, out_n * sizeof(int32_t), state_.device_id), "StreamTopK:slice_out");
            return FinishSortGatherOutput(state_, node_, in, fr, out_n, true, true, 0ULL, out_n);
        }
    }

    DeviceTable ktbl; std::vector<TenzzaSortKeySpec> ksp; EvalSortKeysIntoTable(state_, node_, in, ktbl, ksp); CompactWideSortKeys(state_, ktbl, ksp);
    const bool fshort = (state_.forced_variant == "str.short_key128");
    if (!t1 && (state_.forced_variant.empty() || fshort) && ksp.size() == 1u && ktbl.columns.size() == 1u && ktbl.columns[0].dtype == TENZZA_DTYPE_VARCHAR && (ktbl.row_count >= 1024ULL || fshort)) {
        const uint32_t fl = ksp[0].order_flags; const bool d = (fl & TENZZA_ORDER_DESC) != 0u, nl = (fl & TENZZA_ORDER_NULLS_LAST) != 0u;
        DeviceColumn hi, lo;
        if ((!ktbl.columns[0].has_nulls || (!d && nl) || (d && !nl)) && PackShortStringKey128OnGpu(state_, phys_plan_, ktbl.columns[0], hi, lo)) {
            ktbl.columns.clear(); ktbl.columns.push_back(std::move(hi)); ktbl.columns.push_back(std::move(lo));
            ksp.assign(2u, TenzzaSortKeySpec{}); ksp[0].col_idx = 0u; ksp[0].order_flags = fl; ksp[1].col_idx = 1u; ksp[1].order_flags = fl;
        }
    }
    bool any_td = false;
    for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) { if (!(ktbl.columns[c].dict_is_canonical && ktbl.columns[c].dict_is_sorted_lex)) EnsureLexSortedTransientDictOnGpu(ktbl.columns[c], state_.device_id); any_td = true; }
    std::vector<TenzzaColumnView> kv; const TenzzaTableDesc kd = BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv);
    TenzzaSortPlanDesc pl{}; pl.num_keys = static_cast<uint32_t>(ksp.size()); pl.stable_tiebreak = 1u; pl.has_limit = use_topn ? 1u : 0u; pl.limit_k = use_topn ? lim : 0ULL; pl.offset_m = use_topn ? off : 0ULL; pl.keys = &ksp[0];
    const uint64_t ocap = use_topn ? std::min<uint64_t>(lim, in.row_count - off) : in.row_count;
    DeviceBuffer d_ids(ocap * sizeof(uint32_t), state_.device_id); uint64_t ocnt = 0ULL;
    if (any_td) {
        const auto &sapi = GetNativeAnalyticalApi(); if (!sapi.HasSort()) throw NotImplementedException("Native GPU sort symbol is unavailable in libtenzza_engine");
        int32_t rc = sapi.sort_multi_key(&kd, &pl, d_ids.As<uint32_t>(), &ocnt, state_.device_id);
        if (rc == TENZZA_SORT_ERR_UNSUPPORTED) { for (size_t c = 0u; c < ktbl.columns.size(); ++c) if (ktbl.columns[c].IsTransientDict()) EnsureFlatOnGpu(ktbl.columns[c], state_.device_id); DispatchSortMultiKey(BuildSortOrKeyTableDescFlexSafe(ktbl, state_.device_id, kv), pl, d_ids.As<uint32_t>(), &ocnt, state_.device_id); }
        else ThrowOnSortStatus(rc);
    } else DispatchSortMultiKey(kd, pl, d_ids.As<uint32_t>(), &ocnt, state_.device_id);
    return FinishSortGatherOutput(state_, node_, in, d_ids, ocnt, is_topn, use_topn, off, lim);
}

// Single exhaustive switch over plan::SortTopNDispatchKind.
DeviceTable GpuSortTopNSink::Execute(const PipelineNodeExecCallback *ccb) {
    ScopedWssActivePlanGuard plan_guard(state_, &phys_plan_);
    const bool t1 = IsWssTier1Base(state_, &phys_plan_);
    if (t1 && IsTier2OnlySortForcedVariant(state_.forced_variant))
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state_.forced_variant + " (disabled by Tier1Base)");
    active_dispatch_ = ResolveSortDispatch(state_, node_, phys_plan_);
    DeviceTable out, fb_child; bool has_fb = false;
    switch (active_dispatch_) {
    case SortTopNDispatchKind::StandardSort:
        if (node_.kind != ExecNodeKind::ORDER_BY && node_.kind != ExecNodeKind::TOP_N)
            throw InternalException("[OWNER:OPTIMIZER_ROUTE] StandardSort dispatch requires ORDER_BY or TOP_N node");
        if (node_.kind == ExecNodeKind::TOP_N) {
            if (ExecuteTopNChildRoute(state_, node_, phys_plan_, ccb, !t1 && state_.forced_variant.empty(), out, fb_child, has_fb)) return out;
        } else if (!t1 && state_.forced_variant.empty()) {
            ScopedWssActivePlanGuard rp(state_, nullptr);
            try { if (ExecuteFusedExprSortTopN(state_, node_, out, &fb_child, &has_fb)) return out; } catch (const FlatVarcharOverflowException &) { has_fb = false; }
        }
        break;
    case SortTopNDispatchKind::FusedExprSortTopN:
        if (ExecuteTopNChildRoute(state_, node_, phys_plan_, ccb, true, out, fb_child, has_fb)) return out;
        break;
    case SortTopNDispatchKind::RadixTopK:
    case SortTopNDispatchKind::StreamingChunkedTopK:
        if (node_.kind != ExecNodeKind::TOP_N)
            throw InternalException("[OWNER:OPTIMIZER_ROUTE] TopK sort dispatch requires TOP_N node");
        if (ExecuteTopNChildRoute(state_, node_, phys_plan_, ccb, true, out, fb_child, has_fb)) return out;
        break;
    }
    return ExecuteOnTable(has_fb ? std::move(fb_child) : ExecuteWssChildNode(state_, *node_.children[0], ccb));
}
DeviceTable GpuSortTopNSink::ExecuteSortOrTopNOnTable(ExecRuntimeState &s, const ExecNode &n, DeviceTable in, const PhysicalNodePlan *p) { return GpuSortTopNSink(s, n, 0u, 0u, nullptr, p).ExecuteOnTable(std::move(in)); }
DeviceTable GpuSortTopNSink::ExecuteSortOrTopN(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *p) { return GpuSortTopNSink(s, n, 0u, 0u, nullptr, p).Execute(ccb); }

// --- Pure Deterministic GpuLimitOp ---
LimitOperatorDescriptor GpuLimitOp::Describe(const ExecNode &node) {
    LimitOperatorDescriptor d; d.supports_aqe = false; d.aot_gate_class = node.phys_plan.aot_gate_class; d.data_feature_trust = node.phys_plan.data_feature_trust; return d;
}

DeviceTable GpuLimitOp::ExecuteLimit(ExecRuntimeState &state, const ExecNode &node, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *plan_opt) {
    const PhysicalNodePlan &plan = plan_opt ? *plan_opt : node.phys_plan;
    ScopedWssActivePlanGuard plan_guard(state, &plan);
    if (!node.expressions.empty()) { ScopedWssActivePlanGuard rp(state, nullptr); return ExecuteLimitPercentNode(state, node); }
    const bool t1 = IsWssTier1Base(state, &plan);
    if (t1 && IsTier2OnlyLimitForcedVariant(state.forced_variant))
        throw NotImplementedException("INELIGIBLE_FORCED_VARIANT: " + state.forced_variant + " (disabled by Tier1Base)");
    if (node.children.size() == 1u && node.children[0]) {
        const ExecNode *inner = PeelUnaryProjFilter(node.children[0].get()); DeviceTable fo;
        switch (inner ? inner->kind : ExecNodeKind::PROJECTION) {
        case ExecNodeKind::ORDER_BY: { ScopedWssActivePlanGuard rp(state, nullptr); if (ExecuteLimitOverOrderBy(state, node, plan, ccb, fo)) return fo; } break;
        case ExecNodeKind::DISTINCT:
#ifdef TENZZA_PACKED_VARCHAR_130
            { ScopedWssActivePlanGuard rp(state, nullptr); if (ExecuteTopNOrLimitOverOrderedDistinctOn(state, node, fo)) return fo; }
#endif
            { ScopedWssActivePlanGuard rp(state, nullptr); if (ExecuteEarlyStopDistinctLimit(state, node, fo)) return fo; } break;
        case ExecNodeKind::AGGREGATE:
            try { if (ExecuteLimitOverAggregate(state, node, plan, fo)) return fo; } catch (const FlatVarcharOverflowException &) {}
            { ScopedWssActivePlanGuard rp(state, nullptr); if (ExecutePartitionedChunkedTopNOverAgg(state, node, fo) || ExecutePartitionedTopNOverDistinctAgg(state, node, fo) || ExecuteEarlyStopDistinctLimit(state, node, fo)) return fo; } break;
        case ExecNodeKind::SEQ_SCAN:
            if (!t1) { ScopedWssActivePlanGuard rp(state, nullptr); if (ExecuteEarlyStopScanLimit(state, node, fo)) return fo; } break;
        default: break;
        }
    }
    DeviceTable in = ExecuteWssChildNode(state, *node.children[0], ccb);
    const uint64_t off = (node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t lim = (node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : in.row_count;
    if (IsHostBackedTable(in)) {
        if (auto ic = GetHostBackedCollection(state, in)) {
            auto sl = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, ic->Types());
            if (off < in.row_count && lim > 0ULL) {
                const uint64_t wend = std::min<uint64_t>(in.row_count, SaturatingAddU64(off, lim));
                ColumnDataScanState ss; ic->InitializeScan(ss); DataChunk ch; ic->InitializeScanChunk(ch); ColumnDataAppendState as; sl->InitializeAppend(as);
                for (uint64_t cur = 0ULL; ic->Scan(ss, ch) && cur < wend;) {
                    const uint64_t csz = static_cast<uint64_t>(ch.size()), cend = cur + csz;
                    if (cend > off) { const uint64_t lo = off > cur ? off - cur : 0ULL, hi = std::min<uint64_t>(csz, wend - cur); if (lo || hi < csz) { ch.Slice(static_cast<idx_t>(lo), static_cast<idx_t>(hi - lo)); ch.Flatten(); } sl->Append(as, ch); }
                    cur = cend;
                }
            }
            return MakeHostBackedTable(state, sl, node.output_bindings);
        }
        EnsureHostTableUploadedToGpu(state, in);
    }
    return SliceTable(in, off, lim, state.device_id);
}

// --- 3-Facet GpuDistinctSink ---
DistinctOperatorDescriptor GpuDistinctSink::Describe(const ExecNode &n) {
    DistinctOperatorDescriptor d; d.dispatch = n.phys_plan.distinct_dispatch; d.strategy = n.phys_plan.agg_strategy;
    d.aot_gate_class = n.phys_plan.aot_gate_class; d.data_feature_trust = n.phys_plan.data_feature_trust; return d;
}
bool GpuDistinctSink::ApplyAqeReplan(const AqeReplanOutcome &o) {
    if (!o.decision.switch_to_partitioned && !(o.agg_strategy_changed && (o.target_agg_strategy == AggStrategy::HashGroupedPartitioned || o.target_agg_strategy == AggStrategy::ChunkedVarcharGrouped))) return false;
    aqe_force_partitioned_ = true; return true;
}
int32_t GpuDistinctSink::SelectNextMode(const DeviceTable &ktbl, uint64_t eff, AqeRuntimeDriver *aqe_opt) {
    EvalAqeBreaker(ObserveRuntime(ktbl, QueryLiveArbitratorHeadroomBytes(state_.device_id)), aqe_opt);
    return SelectDistinctVariantMeasured(state_, phys_plan_, ktbl, eff, aqe_force_partitioned_);
}
void GpuDistinctSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { PublishIfNeeded(dev, ExecuteOnTable(DrainMorselsToTable()), reg); }
DeviceTable GpuDistinctSink::ExecuteOnTable(DeviceTable in) {
    ScopedWssActivePlanGuard plan_guard(state_, &phys_plan_);
    const bool hord = !node_.orders.empty(); EnsureHostTableUploadedToGpu(state_, in);
    if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
    ScopedStoreRefPinGuard dist_pin_guard(in, nullptr);
    if (hord) { DeviceTable ao; ScopedWssActivePlanGuard rp(state_, nullptr); if (ExecuteOrderedDistinctOnAsArgMinMax(state_, node_, in, ao)) return ao; }
    if (hord) {
        if (in.has_filter_bitmask) { EnsureCompactedOnGpu(in, state_.device_id); if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
        if (in.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) throw NotImplementedException("DISTINCT ON with ORDER BY exceeds 2B rows on GPU");
        ExecNode sn; sn.kind = ExecNodeKind::ORDER_BY; sn.output_types = (!node_.children.empty() && node_.children[0]) ? node_.children[0]->output_types : node_.output_types;
        sn.output_bindings = in.bindings; sn.phys_plan.execution_tier = EffectiveWssTier(state_, &phys_plan_);
        for (size_t i = 0u; i < node_.orders.size(); ++i) { ExecOrderSpec sp; sp.type = node_.orders[i].type; sp.null_order = node_.orders[i].null_order; sp.expression = node_.orders[i].expression->Copy(); sn.orders.push_back(std::move(sp)); }
        in = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state_, sn, std::move(in));
        if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
    }
    if (node_.expressions.empty()) { std::vector<idx_t> ac(in.columns.size()); for (idx_t c = 0u; c < in.columns.size(); ++c) ac[c] = c; DeviceTable dd = DeduplicateTableOnGpu(state_, in, ac); dd.bindings = node_.output_bindings; return dd; }
    if (in.has_filter_bitmask) {
        for (size_t i = 0u; i < node_.expressions.size(); ++i) if (node_.expressions[i] && ExprContainsErrorFunction(*node_.expressions[i])) { EnsureCompactedOnGpu(in, state_.device_id); if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); break; }
    }
    DeviceTable ktbl; std::vector<TenzzaAggKeySpec> ksp;
    for (int pass = 0; pass < 2; ++pass) {
        try {
            ScopedWssActivePlanGuard kp(state_, nullptr); ktbl = DeviceTable(); ktbl.row_count = in.row_count; ktbl.device_id = state_.device_id; ShareFilterBitmaskMeta(in, ktbl); ksp.clear();
            for (size_t i = 0u; i < node_.expressions.size(); ++i) { CheckNonBinaryCollationOrThrow(*node_.expressions[i]); TenzzaAggKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(ktbl.columns.size()); ktbl.columns.push_back(EvaluateExprOnGpu(state_, in, *node_.expressions[i], ExprLoweringSite::GROUP_BY_KEY)); ksp.push_back(ks); }
            break;
        } catch (const OutOfRangeException &) { if (pass != 0 || !in.has_filter_bitmask) throw; EnsureCompactedOnGpu(in, state_.device_id); if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
          catch (const ConversionException &) { if (pass != 0 || !in.has_filter_bitmask) throw; EnsureCompactedOnGpu(in, state_.device_id); if (!in.row_count) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id); }
    }
    if (ksp.size() > TENZZA_AGG_MAX_KEYS) { DeviceColumn rk = AssignCompositeGroupIdsHash(state_, ktbl.columns); ktbl.columns.clear(); ktbl.columns.push_back(std::move(rk)); ksp.assign(1u, TenzzaAggKeySpec{}); }
    std::vector<TenzzaAggSpec> as(1u); std::memset(&as[0], 0, sizeof(TenzzaAggSpec)); std::vector<LogicalType> at; std::vector<TenzzaDType> ad;
    if (hord) { as[0].agg_op = TENZZA_AGG_OP_MIN; as[0].value_col_idx = static_cast<uint32_t>(ktbl.columns.size()); ktbl.columns.push_back(gpu_micro::MakeArangeI32(state_, in.row_count)); at.push_back(LogicalType::INTEGER); ad.push_back(TENZZA_DTYPE_I32); }
    else { as[0].agg_op = TENZZA_AGG_OP_COUNT_STAR; at.push_back(LogicalType::BIGINT); ad.push_back(TENZZA_DTYPE_I64); }
    std::vector<uint64_t> av(1u, 0ULL); DeviceBuffer d_rep; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rd{};
    const uint64_t eff = ObserveEffectiveRowsWss(state_, in);
    const int32_t vh = SelectNextMode(ktbl, eff, aqe_driver_opt_);
    RunDistinctAggWithAqeFallback(state_, phys_plan_, ktbl, ksp, as, at, ad, av, eff, vh, !aqe_breaker_triggered_, d_rep, ok, oa, rd);
    if (!rd.out_num_groups) return MakeEmptyTableFromSchema(node_.output_types, node_.output_bindings, state_.device_id);
    DeviceTable out = GatherTable(in, hord ? oa[0].data.As<int32_t>() : d_rep.As<int32_t>(), rd.out_num_groups, false, state_.device_id);
    out.bindings = node_.output_bindings; return out;
}

// Single exhaustive switch over plan::DistinctDispatchKind.
DeviceTable GpuDistinctSink::Execute(const PipelineNodeExecCallback *ccb) {
    ScopedWssActivePlanGuard plan_guard(state_, &phys_plan_);
    active_dispatch_ = ResolveDistinctDispatch(node_, phys_plan_);
    bool ok = false; DeviceTable po;
    switch (active_dispatch_) {
    case DistinctDispatchKind::StandardDistinct:
        if (node_.orders.empty()) {
            if (ExecutePlainDistinctAsFusedAgg(state_, node_, phys_plan_, po)) return po;
#ifdef TENZZA_PACKED_VARCHAR_130
            { ScopedWssActivePlanGuard rp(state_, nullptr); if (ExecuteDistinctOnOverStoreScan(state_, node_, phys_plan_, aqe_force_partitioned_, po)) return po; }
#endif
        }
        ok = true; break;
    case DistinctDispatchKind::OrderedDistinctOn:
    case DistinctDispatchKind::ArgMaxDistinctOn:
        if (node_.orders.empty()) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Ordered/ArgMax distinct dispatch requires non-empty ORDER BY");
#ifdef TENZZA_PACKED_VARCHAR_130
        { ScopedWssActivePlanGuard rp(state_, nullptr); if (ExecuteOrderedDistinctOnOverStoreScan(state_, node_, po)) return po; }
#endif
        ok = true; break;
    case DistinctDispatchKind::DistinctLimitStream:
        if (node_.kind == ExecNodeKind::LIMIT) {
            ScopedWssActivePlanGuard rp(state_, nullptr);
            if (ExecuteEarlyStopDistinctLimit(state_, node_, po)) return po;
            throw InternalException("[OWNER:PLANNER_LOWER] DistinctLimitStream static preconditions failed on LIMIT node");
        }
        if (node_.orders.empty() && ExecutePlainDistinctAsFusedAgg(state_, node_, phys_plan_, po)) return po;
        ok = true; break;
    }
    if (!ok) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled DistinctDispatchKind in GpuDistinctSink");
    return ExecuteOnTable(ExecuteWssChildNode(state_, *node_.children[0], ccb));
}
DeviceTable GpuDistinctSink::ExecuteDistinctOnTable(ExecRuntimeState &s, const ExecNode &n, DeviceTable in, const PhysicalNodePlan *p) { return GpuDistinctSink(s, n, 0u, 0u, nullptr, p).ExecuteOnTable(std::move(in)); }
DeviceTable GpuDistinctSink::ExecuteDistinct(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *p) { return GpuDistinctSink(s, n, 0u, 0u, nullptr, p).Execute(ccb); }

// --- 3-Facet GpuWindowSink ---
WindowOperatorDescriptor GpuWindowSink::Describe(const ExecNode &n) {
    WindowOperatorDescriptor d; d.dispatch = n.phys_plan.window_dispatch; d.strategy = n.phys_plan.window_strategy;
    d.aot_gate_class = n.phys_plan.aot_gate_class; d.data_feature_trust = n.phys_plan.data_feature_trust; return d;
}
bool GpuWindowSink::ApplyAqeReplan(const AqeReplanOutcome &o) {
    if (!o.decision.switch_to_partitioned) return false;
    aqe_decision_.use_partitioned = true; active_dispatch_ = WindowDispatchKind::PartitionedWindow; return true;
}
AqePartitionModeDecision GpuWindowSink::SelectNextMode(const DeviceTable &in, uint64_t sc, uint64_t hb, bool retry, bool spill, uint64_t hr, AqeRuntimeDriver *aqe_opt) {
    const bool pp = phys_plan_.cost_selected && (phys_plan_.window_strategy == WindowStrategy::ScratchPartitioned || phys_plan_.window_dispatch == WindowDispatchKind::PartitionedWindow);
    aqe_decision_ = AqeRuntimeDriver::SelectAqeWindowMode(in.row_count, sc, hr, hb, pp, retry, spill, phys_plan_.pipeline_stage_id, nullptr);
    EvalAqeBreaker(ObserveRuntime(in, hr), aqe_opt); return aqe_decision_;
}
void GpuWindowSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { DeviceTable in = DrainMorselsToTable(); PublishIfNeeded(dev, ExecuteOnTable(in), reg); }
DeviceTable GpuWindowSink::ExecuteOnTable(DeviceTable &in) {
    ScopedWssActivePlanGuard plan_guard(state_, &phys_plan_);
    active_dispatch_ = ResolveWindowDispatch(state_, node_, phys_plan_);
    if (node_.kind != ExecNodeKind::WINDOW) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Window dispatch requires WINDOW node");
    EnsureHostTableUploadedToGpu(state_, in); EnsureCompactedOnGpu(in, state_.device_id);
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state_.device_id);
    const uint64_t sc = ops_detail::EstimateWindowScratchBytes(node_, &in, nullptr, in.row_count, false, IsWssTier1Base(state_, &phys_plan_));
    (void)SelectNextMode(in, sc, SaturatingMulU64(in.row_count, 16ULL), false, false, hr, aqe_driver_opt_);
    const bool aqe_force_part = aqe_breaker_triggered_ && aqe_decision_.use_partitioned;
    switch (active_dispatch_) {
    case WindowDispatchKind::QualifyTopK:
    case WindowDispatchKind::StandardWindow:
    case WindowDispatchKind::HashFastWindow:
    case WindowDispatchKind::PartitionedWindow:
    case WindowDispatchKind::FramedDistinctWindow:
        { ScopedWssActivePlanGuard rp(state_, nullptr); return ExecuteWindowExtNodeWithInput(state_, node_, in, &phys_plan_, aqe_force_part); }
    }
    throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled WindowDispatchKind in GpuWindowSink");
}
// Single exhaustive switch over plan::WindowDispatchKind.
DeviceTable GpuWindowSink::Execute(const PipelineNodeExecCallback *ccb) {
    ScopedWssActivePlanGuard plan_guard(state_, &phys_plan_);
    active_dispatch_ = ResolveWindowDispatch(state_, node_, phys_plan_);
    bool ok_win = false;
    switch (active_dispatch_) {
    case WindowDispatchKind::QualifyTopK:
        if (node_.kind == ExecNodeKind::FILTER) {
            DeviceTable qout; ScopedWssActivePlanGuard rp(state_, nullptr);
            if (ExecuteQualifyTopKFilter(state_, node_, qout, &phys_plan_)) return qout;
            throw InternalException("[OWNER:PLANNER_LOWER] QualifyTopK static preconditions failed on FILTER node");
        }
        if (node_.kind != ExecNodeKind::WINDOW) throw InternalException("[OWNER:OPTIMIZER_ROUTE] QualifyTopK dispatch requires FILTER or WINDOW node");
        ok_win = true; break;
    case WindowDispatchKind::StandardWindow:
    case WindowDispatchKind::HashFastWindow:
    case WindowDispatchKind::PartitionedWindow:
    case WindowDispatchKind::FramedDistinctWindow:
        if (node_.kind != ExecNodeKind::WINDOW) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Window dispatch requires WINDOW node");
        ok_win = true; break;
    }
    if (!ok_win) throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled WindowDispatchKind in GpuWindowSink");
    DeviceTable in = ExecuteWssChildNode(state_, *node_.children[0], ccb);
    return ExecuteOnTable(in);
}
DeviceTable GpuWindowSink::ExecuteWindow(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *p) { return GpuWindowSink(s, n, 0u, 0u, nullptr, p).Execute(ccb); }

// --- 3-Facet GpuSetOpSink ---
namespace {

inline bool SameBaseStoreRefCol(const DeviceColumn &a, const DeviceColumn &b) {
    return a.IsGpuColumnStoreRef() && b.IsGpuColumnStoreRef() && a.storage_kind == b.storage_kind && a.dtype == b.dtype &&
           a.ref_table_hash != 0ULL && a.ref_table_hash == b.ref_table_hash && a.ref_table_rows == b.ref_table_rows &&
           a.ref_col_idx == b.ref_col_idx && !a.indexed_allow_null_sentinel && !b.indexed_allow_null_sentinel;
}

bool LowerSharedVarcharKeyToU32SetOp(ExecRuntimeState &state, const DeviceColumn &lcol, const DeviceColumn &rcol,
                                     DeviceColumn &lu32_out, DeviceColumn &ru32_out) {
    if (lcol.dtype != TENZZA_DTYPE_VARCHAR || rcol.dtype != TENZZA_DTYPE_VARCHAR) return false;
    if (BindSharedDictJoinKeyAsU32(state, lcol, rcol, TENZZA_JOIN_CMP_EQ, lu32_out, ru32_out)) return true;
    if (!SameBaseStoreRefCol(lcol, rcol) || lcol.storage_kind != TENZZA_STORAGE_VARCHAR_NATIVE_REF ||
        !ast_analysis::HasBinaryVarcharCollation(lcol.logical_type) || SaturatingAddU64(lcol.row_count, rcol.row_count) < 16000000ULL) return false;
    const auto &sapi = GetStringExprEngineApi(); const auto &papi = GetPrimitivesApi();
    if (!sapi.HasTransientDictApi() || !papi.library_loaded || !papi.device_free) return false;
    auto extract_codes = [&](const DeviceColumn &src, DeviceColumn &u32_out, uint32_t &card_out) -> bool {
        card_out = 0u; TenzzaTransientDictOpDesc id_op{}; id_op.op_kind = TENZZA_TDICT_OP_IDENTITY;
        TenzzaColumnView sv = src.MakeViewAllowIndexed(), dv{}; uint8_t owns = 0u;
        const int32_t rc = sapi.expr_eval_transient_dict_string(&sv, &id_op, 1u, 1u, &dv, &owns, state.device_id);
        if (dv.d_data) (void)papi.device_free(dv.d_data, state.device_id);
        if (dv.d_offs) (void)papi.device_free(dv.d_offs, state.device_id);
        if (dv.d_lens) (void)papi.device_free(dv.d_lens, state.device_id);
        if (dv.d_valid_bits) (void)papi.device_free(dv.d_valid_bits, state.device_id);
        if (dv.d_dict_valid_bits) (void)papi.device_free(const_cast<uint64_t *>(dv.d_dict_valid_bits), state.device_id);
        if (rc != TENZZA_EXPR_OK || !dv.dict_is_canonical || !owns || (src.row_count > 0ULL && !dv.d_dict_codes)) {
            if (owns && dv.d_dict_codes) (void)papi.device_free(const_cast<uint32_t *>(dv.d_dict_codes), state.device_id);
            return false;
        }
        card_out = dv.dict_cardinality;
        DeviceColumn c; c.logical_type = LogicalType::UINTEGER; c.dtype = TENZZA_DTYPE_U32; c.row_count = src.row_count;
        c.byte_count = SaturatingMulU64(src.row_count, sizeof(uint32_t)); c.device_id = state.device_id; c.storage_kind = TENZZA_STORAGE_FLAT; c.has_nulls = false;
        if (src.row_count > 0ULL) c.data = DeviceBuffer::Adopt(const_cast<uint32_t *>(dv.d_dict_codes), c.byte_count, state.device_id);
        if (dv.has_nulls != 0u && src.row_count > 0ULL) {
            gpu_micro::GpuProg p; const uint8_t r0 = p.In(c);
            DeviceColumn nn = p.Run(state, p.Bin(TENZZA_EOP_NOT_EQUAL, r0, p.Const(TENZZA_DTYPE_U32, static_cast<int64_t>(0xFFFFFFFFu)), TENZZA_DTYPE_BOOL), TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
            c.valid_bits = PackBoolColumnToBitmaskOnGpu(nn, state.device_id); c.has_nulls = true; state.RecordKernelLaunch(1ULL);
        }
        u32_out = std::move(c); return true;
    };
    uint32_t lc = 0u, rc = 0u; DeviceColumn lu, ru;
    if (!extract_codes(lcol, lu, lc) || !extract_codes(rcol, ru, rc) || lc != rc) return false;
    lu32_out = std::move(lu); ru32_out = std::move(ru); return true;
}

DeviceColumn ComposeSharedStoreRefSetOpOutput(ExecRuntimeState &state, const DeviceColumn &lcol, const DeviceColumn &rcol,
                                              const DeviceColumn &is_lhs, const DeviceColumn &lidx, const DeviceColumn &ridx, uint64_t out_n) {
    auto map_base = [&](const DeviceColumn &col, const DeviceColumn &idx) -> DeviceColumn {
        if (!col.IsIndexedStoreRef()) return ShareColumn(idx);
        DeviceColumn rc_col; rc_col.logical_type = LogicalType::INTEGER; rc_col.dtype = TENZZA_DTYPE_I32;
        rc_col.row_count = col.row_count; rc_col.device_id = state.device_id; rc_col.data = col.indexed_row_ids.Share();
        return GatherColumn(rc_col, idx.data.As<int32_t>(), out_n, true, state.device_id);
    };
    DeviceColumn base_rids = MuxColumnsOnBoolOnGpu(state, is_lhs, map_base(lcol, lidx), map_base(rcol, ridx), LogicalType::INTEGER);
    DeviceColumn out = MakeStoreRefColumn(lcol.logical_type, lcol.dtype, lcol.storage_kind, lcol.ref_table_hash,
                                          lcol.ref_table_rows, lcol.ref_col_idx, lcol.has_nulls || rcol.has_nulls, state.device_id);
    out.row_count = out_n; out.indexed_row_ids = std::move(base_rids.data); out.indexed_allow_null_sentinel = false; return out;
}

DeviceTable MaterializeSetOpResultFromSideIds(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &lhs, const DeviceTable &rhs,
                                              DeviceBuffer &&d_side, DeviceBuffer &&d_ids, uint64_t out_n) {
    const size_t ncols = node.output_types.size();
    if (!out_n) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    DeviceColumn sc; sc.logical_type = LogicalType::UTINYINT; sc.dtype = TENZZA_DTYPE_U8; sc.row_count = out_n; sc.device_id = state.device_id; sc.data = std::move(d_side);
    DeviceColumn rc = gpu_micro::WrapI32Buf(std::move(d_ids), out_n, state.device_id);
    DeviceColumn is_lhs = gpu_micro::EvalConstOrCastOp(state, sc, TENZZA_EOP_EQUAL, TENZZA_DTYPE_U8, 0LL, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    auto mask_idx = [&](bool on_lhs) {
        gpu_micro::GpuProg p; const uint8_t rb = p.In(is_lhs), ri = p.In(rc), rn = p.I32(-1);
        return p.Run(state, on_lhs ? p.Sel(rb, ri, rn, TENZZA_DTYPE_I32) : p.Sel(rb, rn, ri, TENZZA_DTYPE_I32), TENZZA_DTYPE_I32, LogicalType::INTEGER);
    };
    DeviceColumn lidx = mask_idx(true), ridx = mask_idx(false);
    DeviceTable out; out.row_count = out_n; out.device_id = state.device_id; out.bindings = node.output_bindings; out.columns.reserve(ncols);
    for (size_t c = 0u; c < ncols; ++c) {
        if (SameBaseStoreRefCol(lhs.columns[c], rhs.columns[c]) && lhs.columns[c].dtype == TENZZA_DTYPE_VARCHAR)
            out.columns.push_back(ComposeSharedStoreRefSetOpOutput(state, lhs.columns[c], rhs.columns[c], is_lhs, lidx, ridx, out_n));
        else if (!rhs.row_count && lhs.columns[c].dtype == TENZZA_DTYPE_VARCHAR && lhs.columns[c].IsStoreRef())
            out.columns.push_back(GatherColumn(lhs.columns[c], lidx.data.As<int32_t>(), out_n, false, state.device_id));
        else if (!lhs.row_count && rhs.columns[c].dtype == TENZZA_DTYPE_VARCHAR && rhs.columns[c].IsStoreRef())
            out.columns.push_back(GatherColumn(rhs.columns[c], ridx.data.As<int32_t>(), out_n, false, state.device_id));
        else {
            DeviceColumn lg = GatherColumn(lhs.columns[c], lidx.data.As<int32_t>(), out_n, true, state.device_id);
            DeviceColumn rg = GatherColumn(rhs.columns[c], ridx.data.As<int32_t>(), out_n, true, state.device_id);
            out.columns.push_back(MuxColumnsOnBoolOnGpu(state, is_lhs, lg, rg, node.output_types[c]));
        }
    }
    return out;
}

void RunSingleSetOpDispatch(ExecRuntimeState &state, const ExecNode &node, TenzzaSetOpKind kind, const DeviceTable &lhs,
                            const DeviceTable &rhs, DeviceTable &lk, DeviceTable &rk, DeviceBuffer &d_side_out, DeviceBuffer &d_ids_out, uint64_t &out_n_out) {
    const size_t ncols = node.output_types.size(); const uint64_t cap = SaturatingAddU64(lhs.row_count, rhs.row_count);
    TenzzaSetOpSpec spec{}; spec.setop_kind = static_cast<int32_t>(kind);
    d_side_out.Allocate(std::max<uint64_t>(1ULL, cap), state.device_id);
    d_ids_out.Allocate(SaturatingMulU64(std::max<uint64_t>(1ULL, cap), sizeof(uint32_t)), state.device_id);
    TenzzaSetOpResult res{}; res.capacity_rows = cap; res.d_out_side = d_side_out.As<uint8_t>(); res.d_out_row_ids = d_ids_out.As<uint32_t>();
    EnsureTableFlatOnGpu(lk, state.device_id); EnsureTableFlatOnGpu(rk, state.device_id);
    for (size_t c = 0u; c < ncols; ++c) {
        if (lk.columns[c].IsNativeNested()) { lk.columns[c] = EncodeNativeNestedSortKeyOnGpu(lk.columns[c], state.device_id); rk.columns[c] = EncodeNativeNestedSortKeyOnGpu(rk.columns[c], state.device_id); }
        else if (node.output_types[c].id() == LogicalTypeId::INTERVAL) { lk.columns[c] = MakeTemporalComparisonKey(state, lk.columns[c]); rk.columns[c] = MakeTemporalComparisonKey(state, rk.columns[c]); }
    }
    if (ncols > TENZZA_WINDOW_MAX_KEYS) {
        vector<LogicalType> ct; for (size_t c = 0u; c < ncols; ++c) ct.push_back(lk.columns[c].logical_type);
        std::vector<DeviceTable> parts; parts.push_back(std::move(lk)); parts.push_back(std::move(rk));
        DeviceTable all = ConcatDeviceTablesOnGpu(state, parts, ct, node.output_bindings);
        DeviceTable codes; codes.row_count = cap; codes.device_id = state.device_id; codes.columns.push_back(RankCompositeKeys(state, all.columns, {}));
        lk = SliceTable(codes, 0, lhs.row_count, state.device_id); rk = SliceTable(codes, lhs.row_count, rhs.row_count, state.device_id);
    }
    spec.num_cols = static_cast<uint32_t>(lk.columns.size()); std::vector<TenzzaColumnView> lv, rv;
    DispatchSetOp(lk.BuildTableDesc(lv), rk.BuildTableDesc(rv), spec, res, state.device_id);
    state.RecordVariant("setop.native_gpu", "native_set_op"); state.RecordKernelLaunch(1ULL); out_n_out = res.out_row_count;
}

bool ExecuteZeroUnpackVNativeSetOp(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan,
                                   TenzzaSetOpKind kind, const DeviceTable &lhs, const DeviceTable &rhs, uint64_t hr, DeviceTable &out_table) {
    const size_t ncols = node.output_types.size();
    if (IsWssTier1Base(state, &plan) || (kind != TENZZA_SETOP_EXCEPT && kind != TENZZA_SETOP_INTERSECT) ||
        ncols > TENZZA_JOIN_MAX_KEYS || !GetNativeAnalyticalApi().HasHashJoin() || hr == 0ULL) return false;
    bool any_vn = false, all_ok = true;
    for (size_t c = 0u; c < ncols; ++c) {
        if (lhs.columns[c].IsNativeNested() || node.output_types[c].id() == LogicalTypeId::INTERVAL) { all_ok = false; break; }
        if (lhs.columns[c].dtype == TENZZA_DTYPE_VARCHAR) {
            if (SameBaseStoreRefCol(lhs.columns[c], rhs.columns[c]) && lhs.columns[c].storage_kind == TENZZA_STORAGE_VARCHAR_NATIVE_REF) any_vn = true;
            else { all_ok = false; break; }
        }
    }
    const uint64_t eff_hr = (hr == plan::MemoryBoundedPolicy::kHeadroomUnknown) ? (4ULL << 30) : hr;
    // Equality can collapse different payloads, including opposite signed zeros.
    // INTERSECT and EXCEPT must gather representatives from the left input.
    const DeviceTable &pt = lhs, &bt = rhs;
    if (!any_vn || !all_ok || bt.row_count > 32000000ULL || SaturatingMulU64(bt.row_count, 40ULL) > eff_hr / 2ULL) return false;
    if (!pt.row_count || (kind == TENZZA_SETOP_INTERSECT && !bt.row_count)) { state.RecordVariant("setop.native_gpu", "native_set_op"); out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceTable surv = ShareTable(pt); bool ok_dedup = (bt.row_count == 0ULL); uint64_t match_n = pt.row_count;
    if (bt.row_count > 0ULL) {
        std::vector<TenzzaColumnView> bv, pv; std::vector<TenzzaJoinKeySpec> jks(ncols); uint32_t ndf_m = 0u;
        DeviceTable bf = ShareTable(bt), pf = ShareTable(pt);
        for (size_t c = 0u; c < ncols; ++c) {
            if (bf.columns[c].dtype != TENZZA_DTYPE_VARCHAR && bf.columns[c].IsStoreRef()) EnsureFlatOnGpu(bf.columns[c], state.device_id);
            if (pf.columns[c].dtype != TENZZA_DTYPE_VARCHAR && pf.columns[c].IsStoreRef()) EnsureFlatOnGpu(pf.columns[c], state.device_id);
            bv.push_back(bf.columns[c].MakeViewAllowIndexed()); pv.push_back(pf.columns[c].MakeViewAllowIndexed());
            jks[c] = TenzzaJoinKeySpec{}; jks[c].build_col_idx = jks[c].probe_col_idx = static_cast<uint32_t>(c);
            jks[c].is_not_distinct_from = 1u; jks[c].cmp_op = TENZZA_JOIN_CMP_EQ; ndf_m |= JoinNullSafeBit(c);
        }
        TenzzaTableDesc bd{}, pd{}; bd.num_cols = pd.num_cols = static_cast<uint32_t>(ncols); bd.row_count = bt.row_count; bd.cols = bv.data(); pd.row_count = pt.row_count; pd.cols = pv.data();
        TenzzaJoinPlanDesc jp{}; jp.join_kind = (kind == TENZZA_SETOP_EXCEPT) ? TENZZA_JOIN_ANTI : TENZZA_JOIN_SEMI;
        jp.variant_hint = TENZZA_JOIN_VARIANT_J2_CHAINED_PROBE; jp.num_keys = static_cast<uint32_t>(ncols);
        jp.is_not_distinct_from_mask = ndf_m; jp.keys = jks.data(); jp.plan_flags = TENZZA_JOIN_PLAN_FLAG_BITMASK_OUT;
        DeviceBuffer d_bm(BitmaskWordCount(pt.row_count) * sizeof(uint64_t), state.device_id);
        TenzzaJoinResultDesc jr{}; jr.d_mark_valid_bits_out = d_bm.As<uint64_t>();
        if (GetNativeAnalyticalApi().join_core_eval(&bd, &pd, &jp, &jr, state.device_id) == TENZZA_JOIN_OK) {
            state.RecordKernelLaunch(1ULL); match_n = jr.out_match_count; ok_dedup = true;
            if (!match_n) { state.RecordVariant("setop.native_gpu", "native_set_op"); out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
            if (match_n < pt.row_count) { surv.has_filter_bitmask = true; surv.filter_bitmask = std::move(d_bm); surv.has_filter_surviving_count = true; surv.filter_surviving_count = match_n; }
        }
    }
    if (!ok_dedup) return false;
    std::vector<TenzzaAggKeySpec> aks(ncols); for (size_t c = 0u; c < ncols; ++c) { aks[c] = TenzzaAggKeySpec{}; aks[c].col_idx = static_cast<uint32_t>(c); }
    std::vector<TenzzaAggSpec> aas(1u); std::memset(&aas[0], 0, sizeof(TenzzaAggSpec)); aas[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    DeviceBuffer d_rep; std::vector<DeviceColumn> aok, aoa; TenzzaAggResultDesc ard{};
    RunDistinctAggWithAqeFallback(state, plan, surv, aks, aas, std::vector<LogicalType>(1u, LogicalType::BIGINT), std::vector<TenzzaDType>(1u, TENZZA_DTYPE_I64), std::vector<uint64_t>(1u, 0ULL), match_n, SelectDistinctVariantMeasured(state, plan, surv, match_n, false), true, d_rep, aok, aoa, ard);
    state.RecordVariant("setop.native_gpu", "native_set_op");
    if (!ard.out_num_groups) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    out_table = GatherTable(pt, d_rep.As<int32_t>(), ard.out_num_groups, false, state.device_id); out_table.bindings = node.output_bindings; return true;
}

bool ExecutePartitionedVarcharSetOp(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan,
                                    TenzzaSetOpKind kind, const DeviceTable &lhs, const DeviceTable &rhs,
                                    DeviceTable &out_table, bool has_varchar, bool record_aqe, const char *from_strat) {
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    const size_t ncols = node.output_types.size();
    const uint64_t total_n = SaturatingAddU64(lhs.row_count, rhs.row_count), max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    if (!papi.library_loaded || !papi.select_nonzero || !ncols || ncols > 32u || !total_n || lhs.row_count > max_i32 || rhs.row_count > max_i32) return false;
    for (size_t c = 0u; c < ncols; ++c) if (lhs.columns[c].IsNativeNested() || node.output_types[c].id() == LogicalTypeId::INTERVAL) return false;
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const uint64_t est_b = SaturatingMulU64(total_n, has_varchar ? 160ULL : 40ULL);
    const uint64_t avail_b = (hr == plan::MemoryBoundedPolicy::kHeadroomUnknown) ? (4ULL << 30) : ((hr == 0ULL) ? 0ULL : std::max<uint64_t>(64ULL << 20, hr / 2ULL));
    uint32_t np = (avail_b == 0ULL) ? 64u : CeilDivClampU32(est_b, std::max<uint64_t>(64ULL << 20, avail_b), 4u, 64u);
    np = std::max<uint32_t>(np, has_varchar ? 8u : 4u);
    if (total_n > 32000000ULL) np = std::max<uint32_t>(np, has_varchar ? 16u : 8u);
    if (total_n > 80000000ULL && has_varchar) np = std::max<uint32_t>(np, 32u);
    uint32_t p2 = 4u; while (p2 < np && p2 < 64u) p2 <<= 1u; np = p2;

    ScopedStoreRefPinGuard pin_l(lhs, nullptr), pin_r(rhs, nullptr);
    vector<unique_ptr<Expression>> ref_exprs; std::vector<const Expression *> kexprs;
    ref_exprs.reserve(ncols); kexprs.reserve(ncols);
    for (size_t c = 0u; c < ncols; ++c) { ref_exprs.push_back(make_uniq<BoundReferenceExpression>(node.output_types[c], c)); kexprs.push_back(ref_exprs.back().get()); }
    DeviceColumn l_part, r_part;
    if ((lhs.row_count > 0ULL && !ComputeChunkedPartitionIdsU8OnGpu(state, lhs, kexprs, np, l_part)) ||
        (rhs.row_count > 0ULL && !ComputeChunkedPartitionIdsU8OnGpu(state, rhs, kexprs, np, r_part))) return false;
    if (record_aqe) EmitWssAqeTrigger(state.profiler, plan.pipeline_stage_id, "LiveVramHeadroom", from_strat, "PartitionedSetOp", total_n, "AqeReason::LiveVramHeadroom (parts=" + std::to_string(np) + ")");

    DeviceBuffer d_tmp_ids(std::max<uint64_t>(1ULL, std::max<uint64_t>(lhs.row_count, rhs.row_count)) * sizeof(uint32_t), state.device_id); std::vector<DeviceTable> out_parts; out_parts.reserve(np); uint64_t total_out_n = 0ULL;
    for (uint32_t p = 0u; p < np; ++p) {
        CheckQueryCancelled(state.exec_ctx.client);
        const uint64_t ln = lhs.row_count ? SelectPartitionRowIdsReuseOnGpu(state, l_part, p, lhs.row_count, d_tmp_ids, "PartitionedSetOp:lhs_sel") : 0ULL;
        if ((kind == TENZZA_SETOP_INTERSECT || kind == TENZZA_SETOP_INTERSECT_ALL || kind == TENZZA_SETOP_EXCEPT || kind == TENZZA_SETOP_EXCEPT_ALL) && !ln) continue;
        DeviceTable lp = ln ? GatherTable(lhs, d_tmp_ids.As<int32_t>(), ln, false, state.device_id) : MakeEmptyTableFromSchema(node.output_types, lhs.bindings, state.device_id);
        const uint64_t rn = rhs.row_count ? SelectPartitionRowIdsReuseOnGpu(state, r_part, p, rhs.row_count, d_tmp_ids, "PartitionedSetOp:rhs_sel") : 0ULL;
        if (((kind == TENZZA_SETOP_INTERSECT || kind == TENZZA_SETOP_INTERSECT_ALL) && !rn) || (!ln && !rn)) continue;
        DeviceTable rp = rn ? GatherTable(rhs, d_tmp_ids.As<int32_t>(), rn, false, state.device_id) : MakeEmptyTableFromSchema(node.output_types, rhs.bindings, state.device_id);
        DeviceTable lk = ShareTable(lp), rk = ShareTable(rp); DeviceBuffer d_side_p, d_ids_p; uint64_t out_n_p = 0ULL;
        RunSingleSetOpDispatch(state, node, kind, lp, rp, lk, rk, d_side_p, d_ids_p, out_n_p); lk = DeviceTable(); rk = DeviceTable();
        if (!out_n_p) continue;
        DeviceTable op = MaterializeSetOpResultFromSideIds(state, node, lp, rp, std::move(d_side_p), std::move(d_ids_p), out_n_p);
        total_out_n += op.row_count; out_parts.push_back(std::move(op));
    }
    l_part = DeviceColumn(); r_part = DeviceColumn(); d_tmp_ids.Reset();
    if (out_parts.empty() || !total_out_n) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    out_table = (out_parts.size() == 1u) ? std::move(out_parts[0]) : ConcatDeviceTablesOnGpu(state, out_parts, node.output_types, node.output_bindings);
    return true;
}

} // namespace

SetOpOperatorDescriptor GpuSetOpSink::Describe(const ExecNode &n) {
    SetOpOperatorDescriptor d; d.dispatch = n.phys_plan.setop_dispatch;
    d.aot_gate_class = n.phys_plan.aot_gate_class; d.data_feature_trust = n.phys_plan.data_feature_trust; return d;
}
bool GpuSetOpSink::ApplyAqeReplan(const AqeReplanOutcome &o) {
    if (!o.decision.switch_to_partitioned) return false;
    aqe_decision_.use_partitioned = true; active_dispatch_ = SetOpDispatchKind::PartitionedSetOp; return true;
}
AqePartitionModeDecision GpuSetOpSink::SelectNextMode(const DeviceTable &lhs, const DeviceTable &rhs, uint64_t sc, uint64_t hr, AqeRuntimeDriver *aqe_opt) {
    aqe_decision_ = AqeRuntimeDriver::SelectAqeSetOpMode(SaturatingAddU64(lhs.row_count, rhs.row_count), sc, hr, phys_plan_.pipeline_stage_id, nullptr);
    EvalAqeBreaker(ObserveRuntimePair(lhs, rhs, hr), aqe_opt); return aqe_decision_;
}
void GpuSetOpSink::Finalize(DeviceId dev, TenzzaStream, PipelineBufferRegistry &reg) { PublishIfNeeded(dev, DrainMorselsToTable(), reg); }

// Single exhaustive switch over plan::SetOpDispatchKind.
DeviceTable GpuSetOpSink::Execute(const PipelineNodeExecCallback *ccb) {
    ScopedWssActivePlanGuard plan_guard(state_, &phys_plan_);
    DeviceTable lhs = ExecuteWssChildNode(state_, *node_.children[0], ccb), rhs = ExecuteWssChildNode(state_, *node_.children[1], ccb);
    EnsureHostTableUploadedToGpu(state_, lhs); EnsureHostTableUploadedToGpu(state_, rhs);
    ScopedStoreRefPinGuard setop_pin_l(lhs, nullptr), setop_pin_r(rhs, nullptr);
    EnsureCompactedOnGpu(lhs, state_.device_id); EnsureCompactedOnGpu(rhs, state_.device_id);
    const size_t ncols = node_.output_types.size();
    if (!ncols || lhs.columns.size() != ncols || rhs.columns.size() != ncols)
        throw InternalException("[OWNER:PLANNER_LOWER] Set operation input and output widths do not match");
    for (size_t c = 0u; c < ncols; ++c) {
        CheckNonBinaryCollationInTypeOrThrow(node_.output_types[c]);
        if (lhs.columns[c].logical_type != node_.output_types[c]) lhs.columns[c] = CastColumnOnGpu(state_, lhs.columns[c], node_.output_types[c]);
        if (rhs.columns[c].logical_type != node_.output_types[c]) rhs.columns[c] = CastColumnOnGpu(state_, rhs.columns[c], node_.output_types[c]);
    }
    TenzzaSetOpKind kind = TENZZA_SETOP_UNION;
    if (!TryMapSetOpKind(node_.original_type, node_.setop_all, kind)) throw NotImplementedException("Unsupported SQL set operation kind");
    const bool t1 = IsWssTier1Base(state_, &phys_plan_);
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state_.device_id);
    active_dispatch_ = ResolveSetOpDispatch(state_, phys_plan_, kind);

    auto run_general_or_partitioned = [&](bool allow_u32_lower, bool force_part) -> DeviceTable {
        DeviceTable lk = ShareTable(lhs), rk = ShareTable(rhs);
        bool any_input_varchar = false, any_remaining_varchar = false;
        for (size_t c = 0u; c < ncols; ++c) {
            if (lhs.columns[c].dtype != TENZZA_DTYPE_VARCHAR) continue;
            any_input_varchar = true; DeviceColumn lu32, ru32;
            if (allow_u32_lower && !t1 && LowerSharedVarcharKeyToU32SetOp(state_, lhs.columns[c], rhs.columns[c], lu32, ru32)) { lk.columns[c] = std::move(lu32); rk.columns[c] = std::move(ru32); }
            else any_remaining_varchar = true;
        }
        const uint64_t cap = SaturatingAddU64(lhs.row_count, rhs.row_count);
        const SetOpDispatchKind prev_dispatch = active_dispatch_;
        const AqePartitionModeDecision sdec = SelectNextMode(lhs, rhs, SaturatingMulU64(cap, any_remaining_varchar ? 160ULL : 40ULL), hr, aqe_driver_opt_);
        const bool hr_known = (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown);
        const bool v_part = any_remaining_varchar && cap > 2097152ULL && (cap > 4000000ULL || (hr_known && (hr == 0ULL || SaturatingMulU64(cap, 160ULL) > hr / 3ULL)));
        const bool f_part = !any_remaining_varchar && cap > 4000000ULL && hr_known && (hr == 0ULL || SaturatingMulU64(cap, 40ULL) > hr);
        const bool emit_part_aqe = !force_part && !aqe_breaker_triggered_ && prev_dispatch != SetOpDispatchKind::PartitionedSetOp;
        if (force_part || v_part || f_part || (sdec.use_partitioned && cap > 2097152ULL)) {
            lk = DeviceTable(); rk = DeviceTable(); DeviceTable pout;
            if (ExecutePartitionedVarcharSetOp(state_, node_, phys_plan_, kind, lhs, rhs, pout, any_input_varchar, emit_part_aqe, ToString(prev_dispatch))) return pout;
            lk = ShareTable(lhs); rk = ShareTable(rhs);
        }
        DeviceBuffer d_side, d_ids; uint64_t out_n = 0ULL;
        try { RunSingleSetOpDispatch(state_, node_, kind, lhs, rhs, lk, rk, d_side, d_ids, out_n); }
        catch (const FlatVarcharOverflowException &) {
            lk = DeviceTable(); rk = DeviceTable(); d_side.Reset(); d_ids.Reset(); DeviceTable pout;
            if (any_remaining_varchar && ExecutePartitionedVarcharSetOp(state_, node_, phys_plan_, kind, lhs, rhs, pout, true, !aqe_breaker_triggered_ && prev_dispatch != SetOpDispatchKind::PartitionedSetOp, ToString(prev_dispatch))) return pout;
            throw;
        }
        lk = DeviceTable(); rk = DeviceTable();
        return MaterializeSetOpResultFromSideIds(state_, node_, lhs, rhs, std::move(d_side), std::move(d_ids), out_n);
    };

    switch (active_dispatch_) {
    case SetOpDispatchKind::UnionAllIndexedPreserve: {
        if (kind != TENZZA_SETOP_UNION_ALL) throw InternalException("[OWNER:OPTIMIZER_ROUTE] UnionAllIndexedPreserve dispatch requires UNION ALL");
        std::vector<DeviceTable> parts; parts.push_back(std::move(lhs)); parts.push_back(std::move(rhs));
        DeviceTable out = ConcatDeviceTablesOnGpu(state_, parts, node_.output_types, node_.output_bindings);
        state_.RecordVariant("setop.native_gpu", "native_set_op"); return out;
    }
    case SetOpDispatchKind::ZeroUnpackVNativeSetOp: {
        DeviceTable vn_out;
        if (ExecuteZeroUnpackVNativeSetOp(state_, node_, phys_plan_, kind, lhs, rhs, hr, vn_out)) return vn_out;
        return run_general_or_partitioned(true, false);
    }
    case SetOpDispatchKind::PartitionedSetOp: return run_general_or_partitioned(false, true);
    case SetOpDispatchKind::StandardSetOp: return run_general_or_partitioned(!t1, false);
    }
    throw InternalException("[OWNER:OPTIMIZER_ROUTE] Unhandled SetOpDispatchKind in GpuSetOpSink");
}

DeviceTable GpuSetOpSink::ExecuteSetOp(ExecRuntimeState &s, const ExecNode &n, const PipelineNodeExecCallback *ccb, const PhysicalNodePlan *p) { return GpuSetOpSink(s, n, 0u, 0u, nullptr, p).Execute(ccb); }

} // namespace tenzza
} // namespace duckdb
