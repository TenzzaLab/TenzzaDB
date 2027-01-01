// SPDX-License-Identifier: Apache-2.0
// Native GPU Join SIP Pushdown (F5) and Intra-Query Scan/Filter CSE.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO static estimates (SC-19b); ZERO Try* (SC-19a).

#include "executor/ops_join_sip.hpp"
#include "executor/composite_keys.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "executor/table_cache_invalidation.hpp"

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/extended_op_classifiers.hpp"
#include "planner/fragment_pushdown.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_tzdb_format.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/date.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/timestamp.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace join_sink_detail;
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);
DeviceTable MakeEmptySipTable(const vector<LogicalType> &t, const vector<ColumnBinding> &b, int32_t d) { return MakeEmptyTableFromSchema(t, b, d); }
ScopedSipBloomFilter::~ScopedSipBloomFilter() {
    if (active) {
        const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
        if (api.join_bloom_destroy != nullptr) (void)api.join_bloom_destroy(&handle);
        active = false;
    }
}
bool NodeSubtreeContainsErrorFunc(const ExecNode &node) { return ast_analysis::NodeSubtreeContainsErrorFunc(node); }
bool IsUnfilteredBaseScanSubtreeAst(const ExecNode *node) {
    const ExecNode *cur = node;
    for (int hop = 0; hop < 4 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            const bool has_tf = (cur->table_filters != nullptr && !cur->table_filters->filters.empty()) ||
                (cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN && cur->direct_storage.table_filters != nullptr &&
                 !cur->direct_storage.table_filters->filters.empty());
            return !has_tf && cur->expressions.empty();
        }
        if (cur->kind == ExecNodeKind::PROJECTION && cur->children.size() == 1u && cur->children[0]) {
            cur = cur->children[0].get(); continue;
        }
        return false;
    }
    return false;
}
Value SignedI64ToTypedValue(int64_t v, const LogicalType &ltype) {
    switch (ltype.id()) {
    case LogicalTypeId::TINYINT: return Value::TINYINT(static_cast<int8_t>(v));
    case LogicalTypeId::SMALLINT: return Value::SMALLINT(static_cast<int16_t>(v));
    case LogicalTypeId::INTEGER: return Value::INTEGER(static_cast<int32_t>(v));
    case LogicalTypeId::BIGINT: return Value::BIGINT(v);
    case LogicalTypeId::DATE: return Value::DATE(date_t(static_cast<int32_t>(v)));
    case LogicalTypeId::TIMESTAMP: return Value::TIMESTAMP(timestamp_t(v));
    case LogicalTypeId::TIMESTAMP_TZ: return Value::TIMESTAMPTZ(timestamp_tz_t(v));
    case LogicalTypeId::DECIMAL: return Value::DECIMAL(v, DecimalType::GetWidth(ltype), DecimalType::GetScale(ltype));
    default: return Value::BIGINT(v);
    }
}
bool DownloadSingleRowValues(ExecRuntimeState &state, const DeviceTable &tbl, std::vector<Value> &vals_out) {
    vals_out.clear();
    if (tbl.row_count != 1ULL) return false;
    vector<LogicalType> types; types.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) types.push_back(tbl.columns[c].logical_type);
    ColumnDataCollection coll(state.exec_ctx.client, types); DownloadTableToCollection(state.exec_ctx.client, tbl, state.device_id, coll);
    if (coll.Count() != 1u) return false;
    ColumnDataScanState st; coll.InitializeScan(st); DataChunk chunk; coll.InitializeScanChunk(chunk);
    if (!coll.Scan(st, chunk) || chunk.size() != 1u) return false;
    vals_out.reserve(tbl.columns.size());
    for (size_t c = 0u; c < tbl.columns.size(); ++c) vals_out.push_back(chunk.GetValue(c, 0));
    return true;
}
DeviceTable ApplyGpuProjectionOnVram(ExecRuntimeState &state, const ExecNode &proj, const DeviceTable &stage) {
    ScopedJoinActivePlanGuard proj_plan(state, &proj.phys_plan);
    if (stage.row_count == 0ULL) return MakeEmptyTableFromSchema(proj.output_types, proj.output_bindings, state.device_id);
    DeviceTable next_stage; next_stage.row_count = stage.row_count; next_stage.device_id = state.device_id;
    next_stage.bindings = proj.output_bindings; next_stage.columns.reserve(proj.expressions.size());
    bool all_shared = true;
    for (size_t e = 0u; e < proj.expressions.size(); ++e) {
        CheckNonBinaryCollationOrThrow(*proj.expressions[e]); const Expression &expr = *proj.expressions[e]; idx_t pass_slot = 0;
        bool shared = false;
        if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
            shared = (cr.depth == 0 && stage.FindColumnByBinding(cr.binding, pass_slot));
        } else if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            pass_slot = expr.Cast<BoundReferenceExpression>().index; shared = true;
        }
        if (shared && pass_slot < stage.columns.size() &&
            stage.columns[pass_slot].logical_type == expr.return_type && (e >= proj.output_types.size() ||
             stage.columns[pass_slot].logical_type == proj.output_types[e])) {
            next_stage.columns.push_back(ShareColumn(stage.columns[pass_slot]));
            continue;
        }
            if (stage.has_filter_bitmask) { DeviceTable c = CompactFilteredTableOnGpu(stage, state.device_id); return ApplyGpuProjectionOnVram(state, proj, c); }
        all_shared = false;
        DeviceColumn ec = EvaluateExprOnGpu(state, stage, expr, ExprLoweringSite::PROJECTION);
        if (e < proj.output_types.size() && ec.logical_type != proj.output_types[e]) ec = CastColumnOnGpu(state, ec, proj.output_types[e]);
        next_stage.columns.push_back(std::move(ec));
    }
    if (all_shared && stage.has_filter_bitmask) ShareFilterBitmaskMeta(stage, next_stage);
    return next_stage;
}
void AppendSideProjectedCols(const DeviceTable &src, const vector<idx_t> &proj_map, DeviceTable &dst) {
    AppendProjectedClonedCols(src, proj_map, dst.device_id, dst);
}

namespace {

TzdbGpuColSpec ToGpuColSpec(const SipTzdbColSpec &s) {
    return TzdbGpuColSpec(StorageIndex(s.is_row_id ? 0u : s.tzdb_col_idx), s.tzdb_col_idx, s.logical_type, s.dtype, s.is_varchar, s.is_row_id);
}
std::vector<TzdbGpuColSpec> ToGpuColSpecs(const std::vector<SipTzdbColSpec> &cols) {
    std::vector<TzdbGpuColSpec> out; out.reserve(cols.size());
    for (size_t i = 0u; i < cols.size(); ++i) out.push_back(ToGpuColSpec(cols[i]));
    return out;
}
void ApplyGpuFilterCompactSip(ExecRuntimeState &state, DeviceTable &tbl, const vector<unique_ptr<Expression>> &preds) {
    ScopedJoinActivePlanGuard flt_plan(state, nullptr);
    if (tbl.row_count == 0ULL || preds.empty()) return;
    auto eval_pred = [&]() {
        DeviceColumn pc = EvaluateConjunctionOnGpu(state, tbl, preds, ExprLoweringSite::WHERE_FILTER);
        if (pc.dtype != TENZZA_DTYPE_BOOL) pc = CastColumnOnGpu(state, pc, LogicalType::BOOLEAN);
        return pc;
    };
    DeviceColumn pred_col;
    if (tbl.has_filter_bitmask) {
        try { pred_col = eval_pred(); }
        catch (const OutOfRangeException &) { EnsureCompactedOnGpu(tbl, state.device_id); if (tbl.row_count == 0ULL) return; pred_col = eval_pred(); }
        catch (const ConversionException &) { EnsureCompactedOnGpu(tbl, state.device_id); if (tbl.row_count == 0ULL) return; pred_col = eval_pred(); }
        catch (const InvalidInputException &) { EnsureCompactedOnGpu(tbl, state.device_id); if (tbl.row_count == 0ULL) return; pred_col = eval_pred(); }
        catch (const FlatVarcharOverflowException &) { EnsureCompactedOnGpu(tbl, state.device_id); if (tbl.row_count == 0ULL) return; pred_col = eval_pred(); }
    } else {
        pred_col = eval_pred();
    }
    DeviceBuffer new_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    if (tbl.has_filter_bitmask && !tbl.filter_bitmask.Empty()) {
        new_bits = IntersectBitmasksOnGpu(tbl.filter_bitmask, new_bits, tbl.row_count, state.device_id);
    }
    tbl.has_filter_bitmask = true; tbl.filter_bitmask = std::move(new_bits);
    tbl.has_filter_surviving_count = false; tbl.filter_surviving_count = 0ULL; tbl.filter_surviving_row_ids.Reset();
}
void RecordPrunedAllTzdbRgs(const SipProbeTzdbPlan *active_tz) {
    if (active_tz == nullptr) return;
    SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(active_tz->tz->transport_kind()));
    if (active_tz->tz->rg_count() > 0u) AddStorageRgPruned(static_cast<int64_t>(active_tz->tz->rg_count()));
}

bool CanColdLoadPrunedRgs(ExecRuntimeState &state, const TzdbTableHandle &tz, const std::vector<TzdbGpuColSpec> &gspecs,
                          const std::vector<uint32_t> &rgs, uint64_t rows) {
    const bool selective_rg_ratio = (rgs.size() * 4u <= static_cast<size_t>(tz.rg_count()));
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool hr_known = (hr != std::numeric_limits<uint64_t>::max());
    const bool small_surviving = (rows <= 250000ULL) || (rows <= 2000000ULL && selective_rg_ratio);
    bool full_table_exceeds_vram = false;
    if (!small_surviving && selective_rg_ratio && hr_known) {
        uint64_t full_compressed_est = 0ULL;
        std::unordered_set<uint32_t> seen_cidxs;
        for (size_t i = 0u; i < gspecs.size(); ++i) {
            if (gspecs[i].is_row_id || gspecs[i].cidx >= tz.num_cols()) continue;
            if (!seen_cidxs.insert(gspecs[i].cidx).second) continue;
            const uint64_t col_est = EstimateTzdbFullColGpuBytesStorage(tz, gspecs[i].cidx, gspecs[i].is_varchar, false);
            if (col_est == std::numeric_limits<uint64_t>::max() ||
                full_compressed_est > std::numeric_limits<uint64_t>::max() - col_est) {
                full_compressed_est = std::numeric_limits<uint64_t>::max();
                break;
            }
            full_compressed_est += col_est;
        }
        full_table_exceeds_vram = (full_compressed_est > hr / 2ULL);
    }
    if (!small_surviving && !full_table_exceeds_vram) return false;
    return !hr_known || (hr > 0ULL && EstimateTzdbRgsColdGpuBytes(tz, gspecs, rgs, rows) <= hr / 2ULL);
}
#ifdef TENZZA_PACKED_VARCHAR_130
bool ResolveResidentSipSource(ExecRuntimeState &state, const SipProbeTzdbPlan &plan, const std::vector<TzdbGpuColSpec> &gspecs,
                              StoreScanSource &rsrc, std::vector<TenzzaColumnStorageKind> &rkinds) {
    return plan.scan_node && plan.tz && ResolveStoreScanSource(state, *plan.scan_node, rsrc) &&
           rsrc.tz && rsrc.table_hash == plan.tz->table_hash() && rsrc.total_rows == plan.tz->total_rows() &&
           CheckTzdbColsResidentStorage(rsrc.store, rsrc.table_hash, rsrc.total_rows, gspecs, rkinds);
}
#endif
bool IsPurePassthroughProjChain(const SipProbeTzdbPlan &plan, const ExecNode &scan_node) {
    vector<ColumnBinding> cb = scan_node.output_bindings; vector<LogicalType> ct = scan_node.output_types;
    for (size_t p = plan.proj_chain.size(); p > 0u; --p) {
        const ExecNode &proj = *plan.proj_chain[p - 1u];
        for (size_t e = 0u; e < proj.expressions.size(); ++e) {
            if (!proj.expressions[e]) return false;
            const Expression &ex = *proj.expressions[e]; idx_t sl = ct.size();
            if (ex.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &cr = ex.Cast<BoundColumnRefExpression>(); if (cr.depth != 0) return false;
                for (size_t b = 0u; b < cb.size(); ++b) if (cb[b] == cr.binding) { sl = b; break; }
            } else if (ex.GetExpressionClass() == ExpressionClass::BOUND_REF) sl = ex.Cast<BoundReferenceExpression>().index;
            else return false;
            if (sl >= ct.size() || ct[sl] != ex.return_type || (e < proj.output_types.size() && ct[sl] != proj.output_types[e])) return false;
        }
        cb = proj.output_bindings; ct = proj.output_types;
    }
    return true;
}

// Pure structural & storage-metadata probe/build side selection for build-first SIP
// (ZERO static planner estimates; runtime AQE still swaps INNER sides on measured counts).
void ResolveBuildFirstSipSides(const ExecNode &node, bool has_tz0, const SipProbeTzdbPlan &tz0,
                               bool has_tz1, const SipProbeTzdbPlan &tz1,
                               size_t &probe_side_out, size_t &build_side_out) {
    probe_side_out = 0u; build_side_out = 1u;
    if (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI) {
        probe_side_out = 1u; build_side_out = 0u;
        return;
    }
    if (node.join_type != JoinType::INNER ||
        (node.phys_plan.cost_selected && !node.phys_plan.aqe_fallback.allow_side_swap)) {
        return;
    }
    const uint32_t red0 = ast_analysis::EstimateSipReductionScore(node.children[0].get());
    const uint32_t red1 = ast_analysis::EstimateSipReductionScore(node.children[1].get());
    const bool multi_rg_tz0 = has_tz0 && tz0.tz != nullptr && tz0.tz->rg_count() >= 2u;
    const bool multi_rg_tz1 = has_tz1 && tz1.tz != nullptr && tz1.tz->rg_count() >= 2u;
    bool swap_to_p1 = false;
    if (multi_rg_tz1 && !multi_rg_tz0) {
        swap_to_p1 = true;
    } else if (multi_rg_tz0 && multi_rg_tz1) {
        const uint64_t r0 = tz0.tz->total_rows(), r1 = tz1.tz->total_rows();
        swap_to_p1 = (r1 > r0) || (r1 == r0 && (node.phys_plan.cost_selected ? node.phys_plan.swap_join_sides : (red0 > red1)));
    } else if (!multi_rg_tz0 && !multi_rg_tz1) {
        swap_to_p1 = node.phys_plan.cost_selected ? node.phys_plan.swap_join_sides : (red0 > red1);
    }
    if (swap_to_p1) { probe_side_out = 1u; build_side_out = 0u; }
}
} // namespace

bool ExtractBuildKeyMinMaxOnGpu(ExecRuntimeState &state, const DeviceColumn &key_col, bool want_minmax, SipBuildKeyBounds &out) {
    out = SipBuildKeyBounds();
    if (key_col.row_count == 0ULL) return true;
    if (key_col.logical_type.id() == LogicalTypeId::SQLNULL) { out.has_null = true; return true; }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasGroupedAgg()) return false;
    DeviceTable tbl; tbl.row_count = key_col.row_count; tbl.device_id = state.device_id; DeviceColumn work_col = ShareColumn(key_col);
    if (work_col.IsStoreRef() && (state.device_id != 0 || work_col.dtype == TENZZA_DTYPE_I128 || work_col.IsIndexedStoreRef())) {
        EnsureFlatOnGpu(work_col, state.device_id);
    }
    const TenzzaDType kdt = work_col.dtype; const LogicalType ltype = work_col.logical_type;
    uint64_t vcap = (kdt == TENZZA_DTYPE_VARCHAR) ? std::max<uint64_t>(256ULL, work_col.IsFlat() ? work_col.byte_count : 4096ULL) : 0ULL;
    tbl.columns.push_back(std::move(work_col));
    const bool do_minmax = want_minmax && (kdt != TENZZA_DTYPE_BOOL) && ltype.id() != LogicalTypeId::INTERVAL && ltype.id() != LogicalTypeId::TIME_TZ;
    TenzzaAggSpec aggs[3];
    std::memset(aggs, 0, sizeof(aggs)); aggs[0].agg_op = TENZZA_AGG_OP_COUNT; uint32_t num_aggs = 1u;
    if (do_minmax) { aggs[1].agg_op = TENZZA_AGG_OP_MIN; aggs[2].agg_op = TENZZA_AGG_OP_MAX; num_aggs = 3u; }
    TenzzaAggPlanDesc plan{};
    plan.variant_hint = TENZZA_AGG_VARIANT_A0_TREE_RLE; plan.num_aggs = num_aggs;
    plan.order_by_agg_idx = std::numeric_limits<uint32_t>::max(); plan.aggs = aggs; std::vector<TenzzaColumnView> in_views;
    const TenzzaTableDesc in_desc = tbl.BuildTableDesc(in_views); DeviceTable res_tbl;
    res_tbl.row_count = 1ULL; res_tbl.device_id = state.device_id;
    for (int attempt = 0; attempt < 2; ++attempt) {
        res_tbl.columns.clear();
        res_tbl.columns.push_back(AllocateDeviceColumn(LogicalType::BIGINT, TENZZA_DTYPE_I64, 1ULL, 0ULL, true, state.device_id));
        if (do_minmax) {
            const uint64_t vb = (kdt == TENZZA_DTYPE_VARCHAR) ? vcap : 0ULL;
            res_tbl.columns.push_back(AllocateDeviceColumn(ltype, kdt, 1ULL, vb, true, state.device_id));
            res_tbl.columns.push_back(AllocateDeviceColumn(ltype, kdt, 1ULL, vb, true, state.device_id));
        }
        std::vector<TenzzaColumnView> out_views(num_aggs);
        for (uint32_t a = 0u; a < num_aggs; ++a) out_views[a] = res_tbl.columns[a].MakeMutableView();
        TenzzaAggResultDesc res_desc{};
        res_desc.capacity_groups = 1ULL; res_desc.out_agg_cols = &out_views[0];
        const int32_t rc = api.agg_eval(&in_desc, &plan, &res_desc, state.device_id);
        if (rc == TENZZA_AGG_ERR_BUFFER_TOO_SMALL && do_minmax && kdt == TENZZA_DTYPE_VARCHAR && attempt == 0) {
            vcap = std::max<uint64_t>(vcap * 2ULL, std::max<uint64_t>(out_views[1].byte_count, out_views[2].byte_count) + 64ULL);
            continue;
        }
        if (rc != TENZZA_AGG_OK) return false;
        state.RecordKernelLaunch(1ULL);
        for (uint32_t a = 0u; a < num_aggs; ++a) {
            res_tbl.columns[a].row_count = out_views[a].row_count; res_tbl.columns[a].byte_count = out_views[a].byte_count;
            res_tbl.columns[a].has_nulls = (out_views[a].has_nulls != 0u);
        }
        break;
    }
    std::vector<Value> row_vals;
    if (!DownloadSingleRowValues(state, res_tbl, row_vals) || row_vals.size() < num_aggs) return false;
    const int64_t non_null_cnt = row_vals[0].GetValue<int64_t>();
    out.has_non_null = (non_null_cnt > 0LL); out.has_null = (static_cast<uint64_t>(non_null_cnt) < key_col.row_count);
    if (do_minmax && out.has_non_null && !row_vals[1].IsNull() && !row_vals[2].IsNull()) {
        bool finite_ok = true;
        if (ltype.id() == LogicalTypeId::FLOAT) {
            finite_ok = !std::isnan(FloatValue::Get(row_vals[1])) && !std::isnan(FloatValue::Get(row_vals[2]));
        } else if (ltype.id() == LogicalTypeId::DOUBLE) {
            finite_ok = !std::isnan(DoubleValue::Get(row_vals[1])) && !std::isnan(DoubleValue::Get(row_vals[2]));
        }
        if (finite_ok) { out.min_val = row_vals[1]; out.max_val = row_vals[2]; out.has_bounds = true; }
    }
    return true;
}

bool LoadPrunedTzdbProbeTable(ExecRuntimeState &state, const SipProbeTzdbPlan &plan,
                              const std::vector<uint32_t> &surviving_rgs, DeviceTable &probe_out) {
    uint64_t total_rows = 0ULL;
    for (size_t i = 0u; i < surviving_rgs.size(); ++i) total_rows += static_cast<uint64_t>(plan.tz->row_count(surviving_rgs[i]));
    if (total_rows == 0ULL) {
        const ExecNode &root = !plan.proj_chain.empty() ? *plan.proj_chain.front()
                                     : (!plan.filter_chain.empty() ? *plan.filter_chain.front() : *plan.scan_node);
        probe_out = MakeEmptyTableFromSchema(root.output_types, root.output_bindings, state.device_id);
        return true;
    }
    DeviceTable batch_raw; const ExecNode &scan_node = *plan.scan_node;
    const std::vector<TzdbGpuColSpec> gspecs = ToGpuColSpecs(plan.batch_cols);
    std::unique_ptr<ScopedStoreRefPinGuard> res_pin;
    bool loaded_resident = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    StoreScanSource rsrc; std::vector<TenzzaColumnStorageKind> rkinds;
    if (ResolveResidentSipSource(state, plan, gspecs, rsrc, rkinds)) {
        const bool has_flt = (scan_node.table_filters && !scan_node.table_filters->filters.empty()) ||
                             !scan_node.expressions.empty() || !plan.filter_chain.empty();
        bool has_cast = false;
        for (size_t i = 0u; !has_cast && i < plan.scan_out_rel_cols.size() && i < scan_node.output_types.size(); ++i)
            has_cast = (plan.batch_cols[plan.rel_to_batch_slot.at(plan.scan_out_rel_cols[i])].logical_type != scan_node.output_types[i]);
        const bool can_lazy = !has_flt && !has_cast && IsPurePassthroughProjChain(plan, scan_node);
        bool used_lazy = false; DeviceBuffer span_bm;
        if (!SliceResidentTzdbRgsToDeviceCols(*plan.tz, rsrc.store, rsrc.table_hash, rsrc.total_rows, gspecs,
                surviving_rgs, total_rows, state.device_id, can_lazy, QueryLiveArbitratorHeadroomBytes(state.device_id),
                batch_raw.columns, used_lazy, span_bm)) return false;
        batch_raw.device_id = state.device_id; batch_raw.row_count = used_lazy ? rsrc.total_rows : total_rows;
        if (used_lazy) {
            batch_raw.has_filter_bitmask = batch_raw.has_filter_surviving_count = true;
            batch_raw.filter_bitmask = std::move(span_bm); batch_raw.filter_surviving_count = total_rows;
        }
        res_pin.reset(new ScopedStoreRefPinGuard(batch_raw, nullptr));
        if (!CheckTzdbColsResidentStorage(rsrc.store, rsrc.table_hash, rsrc.total_rows, gspecs, rkinds)) return false;
        state.RecordKernelLaunch(1ULL); loaded_resident = true;
    }
#endif
    if (!loaded_resident) {
        if (!CanColdLoadPrunedRgs(state, *plan.tz, gspecs, surviving_rgs, total_rows)) return false;
        batch_raw.row_count = total_rows; batch_raw.device_id = state.device_id; batch_raw.columns.reserve(gspecs.size());
        for (size_t c = 0u; c < gspecs.size(); ++c) {
            DeviceColumn col; if (!LoadTzdbColumnRgsToGpu(*plan.tz, gspecs[c], surviving_rgs, total_rows, state.device_id, col)) return false;
            batch_raw.columns.push_back(std::move(col));
        }
        AddStorageRgLoaded(static_cast<int64_t>(surviving_rgs.size())); state.RecordKernelLaunch(1ULL);
    }
    if (scan_node.table_filters && !scan_node.table_filters->filters.empty()) {
        vector<unique_ptr<Expression>> tf_exprs;
        for (const auto &entry : scan_node.table_filters->filters) {
            if (!entry.second) continue;
            const size_t bslot = plan.rel_to_batch_slot.at(entry.first);
            unique_ptr<Expression> ref = make_uniq<BoundReferenceExpression>(plan.batch_cols[bslot].logical_type, bslot);
            tf_exprs.push_back(entry.second->ToExpression(*ref));
        }
        ApplyGpuFilterCompactSip(state, batch_raw, tf_exprs);
    }
    DeviceTable stage;
    const size_t n_scan_out = plan.scan_out_rel_cols.size();
    auto build_stage_cols = [&]() {
        stage = DeviceTable(); stage.row_count = batch_raw.row_count; stage.device_id = state.device_id; stage.bindings = scan_node.output_bindings;
        ShareFilterBitmaskMeta(batch_raw, stage);
        stage.columns.reserve(n_scan_out);
        for (size_t i = 0u; i < n_scan_out; ++i) {
            const size_t bslot = plan.rel_to_batch_slot.at(plan.scan_out_rel_cols[i]);
            DeviceColumn c = ShareColumn(batch_raw.columns[bslot]);
            if (i < scan_node.output_types.size() && c.logical_type != scan_node.output_types[i]) {
                c = CastColumnOnGpu(state, c, scan_node.output_types[i]);
            }
            stage.columns.push_back(std::move(c));
        }
    };
    if (batch_raw.has_filter_bitmask) {
        try { build_stage_cols(); }
        catch (const OutOfRangeException &) { EnsureCompactedOnGpu(batch_raw, state.device_id); build_stage_cols(); }
        catch (const ConversionException &) { EnsureCompactedOnGpu(batch_raw, state.device_id); build_stage_cols(); }
        catch (const InvalidInputException &) { EnsureCompactedOnGpu(batch_raw, state.device_id); build_stage_cols(); }
        catch (const FlatVarcharOverflowException &) { EnsureCompactedOnGpu(batch_raw, state.device_id); build_stage_cols(); }
    } else {
        build_stage_cols();
    }
    if (!scan_node.expressions.empty()) ApplyGpuFilterCompactSip(state, stage, scan_node.expressions);
    for (size_t f = plan.filter_chain.size(); f > 0u; --f) {
        const ExecNode &flt = *plan.filter_chain[f - 1u]; ApplyGpuFilterCompactSip(state, stage, flt.expressions);
        if (!flt.projection_map.empty()) {
            DeviceTable mapped; mapped.row_count = stage.row_count; mapped.device_id = state.device_id; mapped.bindings = flt.output_bindings;
            ShareFilterBitmaskMeta(stage, mapped);
            AppendProjectedClonedCols(stage, flt.projection_map, state.device_id, mapped); stage = std::move(mapped);
        } else { stage.bindings = flt.output_bindings; }
    }
    for (size_t p = plan.proj_chain.size(); p > 0u; --p) stage = ApplyGpuProjectionOnVram(state, *plan.proj_chain[p - 1u], stage);
    probe_out = std::move(stage);
    return true;
}

bool PruneTzdbProbeWithBuildBounds(ExecRuntimeState &state, const SipProbeTzdbPlan &active_tz,
                                   const std::vector<const Expression *> &probe_key_exprs, const std::vector<uint8_t> &is_ndf_flags,
                                   const std::vector<SipBuildKeyBounds> &key_bounds, DeviceTable &probe_out, bool &all_pruned_out) {
    all_pruned_out = false;
    if (!active_tz.valid || !active_tz.tz || active_tz.tz->rg_count() < 1u) return false;
    std::vector<ast_analysis::SipKeyRangeCheck> checks;
    for (size_t e = 0u; e < probe_key_exprs.size(); ++e) {
        if (!probe_key_exprs[e] || (!key_bounds[e].has_bounds && !key_bounds[e].has_null) ||
            probe_key_exprs[e]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) continue;
        const auto &cr = probe_key_exprs[e]->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) continue;
        const uint64_t pk = PackSipBindingKey(cr.binding); auto it = active_tz.root_bind_to_tzdb_col.find(pk);
        if (it == active_tz.root_bind_to_tzdb_col.end()) continue;
        ast_analysis::SipKeyRangeCheck chk; chk.tzdb_col_idx = it->second; chk.col_type = active_tz.root_bind_to_type.at(pk);
        chk.is_ndf = (is_ndf_flags[e] != 0u); chk.has_bounds = key_bounds[e].has_bounds; chk.has_null = key_bounds[e].has_null;
        chk.min_val = key_bounds[e].min_val; chk.max_val = key_bounds[e].max_val; checks.push_back(std::move(chk));
    }
    if (checks.empty()) return false;
    const std::vector<TzdbGpuColSpec> gspecs = ToGpuColSpecs(active_tz.batch_cols);
    const uint32_t total_rgs = active_tz.tz->rg_count(); std::vector<uint32_t> surviving_rgs; uint32_t pruned_rgs = 0u;
    ast_analysis::PruneTzdbRgsWithBuildRanges(*active_tz.tz, *active_tz.scan_node, gspecs, active_tz.rel_to_batch_slot, checks, surviving_rgs, pruned_rgs);
    if (pruned_rgs == 0u) return false;
    if (surviving_rgs.empty()) {
        SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(active_tz.tz->transport_kind()));
        AddStorageRgPruned(static_cast<int64_t>(pruned_rgs)); all_pruned_out = true; return true;
    }
    uint64_t surviving_rows = 0ULL;
    for (size_t i = 0u; i < surviving_rgs.size(); ++i) surviving_rows += static_cast<uint64_t>(active_tz.tz->row_count(surviving_rgs[i]));
    bool all_res = false;
#ifdef TENZZA_PACKED_VARCHAR_130
    StoreScanSource rsrc; std::vector<TenzzaColumnStorageKind> rkinds;
    all_res = ResolveResidentSipSource(state, active_tz, gspecs, rsrc, rkinds);
#endif
    const bool allow_prune = all_res
        ? (surviving_rgs.size() < static_cast<size_t>(total_rgs) && surviving_rows * 4ULL < active_tz.tz->total_rows() * 3ULL)
        : CanColdLoadPrunedRgs(state, *active_tz.tz, gspecs, surviving_rgs, surviving_rows);
    if (!allow_prune || !LoadPrunedTzdbProbeTable(state, active_tz, surviving_rgs, probe_out)) return false;
    SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(active_tz.tz->transport_kind()));
    AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
    return true;
}

bool CanDirectCoreProbeFilterMask(const ExecNode &node, size_t probe_side, const std::string &forced_variant) {
    bool forced_non_core = false;
    if (!forced_variant.empty()) { int32_t hint = TENZZA_JOIN_VARIANT_AUTO; forced_non_core = TryParseForcedJoinVariant(forced_variant, hint) && !IsCoreJoinVariant(hint); }
    return ast_analysis::CanDirectCoreProbeFilterMask(node, probe_side, forced_non_core);
}

bool AreScanFilterSubplansIdentical(ExecRuntimeState &state, const ExecNode &lhs_node, const ExecNode &rhs_node) {
    ast_analysis::ScanFilterSubplanSig sl, sr;
    if (!ast_analysis::ExtractScanFilterSubplanSig(state.exec_ctx.client, lhs_node, sl) ||
        !ast_analysis::ExtractScanFilterSubplanSig(state.exec_ctx.client, rhs_node, sr) ||
        sl.table_identity == nullptr || sl.table_identity != sr.table_identity ||
        sl.is_tzdb != sr.is_tzdb || sl.canonical_preds != sr.canonical_preds) return false;
    std::vector<size_t> m; return ast_analysis::MapSubsetCols(sl, sr, m) || ast_analysis::MapSubsetCols(sr, sl, m);
}

bool ExecuteIdenticalScanFilterPair(ExecRuntimeState &state, const ExecNode &lhs_node,
                                    const ExecNode &rhs_node, DeviceTable &lhs_out, DeviceTable &rhs_out) {
    ast_analysis::ScanFilterSubplanSig sl, sr;
    if (!ast_analysis::ExtractScanFilterSubplanSig(state.exec_ctx.client, lhs_node, sl) ||
        !ast_analysis::ExtractScanFilterSubplanSig(state.exec_ctx.client, rhs_node, sr) ||
        sl.table_identity == nullptr || sl.table_identity != sr.table_identity ||
        sl.is_tzdb != sr.is_tzdb || sl.canonical_preds != sr.canonical_preds) return false;
    std::vector<size_t> sub_map; bool lhs_is_super = false;
    if (ast_analysis::MapSubsetCols(sl, sr, sub_map)) lhs_is_super = true;
    else if (!ast_analysis::MapSubsetCols(sr, sl, sub_map)) return false;
    auto derive = [&](const DeviceTable &sup_tbl, const ExecNode &sub_node) -> DeviceTable {
        DeviceTable sub_tbl; sub_tbl.row_count = sup_tbl.row_count; sub_tbl.device_id = sup_tbl.device_id;
        sub_tbl.bindings = sub_node.output_bindings; sub_tbl.columns.reserve(sub_map.size());
        for (size_t i = 0u; i < sub_map.size(); ++i) sub_tbl.columns.push_back(ShareColumn(sup_tbl.columns[sub_map[i]]));
        ShareFilterBitmaskMeta(sup_tbl, sub_tbl); return sub_tbl;
    };
    if (lhs_is_super) {
        lhs_out = ExecuteJoinChildNode(state, lhs_node); EnsureHostTableUploadedToGpu(state, lhs_out);
        if (lhs_out.columns.size() != sl.out_phys_cols.size()) {
            ScopedStoreRefPinGuard lhs_pin(lhs_out, nullptr);
            rhs_out = ExecuteJoinChildNode(state, rhs_node); EnsureHostTableUploadedToGpu(state, rhs_out);
        } else rhs_out = derive(lhs_out, rhs_node);
    } else {
        rhs_out = ExecuteJoinChildNode(state, rhs_node); EnsureHostTableUploadedToGpu(state, rhs_out);
        if (rhs_out.columns.size() != sr.out_phys_cols.size()) {
            ScopedStoreRefPinGuard rhs_pin(rhs_out, nullptr);
            lhs_out = ExecuteJoinChildNode(state, lhs_node); EnsureHostTableUploadedToGpu(state, lhs_out);
        } else lhs_out = derive(rhs_out, lhs_node);
    }
    return true;
}

bool CanExecuteSipHashJoin(ExecRuntimeState &state, const ExecNode &node) {
    if (node.phys_plan.cost_selected && !node.phys_plan.aqe_fallback.allow_runtime_sip) return false;
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_conditions.empty() ||
        node.join_conditions.size() > TENZZA_JOIN_MAX_KEYS || !state.forced_variant.empty()) { return false; }
    if (node.join_type != JoinType::INNER && node.join_type != JoinType::SEMI &&
        node.join_type != JoinType::RIGHT_SEMI && node.join_type != JoinType::ANTI &&
        node.join_type != JoinType::RIGHT_ANTI && node.join_type != JoinType::LEFT &&
        node.join_type != JoinType::RIGHT) { return false; }
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    if (!api.HasHashJoin() || !api.HasHashJoinProbeBloomBitmask()) return false;
    if (AreScanFilterSubplansIdentical(state, *node.children[0], *node.children[1])) return false;
    bool any_equi = false;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        if (!cond.left || !cond.right) return false;
        if (cond.comparison == ExpressionType::COMPARE_EQUAL || cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            if (cond.left->return_type != cond.right->return_type) return false;
            any_equi = true;
        }
    }
    return any_equi;
}

// ============================================================================
// F5: L2-Bounded Build-Side Bloom + Min/Max SIP Pushdown
// ============================================================================

namespace join_sink_detail {
std::shared_ptr<TzdbTableHandle> ResolveTzdbForScanNode(ExecRuntimeState &state, const ExecNode &scan_node) {
    return ast_analysis::ResolveTzdbHandleForScan(state.exec_ctx.client, scan_node);
}

bool ExecuteSipHashJoinWithOpts(ExecRuntimeState &state, const ExecNode &node, const JoinExecOptions *opts_opt, DeviceTable &out_table) {
    if (!CanExecuteSipHashJoin(state, node)) return false;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    std::vector<size_t> equi_cond_idxs; equi_cond_idxs.reserve(node.join_conditions.size());
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = node.join_conditions[k];
        CheckNonBinaryCollationOrThrow(*cond.left); CheckNonBinaryCollationOrThrow(*cond.right);
        if (cond.comparison == ExpressionType::COMPARE_EQUAL || cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            equi_cond_idxs.push_back(k);
        }
    }
    if (equi_cond_idxs.empty()) return false;
    SipProbeTzdbPlan tz_plan_0, tz_plan_1;
    const bool has_tz0 = AnalyzeSipProbeTzdbPlan(*node.children[0], tz_plan_0, &state.exec_ctx.client);
    const bool has_tz1 = AnalyzeSipProbeTzdbPlan(*node.children[1], tz_plan_1, &state.exec_ctx.client);
    size_t probe_side = 0u, build_side = 1u;
    ResolveBuildFirstSipSides(node, has_tz0, tz_plan_0, has_tz1, tz_plan_1, probe_side, build_side);
    const bool is_anti_join = (node.join_type == JoinType::ANTI || node.join_type == JoinType::RIGHT_ANTI);
    const bool is_semi_join = (node.join_type == JoinType::SEMI || node.join_type == JoinType::RIGHT_SEMI);
    const bool is_right_join = (node.join_type == JoinType::RIGHT);
    const bool can_prune_probe_rows = !is_anti_join && (node.join_type != JoinType::LEFT);
    const SipProbeTzdbPlan *active_tz = can_prune_probe_rows ? ((probe_side == 0u) ? (has_tz0 ? &tz_plan_0 : nullptr)
                                                   : (has_tz1 ? &tz_plan_1 : nullptr)) : nullptr;
    if (can_prune_probe_rows && NodeSubtreeContainsErrorFunc(*node.children[probe_side])) return false;
    auto finish_empty_sip = [&](bool prune_all) -> bool {
        if (prune_all) RecordPrunedAllTzdbRgs(active_tz);
        out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        return true;
    };
    auto finish_unmatched_probe_all = [&](const DeviceTable &btbl) -> bool {
        DeviceTable pt = ExecuteJoinChildNode(state, *node.children[probe_side]); EnsureHostTableUploadedToGpu(state, pt);
        ScopedStoreRefPinGuard pt_pin(pt, nullptr);
        if (pt.row_count == 0ULL) return finish_empty_sip(false);
        DeviceTable res; res.row_count = pt.row_count; res.device_id = state.device_id; res.bindings = node.output_bindings;
        ShareFilterBitmaskMeta(pt, res);
        if (is_anti_join) {
            AppendSideProjectedCols(pt, (probe_side == 0u) ? node.left_projection_map : node.right_projection_map, res);
        } else {
            AppendSideProjectedCols(pt, node.left_projection_map, res); const vector<idx_t> &bmap = node.right_projection_map;
            const size_t cnt = bmap.empty() ? btbl.columns.size() : bmap.size();
            for (size_t i = 0u; i < cnt; ++i) {
                const size_t c = bmap.empty() ? i : bmap[i];
                res.columns.push_back(MakeAllNullColumnOnGpu(btbl.columns[c].logical_type, pt.row_count, state.device_id));
            }
        }
        out_table = std::move(res);
        return true;
    };
    DeviceTable thin_build; DeviceBuffer d_build_orig_ids; uint64_t build_surv = 0ULL; bool use_thin_build = false;
    auto finish_no_probe_matches = [&](const DeviceTable &btbl, bool prune_all) -> bool {
        if (!is_right_join) return finish_empty_sip(prune_all);
        if (prune_all) RecordPrunedAllTzdbRgs(active_tz);
        const uint64_t b_out_rows = use_thin_build ? build_surv : btbl.row_count;
        if (b_out_rows == 0ULL) return finish_empty_sip(false);
        DeviceTable res; res.row_count = b_out_rows; res.device_id = state.device_id; res.bindings = node.output_bindings;
        const vector<LogicalType> &ltypes = node.children[0]->output_types;
        const size_t cnt = node.left_projection_map.empty() ? ltypes.size() : node.left_projection_map.size();
        for (size_t i = 0u; i < cnt; ++i) {
            const size_t c = node.left_projection_map.empty() ? i : node.left_projection_map[i];
            res.columns.push_back(MakeAllNullColumnOnGpu(ltypes[c], b_out_rows, state.device_id));
        }
        if (use_thin_build) {
            DeviceTable rpart = GatherTableProjected(btbl, node.right_projection_map, &d_build_orig_ids,
                                                     d_build_orig_ids.As<int32_t>(), build_surv, false, state.device_id, false);
            for (size_t i = 0u; i < rpart.columns.size(); ++i) res.columns.push_back(std::move(rpart.columns[i]));
            res.lineage = std::move(rpart.lineage);
        } else {
            AppendSideProjectedCols(btbl, node.right_projection_map, res);
        }
        out_table = std::move(res);
        return true;
    };
    // 1. Materialize build side FIRST (measuring exact actual_build_rows -> DataFeatureTrust::BuildSideMeasured).
    DeviceTable build_table = ExecuteJoinChildNode(state, *node.children[build_side]); EnsureHostTableUploadedToGpu(state, build_table);
    if (build_table.has_filter_bitmask && (is_semi_join || is_anti_join) && !node.join_predicate && build_table.columns.size() >= 2u) {
        std::unordered_set<uint64_t> bkey_binds; bool bbinds_ok = true;
        for (size_t k = 0u; k < node.join_conditions.size() && bbinds_ok; ++k) {
            const Expression *be = (build_side == 0u) ? node.join_conditions[k].left.get() : node.join_conditions[k].right.get();
            if (!be || !CollectJoinColRefBindings(*be, bkey_binds)) bbinds_ok = false;
        }
        std::vector<size_t> keep_bcols;
        if (bbinds_ok && !bkey_binds.empty()) {
            for (size_t c = 0u; c < build_table.bindings.size() && c < build_table.columns.size(); ++c) {
                if (bkey_binds.count(PackSipBindingKey(build_table.bindings[c])) != 0u) keep_bcols.push_back(c);
            }
        }
        if (bbinds_ok && !keep_bcols.empty() && keep_bcols.size() < build_table.columns.size()) {
            DeviceTable slim; slim.row_count = build_table.row_count; slim.device_id = build_table.device_id;
            ShareFilterBitmaskMeta(build_table, slim);
            for (size_t i = 0u; i < keep_bcols.size(); ++i) {
                slim.bindings.push_back(build_table.bindings[keep_bcols[i]]);
                slim.columns.push_back(ShareColumn(build_table.columns[keep_bcols[i]]));
            }
            build_table = std::move(slim);
        }
    }
    ScopedStoreRefPinGuard build_pin(build_table, nullptr);
    if (build_table.has_filter_bitmask) {
        if (build_table.columns.size() >= 2u &&
            LateCompactMaskedJoinSide(state, node, build_side, build_table, thin_build, d_build_orig_ids, build_surv)) {
            use_thin_build = true;
        } else {
            EnsureCompactedOnGpu(build_table, state.device_id);
        }
    }
    const DeviceTable &eff_build_table = use_thin_build ? thin_build : build_table;
    JoinAqeBreakerDecision sip_breaker_dec; bool has_sip_breaker_dec = false;
    if (opts_opt != nullptr) {
        if (opts_opt->observed_build_rows_out != nullptr) *opts_opt->observed_build_rows_out = eff_build_table.row_count;
        if (opts_opt->aqe_driver_opt != nullptr || opts_opt->stats_sink_opt != nullptr) {
            JoinSinkProbeOperator op(state, node);
            sip_breaker_dec = op.SelectNextMode(eff_build_table, 0ULL, 16u, false, opts_opt->aqe_driver_opt, opts_opt->stats_sink_opt);
            has_sip_breaker_dec = true;
        }
    }
    if (eff_build_table.row_count == 0ULL) return can_prune_probe_rows ? finish_empty_sip(true) : finish_unmatched_probe_all(build_table);
    // 2. Build equi-key columns + L2-bounded Blocked Bloom + ZoneMap ONLY when Bloom or multi-RG ZoneMap is active.
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    const bool base_direct_probe_mask = CanDirectCoreProbeFilterMask(node, probe_side, state.forced_variant);
    const bool build_larger_than_tz = (active_tz != nullptr && eff_build_table.row_count >= active_tz->tz->total_rows());
    const bool want_tzdb_minmax = (active_tz != nullptr && active_tz->tz->rg_count() >= 2u && !build_larger_than_tz);
    ColumnBinding live_sip_scan_bind; bool can_push_live_sip = false;
    if (can_prune_probe_rows && equi_cond_idxs.size() == 1u &&
        node.join_conditions[equi_cond_idxs[0]].comparison == ExpressionType::COMPARE_EQUAL &&
        !IsJoinTier1Base(state, &node.phys_plan) && state.forced_variant.empty()) {
        const ExecJoinCondSpec &scond = node.join_conditions[equi_cond_idxs[0]];
        const Expression *sbexpr = (build_side == 0u) ? scond.left.get() : scond.right.get();
        const Expression *spexpr = (probe_side == 0u) ? scond.left.get() : scond.right.get();
        TenzzaDType skdt = TENZZA_DTYPE_VARCHAR;
        if (sbexpr != nullptr && sbexpr->return_type.id() != LogicalTypeId::INTERVAL &&
            TryMapLogicalTypeToBridgeDType(sbexpr->return_type, skdt) && IsScalarFixedSipKeyDType(skdt) &&
            spexpr != nullptr && TraceScalarProbeKeyToScanBinding(node.children[probe_side].get(), *spexpr,
                                                 live_sip_scan_bind, false, state.dag_cte_cache)) { can_push_live_sip = true; }
    }
    const bool is_tier1_sip = IsJoinTier1Base(state, &node.phys_plan);
    const bool build_is_filtered = !IsUnfilteredBaseScanSubtreeAst(node.children[build_side].get());
    const bool build_exceeds_l2 = ExceedsHardwareL2JoinBuildThreshold(
        hw, eff_build_table.row_count, static_cast<uint32_t>(equi_cond_idxs.size()));
    const bool t1_wide_bloom_cand = is_tier1_sip && build_is_filtered && can_prune_probe_rows &&
        state.forced_variant.empty() && active_tz == nullptr && !build_exceeds_l2 && eff_build_table.row_count <= 65536ULL;
    const bool sip_bloom_eligible = !build_larger_than_tz && (eff_build_table.row_count > 4096ULL) &&
        (build_exceeds_l2 || (build_is_filtered && can_push_live_sip) || t1_wide_bloom_cand);
    const bool build_bloom_pre = sip_bloom_eligible && can_push_live_sip;
    std::vector<DeviceColumn> build_key_cols; std::vector<TenzzaColumnView> build_key_views; std::vector<TenzzaJoinKeySpec> bloom_keys;
    ScopedSipBloomFilter bloom;
    std::vector<SipBuildKeyBounds> key_bounds(equi_cond_idxs.size());
    auto ensure_build_keys = [&]() {
        if (!bloom_keys.empty()) return;
        build_key_cols.reserve(equi_cond_idxs.size()); build_key_views.reserve(equi_cond_idxs.size()); bloom_keys.reserve(equi_cond_idxs.size());
        for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
            const ExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
            DeviceColumn bk = EvaluateExprOnGpu(state, eff_build_table, (build_side == 0u) ? *cond.left : *cond.right, ExprLoweringSite::JOIN_RESIDUAL);
            if (bk.logical_type.id() == LogicalTypeId::INTERVAL) bk = MakeTemporalComparisonKey(state, bk);
            if (JoinNeedsFlatKey(bk, state.device_id, false)) EnsureFlatOnGpu(bk, state.device_id);
            TenzzaJoinKeySpec ks{}; ks.build_col_idx = static_cast<uint32_t>(e); ks.probe_col_idx = static_cast<uint32_t>(e);
            ks.is_not_distinct_from = (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
            ks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ); bloom_keys.push_back(ks);
            build_key_views.push_back(bk.MakeViewAllowIndexed()); build_key_cols.push_back(std::move(bk));
        }
    };
    auto run_bloom_build = [&]() {
        ensure_build_keys(); TenzzaTableDesc bd{}; bd.num_cols = static_cast<uint32_t>(build_key_views.size());
        bd.row_count = eff_build_table.row_count; bd.cols = &build_key_views[0];
        if (api.join_bloom_build(&bd, &bloom_keys[0], static_cast<uint32_t>(bloom_keys.size()), &bloom.handle, state.device_id) == TENZZA_JOIN_OK) {
            bloom.active = true; state.RecordKernelLaunch(1ULL);
        }
    };
    if (build_bloom_pre || want_tzdb_minmax) {
        ensure_build_keys(); if (build_bloom_pre) run_bloom_build();
        // 3. Extract build [min, max] bounds & check 0-non-null short-circuit on `=` keys.
        for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
            const bool is_ndf = (bloom_keys[e].is_not_distinct_from != 0u); const DeviceColumn &bk = build_key_cols[e];
            const bool is_signed_int = (bk.dtype == TENZZA_DTYPE_I8 || bk.dtype == TENZZA_DTYPE_I16 ||
                                        bk.dtype == TENZZA_DTYPE_I32 || bk.dtype == TENZZA_DTYPE_I64);
            if (bloom.active && equi_cond_idxs.size() == 1u && is_signed_int && !is_ndf) {
                if (bloom.handle.has_i64_zonemap == 0u) {
                    return can_prune_probe_rows ? finish_no_probe_matches(build_table, true) : finish_unmatched_probe_all(build_table);
                }
                key_bounds[e].has_non_null = true; key_bounds[e].has_null = bk.has_nulls;
                key_bounds[e].min_val = SignedI64ToTypedValue(bloom.handle.min_i64, bk.logical_type);
                key_bounds[e].max_val = SignedI64ToTypedValue(bloom.handle.max_i64, bk.logical_type); key_bounds[e].has_bounds = true;
            } else if ((!is_ndf && bk.has_nulls) || want_tzdb_minmax) {
                if (ExtractBuildKeyMinMaxOnGpu(state, bk, want_tzdb_minmax, key_bounds[e]) && !is_ndf && !key_bounds[e].has_non_null) {
                    return can_prune_probe_rows ? finish_no_probe_matches(build_table, true) : finish_unmatched_probe_all(build_table);
                }
            }
        }
    }
    bool bloom_useful = bloom.active && (bloom.handle.bloom_fp_pct <= 50u);
    // 4. Execute probe side with `.tzdb` ZoneMap RG pruning or live Mode F0 SIP Bloom pushdown.
    DeviceTable probe_table; std::unique_ptr<ScopedStoreRefPinGuard> probe_pin; bool loaded_via_pruned_tzdb = false;
    if (can_prune_probe_rows && want_tzdb_minmax && !bloom_keys.empty()) {
        std::vector<const Expression *> rg_pexprs(equi_cond_idxs.size(), nullptr); std::vector<uint8_t> rg_ndf(equi_cond_idxs.size(), 0u);
        for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
            const ExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
            rg_pexprs[e] = (probe_side == 0u) ? cond.left.get() : cond.right.get(); rg_ndf[e] = bloom_keys[e].is_not_distinct_from;
        }
        bool all_pruned = false;
        if (PruneTzdbProbeWithBuildBounds(state, *active_tz, rg_pexprs, rg_ndf, key_bounds, probe_table, all_pruned)) {
            if (!all_pruned) {
                probe_pin.reset(new ScopedStoreRefPinGuard(probe_table, nullptr));
                if (!VerifyTableStoreRefsResidentStorage(probe_table)) { probe_pin.reset(); probe_table = DeviceTable(); }
                else loaded_via_pruned_tzdb = true;
            }
            if ((all_pruned || loaded_via_pruned_tzdb) && node.phys_plan.join_dispatch != JoinDispatchKind::SipHash) {
                EmitJoinAqeTrigger(state.profiler, node.phys_plan.pipeline_stage_id, "runtime_sip_activate",
                                   "HashJoinMaterialized", "HashJoinSipPushdown", eff_build_table.row_count,
                                   "build_side_measured_tzdb_zonemap_pruning");
            }
            if (all_pruned) return finish_no_probe_matches(build_table, false);
        }
    }
    bool live_sip_applied = false;
    if (!loaded_via_pruned_tzdb) {
        ScopedActiveSipBloomGuard live_sip_guard;
        if (can_push_live_sip && bloom_useful) {
            ActiveSipBloomBinding sb; sb.probe_binding_key = PackSipBindingKey(live_sip_scan_bind); sb.bloom = &bloom.handle;
            sb.key_dtype = build_key_cols[0].dtype; live_sip_guard.Push(state.active_sip_blooms, sb);
        }
        probe_table = ExecuteJoinChildNode(state, *node.children[probe_side]); live_sip_applied = live_sip_guard.WasApplied(); live_sip_guard.Pop();
        EnsureHostTableUploadedToGpu(state, probe_table);
        probe_pin.reset(new ScopedStoreRefPinGuard(probe_table, nullptr));
        if (live_sip_applied && node.phys_plan.join_dispatch != JoinDispatchKind::SipHash) {
            EmitJoinAqeTrigger(state.profiler, node.phys_plan.pipeline_stage_id, "runtime_sip_activate",
                               "HashJoinMaterialized", "HashJoinSipPushdown", eff_build_table.row_count,
                               "build_side_measured_live_mode_f0_sip");
        }
    }
    if (probe_table.row_count == 0ULL) return finish_no_probe_matches(build_table, false);
    // 5. Decide inline Bloom vs ProbeBloomBitmask (never double-probe, never drop ANTI/LEFT/RIGHT).
    bool bloom_keys_stable = true;
    for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
        const ExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
        const ExpressionClass lc = cond.left->GetExpressionClass(), rc = cond.right->GetExpressionClass();
        if ((lc != ExpressionClass::BOUND_COLUMN_REF && lc != ExpressionClass::BOUND_REF) ||
            (rc != ExpressionClass::BOUND_COLUMN_REF && rc != ExpressionClass::BOUND_REF)) {
            bloom_keys_stable = false;
            break;
        }
    }
    const uint64_t obs_build_rows = EffectiveObservedRows(eff_build_table), obs_probe_rows = EffectiveObservedRows(probe_table);
    const bool allow_sip_side_swap = !node.phys_plan.cost_selected || node.phys_plan.aqe_fallback.allow_side_swap;
    const bool drop_bloom_for_runtime_swap = (node.join_type == JoinType::INNER) && allow_sip_side_swap && !live_sip_applied && (obs_build_rows > obs_probe_rows);
    const bool small_branch_direct = ShouldBypassHeavyJoinSetupForSmallBranch(
        hw, obs_build_rows, obs_probe_rows, static_cast<uint32_t>(equi_cond_idxs.size()));
    const bool large_build_l2_miss = ExceedsHardwareL2JoinBuildThreshold(hw, obs_build_rows, static_cast<uint32_t>(equi_cond_idxs.size()));
    const bool t1_wide_bloom_worth = t1_wide_bloom_cand && obs_probe_rows >= obs_build_rows * 32ULL && probe_table.columns.size() >= 3u;
    const bool post_bloom_cand = !small_branch_direct && (ShouldEnableRuntimeSipBloom(hw, obs_build_rows, obs_probe_rows) || t1_wide_bloom_worth ||
         (large_build_l2_miss && obs_build_rows > 4096ULL && obs_probe_rows >= 16384ULL && obs_build_rows * 10ULL <= obs_probe_rows * 7ULL));
    const bool anti_bloom_cand = !small_branch_direct && is_anti_join && bloom_keys_stable && obs_build_rows > 4096ULL && large_build_l2_miss && obs_probe_rows >= 16384ULL;
    if (!bloom.active && !live_sip_applied && !drop_bloom_for_runtime_swap && sip_bloom_eligible && (can_prune_probe_rows || is_anti_join) &&
        obs_probe_rows > 0ULL && obs_build_rows < obs_probe_rows && (post_bloom_cand || anti_bloom_cand)) { run_bloom_build(); }
    bloom_useful = bloom.active && (bloom.handle.bloom_fp_pct <= 50u);
    const bool runtime_bloom_worth = post_bloom_cand && bloom_useful;
    const bool anti_bloom_fast_accept = anti_bloom_cand && bloom_useful;
    const bool sparse_masked_probe = probe_table.has_filter_bitmask && ((probe_table.has_filter_surviving_count &&
          probe_table.filter_surviving_count * 4ULL < probe_table.row_count) || large_build_l2_miss);
    const bool direct_probe_mask = base_direct_probe_mask && !sparse_masked_probe && !drop_bloom_for_runtime_swap;
    const TenzzaJoinBloomFilterHandle *pass_bloom = (!live_sip_applied && !drop_bloom_for_runtime_swap && bloom_useful && bloom_keys_stable &&
         obs_build_rows > 4096ULL && (runtime_bloom_worth || anti_bloom_fast_accept)) ? &bloom.handle : nullptr;
    if (!live_sip_applied && !drop_bloom_for_runtime_swap && can_prune_probe_rows && bloom_useful &&
        (!direct_probe_mask || (is_tier1_sip && (large_build_l2_miss || t1_wide_bloom_worth))) && obs_probe_rows > 0ULL && runtime_bloom_worth) {
        std::vector<DeviceColumn> pkeys; std::vector<TenzzaColumnView> pviews; bool pkeys_ok = true;
        for (size_t e = 0u; e < equi_cond_idxs.size(); ++e) {
            const ExecJoinCondSpec &cond = node.join_conditions[equi_cond_idxs[e]];
            DeviceColumn pk = EvaluateExprOnGpu(state, probe_table, (probe_side == 0u) ? *cond.left : *cond.right, ExprLoweringSite::JOIN_RESIDUAL);
            if (pk.logical_type.id() == LogicalTypeId::INTERVAL) pk = MakeTemporalComparisonKey(state, pk);
            if (pk.row_count != probe_table.row_count || pk.dtype != build_key_cols[e].dtype) { pkeys_ok = false; break; }
            if (JoinNeedsFlatKey(pk, state.device_id, false)) EnsureFlatOnGpu(pk, state.device_id);
            pviews.push_back(pk.MakeViewAllowIndexed()); pkeys.push_back(std::move(pk));
        }
        if (pkeys_ok) {
            TenzzaTableDesc pdesc{};
            pdesc.num_cols = static_cast<uint32_t>(pviews.size()); pdesc.row_count = probe_table.row_count; pdesc.cols = &pviews[0];
            DeviceBuffer d_sip_mask(BitmaskWordCount(probe_table.row_count) * sizeof(uint64_t), state.device_id); uint64_t sip_surv = 0ULL;
            const uint64_t *d_in_mask = probe_table.has_filter_bitmask ? probe_table.filter_bitmask.As<uint64_t>() : nullptr;
            DispatchJoinProbeBloomBitmask(bloom.handle, pdesc, &bloom_keys[0], static_cast<uint32_t>(bloom_keys.size()), d_in_mask,
                                          d_sip_mask.As<uint64_t>(), &sip_surv, state.device_id);
            state.RecordKernelLaunch(1ULL); pass_bloom = nullptr;
            if (node.phys_plan.join_dispatch != JoinDispatchKind::SipHash) {
                EmitJoinAqeTrigger(state.profiler, node.phys_plan.pipeline_stage_id, "runtime_sip_activate",
                                   "HashJoinMaterialized", "HashJoinSipPushdown", obs_build_rows,
                                   "build_side_measured_probe_bloom_bitmask");
            }
            if (sip_surv == 0ULL) return finish_no_probe_matches(build_table, false);
            if (sip_surv < probe_table.row_count) {
                probe_table.has_filter_bitmask = true; probe_table.filter_bitmask = std::move(d_sip_mask);
                probe_table.has_filter_surviving_count = true; probe_table.filter_surviving_count = sip_surv;
                probe_table.filter_surviving_row_ids.Reset();
            }
        }
    }
    JoinExecOptions exec_opts = (opts_opt != nullptr) ? *opts_opt : JoinExecOptions();
    exec_opts.sip_bloom = pass_bloom; exec_opts.sip_bloom_on_lhs = (build_side == 0u);
    if (has_sip_breaker_dec) exec_opts.breaker_decision_opt = &sip_breaker_dec;
    auto dispatch_probe = [&](const DeviceTable &pt, const LateProbePayloadOverride *ov) {
        LateProbePayloadOverride merged_ov;
        bool has_ov = (ov != nullptr);
        if (ov != nullptr) merged_ov = *ov;
        if (use_thin_build && !is_semi_join && !is_anti_join) {
            if (build_side == 0u) {
                merged_ov.orig_lhs = &build_table; merged_ov.d_lhs_orig_ids = &d_build_orig_ids; merged_ov.lhs_compacted_rows = build_surv;
            } else {
                merged_ov.orig_rhs = &build_table; merged_ov.d_rhs_orig_ids = &d_build_orig_ids; merged_ov.rhs_compacted_rows = build_surv;
            }
            has_ov = true;
        }
        exec_opts.late_override = has_ov ? &merged_ov : nullptr;
        if (probe_side == 0u) {
            out_table = GpuJoinProbeOp::ExecuteJoinOnTables(state, node, pt, eff_build_table, exec_opts);
        } else { out_table = GpuJoinProbeOp::ExecuteJoinOnTables(state, node, eff_build_table, pt, exec_opts); }
    };
    const bool post_sip_sparse = probe_table.has_filter_bitmask && probe_table.has_filter_surviving_count &&
        probe_table.filter_surviving_count * 4ULL < probe_table.row_count;
    if (direct_probe_mask && !post_sip_sparse) { dispatch_probe(probe_table, nullptr); return true; }
    // 7. Late-probe payload materialization avoids compacting unreferenced wide payloads.
    if (probe_table.has_filter_bitmask && probe_table.columns.size() >= 2u) {
        if (probe_table.has_filter_surviving_count && probe_table.filter_surviving_count == 0ULL) {
            return finish_no_probe_matches(build_table, false);
        }
        DeviceTable thin_probe; DeviceBuffer d_surv_ids; uint64_t surviving = 0ULL;
        if (LateCompactMaskedJoinSide(state, node, probe_side, probe_table, thin_probe, d_surv_ids, surviving)) {
            if (surviving == 0ULL) return finish_no_probe_matches(build_table, false);
            LateProbePayloadOverride ov;
            if (probe_side == 0u) { ov.orig_lhs = &probe_table; ov.d_lhs_orig_ids = &d_surv_ids; ov.lhs_compacted_rows = surviving; }
            else { ov.orig_rhs = &probe_table; ov.d_rhs_orig_ids = &d_surv_ids; ov.rhs_compacted_rows = surviving; }
            dispatch_probe(thin_probe, &ov);
            return true;
        }
    }
    EnsureCompactedOnGpu(probe_table, state.device_id); dispatch_probe(probe_table, nullptr);
    return true;
}
} // namespace join_sink_detail
} // namespace tenzza
} // namespace duckdb
