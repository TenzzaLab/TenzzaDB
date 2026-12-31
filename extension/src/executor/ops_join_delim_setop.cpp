// SPDX-License-Identifier: Apache-2.0 AND LicenseRef-MITNAR-1.0
// Original code: Apache-2.0. Relational key and representative changes: MITNAR-1.0, TenzzaLab 2026.
// RowId point-lookup join, correlated SEMI/ANTI delim flattening,
// and Scalar Subquery folding + VRAM-resident 2-stage GPU agg (F13).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO Try* defs (SC-19a); ZERO SC-07/SC-08 hits.

#include "executor/ops_internal.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "executor/table_cache_invalidation.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_store_ops.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;
using namespace join_sink_detail;

namespace {

static const uint64_t kRowIdPointLookupMaxBuildRows = 65536ULL;

struct RowIdProbeCandidate {
    size_t probe_side, build_side, cond_idx;
    const ExecNode *proj_node, *scan_node;
    std::shared_ptr<TzdbTableHandle> tz;
    DuckTableEntry *dt;
    uint64_t total_rows;
    std::vector<uint32_t> scan_col_indices;
    std::vector<StorageIndex> dt_storage_indices;
    RowIdProbeCandidate() : probe_side(0u), build_side(1u), cond_idx(0u), proj_node(nullptr),
                            scan_node(nullptr), dt(nullptr), total_rows(0ULL) {}
};

bool ReadDuckTableRowsByRowIds(ClientContext &ctx, DuckTableEntry &dt, const std::vector<uint32_t> &col_indices,
                               const std::vector<StorageIndex> &storage_indices, const vector<LogicalType> &out_types,
                               const std::vector<uint64_t> &unique_rids, ColumnDataCollection &out_coll) {
    if (col_indices.size() != out_types.size() || storage_indices.size() != out_types.size()) return false;
    if (unique_rids.empty()) return true;
    vector<StorageIndex> pcols; vector<LogicalType> ptypes; std::vector<size_t> pslots;
    for (size_t i = 0u; i < col_indices.size(); ++i) {
        if (col_indices[i] == TzdbTableHandle::kRowIdColSentinel || col_indices[i] == TzdbTableHandle::kEmptyColSentinel) continue;
        pcols.push_back(storage_indices[i]); ptypes.push_back(out_types[i]); pslots.push_back(i);
    }
    DuckTransaction &tx = DuckTransaction::Get(ctx, dt.catalog); ColumnFetchState pins;
    DataChunk pc, oc; if (!ptypes.empty()) pc.Initialize(ctx, ptypes); oc.Initialize(ctx, out_types);
    for (size_t off = 0u; off < unique_rids.size(); off += STANDARD_VECTOR_SIZE) {
        const size_t b = std::min<size_t>(STANDARD_VECTOR_SIZE, unique_rids.size() - off);
        Vector rids(LogicalType::ROW_TYPE, static_cast<idx_t>(b));
        row_t *rdst = FlatVector::GetData<row_t>(rids);
        for (size_t k = 0u; k < b; ++k) rdst[k] = static_cast<row_t>(unique_rids[off + k]);
        if (!pcols.empty()) { pc.Reset(); dt.GetStorage().Fetch(tx, pc, pcols, rids, static_cast<idx_t>(b), pins); if (pc.size() != static_cast<idx_t>(b)) return false; }
        oc.Reset();
        for (size_t p = 0u; p < pslots.size(); ++p) oc.data[pslots[p]].Reference(pc.data[p]);
        for (size_t i = 0u; i < col_indices.size(); ++i) {
            if (col_indices[i] == TzdbTableHandle::kRowIdColSentinel) {
                if (out_types[i].id() == LogicalTypeId::UBIGINT) { uint64_t *d = FlatVector::GetData<uint64_t>(oc.data[i]); for (size_t k = 0u; k < b; ++k) d[k] = unique_rids[off + k]; }
                else { int64_t *d = FlatVector::GetData<int64_t>(oc.data[i]); for (size_t k = 0u; k < b; ++k) d[k] = static_cast<int64_t>(unique_rids[off + k]); }
            } else if (col_indices[i] == TzdbTableHandle::kEmptyColSentinel) {
                oc.data[i].SetVectorType(VectorType::CONSTANT_VECTOR); ConstantVector::SetNull(oc.data[i], true);
            }
        }
        oc.SetCardinality(static_cast<idx_t>(b)); out_coll.Append(oc);
    }
    return true;
}

// The planner resolved the binding and proved that pruning cannot replay
// volatile expressions. Only the storage snapshot can change between runs.
bool BindRowIdStorage(ExecRuntimeState &state, RowIdProbeCandidate &cand) {
    const auto *sn = cand.scan_node;
    std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbForScanNode(state, *sn);
    DuckTableEntry *dt = nullptr; uint64_t tot = 0ULL;
    if (tz) tot = tz->total_rows();
    else if (IsTableFunctionName(sn->table_function, "seq_scan") && sn->bind_data) {
        auto &b = sn->bind_data->Cast<TableScanBindData>();
        if (b.table.IsDuckTable()) {
            auto &dte = b.table.Cast<DuckTableEntry>();
            if (IsTableCleanForGpuResidentCache(state.exec_ctx.client, dte)) { dt = &dte; tot = static_cast<uint64_t>(dte.GetStorage().GetTotalRows()); }
        }
    }
    const bool up = !sn->projection_ids.empty();
    const size_t sc = up ? sn->projection_ids.size() : sn->column_ids.size();
    if ((!tz && !dt) || !sc || sn->output_bindings.size() != sc || sn->output_types.size() != sc) return false;
    std::vector<uint32_t> cidx; std::vector<StorageIndex> sidx;
    for (size_t i = 0u; i < sc; ++i) {
        const idx_t ri = up ? sn->projection_ids[i] : static_cast<idx_t>(i);
        if (ri >= sn->column_ids.size()) return false;
        const ColumnIndex &ci = sn->column_ids[ri]; TenzzaDType bdt = TENZZA_DTYPE_I64;
        if (!ci.GetChildIndexes().empty() || !TryMapLogicalTypeToBridgeDType(sn->output_types[i], bdt)) return false;
        if (ci.IsRowIdColumn()) {
            if (sn->output_types[i].id() != LogicalTypeId::BIGINT && sn->output_types[i].id() != LogicalTypeId::UBIGINT) return false;
            cidx.push_back(TzdbTableHandle::kRowIdColSentinel); sidx.push_back(StorageIndex(0));
        } else if (ci.IsEmptyColumn()) { cidx.push_back(TzdbTableHandle::kEmptyColSentinel); sidx.push_back(StorageIndex(0)); }
        else if (ci.IsVirtualColumn()) return false;
        else if (tz) {
            const idx_t pi = ci.GetPrimaryIndex();
            if (pi >= tz->num_cols() || sn->output_types[i].InternalType() != tz->duckdb_types()[pi].InternalType()) return false;
            cidx.push_back(static_cast<uint32_t>(pi)); sidx.push_back(StorageIndex(pi));
        } else {
            const StorageIndex si = TzdbCpuResolveStorageIndex(*dt, ci); const idx_t pi = si.GetPrimaryIndex();
            if (pi >= dt->GetStorage().ColumnCount() || sn->output_types[i].InternalType() != dt->GetColumn(ci.ToLogical()).GetType().InternalType()) return false;
            cidx.push_back(static_cast<uint32_t>(pi)); sidx.push_back(si);
        }
    }
    cand.tz = std::move(tz);
    cand.dt = dt;
    cand.total_rows = tot;
    cand.scan_col_indices = std::move(cidx);
    cand.dt_storage_indices = std::move(sidx);
    return true;
}

bool EvalBuildRowIdKeyCol(ExecRuntimeState &state, const DeviceTable &btbl, const Expression &bexpr, DeviceColumn &kc, bool &is_null) {
    is_null = false; CheckNonBinaryCollationOrThrow(bexpr); kc = EvaluateExprOnGpu(state, btbl, bexpr, ExprLoweringSite::JOIN_RESIDUAL);
    if (kc.row_count != btbl.row_count) return false;
    const LogicalTypeId tid = kc.logical_type.id(); if (tid == LogicalTypeId::SQLNULL) { is_null = true; return true; }
    if (ast_analysis::IsIntegralTypeId(tid) && tid != LogicalTypeId::BIGINT && tid != LogicalTypeId::UBIGINT) kc = CastColumnOnGpu(state, kc, LogicalType::BIGINT);
    else if (tid != LogicalTypeId::BIGINT && tid != LogicalTypeId::UBIGINT) return false;
    if (kc.dtype != TENZZA_DTYPE_I64 && kc.dtype != TENZZA_DTYPE_U64) return false;
    gpu_micro::EnsureFlatIfRef(kc, state.device_id); return true;
}

#ifdef TENZZA_PACKED_VARCHAR_130
// Direct GPU RowIdPointLookup over GPU-resident GpuColumnStore columns (0 D2H/CPU/H2D round-trip).
bool ExecuteGpuResidentRowIdLookup(ExecRuntimeState &state, const RowIdProbeCandidate &cand, const DeviceTable &btbl, const Expression &bexpr, DeviceTable &ptbl_out, bool &empty_out) {
    empty_out = false; const auto *sn = cand.scan_node; StoreScanSource src;
    if (state.device_id != 0 || !btbl.row_count || !sn || !scan_source_detail::ResolveStoreScanSourceCore(state, *sn, src) || !src.total_rows || src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    const size_t sc = cand.scan_col_indices.size(); ScopedScanStorePinGuard pin_guard(src.store);
    DeviceTable stbl; stbl.row_count = src.total_rows; stbl.device_id = state.device_id; std::vector<size_t> pslots;
    for (size_t i = 0u; i < sc; ++i) {
        const uint32_t ci = cand.scan_col_indices[i]; if (ci == TzdbTableHandle::kRowIdColSentinel || ci == TzdbTableHandle::kEmptyColSentinel) continue;
        StoreColSpec sp; sp.cidx = ci; sp.logical_type = sn->output_types[i]; TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (!TryMapLogicalTypeToBridgeDType(sp.logical_type, sp.dtype)) return false; else sp.is_varchar = (sp.dtype == TENZZA_DTYPE_VARCHAR);
        if (pin_guard.Pin(src, ci, sp.is_varchar) != ScanStorePinStatus::Pinned || !IsStoreColResident(src, sp, nullptr, &sk)) return false;
        pslots.push_back(i); stbl.columns.push_back(MakeStoreRefColumn(sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, ci, true, state.device_id));
    }
    DeviceColumn kc; bool is_null = false; if (!EvalBuildRowIdKeyCol(state, btbl, bexpr, kc, is_null)) return false;
    if (is_null) { empty_out = true; return true; }
    gpu_micro::GpuProg vp; const uint8_t rk = vp.In(kc);
    const uint8_t rb = (kc.dtype == TENZZA_DTYPE_U64) ? vp.Bin(TENZZA_EOP_LESS_THAN, rk, vp.U64(src.total_rows), TENZZA_DTYPE_BOOL)
        : vp.Bin(TENZZA_EOP_AND, vp.Bin(TENZZA_EOP_GREATER_THAN_OR_EQUAL, rk, vp.I64(0LL), TENZZA_DTYPE_BOOL), vp.Bin(TENZZA_EOP_LESS_THAN, rk, vp.I64(static_cast<int64_t>(src.total_rows)), TENZZA_DTYPE_BOOL), TENZZA_DTYPE_BOOL);
    DeviceColumn vmask = vp.Run(state, rb, TENZZA_DTYPE_BOOL, LogicalType::BOOLEAN);
    DeviceBuffer d_vpos; const uint64_t vn = window_sort_setop_detail::SelectNonZeroRowIds(state, vmask, kc.row_count, d_vpos, "RowIdPointLookup:valid");
    if (!vn) { empty_out = true; return true; }
    DeviceColumn urids = CastColumnOnGpu(state, (vn == kc.row_count) ? ShareColumn(kc) : GatherColumn(kc, d_vpos.As<int32_t>(), vn, false, state.device_id), LogicalType::INTEGER);
    urids.has_nulls = false; urids.valid_bits.Reset();
    if (vn > 1ULL) {
        DeviceBuffer dp(vn * sizeof(uint32_t), state.device_id), dl(vn * sizeof(uint32_t), state.device_id); uint64_t snr = 0ULL, un = 0ULL;
        std::vector<DeviceColumn> kv; kv.push_back(ShareColumn(urids));
        gpu_micro::SortKeysToPerm(state, kv, std::vector<uint32_t>(1u, gpu_micro::EncodeSortFlags(false, false)), vn, dp.As<uint32_t>(), snr);
        DeviceColumn sr = GatherColumn(urids, dp.As<int32_t>(), snr, false, state.device_id), ded = AllocateDeviceColumn(LogicalType::INTEGER, TENZZA_DTYPE_I32, snr, 0ULL, false, state.device_id);
        sr.has_nulls = false; sr.valid_bits.Reset(); TenzzaColumnView sv = sr.MakeView(), uv = ded.MakeMutableView();
        CheckPrimStatus(GetPrimitivesApi().rle_unique(&sv, &uv, dl.As<uint32_t>(), &un, state.device_id), "RowIdPointLookup:rle");
        state.RecordKernelLaunch(1ULL); ded.row_count = un; ded.byte_count = un * sizeof(int32_t); urids = std::move(ded);
    }
    const uint64_t on = urids.row_count;
    DeviceTable gp = stbl.columns.empty() ? DeviceTable() : GatherTableProjected(stbl, vector<idx_t>(), &urids.data, urids.data.As<int32_t>(), on, true, state.device_id, true);
    ptbl_out = DeviceTable(); ptbl_out.row_count = on; ptbl_out.device_id = state.device_id; ptbl_out.bindings = sn->output_bindings; ptbl_out.columns.resize(sc);
    for (size_t p = 0u; p < pslots.size(); ++p) ptbl_out.columns[pslots[p]] = std::move(gp.columns[p]);
    for (size_t i = 0u; i < sc; ++i)
        if (cand.scan_col_indices[i] == TzdbTableHandle::kRowIdColSentinel) ptbl_out.columns[i] = CastColumnOnGpu(state, urids, sn->output_types[i]);
        else if (cand.scan_col_indices[i] == TzdbTableHandle::kEmptyColSentinel) ptbl_out.columns[i] = MakeAllNullColumnOnGpu(sn->output_types[i], on, state.device_id);
    return true;
}
#endif

bool ExtractUniqueBuildRowIds(ExecRuntimeState &state, const DeviceTable &btbl, const Expression &bexpr,
                              uint64_t total_rows, std::vector<uint64_t> &rids) {
    rids.clear(); if (btbl.row_count == 0ULL) return true;
    DeviceColumn kc; bool is_null = false;
    if (!EvalBuildRowIdKeyCol(state, btbl, bexpr, kc, is_null)) return false;
    if (is_null) return true;
    const uint64_t n = kc.row_count; std::vector<uint64_t> hv_bits;
    const bool cv = !kc.valid_bits.Empty();
    if (cv) { hv_bits.resize(static_cast<size_t>(BitmaskWordCount(n)), 0ULL); kc.valid_bits.CopyToHost(hv_bits.data(), hv_bits.size() * sizeof(uint64_t)); }
    auto ok = [&](uint64_t i) { return !cv || (((hv_bits[static_cast<size_t>(i >> 6u)] >> (i & 63ULL)) & 1ULL) != 0ULL); };
    rids.reserve(static_cast<size_t>(n));
    if (kc.dtype == TENZZA_DTYPE_U64) {
        std::vector<uint64_t> h(static_cast<size_t>(n), 0ULL); kc.data.CopyToHost(h.data(), n * sizeof(uint64_t));
        for (uint64_t i = 0ULL; i < n; ++i) if (ok(i) && h[static_cast<size_t>(i)] < total_rows) rids.push_back(h[static_cast<size_t>(i)]);
    } else {
        std::vector<int64_t> h(static_cast<size_t>(n), 0LL); kc.data.CopyToHost(h.data(), n * sizeof(int64_t));
        for (uint64_t i = 0ULL; i < n; ++i) if (ok(i) && h[static_cast<size_t>(i)] >= 0LL && static_cast<uint64_t>(h[static_cast<size_t>(i)]) < total_rows) rids.push_back(static_cast<uint64_t>(h[static_cast<size_t>(i)]));
    }
    if (rids.size() > 1u) { std::sort(rids.begin(), rids.end()); rids.erase(std::unique(rids.begin(), rids.end()), rids.end()); }
    return true;
}

bool SubtreeContainsDelimGet(const ExecNode &n) {
    if (n.kind == ExecNodeKind::DELIM_GET) return true;
    for (size_t i = 0u; i < n.children.size(); ++i) if (n.children[i] && SubtreeContainsDelimGet(*n.children[i])) return true;
    return false;
}

bool IsFlippableJoinCmp(ExpressionType cmp) {
    return cmp == ExpressionType::COMPARE_EQUAL || cmp == ExpressionType::COMPARE_NOTEQUAL ||
           cmp == ExpressionType::COMPARE_NOT_DISTINCT_FROM || cmp == ExpressionType::COMPARE_DISTINCT_FROM ||
           cmp == ExpressionType::COMPARE_LESSTHAN || cmp == ExpressionType::COMPARE_LESSTHANOREQUALTO ||
           cmp == ExpressionType::COMPARE_GREATERTHAN || cmp == ExpressionType::COMPARE_GREATERTHANOREQUALTO;
}

bool ResolveConsumerExprToDelimCol(const Expression *cur, const std::vector<const ExecNode *> &peeled,
                                   const std::unordered_map<uint64_t, size_t> &dg_map, size_t &dg_idx_out) {
    for (size_t p = 0u; p < peeled.size(); ++p) {
        if (!cur) return false;
        const ExecNode *pn = peeled[p];
        if (pn->kind == ExecNodeKind::PROJECTION) {
            size_t sl = 0u;
            if (!ast_analysis::ResolveExprColSlotAst(*cur, pn->output_bindings, pn->expressions.size(), sl) || !pn->expressions[sl]) return false;
            cur = pn->expressions[sl].get();
        } else if (pn->kind != ExecNodeKind::DISTINCT || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return false;
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return false;
    const auto &cr = cur->Cast<BoundColumnRefExpression>();
    auto it = (cr.depth == 0) ? dg_map.find(PackBindingKey(cr.binding)) : dg_map.end();
    if (it == dg_map.end()) return false;
    dg_idx_out = it->second; return true;
}

void RemapDelimGetRefsRecursive(unique_ptr<Expression> &expr, const std::unordered_map<uint64_t, size_t> &dg_map,
                                const vector<unique_ptr<Expression>> &delim_exprs, std::vector<uint8_t> &used_dg, bool &ok) {
    if (!expr || !ok) return;
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr->Cast<BoundColumnRefExpression>(); if (cr.depth != 0) { ok = false; return; }
        auto it = dg_map.find(PackBindingKey(cr.binding));
        if (it != dg_map.end()) {
            const size_t idx = it->second;
            if (idx >= delim_exprs.size() || !delim_exprs[idx] || delim_exprs[idx]->return_type != cr.return_type) { ok = false; return; }
            used_dg[idx] = 1u; expr = delim_exprs[idx]->Copy();
        }
        return;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_REF) { ok = false; return; }
    ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &ch) { RemapDelimGetRefsRecursive(ch, dg_map, delim_exprs, used_dg, ok); });
}

void AppendScalarBroadcastProjectedCols(const DeviceTable &scalar_tbl, const std::vector<Value> &scalar_vals,
                                        const vector<idx_t> &proj_map, uint64_t out_rows, int32_t device_id, DeviceTable &dst) {
    const size_t cnt = proj_map.empty() ? scalar_tbl.columns.size() : proj_map.size();
    for (size_t i = 0u; i < cnt; ++i) {
        const size_t c = proj_map.empty() ? i : proj_map[i]; const Value &v = scalar_vals[c];
        dst.columns.push_back(v.IsNull() ? MakeAllNullColumnOnGpu(scalar_tbl.columns[c].logical_type, out_rows, device_id)
                                         : MakeConstantColumnOnGpu(v, scalar_tbl.columns[c].logical_type, out_rows, device_id));
    }
}

} // namespace

namespace join_sink_detail {

DeviceTable ExecuteRowIdPointLookupJoin(ExecRuntimeState &state, const ExecNode &node,
                                       const RowIdLookupPlan &lookup, const JoinExecOptions &eopts) {
    if (node.children.size() != 2u || !node.children[0] || !node.children[1] ||
        lookup.probe_side > 1u || lookup.condition_index >= node.join_conditions.size())
        throw InternalException("[OWNER:PLANNER_LOWER] Invalid row-id lookup binding");
    RowIdProbeCandidate cand;
    cand.probe_side = lookup.probe_side;
    cand.build_side = 1u - lookup.probe_side;
    cand.cond_idx = lookup.condition_index;
    cand.scan_node = node.children[cand.probe_side].get();
    if (lookup.projected) {
        cand.proj_node = cand.scan_node;
        if (cand.proj_node->kind != ExecNodeKind::PROJECTION ||
            cand.proj_node->children.size() != 1u || !cand.proj_node->children[0])
            throw InternalException("[OWNER:PLANNER_LOWER] Invalid row-id lookup projection");
        cand.scan_node = cand.proj_node->children[0].get();
    }
    if (cand.scan_node->kind != ExecNodeKind::SEQ_SCAN)
        throw InternalException("[OWNER:PLANNER_LOWER] Invalid row-id lookup scan");
    DeviceTable btbl = ExecuteJoinChildNode(state, *node.children[cand.build_side]);
    EnsureHostTableUploadedToGpu(state, btbl);
    ScopedStoreRefPinGuard btbl_pin(btbl, nullptr);
    EnsureCompactedOnGpu(btbl, state.device_id);
    auto finish = [&](DeviceTable &ptbl) {
        return (cand.probe_side == 0u) ? GpuJoinProbeOp::ExecuteJoinOnTables(state, node, ptbl, btbl, eopts)
                                       : GpuJoinProbeOp::ExecuteJoinOnTables(state, node, btbl, ptbl, eopts);
    };
    auto set_meta = [&]() {
        if (cand.tz) { SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind())); }
        else SetStorageBackend("duckdb");
    };
    auto finish_empty = [&]() -> DeviceTable {
        set_meta();
        if (state.forced_variant.empty()) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        const ExecNode &pr = *node.children[cand.probe_side];
        DeviceTable ep = MakeEmptyTableFromSchema(pr.output_types, pr.output_bindings, state.device_id);
        return finish(ep);
    };
    if (btbl.row_count == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    if (btbl.row_count <= kRowIdPointLookupMaxBuildRows && BindRowIdStorage(state, cand)) {
        const auto &cond = node.join_conditions[cand.cond_idx];
        const Expression &bexpr = (cand.probe_side == 0u) ? *cond.right : *cond.left;
#ifdef TENZZA_PACKED_VARCHAR_130
        DeviceTable gpu_ptbl; bool gpu_empty = false;
        if (ExecuteGpuResidentRowIdLookup(state, cand, btbl, bexpr, gpu_ptbl, gpu_empty)) {
            if (gpu_empty) return finish_empty();
            set_meta();
            if (cand.proj_node) gpu_ptbl = window_sort_setop_detail::ExecuteWssProjWithInput(state, *cand.proj_node, std::move(gpu_ptbl));
            return finish(gpu_ptbl);
        }
#endif
        std::vector<uint64_t> rids;
        if (ExtractUniqueBuildRowIds(state, btbl, bexpr, cand.total_rows, rids)) {
            if (rids.empty()) return finish_empty();
            auto pcoll = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, cand.scan_node->output_types);
            std::string err;
            const bool rok = cand.tz ? cand.tz->ReadRowsByRowIds(cand.scan_col_indices, cand.scan_node->output_types, rids, *pcoll, err)
                                     : ReadDuckTableRowsByRowIds(state.exec_ctx.client, *cand.dt, cand.scan_col_indices, cand.dt_storage_indices, cand.scan_node->output_types, rids, *pcoll);
            if (rok && static_cast<uint64_t>(pcoll->Count()) == static_cast<uint64_t>(rids.size())) {
                set_meta();
                const bool psemi = (node.join_type == JoinType::SEMI && cand.probe_side == 0u) || (node.join_type == JoinType::RIGHT_SEMI && cand.probe_side == 1u);
                if (psemi && rids.size() <= 4096ULL && node.join_conditions.size() == 1u && !node.join_predicate && state.forced_variant.empty()) {
                    CheckNonBinaryCollationOrThrow(*cond.left); CheckNonBinaryCollationOrThrow(*cond.right);
                    shared_ptr<ColumnDataCollection> cc = pcoll; bool hok = true;
                    if (cand.proj_node) {
                        auto pc = make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, cand.proj_node->output_types);
                        if (ExecuteHostProjectionOnCollection(state, *cand.proj_node, *cc, cand.scan_node->output_bindings, *pc)) cc = pc; else hok = false;
                    }
                    if (hok) {
                        auto oc = ProjectHostCollectionByMap(state.exec_ctx.client, cc, (cand.probe_side == 0u) ? node.left_projection_map : node.right_projection_map, node.output_types);
                        if (oc && oc->ColumnCount() == node.output_bindings.size())
                            return MakeHostBackedTable(state, oc, node.output_bindings);
                    }
                }
                DeviceTable ptbl = UploadCollectionToTable(*pcoll, cand.scan_node->output_bindings, state.device_id);
                if (cand.proj_node) ptbl = window_sort_setop_detail::ExecuteWssProjWithInput(state, *cand.proj_node, std::move(ptbl));
                return finish(ptbl);
            }
        }
    }
    DeviceTable ptbl = ExecuteJoinChildNode(state, *node.children[cand.probe_side]);
    EnsureHostTableUploadedToGpu(state, ptbl);
    ScopedStoreRefPinGuard ptbl_pin(ptbl, nullptr);
    EnsureCompactedOnGpu(ptbl, state.device_id);
    return finish(ptbl);
}

bool FlattenCorrelatedSemiAntiDelimJoinWithOpts(ExecRuntimeState &state, const ExecNode &node,
                                                const JoinExecOptions *opts_opt, DeviceTable &out_table) {
    if (!state.forced_variant.empty() || IsJoinTier1Base(state, &node.phys_plan) || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_predicate || node.join_conditions.empty() || node.duplicate_eliminated_columns.empty()) return false;
    const bool pr = node.delim_flipped;
    const bool semi = (!pr && node.join_type == JoinType::SEMI) || (pr && node.join_type == JoinType::RIGHT_SEMI);
    const bool anti = (!pr && node.join_type == JoinType::ANTI) || (pr && node.join_type == JoinType::RIGHT_ANTI);
    if (!semi && !anti) return false;
    for (size_t i = 0u; i < node.duplicate_eliminated_columns.size(); ++i) {
        const auto &de = node.duplicate_eliminated_columns[i];
        if (!de || de->IsVolatile() || de->HasSubquery() || ExprContainsErrorFunction(*de)) return false;
        CheckNonBinaryCollationOrThrow(*de);
    }
    const size_t pidx = pr ? 1u : 0u, cidx = pr ? 0u : 1u;
    std::vector<const ExecNode *> peeled; const ExecNode *cur = node.children[cidx].get();
    while (cur && peeled.size() < 8u && (cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::DISTINCT) &&
           cur->children.size() == 1u && cur->children[0]) { peeled.push_back(cur); cur = cur->children[0].get(); }
    if (!cur || cur->kind != ExecNodeKind::COMPARISON_JOIN || cur->children.size() != 2u || !cur->children[0] || !cur->children[1]) return false;
    const size_t dgs = (cur->children[0]->kind == ExecNodeKind::DELIM_GET) ? 0u : ((cur->children[1]->kind == ExecNodeKind::DELIM_GET) ? 1u : 2u);
    if (dgs >= 2u) return false;
    const ExecNode *dgn = cur->children[dgs].get(), *oth = cur->children[1u - dgs].get();
    const size_t nd = node.duplicate_eliminated_columns.size();
    const bool vi = (cur->join_type == JoinType::INNER) || (cur->join_type == JoinType::SEMI && dgs == 0u) || (cur->join_type == JoinType::RIGHT_SEMI && dgs == 1u);
    if (SubtreeContainsDelimGet(*oth) || !vi || dgn->output_bindings.size() != nd) return false;
    for (size_t j = 0u; j < nd && j < dgn->output_types.size(); ++j) if (dgn->output_types[j] != node.duplicate_eliminated_columns[j]->return_type) return false;
    std::unordered_map<uint64_t, size_t> dg_map;
    for (size_t j = 0u; j < nd; ++j) dg_map[PackBindingKey(dgn->output_bindings[j])] = j;
    std::unordered_map<uint64_t, size_t> ceq = dg_map;
    if (cur->join_type == JoinType::INNER) {
        for (size_t k = 0u; k < cur->join_conditions.size(); ++k) {
            const auto &ic = cur->join_conditions[k];
            if ((ic.comparison != ExpressionType::COMPARE_EQUAL && ic.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) || !ic.left || !ic.right) continue;
            const Expression *de = (dgs == 0u) ? ic.left.get() : ic.right.get(), *oe = (dgs == 0u) ? ic.right.get() : ic.left.get();
            if (de->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF && oe->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const auto &dcr = de->Cast<BoundColumnRefExpression>(), &ocr = oe->Cast<BoundColumnRefExpression>();
                auto dit = (dcr.depth == 0 && ocr.depth == 0 && dcr.return_type == ocr.return_type) ? dg_map.find(PackBindingKey(dcr.binding)) : dg_map.end();
                if (dit != dg_map.end()) ceq[PackBindingKey(ocr.binding)] = dit->second;
            }
        }
    }
    std::vector<uint8_t> mdg(nd, 0u);
    for (size_t c = 0u; c < node.join_conditions.size(); ++c) {
        const auto &oc = node.join_conditions[c]; size_t di = 0u;
        if (oc.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM || !oc.left || !oc.right ||
            !ResolveConsumerExprToDelimCol(pr ? oc.left.get() : oc.right.get(), peeled, ceq, di) ||
            di >= nd || !(pr ? oc.right : oc.left)->Equals(*node.duplicate_eliminated_columns[di])) return false;
        mdg[di] = 1u;
    }
    ExecNode fn; fn.kind = ExecNodeKind::COMPARISON_JOIN; fn.join_type = semi ? JoinType::SEMI : JoinType::ANTI;
    fn.output_bindings = node.output_bindings; fn.output_types = node.output_types;
    fn.left_projection_map = pr ? node.right_projection_map : node.left_projection_map;
    std::vector<uint8_t> udg(nd, 0u); bool rok = true;
    for (size_t k = 0u; k < cur->join_conditions.size(); ++k) {
        const auto &ic = cur->join_conditions[k];
        if (!ic.left || !ic.right || (dgs != 0u && !IsFlippableJoinCmp(ic.comparison))) return false;
        ExecJoinCondSpec jc; jc.comparison = (dgs == 0u) ? ic.comparison : ast_analysis::FlipComparisonType(ic.comparison);
        jc.left = (dgs == 0u) ? ic.left->Copy() : ic.right->Copy(); jc.right = (dgs == 0u) ? ic.right->Copy() : ic.left->Copy();
        RemapDelimGetRefsRecursive(jc.left, dg_map, node.duplicate_eliminated_columns, udg, rok);
        RemapDelimGetRefsRecursive(jc.right, dg_map, node.duplicate_eliminated_columns, udg, rok);
        if (!rok) return false;
        fn.join_conditions.push_back(std::move(jc));
    }
    if (cur->join_predicate) { fn.join_predicate = cur->join_predicate->Copy(); RemapDelimGetRefsRecursive(fn.join_predicate, dg_map, node.duplicate_eliminated_columns, udg, rok); if (!rok) return false; }
    if (fn.join_conditions.empty() && !fn.join_predicate) return false;
    for (size_t j = 0u; j < nd; ++j) if (udg[j] && !mdg[j]) return false;
    DeviceTable ptbl = ExecuteJoinChildNode(state, *node.children[pidx]); EnsureHostTableUploadedToGpu(state, ptbl);
    ScopedStoreRefPinGuard ptbl_pin(ptbl, nullptr);
    DeviceTable otbl = ExecuteJoinChildNode(state, *oth); EnsureHostTableUploadedToGpu(state, otbl);
    ScopedStoreRefPinGuard otbl_pin(otbl, nullptr);
    EnsureCompactedOnGpu(otbl, state.device_id);
    if (otbl.row_count == 0ULL) {
        if (semi) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
        DeviceTable res; res.row_count = ptbl.row_count; res.device_id = state.device_id; res.bindings = node.output_bindings;
        AppendProjectedClonedCols(ptbl, fn.left_projection_map, state.device_id, res); ShareFilterBitmaskMeta(ptbl, res);
        out_table = std::move(res); return true;
    }
    if (ptbl.has_filter_bitmask && !CanDirectCoreProbeFilterMask(fn, 0u, state.forced_variant)) EnsureCompactedOnGpu(ptbl, state.device_id);
    out_table = GpuJoinProbeOp::ExecuteJoinOnTables(state, fn, ptbl, otbl, opts_opt ? *opts_opt : JoinExecOptions());
    return true;
}

} // namespace join_sink_detail

// ============================================================================
// F13: Scalar Subquery Error Guard, Constant Folding, & 2-Stage GPU Agg
// ============================================================================
bool ExecuteScalarSubqueryErrorGuardProjection(ExecRuntimeState &state, const ExecNode &proj_node, DeviceTable &out_table) {
    if (proj_node.kind != ExecNodeKind::PROJECTION || !proj_node.is_scalar_subquery_error_guard ||
        proj_node.children.size() != 1u || !proj_node.children[0]) { return false; }
    DeviceTable agg_in = ExecuteJoinChildNode(state, *proj_node.children[0]); EnsureHostTableUploadedToGpu(state, agg_in);
    EnsureCompactedOnGpu(agg_in, state.device_id);
    if (agg_in.row_count != 1ULL || proj_node.scalar_guard_count_agg_idx >= agg_in.columns.size() ||
        proj_node.scalar_guard_first_agg_idx >= agg_in.columns.size() || proj_node.scalar_guard_output_expr_idx >= proj_node.expressions.size()) {
        return false;
    }
    const DeviceColumn &cnt_col = agg_in.columns[proj_node.scalar_guard_count_agg_idx]; Vector cnt_vec(cnt_col.logical_type, 1u);
    DownloadColumnToVector(cnt_col, 0ULL, 1ULL, state.device_id, cnt_vec); const Value cnt_val = cnt_vec.GetValue(0);
    const int64_t row_cnt = cnt_val.IsNull() ? 0LL : cnt_val.DefaultCastAs(LogicalType::BIGINT).GetValue<int64_t>();
    if (row_cnt > 1LL) {
        throw InvalidInputException(proj_node.scalar_guard_error_message.empty() ? "More than one row returned by a subquery used as an expression"
                                        : proj_node.scalar_guard_error_message);
    }
    DeviceTable res; res.row_count = 1ULL; res.device_id = state.device_id; res.bindings = proj_node.output_bindings;
    for (size_t e = 0u; e < proj_node.expressions.size(); ++e) {
        DeviceColumn c;
        if (e == static_cast<size_t>(proj_node.scalar_guard_output_expr_idx)) {
            c = ShareColumn(agg_in.columns[proj_node.scalar_guard_first_agg_idx]);
        } else {
            CheckNonBinaryCollationOrThrow(*proj_node.expressions[e]);
            c = EvaluateExprOnGpu(state, agg_in, *proj_node.expressions[e], ExprLoweringSite::PROJECTION);
        }
        if (e < proj_node.output_types.size() && c.logical_type != proj_node.output_types[e]) {
            c = CastColumnOnGpu(state, c, proj_node.output_types[e]);
        }
        res.columns.push_back(std::move(c));
    }
    out_table = std::move(res);
    return true;
}
bool ExecuteScalarSubqueryJoinRhs(ExecRuntimeState &state, const ExecNode &join_node, DeviceTable &out_table) {
    if (!join_node.has_scalar_subquery_rhs || join_node.children.size() != 2u || !join_node.children[0] || !join_node.children[1] || join_node.scalar_subquery_child_idx >= 2u) return false;
    int32_t forced_join = TENZZA_JOIN_VARIANT_AUTO;
    if (TryParseForcedJoinVariant(state.forced_variant, forced_join)) return false;
    const uint32_t scalar_idx = join_node.scalar_subquery_child_idx, probe_idx = 1u - scalar_idx;
    DeviceTable scalar_tbl = ExecuteJoinChildNode(state, *join_node.children[scalar_idx]); EnsureHostTableUploadedToGpu(state, scalar_tbl);
    ScopedStoreRefPinGuard scalar_pin(scalar_tbl, nullptr);
    EnsureCompactedOnGpu(scalar_tbl, state.device_id);
    auto fallback_with_eval_scalar = [&]() -> bool {
        DeviceTable probe_tbl = ExecuteJoinChildNode(state, *join_node.children[probe_idx]); EnsureHostTableUploadedToGpu(state, probe_tbl);
        ScopedStoreRefPinGuard probe_pin(probe_tbl, nullptr);
        EnsureCompactedOnGpu(probe_tbl, state.device_id);
        out_table = (scalar_idx == 1u) ? ExecuteJoinOnTables(state, join_node, probe_tbl, scalar_tbl) : ExecuteJoinOnTables(state, join_node, scalar_tbl, probe_tbl); return true;
    };
    if (scalar_tbl.row_count > 1ULL) {
        if (join_node.join_type == JoinType::SINGLE && join_node.join_conditions.empty() && !join_node.join_predicate) throw InvalidInputException("More than one row returned by a subquery used as an expression");
        return fallback_with_eval_scalar();
    }
    if (scalar_tbl.row_count == 0ULL) {
        if ((join_node.kind == ExecNodeKind::CROSS_PRODUCT || join_node.join_type == JoinType::INNER || (join_node.join_type == JoinType::SEMI && scalar_idx == 1u) ||
             (join_node.join_type == JoinType::RIGHT_SEMI && scalar_idx == 0u)) && !NodeSubtreeContainsErrorFunc(*join_node.children[probe_idx])) {
            out_table = MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id); return true;
        }
        if ((join_node.join_type == JoinType::SINGLE || join_node.join_type == JoinType::LEFT) && scalar_idx == 1u) {
            DeviceTable probe_tbl = ExecuteJoinChildNode(state, *join_node.children[0]); EnsureHostTableUploadedToGpu(state, probe_tbl);
            ScopedStoreRefPinGuard probe_pin(probe_tbl, nullptr);
            EnsureCompactedOnGpu(probe_tbl, state.device_id);
            DeviceTable res; res.row_count = probe_tbl.row_count; res.device_id = state.device_id; res.bindings = join_node.output_bindings;
            AppendSideProjectedCols(probe_tbl, join_node.left_projection_map, res);
            const size_t cnt = join_node.right_projection_map.empty() ? scalar_tbl.columns.size() : join_node.right_projection_map.size();
            for (size_t i = 0u; i < cnt; ++i) { const size_t c = join_node.right_projection_map.empty() ? i : join_node.right_projection_map[i]; res.columns.push_back(MakeAllNullColumnOnGpu(scalar_tbl.columns[c].logical_type, probe_tbl.row_count, state.device_id)); }
            out_table = std::move(res); return true;
        }
        return fallback_with_eval_scalar();
    }
    std::vector<Value> scalar_vals;
    if (!DownloadSingleRowValues(state, scalar_tbl, scalar_vals)) return fallback_with_eval_scalar();
    const bool is_unconditional = (join_node.kind == ExecNodeKind::CROSS_PRODUCT) || (join_node.join_conditions.empty() && !join_node.join_predicate);
    if (is_unconditional && (join_node.join_type == JoinType::INNER || join_node.join_type == JoinType::LEFT || join_node.join_type == JoinType::SINGLE || join_node.join_type == JoinType::RIGHT || join_node.join_type == JoinType::OUTER)) {
        DeviceTable probe_tbl = ExecuteJoinChildNode(state, *join_node.children[probe_idx]); EnsureHostTableUploadedToGpu(state, probe_tbl);
        ScopedStoreRefPinGuard probe_pin(probe_tbl, nullptr);
        EnsureCompactedOnGpu(probe_tbl, state.device_id);
        if (probe_tbl.row_count == 0ULL && (join_node.join_type == JoinType::RIGHT || join_node.join_type == JoinType::OUTER)) return fallback_with_eval_scalar();
        DeviceTable res; res.row_count = probe_tbl.row_count; res.device_id = state.device_id; res.bindings = join_node.output_bindings;
        if (scalar_idx == 1u) { AppendSideProjectedCols(probe_tbl, join_node.left_projection_map, res); AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals, join_node.right_projection_map, probe_tbl.row_count, state.device_id, res); }
        else { AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals, join_node.left_projection_map, probe_tbl.row_count, state.device_id, res); AppendSideProjectedCols(probe_tbl, join_node.right_projection_map, res); }
        out_table = std::move(res); return true;
    }
    const bool is_semi_probe = (join_node.join_type == JoinType::SEMI && scalar_idx == 1u) || (join_node.join_type == JoinType::RIGHT_SEMI && scalar_idx == 0u);
    if (join_node.join_type != JoinType::INNER && !is_semi_probe) return fallback_with_eval_scalar();
    std::unordered_map<uint64_t, Value> scalar_map;
    for (size_t c = 0u; c < scalar_tbl.bindings.size() && c < scalar_vals.size(); ++c) scalar_map[PackSipBindingKey(scalar_tbl.bindings[c])] = scalar_vals[c];
    vector<unique_ptr<Expression> > folded_preds; bool provably_false = false;
    for (size_t k = 0u; k < join_node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = join_node.join_conditions[k]; if (!cond.left || !cond.right) return fallback_with_eval_scalar();
        CheckNonBinaryCollationOrThrow(*cond.left); CheckNonBinaryCollationOrThrow(*cond.right);
        unique_ptr<Expression> lc = cond.left->Copy(), rc = cond.right->Copy();
        if (!ast_analysis::SubstituteScalarRefsInExpr(lc, scalar_map) || !ast_analysis::SubstituteScalarRefsInExpr(rc, scalar_map)) return fallback_with_eval_scalar();
        if (cond.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM && cond.comparison != ExpressionType::COMPARE_DISTINCT_FROM &&
            ((lc->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && lc->Cast<BoundConstantExpression>().value.IsNull()) ||
             (rc->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT && rc->Cast<BoundConstantExpression>().value.IsNull()))) provably_false = true;
        folded_preds.push_back(make_uniq<BoundComparisonExpression>(cond.comparison, std::move(lc), std::move(rc)));
    }
    if (join_node.join_predicate) {
        CheckNonBinaryCollationOrThrow(*join_node.join_predicate); unique_ptr<Expression> pc = join_node.join_predicate->Copy();
        if (!ast_analysis::SubstituteScalarRefsInExpr(pc, scalar_map)) return fallback_with_eval_scalar();
        folded_preds.push_back(std::move(pc));
    }
    if (provably_false && !NodeSubtreeContainsErrorFunc(*join_node.children[probe_idx])) { out_table = MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id); return true; }
    DeviceTable probe_tbl = ExecuteJoinChildNode(state, *join_node.children[probe_idx]); EnsureHostTableUploadedToGpu(state, probe_tbl);
    ScopedStoreRefPinGuard probe_pin(probe_tbl, nullptr);
    if (probe_tbl.row_count == 0ULL) { out_table = MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id); return true; }
    DeviceColumn pred_col = EvaluateConjunctionOnGpu(state, probe_tbl, folded_preds, ExprLoweringSite::WHERE_FILTER);
    if (pred_col.dtype != TENZZA_DTYPE_BOOL) pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    DeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    if (probe_tbl.has_filter_bitmask) fbits = IntersectBitmasksOnGpu(probe_tbl.filter_bitmask, fbits, probe_tbl.row_count, state.device_id);
    DeviceBuffer d_sel_ids(probe_tbl.row_count * sizeof(uint32_t), state.device_id); uint64_t surv_n = 0ULL;
    CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, fbits.As<uint64_t>(), probe_tbl.row_count, d_sel_ids.As<uint32_t>(), &surv_n, state.device_id), "ExecuteScalarSubqueryJoinRhs:select_nonzero");
    state.RecordKernelLaunch(1ULL);
    if (surv_n == 0ULL) { out_table = MakeEmptySipTable(join_node.output_types, join_node.output_bindings, state.device_id); return true; }
    const vector<idx_t> &probe_pmap = (probe_idx == 0u) ? join_node.left_projection_map : join_node.right_projection_map;
    const vector<idx_t> &scalar_pmap = (scalar_idx == 0u) ? join_node.left_projection_map : join_node.right_projection_map;
    DeviceTable res; res.row_count = surv_n; res.device_id = state.device_id; res.bindings = join_node.output_bindings;
    if (is_semi_probe) AppendProjectedGatheredCols(probe_tbl, probe_pmap, d_sel_ids.As<int32_t>(), surv_n, false, state.device_id, res);
    else if (scalar_idx == 1u) { AppendProjectedGatheredCols(probe_tbl, probe_pmap, d_sel_ids.As<int32_t>(), surv_n, false, state.device_id, res); AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals, scalar_pmap, surv_n, state.device_id, res); }
    else { AppendScalarBroadcastProjectedCols(scalar_tbl, scalar_vals, scalar_pmap, surv_n, state.device_id, res); AppendProjectedGatheredCols(probe_tbl, probe_pmap, d_sel_ids.As<int32_t>(), surv_n, false, state.device_id, res); }
    out_table = std::move(res); return true;
}
bool PrepareTwoStageGpuAggInput(ExecRuntimeState &state, const ExecNode &agg_node, DeviceTable &input_out) {
    if (agg_node.kind != ExecNodeKind::AGGREGATE || !agg_node.is_two_stage_gpu_agg || agg_node.children.size() != 1u || !agg_node.children[0]) return false;
    std::vector<const ExecNode *> mid_projs; const ExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && mid_projs.size() < 6u && cur->children.size() == 1u && cur->children[0]) { mid_projs.push_back(cur); cur = cur->children[0].get(); }
    if (cur == nullptr || cur->kind != ExecNodeKind::AGGREGATE) return false;
    DeviceTable stage = ExecuteJoinChildNode(state, *cur); EnsureHostTableUploadedToGpu(state, stage); EnsureCompactedOnGpu(stage, state.device_id);
    for (size_t p = mid_projs.size(); p > 0u; --p) stage = ApplyGpuProjectionOnVram(state, *mid_projs[p - 1u], stage);
    input_out = std::move(stage); return true;
}

} // namespace tenzza
} // namespace duckdb
