// SPDX-License-Identifier: Apache-2.0
// RowId point-lookup join, correlated SEMI/ANTI delim flattening, and legacy
// MaterializedCte/CteRef forwarders used by fragment_executor.cpp.
// Strict -std=c++11; ZERO optimizer/ includes; ZERO Try* defs (SC-19a); ZERO SC-07/SC-08 hits.

#include "executor/ops_internal.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "abi/column_bridge.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/table_cache_invalidation.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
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

bool MatchesAnyRidExpr(const Expression &e, const std::vector<ColumnBinding> &binds, const std::vector<idx_t> &slots) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF)
        return std::find(binds.begin(), binds.end(), e.Cast<BoundColumnRefExpression>().binding) != binds.end();
    if (e.GetExpressionClass() == ExpressionClass::BOUND_REF)
        return std::find(slots.begin(), slots.end(), e.Cast<BoundReferenceExpression>().index) != slots.end();
    return false;
}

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

bool MatchRowIdProbeSide(ExecRuntimeState &state, const ExecNode &jn, size_t pside, RowIdProbeCandidate &cand) {
    if (pside >= jn.children.size() || !jn.children[pside]) return false;
    const ExecNode *pr = jn.children[pside].get(), *pn = nullptr, *sn = pr;
    if (pr->kind == ExecNodeKind::PROJECTION) {
        if (pr->children.size() != 1u || !pr->children[0] || pr->expressions.size() != pr->output_bindings.size() ||
            pr->expressions.size() != pr->output_types.size()) return false;
        for (size_t i = 0u; i < pr->expressions.size(); ++i)
            if (!pr->expressions[i] || pr->expressions[i]->IsVolatile() || ExprContainsErrorFunction(*pr->expressions[i])) return false;
        pn = pr; sn = pr->children[0].get();
    }
    if (!sn || sn->kind != ExecNodeKind::SEQ_SCAN || !sn->table_function.projection_pushdown ||
        (sn->table_filters && !sn->table_filters->filters.empty()) || !sn->expressions.empty() || sn->column_ids.empty()) return false;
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
    std::vector<uint32_t> cidx; std::vector<StorageIndex> sidx; std::vector<ColumnBinding> rb; std::vector<idx_t> rs;
    for (size_t i = 0u; i < sc; ++i) {
        const idx_t ri = up ? sn->projection_ids[i] : static_cast<idx_t>(i);
        if (ri >= sn->column_ids.size()) return false;
        const ColumnIndex &ci = sn->column_ids[ri]; TenzzaDType bdt = TENZZA_DTYPE_I64;
        if (!ci.GetChildIndexes().empty() || !TryMapLogicalTypeToBridgeDType(sn->output_types[i], bdt)) return false;
        if (ci.IsRowIdColumn()) {
            if (sn->output_types[i].id() != LogicalTypeId::BIGINT && sn->output_types[i].id() != LogicalTypeId::UBIGINT) return false;
            cidx.push_back(TzdbTableHandle::kRowIdColSentinel); sidx.push_back(StorageIndex(0));
            rb.push_back(sn->output_bindings[i]); rs.push_back(static_cast<idx_t>(i));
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
    if (rb.empty()) return false;
    std::vector<ColumnBinding> prb = rb; std::vector<idx_t> prs = rs;
    if (pn) {
        prb.clear(); prs.clear();
        for (size_t i = 0u; i < pn->expressions.size(); ++i)
            if (MatchesAnyRidExpr(*pn->expressions[i], rb, rs)) { prb.push_back(pn->output_bindings[i]); prs.push_back(static_cast<idx_t>(i)); }
        if (prb.empty()) return false;
    }
    for (size_t k = 0u; k < jn.join_conditions.size(); ++k) {
        const auto &c = jn.join_conditions[k];
        if (c.comparison == ExpressionType::COMPARE_EQUAL && c.left && c.right && MatchesAnyRidExpr(pside == 0u ? *c.left : *c.right, prb, prs)) {
            cand.probe_side = pside; cand.build_side = 1u - pside; cand.cond_idx = k; cand.proj_node = pn; cand.scan_node = sn;
            cand.tz = std::move(tz); cand.dt = dt; cand.total_rows = tot;
            cand.scan_col_indices = std::move(cidx); cand.dt_storage_indices = std::move(sidx); return true;
        }
    }
    return false;
}

bool SelectRowIdProbeCandidate(ExecRuntimeState &state, const ExecNode &node, RowIdProbeCandidate &cand) {
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u || node.join_conditions.empty()) return false;
    if (node.join_type == JoinType::SEMI) return MatchRowIdProbeSide(state, node, 0u, cand) || MatchRowIdProbeSide(state, node, 1u, cand);
    if (node.join_type == JoinType::RIGHT_SEMI) return MatchRowIdProbeSide(state, node, 1u, cand) || MatchRowIdProbeSide(state, node, 0u, cand);
    if (node.join_type != JoinType::INNER) return false;
    RowIdProbeCandidate c0, c1;
    const bool m0 = MatchRowIdProbeSide(state, node, 0u, c0), m1 = MatchRowIdProbeSide(state, node, 1u, c1);
    if (!m0 && !m1) return false;
    cand = (!m0 || (m1 && (c1.total_rows > c0.total_rows || (c1.total_rows == c0.total_rows && c1.scan_col_indices.size() > c0.scan_col_indices.size())))) ? std::move(c1) : std::move(c0);
    return true;
}

bool ExtractUniqueBuildRowIds(ExecRuntimeState &state, const DeviceTable &btbl, const Expression &bexpr,
                              uint64_t total_rows, std::vector<uint64_t> &rids) {
    rids.clear(); if (btbl.row_count == 0ULL) return true;
    CheckNonBinaryCollationOrThrow(bexpr);
    DeviceColumn kc = EvaluateExprOnGpu(state, btbl, bexpr, ExprLoweringSite::JOIN_RESIDUAL);
    if (kc.row_count != btbl.row_count) return false;
    const LogicalTypeId tid = kc.logical_type.id();
    if (tid == LogicalTypeId::SQLNULL) return true;
    if (ast_analysis::IsIntegralTypeId(tid) && tid != LogicalTypeId::BIGINT && tid != LogicalTypeId::UBIGINT) kc = CastColumnOnGpu(state, kc, LogicalType::BIGINT);
    else if (tid != LogicalTypeId::BIGINT && tid != LogicalTypeId::UBIGINT) return false;
    if (kc.dtype != TENZZA_DTYPE_I64 && kc.dtype != TENZZA_DTYPE_U64) return false;
    gpu_micro::EnsureFlatIfRef(kc, state.device_id);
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

} // namespace

namespace join_sink_detail {

bool IsRowIdPointLookupCandidate(ExecRuntimeState &state, const ExecNode &node) {
    RowIdProbeCandidate cand;
    return SelectRowIdProbeCandidate(state, node, cand);
}

bool ExecuteRowIdPointLookupJoin(ExecRuntimeState &state, const ExecNode &node,
                                 const JoinExecOptions *opts_opt, DeviceTable &out_table) {
    RowIdProbeCandidate cand;
    if (!SelectRowIdProbeCandidate(state, node, cand)) return false;
    DeviceTable btbl = ExecuteJoinChildNode(state, *node.children[cand.build_side]);
    EnsureHostTableUploadedToGpu(state, btbl); EnsureCompactedOnGpu(btbl, state.device_id);
    const JoinExecOptions eopts = opts_opt ? *opts_opt : JoinExecOptions();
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
    if (btbl.row_count == 0ULL) { out_table = finish_empty(); return true; }
    if (btbl.row_count <= kRowIdPointLookupMaxBuildRows) {
        const auto &cond = node.join_conditions[cand.cond_idx]; std::vector<uint64_t> rids;
        if (ExtractUniqueBuildRowIds(state, btbl, (cand.probe_side == 0u) ? *cond.right : *cond.left, cand.total_rows, rids)) {
            if (rids.empty()) { out_table = finish_empty(); return true; }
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
                        if (TryExecuteHostProjectionOnCollection(state, *cand.proj_node, *cc, cand.scan_node->output_bindings, *pc)) cc = pc; else hok = false;
                    }
                    if (hok) {
                        auto oc = TryProjectHostCollectionByMap(state.exec_ctx.client, cc, (cand.probe_side == 0u) ? node.left_projection_map : node.right_projection_map, node.output_types);
                        if (oc && oc->ColumnCount() == node.output_bindings.size()) { out_table = MakeHostBackedTable(state, oc, node.output_bindings); return true; }
                    }
                }
                DeviceTable ptbl = UploadCollectionToTable(*pcoll, cand.scan_node->output_bindings, state.device_id);
                if (cand.proj_node) {
                    DeviceTable pt; pt.row_count = ptbl.row_count; pt.device_id = state.device_id; pt.bindings = cand.proj_node->output_bindings;
                    for (size_t i = 0u; i < cand.proj_node->expressions.size(); ++i) pt.columns.push_back(EvaluateExprOnGpu(state, ptbl, *cand.proj_node->expressions[i], ExprLoweringSite::PROJECTION));
                    ptbl = std::move(pt);
                }
                out_table = finish(ptbl); return true;
            }
        }
    }
    DeviceTable ptbl = ExecuteJoinChildNode(state, *node.children[cand.probe_side]);
    EnsureHostTableUploadedToGpu(state, ptbl); EnsureCompactedOnGpu(ptbl, state.device_id);
    out_table = finish(ptbl); return true;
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
    DeviceTable otbl = ExecuteJoinChildNode(state, *oth); EnsureHostTableUploadedToGpu(state, otbl); EnsureCompactedOnGpu(otbl, state.device_id);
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

DeviceTable ExecuteMaterializedCteNode(ExecRuntimeState &state, const ExecNode &node) {
    DeviceTable body;
    { ScopedSuppressActiveSipBlooms suppress_sip(state); body = ExecuteJoinChildNode(state, *node.children[0]); }
    EnsureHostTableUploadedToGpu(state, body);
    auto it = state.cte_tables.find(node.cte_index); const bool had = (it != state.cte_tables.end());
    DeviceTable prev = had ? std::move(it->second) : DeviceTable(); state.cte_tables[node.cte_index] = std::move(body);
    auto restore = [&]() { if (had) state.cte_tables[node.cte_index] = std::move(prev); else state.cte_tables.erase(node.cte_index); };
    try { DeviceTable res = ExecuteJoinChildNode(state, *node.children[1]); restore(); return res; }
    catch (...) { restore(); throw; }
}
DeviceTable ExecuteCteRefNode(ExecRuntimeState &state, const ExecNode &node) {
    auto it = state.cte_tables.find(node.cte_index);
    if (it == state.cte_tables.end()) throw InternalException("[OWNER:EXECUTOR_EXEC] CTE_REF references unmaterialized CTE index");
    DeviceTable out = ShareTable(it->second); out.bindings = node.output_bindings; return out;
}

} // namespace tenzza
} // namespace duckdb
