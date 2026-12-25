// SPDX-License-Identifier: Apache-2.0
// Thin cross-TU join/delim forwarders into `GpuJoinProbeOp` & `DelimDistinctSink`,
// RowId point-lookup & correlated SEMI/ANTI delim flattening helpers, plus
// Materialized CTE / CTERef / Window / SetOp operators (Slice S-4E).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07 tokens; ZERO SC-08 hits.

#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/operators/join_sink_probe.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/table_cache_invalidation.hpp"
#include "plan/func_alias_canonical.hpp"
#include "planner/fragment_tpch_ops.hpp"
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
#include <cstring>
#include <limits>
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
    size_t probe_side, build_side, cond_idx; const ExecNode *proj_node, *scan_node; std::shared_ptr<TzdbTableHandle> tz; DuckTableEntry *dt;
    uint64_t total_rows; std::vector<uint32_t> scan_col_indices; std::vector<StorageIndex> dt_storage_indices;
    RowIdProbeCandidate() : probe_side(0u), build_side(1u), cond_idx(0u), proj_node(nullptr), scan_node(nullptr), dt(nullptr), total_rows(0ULL) {}
};
bool ReadDuckTableRowsByRowIds(ClientContext &ctx, DuckTableEntry &dt, const std::vector<uint32_t> &col_indices,
                               const std::vector<StorageIndex> &storage_indices,
                               const vector<LogicalType> &out_types, const std::vector<uint64_t> &unique_rids, ColumnDataCollection &out_coll) {
    if (col_indices.size() != out_types.size() || storage_indices.size() != out_types.size()) return false;
    if (unique_rids.empty()) return true;
    vector<StorageIndex> phys_cols; vector<LogicalType> phys_types; std::vector<size_t> phys_out_slots;
    for (size_t i = 0u; i < col_indices.size(); ++i) {
        if (col_indices[i] == TzdbTableHandle::kRowIdColSentinel || col_indices[i] == TzdbTableHandle::kEmptyColSentinel) continue;
        phys_cols.push_back(storage_indices[i]); phys_types.push_back(out_types[i]); phys_out_slots.push_back(i);
    }
    DuckTransaction &tx = DuckTransaction::Get(ctx, dt.catalog); ColumnFetchState fetch_pins; DataChunk phys_chunk, out_chunk;
    if (!phys_types.empty()) phys_chunk.Initialize(ctx, phys_types);
    out_chunk.Initialize(ctx, out_types); const size_t total = unique_rids.size();
    for (size_t off = 0u; off < total; off += STANDARD_VECTOR_SIZE) {
        const size_t batch = std::min<size_t>(STANDARD_VECTOR_SIZE, total - off); Vector rowids(LogicalType::ROW_TYPE, static_cast<idx_t>(batch));
        row_t *rid_dst = FlatVector::GetData<row_t>(rowids);
        for (size_t k = 0u; k < batch; ++k) rid_dst[k] = static_cast<row_t>(unique_rids[off + k]);
        if (!phys_cols.empty()) {
            phys_chunk.Reset(); dt.GetStorage().Fetch(tx, phys_chunk, phys_cols, rowids, static_cast<idx_t>(batch), fetch_pins);
            if (phys_chunk.size() != static_cast<idx_t>(batch)) return false;
        }
        out_chunk.Reset();
        for (size_t p = 0u; p < phys_out_slots.size(); ++p) out_chunk.data[phys_out_slots[p]].Reference(phys_chunk.data[p]);
        for (size_t i = 0u; i < col_indices.size(); ++i) {
            if (col_indices[i] == TzdbTableHandle::kRowIdColSentinel) {
                if (out_types[i].id() == LogicalTypeId::UBIGINT) {
                    uint64_t *dst = FlatVector::GetData<uint64_t>(out_chunk.data[i]);
                    for (size_t k = 0u; k < batch; ++k) dst[k] = unique_rids[off + k];
                } else {
                    int64_t *dst = FlatVector::GetData<int64_t>(out_chunk.data[i]);
                    for (size_t k = 0u; k < batch; ++k) dst[k] = static_cast<int64_t>(unique_rids[off + k]);
                }
            } else if (col_indices[i] == TzdbTableHandle::kEmptyColSentinel) {
                out_chunk.data[i].SetVectorType(VectorType::CONSTANT_VECTOR); ConstantVector::SetNull(out_chunk.data[i], true);
            }
        }
        out_chunk.SetCardinality(static_cast<idx_t>(batch)); out_coll.Append(out_chunk);
    }
    return true;
}
bool TryMatchRowIdProbeSide(ExecRuntimeState &state, const ExecNode &join_node, size_t probe_side, RowIdProbeCandidate &out_cand) {
    if (probe_side >= join_node.children.size() || !join_node.children[probe_side]) return false;
    const ExecNode *probe_root = join_node.children[probe_side].get(); const ExecNode *proj_node = nullptr, *scan_node = probe_root;
    if (probe_root->kind == ExecNodeKind::PROJECTION) {
        if (probe_root->children.size() != 1u || !probe_root->children[0] || probe_root->expressions.size() != probe_root->output_bindings.size() ||
            probe_root->expressions.size() != probe_root->output_types.size()) { return false; }
        for (size_t i = 0u; i < probe_root->expressions.size(); ++i) {
            if (!probe_root->expressions[i] || probe_root->expressions[i]->IsVolatile() || ExprContainsErrorFunction(*probe_root->expressions[i])) {
                return false;
            }
        }
        proj_node = probe_root; scan_node = probe_root->children[0].get();
    }
    if (!scan_node || scan_node->kind != ExecNodeKind::SEQ_SCAN || !scan_node->table_function.projection_pushdown ||
        (scan_node->table_filters && !scan_node->table_filters->filters.empty()) ||
        !scan_node->expressions.empty() || scan_node->column_ids.empty()) { return false; }
    std::shared_ptr<TzdbTableHandle> tz = ResolveTzdbForScanNode(state, *scan_node); DuckTableEntry *dt = nullptr; uint64_t total_rows = 0ULL;
    if (tz) {
        total_rows = tz->total_rows();
    } else if (IsTableFunctionName(scan_node->table_function, "seq_scan") && scan_node->bind_data) {
        TableScanBindData &bind = scan_node->bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            DuckTableEntry &dte = bind.table.Cast<DuckTableEntry>();
            if (IsTableCleanForGpuResidentCache(state.exec_ctx.client, dte)) {
                dt = &dte; total_rows = static_cast<uint64_t>(dte.GetStorage().GetTotalRows());
            }
        }
    }
    if (!tz && !dt) return false;
    const bool use_proj_ids = !scan_node->projection_ids.empty();
    const size_t scan_out_cols = use_proj_ids ? scan_node->projection_ids.size() : scan_node->column_ids.size();
    if (scan_out_cols == 0u || scan_node->output_bindings.size() != scan_out_cols || scan_node->output_types.size() != scan_out_cols) return false;
    std::vector<uint32_t> scan_col_indices; std::vector<StorageIndex> dt_storage_indices; std::vector<ColumnBinding> scan_rid_binds;
    std::vector<idx_t> scan_rid_slots;
    for (size_t i = 0u; i < scan_out_cols; ++i) {
        const idx_t rel_idx = use_proj_ids ? scan_node->projection_ids[i] : static_cast<idx_t>(i);
        if (rel_idx >= scan_node->column_ids.size()) return false;
        const ColumnIndex &ci = scan_node->column_ids[rel_idx]; TenzzaDType bridge_dt = TENZZA_DTYPE_I64;
        if (!ci.GetChildIndexes().empty() || !TryMapLogicalTypeToBridgeDType(scan_node->output_types[i], bridge_dt)) return false;
        if (ci.IsRowIdColumn()) {
            if (scan_node->output_types[i].id() != LogicalTypeId::BIGINT && scan_node->output_types[i].id() != LogicalTypeId::UBIGINT) return false;
            scan_col_indices.push_back(TzdbTableHandle::kRowIdColSentinel); dt_storage_indices.push_back(StorageIndex(0));
            scan_rid_binds.push_back(scan_node->output_bindings[i]); scan_rid_slots.push_back(static_cast<idx_t>(i));
        } else if (ci.IsEmptyColumn()) {
            scan_col_indices.push_back(TzdbTableHandle::kEmptyColSentinel); dt_storage_indices.push_back(StorageIndex(0));
        } else if (ci.IsVirtualColumn()) {
            return false;
        } else if (tz) {
            const idx_t pidx = ci.GetPrimaryIndex();
            if (pidx >= tz->num_cols() || scan_node->output_types[i].InternalType() != tz->duckdb_types()[pidx].InternalType()) return false;
            scan_col_indices.push_back(static_cast<uint32_t>(pidx)); dt_storage_indices.push_back(StorageIndex(pidx));
        } else {
            const StorageIndex si = TzdbCpuResolveStorageIndex(*dt, ci); const idx_t pidx = si.GetPrimaryIndex();
            if (pidx >= dt->GetStorage().ColumnCount() || scan_node->output_types[i].InternalType() !=
                    dt->GetColumn(ci.ToLogical()).GetType().InternalType()) { return false; }
            scan_col_indices.push_back(static_cast<uint32_t>(pidx)); dt_storage_indices.push_back(si);
        }
    }
    if (scan_rid_binds.empty()) return false;
    std::vector<ColumnBinding> probe_rid_binds = scan_rid_binds; std::vector<idx_t> probe_rid_slots = scan_rid_slots;
    if (proj_node != nullptr) {
        probe_rid_binds.clear(); probe_rid_slots.clear();
        for (size_t i = 0u; i < proj_node->expressions.size(); ++i) {
            const Expression &pe = *proj_node->expressions[i]; bool hit = false;
            if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const ColumnBinding &b = pe.Cast<BoundColumnRefExpression>().binding;
                hit = std::find(scan_rid_binds.begin(), scan_rid_binds.end(), b) != scan_rid_binds.end();
            } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t s = pe.Cast<BoundReferenceExpression>().index;
                hit = std::find(scan_rid_slots.begin(), scan_rid_slots.end(), s) != scan_rid_slots.end();
            }
            if (hit) { probe_rid_binds.push_back(proj_node->output_bindings[i]); probe_rid_slots.push_back(static_cast<idx_t>(i)); }
        }
        if (probe_rid_binds.empty()) return false;
    }
    for (size_t k = 0u; k < join_node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = join_node.join_conditions[k];
        if (cond.comparison != ExpressionType::COMPARE_EQUAL || !cond.left || !cond.right) continue;
        const Expression &pe = (probe_side == 0u) ? *cond.left : *cond.right; bool matches = false;
        if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const ColumnBinding &b = pe.Cast<BoundColumnRefExpression>().binding;
            matches = std::find(probe_rid_binds.begin(), probe_rid_binds.end(), b) != probe_rid_binds.end();
        } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t s = pe.Cast<BoundReferenceExpression>().index;
            matches = std::find(probe_rid_slots.begin(), probe_rid_slots.end(), s) != probe_rid_slots.end();
        }
        if (matches) {
            out_cand.probe_side = probe_side; out_cand.build_side = 1u - probe_side; out_cand.cond_idx = k;
            out_cand.proj_node = proj_node; out_cand.scan_node = scan_node; out_cand.tz = std::move(tz);
            out_cand.dt = dt; out_cand.total_rows = total_rows;
            out_cand.scan_col_indices = std::move(scan_col_indices); out_cand.dt_storage_indices = std::move(dt_storage_indices);
            return true;
        }
    }
    return false;
}
bool TrySelectRowIdProbeCandidate(ExecRuntimeState &state, const ExecNode &node, RowIdProbeCandidate &out_cand) {
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u || node.join_conditions.empty()) return false;
    if (node.join_type == JoinType::SEMI) {
        return TryMatchRowIdProbeSide(state, node, 0u, out_cand) || TryMatchRowIdProbeSide(state, node, 1u, out_cand);
    }
    if (node.join_type == JoinType::RIGHT_SEMI) {
        return TryMatchRowIdProbeSide(state, node, 1u, out_cand) || TryMatchRowIdProbeSide(state, node, 0u, out_cand);
    }
    if (node.join_type == JoinType::INNER) {
        RowIdProbeCandidate c0, c1; const bool m0 = TryMatchRowIdProbeSide(state, node, 0u, c0);
        const bool m1 = TryMatchRowIdProbeSide(state, node, 1u, c1);
        if (m0 && !m1) { out_cand = std::move(c0); return true; }
        if (m1 && !m0) { out_cand = std::move(c1); return true; }
        if (m0 && m1) {
            out_cand = (c1.total_rows > c0.total_rows || (c1.total_rows == c0.total_rows &&
                         c1.scan_col_indices.size() > c0.scan_col_indices.size())) ? std::move(c1) : std::move(c0);
            return true;
        }
    }
    return false;
}
bool TryExtractUniqueBuildRowIds(ExecRuntimeState &state, const DeviceTable &build_table,
                                 const Expression &build_expr, uint64_t total_rows, std::vector<uint64_t> &unique_rids_out) {
    unique_rids_out.clear();
    if (build_table.row_count == 0ULL) return true;
    CheckNonBinaryCollationOrThrow(build_expr);
    DeviceColumn key_col = EvaluateExprOnGpu(state, build_table, build_expr, ExprLoweringSite::JOIN_RESIDUAL);
    if (key_col.row_count != build_table.row_count) return false;
    const LogicalTypeId tid = key_col.logical_type.id();
    if (tid == LogicalTypeId::SQLNULL) return true;
    if (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT || tid == LogicalTypeId::INTEGER || tid == LogicalTypeId::UTINYINT ||
        tid == LogicalTypeId::USMALLINT || tid == LogicalTypeId::UINTEGER) {
        key_col = CastColumnOnGpu(state, key_col, LogicalType::BIGINT);
    } else if (tid != LogicalTypeId::BIGINT && tid != LogicalTypeId::UBIGINT) { return false; }
    if (key_col.dtype != TENZZA_DTYPE_I64 && key_col.dtype != TENZZA_DTYPE_U64) return false;
    if (key_col.IsStoreRef()) EnsureFlatOnGpu(key_col, state.device_id);
    const uint64_t n = key_col.row_count; std::vector<uint64_t> h_valid; const bool check_valid = !key_col.valid_bits.Empty();
    if (check_valid) {
        const uint64_t vw = BitmaskWordCount(n); h_valid.resize(static_cast<size_t>(vw), 0ULL);
        key_col.valid_bits.CopyToHost(h_valid.data(), vw * sizeof(uint64_t));
    }
    auto is_ok = [&](uint64_t i) -> bool {
        return !check_valid || (((h_valid[static_cast<size_t>(i >> 6u)] >> (i & 63ULL)) & 1ULL) != 0ULL);
    };
    unique_rids_out.reserve(static_cast<size_t>(n));
    if (key_col.dtype == TENZZA_DTYPE_U64) {
        std::vector<uint64_t> hv(static_cast<size_t>(n), 0ULL); key_col.data.CopyToHost(hv.data(), n * sizeof(uint64_t));
        for (uint64_t i = 0ULL; i < n; ++i) {
            if (is_ok(i) && hv[static_cast<size_t>(i)] < total_rows) unique_rids_out.push_back(hv[static_cast<size_t>(i)]);
        }
    } else {
        std::vector<int64_t> hv(static_cast<size_t>(n), 0LL); key_col.data.CopyToHost(hv.data(), n * sizeof(int64_t));
        for (uint64_t i = 0ULL; i < n; ++i) {
            const int64_t r = hv[static_cast<size_t>(i)];
            if (is_ok(i) && r >= 0LL && static_cast<uint64_t>(r) < total_rows) unique_rids_out.push_back(static_cast<uint64_t>(r));
        }
    }
    if (unique_rids_out.size() > 1u) {
        std::sort(unique_rids_out.begin(), unique_rids_out.end());
        unique_rids_out.erase(std::unique(unique_rids_out.begin(), unique_rids_out.end()), unique_rids_out.end());
    }
    return true;
}
bool SubtreeContainsDelimGet(const ExecNode &n) {
    if (n.kind == ExecNodeKind::DELIM_GET) return true;
    for (size_t i = 0u; i < n.children.size(); ++i) {
        if (n.children[i] && SubtreeContainsDelimGet(*n.children[i])) return true;
    }
    return false;
}
bool FlipJoinComparisonType(ExpressionType cmp, ExpressionType &flipped_out) {
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL:
    case ExpressionType::COMPARE_NOTEQUAL:
    case ExpressionType::COMPARE_NOT_DISTINCT_FROM:
    case ExpressionType::COMPARE_DISTINCT_FROM:
        flipped_out = cmp; return true;
    case ExpressionType::COMPARE_LESSTHAN: flipped_out = ExpressionType::COMPARE_GREATERTHAN; return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: flipped_out = ExpressionType::COMPARE_GREATERTHANOREQUALTO; return true;
    case ExpressionType::COMPARE_GREATERTHAN: flipped_out = ExpressionType::COMPARE_LESSTHAN; return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: flipped_out = ExpressionType::COMPARE_LESSTHANOREQUALTO; return true;
    default: return false;
    }
}
bool ResolveConsumerExprToDelimCol(const Expression *expr, const std::vector<const ExecNode *> &peeled,
                                   const std::unordered_map<uint64_t, size_t> &dg_bind_to_idx, size_t &dg_idx_out) {
    const Expression *cur = expr;
    for (size_t p = 0u; p < peeled.size(); ++p) {
        if (!cur) return false;
        const ExecNode *pn = peeled[p];
        if (pn->kind == ExecNodeKind::PROJECTION) {
            size_t slot = static_cast<size_t>(-1);
            if (cur->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = cur->Cast<BoundColumnRefExpression>();
                if (cr.depth != 0) return false;
                for (size_t c = 0u; c < pn->output_bindings.size(); ++c) {
                    if (pn->output_bindings[c] == cr.binding) { slot = c; break; }
                }
            } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                slot = static_cast<size_t>(cur->Cast<BoundReferenceExpression>().index);
            } else { return false; }
            if (slot >= pn->expressions.size() || !pn->expressions[slot]) return false;
            cur = pn->expressions[slot].get();
        } else if (pn->kind == ExecNodeKind::DISTINCT) {
            if (cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return false;
        } else { return false; }
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return false;
    const BoundColumnRefExpression &dg_cr = cur->Cast<BoundColumnRefExpression>();
    if (dg_cr.depth != 0) return false;
    std::unordered_map<uint64_t, size_t>::const_iterator it = dg_bind_to_idx.find(PackBindingKey(dg_cr.binding));
    if (it == dg_bind_to_idx.end()) return false;
    dg_idx_out = it->second;
    return true;
}
void RemapDelimGetRefsRecursive(unique_ptr<Expression> &expr, const std::unordered_map<uint64_t, size_t> &dg_bind_to_idx,
                                const vector<unique_ptr<Expression>> &delim_exprs, std::vector<uint8_t> &used_dg, bool &ok) {
    if (!expr || !ok) return;
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) { ok = false; return; }
        std::unordered_map<uint64_t, size_t>::const_iterator it = dg_bind_to_idx.find(PackBindingKey(cr.binding));
        if (it != dg_bind_to_idx.end()) {
            const size_t idx = it->second;
            if (idx >= delim_exprs.size() || !delim_exprs[idx] || delim_exprs[idx]->return_type != cr.return_type) { ok = false; return; }
            used_dg[idx] = 1u; expr = delim_exprs[idx]->Copy();
        }
        return;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_REF) { ok = false; return; }
    ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &child) {
        RemapDelimGetRefsRecursive(child, dg_bind_to_idx, delim_exprs, used_dg, ok);
    });
}
} // namespace

namespace join_sink_detail {

bool TryExecuteRowIdPointLookupJoin(ExecRuntimeState &state, const ExecNode &node, const JoinExecOptions *opts_opt, DeviceTable &out_table) {
    RowIdProbeCandidate cand;
    if (!TrySelectRowIdProbeCandidate(state, node, cand)) return false;
    DeviceTable build_table = ExecuteJoinChildNode(state, *node.children[cand.build_side]); EnsureHostTableUploadedToGpu(state, build_table);
    EnsureCompactedOnGpu(build_table, state.device_id); const JoinExecOptions eff_opts = (opts_opt != nullptr) ? *opts_opt : JoinExecOptions();
    auto finish_join = [&](DeviceTable &probe_table) -> DeviceTable {
        return (cand.probe_side == 0u) ? GpuJoinProbeOp::ExecuteJoinOnTables(state, node, probe_table, build_table, eff_opts)
                   : GpuJoinProbeOp::ExecuteJoinOnTables(state, node, build_table, probe_table, eff_opts);
    };
    auto set_backend_meta = [&]() {
        if (cand.tz) {
            SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));
        } else { SetStorageBackend("duckdb"); }
    };
    auto finish_empty = [&]() -> DeviceTable {
        set_backend_meta();
        if (state.forced_variant.empty()) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
        const ExecNode &pr = *node.children[cand.probe_side];
        DeviceTable ep = MakeEmptyTableFromSchema(pr.output_types, pr.output_bindings, state.device_id);
        return finish_join(ep);
    };
    if (build_table.row_count == 0ULL) { out_table = finish_empty(); return true; }
    if (build_table.row_count <= kRowIdPointLookupMaxBuildRows) {
        const ExecJoinCondSpec &cond = node.join_conditions[cand.cond_idx];
        const Expression &bexpr = (cand.probe_side == 0u) ? *cond.right : *cond.left; std::vector<uint64_t> unique_rids;
        if (TryExtractUniqueBuildRowIds(state, build_table, bexpr, cand.total_rows, unique_rids)) {
            if (unique_rids.empty()) { out_table = finish_empty(); return true; }
            shared_ptr<ColumnDataCollection> probe_coll =
                make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client, cand.scan_node->output_types);
            std::string read_err;
            const bool read_ok = cand.tz ? cand.tz->ReadRowsByRowIds(cand.scan_col_indices, cand.scan_node->output_types,
                                                    unique_rids, *probe_coll, read_err)
                        : ReadDuckTableRowsByRowIds(state.exec_ctx.client, *cand.dt, cand.scan_col_indices, cand.dt_storage_indices,
                                                    cand.scan_node->output_types, unique_rids, *probe_coll);
            if (read_ok && static_cast<uint64_t>(probe_coll->Count()) == static_cast<uint64_t>(unique_rids.size())) {
                set_backend_meta();
                const bool is_psemi = (node.join_type == JoinType::SEMI && cand.probe_side == 0u) ||
                    (node.join_type == JoinType::RIGHT_SEMI && cand.probe_side == 1u);
                if (is_psemi && unique_rids.size() <= 4096ULL && node.join_conditions.size() == 1u &&
                    !node.join_predicate && state.forced_variant.empty()) {
                    CheckNonBinaryCollationOrThrow(*cond.left); CheckNonBinaryCollationOrThrow(*cond.right);
                    shared_ptr<ColumnDataCollection> cur_coll = probe_coll; bool host_ok = true;
                    if (cand.proj_node != nullptr) {
                        shared_ptr<ColumnDataCollection> pc = make_shared_ptr<ColumnDataCollection>(
                            state.exec_ctx.client, cand.proj_node->output_types);
                        if (TryExecuteHostProjectionOnCollection(state, *cand.proj_node, *cur_coll, cand.scan_node->output_bindings, *pc)) {
                            cur_coll = pc;
                        } else { host_ok = false; }
                    }
                    if (host_ok) {
                        const vector<idx_t> &pm = (cand.probe_side == 0u) ? node.left_projection_map : node.right_projection_map;
                        shared_ptr<ColumnDataCollection> oc = TryProjectHostCollectionByMap(state.exec_ctx.client, cur_coll, pm, node.output_types);
                        if (oc && oc->ColumnCount() == node.output_bindings.size()) {
                            out_table = MakeHostBackedTable(state, oc, node.output_bindings);
                            return true;
                        }
                    }
                }
                DeviceTable probe_table = UploadCollectionToTable(
                    *probe_coll, cand.scan_node->output_bindings, state.device_id);
                if (cand.proj_node != nullptr) {
                    DeviceTable pt; pt.row_count = probe_table.row_count; pt.device_id = state.device_id;
                    pt.bindings = cand.proj_node->output_bindings; pt.columns.reserve(cand.proj_node->expressions.size());
                    for (size_t i = 0u; i < cand.proj_node->expressions.size(); ++i) {
                        pt.columns.push_back(EvaluateExprOnGpu(state, probe_table, *cand.proj_node->expressions[i], ExprLoweringSite::PROJECTION));
                    }
                    probe_table = std::move(pt);
                }
                out_table = finish_join(probe_table);
                return true;
            }
        }
    }
    DeviceTable probe_table = ExecuteJoinChildNode(state, *node.children[cand.probe_side]); EnsureHostTableUploadedToGpu(state, probe_table);
    EnsureCompactedOnGpu(probe_table, state.device_id); out_table = finish_join(probe_table);
    return true;
}
bool TryFlattenCorrelatedSemiAntiDelimJoinWithOpts(ExecRuntimeState &state, const ExecNode &node,
                                                   const JoinExecOptions *opts_opt, DeviceTable &out_table) {
    if (!state.forced_variant.empty() || IsJoinTier1Base(state, &node.phys_plan)) return false;
    if (node.children.size() != 2u || !node.children[0] || !node.children[1] ||
        node.join_predicate != nullptr || node.join_conditions.empty() || node.duplicate_eliminated_columns.empty()) { return false; }
    const bool prod_is_right = node.delim_flipped; bool is_semi = false;
    if (!prod_is_right) {
        if (node.join_type == JoinType::SEMI) is_semi = true; else if (node.join_type == JoinType::ANTI) is_semi = false; else return false;
    } else {
        if (node.join_type == JoinType::RIGHT_SEMI) is_semi = true; else if (node.join_type == JoinType::RIGHT_ANTI) is_semi = false;
        else return false;
    }
    for (size_t i = 0u; i < node.duplicate_eliminated_columns.size(); ++i) {
        const unique_ptr<Expression> &de = node.duplicate_eliminated_columns[i];
        if (!de || de->IsVolatile() || de->HasSubquery() || ExprContainsErrorFunction(*de)) return false;
        CheckNonBinaryCollationOrThrow(*de);
    }
    const size_t prod_idx = prod_is_right ? 1u : 0u, cons_idx = prod_is_right ? 0u : 1u; std::vector<const ExecNode *> peeled;
    const ExecNode *cur = node.children[cons_idx].get();
    while (cur != nullptr && peeled.size() < 8u && (cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::DISTINCT) &&
           cur->children.size() == 1u && cur->children[0]) { peeled.push_back(cur); cur = cur->children[0].get(); }
    if (cur == nullptr || cur->kind != ExecNodeKind::COMPARISON_JOIN || cur->children.size() != 2u || !cur->children[0] || !cur->children[1]) {
        return false;
    }
    size_t dg_side = 2u;
    if (cur->children[0]->kind == ExecNodeKind::DELIM_GET) dg_side = 0u; else if (cur->children[1]->kind == ExecNodeKind::DELIM_GET) dg_side = 1u;
    else return false;
    const ExecNode *dg_node = cur->children[dg_side].get(); const ExecNode *other_child = cur->children[1u - dg_side].get();
    if (SubtreeContainsDelimGet(*other_child)) return false;
    const bool valid_inner = (cur->join_type == JoinType::INNER) || (cur->join_type == JoinType::SEMI && dg_side == 0u) ||
        (cur->join_type == JoinType::RIGHT_SEMI && dg_side == 1u);
    const size_t num_delim = node.duplicate_eliminated_columns.size();
    if (!valid_inner || dg_node->output_bindings.size() != num_delim) return false;
    for (size_t j = 0u; j < num_delim && j < dg_node->output_types.size(); ++j) {
        if (dg_node->output_types[j] != node.duplicate_eliminated_columns[j]->return_type) return false;
    }
    std::unordered_map<uint64_t, size_t> dg_bind_to_idx;
    for (size_t j = 0u; j < num_delim; ++j) dg_bind_to_idx[PackBindingKey(dg_node->output_bindings[j])] = j;
    std::unordered_map<uint64_t, size_t> cons_equiv = dg_bind_to_idx;
    if (cur->join_type == JoinType::INNER) {
        for (size_t k = 0u; k < cur->join_conditions.size(); ++k) {
            const ExecJoinCondSpec &ic = cur->join_conditions[k];
            if ((ic.comparison != ExpressionType::COMPARE_EQUAL &&
                 ic.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) || !ic.left || !ic.right) continue;
            const Expression *de = (dg_side == 0u) ? ic.left.get() : ic.right.get();
            const Expression *oe = (dg_side == 0u) ? ic.right.get() : ic.left.get();
            if (de->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF && oe->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &dcr = de->Cast<BoundColumnRefExpression>();
                const BoundColumnRefExpression &ocr = oe->Cast<BoundColumnRefExpression>();
                if (dcr.depth == 0 && ocr.depth == 0 && dcr.return_type == ocr.return_type) {
                    std::unordered_map<uint64_t, size_t>::const_iterator dit = dg_bind_to_idx.find(PackBindingKey(dcr.binding));
                    if (dit != dg_bind_to_idx.end()) cons_equiv[PackBindingKey(ocr.binding)] = dit->second;
                }
            }
        }
    }
    std::vector<uint8_t> matched_dg(num_delim, 0u);
    for (size_t c = 0u; c < node.join_conditions.size(); ++c) {
        const ExecJoinCondSpec &oc = node.join_conditions[c];
        if (oc.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM || !oc.left || !oc.right) return false;
        const Expression *pe = prod_is_right ? oc.right.get() : oc.left.get();
        const Expression *ce = prod_is_right ? oc.left.get() : oc.right.get(); size_t dg_idx = 0u;
        if (!ResolveConsumerExprToDelimCol(ce, peeled, cons_equiv, dg_idx) ||
            dg_idx >= num_delim || !pe->Equals(*node.duplicate_eliminated_columns[dg_idx])) { return false; }
        matched_dg[dg_idx] = 1u;
    }
    ExecNode flat_node; flat_node.kind = ExecNodeKind::COMPARISON_JOIN; flat_node.join_type = is_semi ? JoinType::SEMI : JoinType::ANTI;
    flat_node.output_bindings = node.output_bindings; flat_node.output_types = node.output_types;
    flat_node.left_projection_map = prod_is_right ? node.right_projection_map : node.left_projection_map;
    flat_node.join_conditions.reserve(cur->join_conditions.size()); std::vector<uint8_t> used_dg(num_delim, 0u); bool remap_ok = true;
    for (size_t k = 0u; k < cur->join_conditions.size(); ++k) {
        const ExecJoinCondSpec &ic = cur->join_conditions[k];
        if (!ic.left || !ic.right) return false;
        ExecJoinCondSpec jc;
        if (dg_side == 0u) {
            jc.comparison = ic.comparison; jc.left = ic.left->Copy(); jc.right = ic.right->Copy();
        } else {
            if (!FlipJoinComparisonType(ic.comparison, jc.comparison)) return false;
            jc.left = ic.right->Copy(); jc.right = ic.left->Copy();
        }
        RemapDelimGetRefsRecursive(jc.left, dg_bind_to_idx, node.duplicate_eliminated_columns, used_dg, remap_ok);
        RemapDelimGetRefsRecursive(jc.right, dg_bind_to_idx, node.duplicate_eliminated_columns, used_dg, remap_ok);
        if (!remap_ok) return false;
        flat_node.join_conditions.push_back(std::move(jc));
    }
    if (cur->join_predicate != nullptr) {
        flat_node.join_predicate = cur->join_predicate->Copy();
        RemapDelimGetRefsRecursive(flat_node.join_predicate, dg_bind_to_idx, node.duplicate_eliminated_columns, used_dg, remap_ok);
        if (!remap_ok) return false;
    }
    if (flat_node.join_conditions.empty() && flat_node.join_predicate == nullptr) return false;
    for (size_t j = 0u; j < num_delim; ++j) {
        if (used_dg[j] != 0u && matched_dg[j] == 0u) return false;
    }
    DeviceTable prod_tbl = ExecuteJoinChildNode(state, *node.children[prod_idx]); EnsureHostTableUploadedToGpu(state, prod_tbl);
    DeviceTable other_tbl = ExecuteJoinChildNode(state, *other_child); EnsureHostTableUploadedToGpu(state, other_tbl);
    EnsureCompactedOnGpu(other_tbl, state.device_id);
    if (other_tbl.row_count == 0ULL) {
        if (is_semi) { out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
        DeviceTable res; res.row_count = prod_tbl.row_count; res.device_id = state.device_id; res.bindings = node.output_bindings;
        AppendProjectedClonedCols(prod_tbl, flat_node.left_projection_map, state.device_id, res); ShareFilterBitmaskMeta(prod_tbl, res);
        out_table = std::move(res);
        return true;
    }
    if (prod_tbl.has_filter_bitmask && !CanDirectCoreProbeFilterMask(flat_node, 0u, state.forced_variant)) {
        EnsureCompactedOnGpu(prod_tbl, state.device_id);
    }
    const JoinExecOptions eff_opts = (opts_opt != nullptr) ? *opts_opt : JoinExecOptions();
    out_table = GpuJoinProbeOp::ExecuteJoinOnTables(state, flat_node, prod_tbl, other_tbl, eff_opts);
    return true;
}
} // namespace join_sink_detail

// ============================================================================
// Link-safe Cross-TU Forwarders (called by fragment_executor.cpp until S-4F2)
// ============================================================================
DeviceTable ExecuteJoinNode(ExecRuntimeState &state, const ExecNode &node) { return GpuJoinProbeOp::ExecuteJoinNode(state, node, nullptr); }
DeviceTable ExecuteDelimJoinNode(ExecRuntimeState &state, const ExecNode &node) {
    return GpuJoinProbeOp::ExecuteDelimJoinNode(state, node, nullptr);
}
DeviceTable ExecuteDelimGetNode(ExecRuntimeState &state, const ExecNode &node) {
    if (state.delim_stack.empty() || state.delim_stack.back() == nullptr) {
        throw InternalException("DELIM_GET executed without active DELIM_JOIN context");
    }
    return DelimDistinctSink::MaterializeDelimTableFromEntry(state, node, *state.delim_stack.back());
}

// ============================================================================
// Materialized CTE / CTERef / Window / SetOp (preserved until S-4F1)
// ============================================================================
DeviceTable ExecuteMaterializedCteNode(ExecRuntimeState &state, const ExecNode &node) {
    DeviceTable body;
    { ScopedSuppressActiveSipBlooms suppress_sip(state); body = ExecuteJoinChildNode(state, *node.children[0]); }
    EnsureHostTableUploadedToGpu(state, body); bool had_prev = false; DeviceTable prev_entry;
    std::unordered_map<idx_t, DeviceTable>::iterator it = state.cte_tables.find(node.cte_index);
    if (it != state.cte_tables.end()) { had_prev = true; prev_entry = std::move(it->second); }
    state.cte_tables[node.cte_index] = std::move(body);
    try {
        DeviceTable res = ExecuteJoinChildNode(state, *node.children[1]);
        if (had_prev) state.cte_tables[node.cte_index] = std::move(prev_entry); else state.cte_tables.erase(node.cte_index);
        return res;
    } catch (...) {
        if (had_prev) state.cte_tables[node.cte_index] = std::move(prev_entry); else state.cte_tables.erase(node.cte_index);
        throw;
    }
}
DeviceTable ExecuteCteRefNode(ExecRuntimeState &state, const ExecNode &node) {
    std::unordered_map<idx_t, DeviceTable>::const_iterator it = state.cte_tables.find(node.cte_index);
    if (it == state.cte_tables.end()) throw InternalException("CTE_REF references unmaterialized CTE index");
    DeviceTable out = ShareTable(it->second); out.bindings = node.output_bindings;
    return out;
}
DeviceTable ExecuteWindowNode(ExecRuntimeState &state, const ExecNode &node) { return ExecuteWindowExtNode(state, node); }
DeviceTable ExecuteSetOpNode(ExecRuntimeState &state, const ExecNode &node) {
    DeviceTable lhs = ExecuteJoinChildNode(state, *node.children[0]); DeviceTable rhs = ExecuteJoinChildNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs); EnsureHostTableUploadedToGpu(state, rhs); EnsureCompactedOnGpu(lhs, state.device_id);
    EnsureCompactedOnGpu(rhs, state.device_id); const size_t ncols = node.output_types.size();
    if (!ncols || lhs.columns.size() != ncols || rhs.columns.size() != ncols) {
        throw InternalException("Set operation input and output widths do not match");
    }
    for (size_t c = 0u; c < ncols; ++c) {
        CheckNonBinaryCollationInTypeOrThrow(node.output_types[c]);
        if (lhs.columns[c].logical_type != node.output_types[c]) lhs.columns[c] = CastColumnOnGpu(state, lhs.columns[c], node.output_types[c]);
        if (rhs.columns[c].logical_type != node.output_types[c]) rhs.columns[c] = CastColumnOnGpu(state, rhs.columns[c], node.output_types[c]);
    }
    TenzzaSetOpKind kind = TENZZA_SETOP_UNION;
    if (!TryMapSetOpKind(node.original_type, node.setop_all, kind)) throw NotImplementedException("Unsupported SQL set operation kind");
    if (kind == TENZZA_SETOP_UNION_ALL) {
        std::vector<DeviceTable> parts; parts.push_back(std::move(lhs)); parts.push_back(std::move(rhs));
        DeviceTable out = ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings);
        state.RecordVariant("setop.native_gpu", "native_set_op");
        return out;
    }
    TenzzaSetOpSpec spec{};
    spec.setop_kind = static_cast<int32_t>(kind); const uint64_t cap = lhs.row_count + rhs.row_count; DeviceBuffer d_out_side(cap, state.device_id);
    DeviceBuffer d_out_ids(cap * sizeof(uint32_t), state.device_id);
    TenzzaSetOpResult res{};
    res.capacity_rows = cap; res.d_out_side = d_out_side.As<uint8_t>(); res.d_out_row_ids = d_out_ids.As<uint32_t>();
    EnsureTableFlatOnGpu(lhs, state.device_id); EnsureTableFlatOnGpu(rhs, state.device_id);
    {
        DeviceTable lk = ShareTable(lhs), rk = ShareTable(rhs);
        for (size_t c = 0u; c < ncols; ++c) {
            if (lhs.columns[c].IsNativeNested()) {
                lk.columns[c] = EncodeNativeNestedSortKeyOnGpu(lhs.columns[c], state.device_id);
                rk.columns[c] = EncodeNativeNestedSortKeyOnGpu(rhs.columns[c], state.device_id);
            } else if (node.output_types[c].id() == LogicalTypeId::INTERVAL) {
                lk.columns[c] = MakeTemporalComparisonKey(state, lhs.columns[c]); rk.columns[c] = MakeTemporalComparisonKey(state, rhs.columns[c]);
            }
        }
        if (ncols > TENZZA_WINDOW_MAX_KEYS) {
            vector<LogicalType> ctypes;
            for (size_t c = 0u; c < ncols; ++c) ctypes.push_back(lk.columns[c].logical_type);
            std::vector<DeviceTable> parts; parts.push_back(std::move(lk)); parts.push_back(std::move(rk));
            DeviceTable all = ConcatDeviceTablesOnGpu(state, parts, ctypes, node.output_bindings); DeviceTable codes;
            codes.row_count = cap; codes.device_id = state.device_id;
            codes.columns.push_back(RankCompositeKeys(state, all.columns, {}));
            lk = SliceTable(codes, 0, lhs.row_count, state.device_id); rk = SliceTable(codes, lhs.row_count, rhs.row_count, state.device_id);
        }
        spec.num_cols = static_cast<uint32_t>(lk.columns.size()); std::vector<TenzzaColumnView> lv, rv;
        const TenzzaTableDesc left = lk.BuildTableDesc(lv); const TenzzaTableDesc right = rk.BuildTableDesc(rv);
        DispatchSetOp(left, right, spec, res, state.device_id);
    }
    state.RecordVariant("setop.native_gpu", "native_set_op"); state.RecordKernelLaunch(1ULL); const uint64_t out_n = res.out_row_count;
    if (out_n == 0ULL) return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    DeviceColumn side_col, rid_col; side_col.logical_type = LogicalType::UTINYINT; side_col.dtype = TENZZA_DTYPE_U8;
    side_col.row_count = out_n; side_col.device_id = state.device_id; side_col.data = std::move(d_out_side);
    rid_col.logical_type = LogicalType::INTEGER; rid_col.dtype = TENZZA_DTYPE_I32;
    rid_col.row_count = out_n; rid_col.device_id = state.device_id; rid_col.data = std::move(d_out_ids);
    TenzzaExprProgramDesc is_lhs_prog{};
    is_lhs_prog.num_instructions = 3u; is_lhs_prog.output_reg = 2u; is_lhs_prog.output_dtype = TENZZA_DTYPE_BOOL;
    is_lhs_prog.num_inputs = 1u; is_lhs_prog.max_live_regs = 3u;
    SetJoinInstr(is_lhs_prog.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_U8);
    SetJoinInstr(is_lhs_prog.instructions[1], TENZZA_EOP_CONSTANT, 1u, 0u, 0u, 0u, TENZZA_DTYPE_U8, 0LL);
    SetJoinInstr(is_lhs_prog.instructions[2], TENZZA_EOP_EQUAL, 2u, 0u, 1u, 0u, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> side_in(1u, &side_col);
    DeviceColumn is_lhs_col = RunCompiledProgramOnGpu(state, is_lhs_prog, side_in, LogicalType::BOOLEAN);
    TenzzaExprProgramDesc mask_lhs{};
    mask_lhs.num_instructions = 4u; mask_lhs.output_reg = 3u; mask_lhs.output_dtype = TENZZA_DTYPE_I32;
    mask_lhs.num_inputs = 2u; mask_lhs.max_live_regs = 4u;
    SetJoinInstr(mask_lhs.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
    SetJoinInstr(mask_lhs.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, TENZZA_DTYPE_I32);
    SetJoinInstr(mask_lhs.instructions[2], TENZZA_EOP_CONSTANT, 2u, 0u, 0u, 0u, TENZZA_DTYPE_I32, -1LL);
    SetJoinInstr(mask_lhs.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, TENZZA_DTYPE_I32); TenzzaExprProgramDesc mask_rhs = mask_lhs;
    SetJoinInstr(mask_rhs.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 2u, 1u, TENZZA_DTYPE_I32); std::vector<const DeviceColumn *> idx_in(2u);
    idx_in[0] = &is_lhs_col; idx_in[1] = &rid_col; DeviceColumn lhs_idx = RunCompiledProgramOnGpu(state, mask_lhs, idx_in, LogicalType::INTEGER);
    DeviceColumn rhs_idx = RunCompiledProgramOnGpu(state, mask_rhs, idx_in, LogicalType::INTEGER); DeviceTable out;
    out.row_count = out_n; out.device_id = state.device_id; out.bindings = node.output_bindings; out.columns.reserve(ncols);
    for (size_t c = 0u; c < ncols; ++c) {
        DeviceColumn lg = GatherColumn(lhs.columns[c], lhs_idx.data.As<int32_t>(), out_n, true, state.device_id);
        DeviceColumn rg = GatherColumn(rhs.columns[c], rhs_idx.data.As<int32_t>(), out_n, true, state.device_id);
        if (lg.IsNativeNested()) { out.columns.push_back(MuxNativeNestedColumnsOnGpu(is_lhs_col, lg, rg, state.device_id)); continue; }
        TenzzaExprProgramDesc mp{};
        mp.num_instructions = 4u; mp.output_reg = 3u; mp.output_dtype = static_cast<uint8_t>(lg.dtype); mp.num_inputs = 3u; mp.max_live_regs = 4u;
        if (lg.dtype == TENZZA_DTYPE_I128) mp.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
        if (lg.dtype == TENZZA_DTYPE_VARCHAR) mp.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
        SetJoinInstr(mp.instructions[0], TENZZA_EOP_COLUMN, 0u, 0u, 0u, 0u, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mp.instructions[1], TENZZA_EOP_COLUMN, 1u, 1u, 0u, 0u, static_cast<uint8_t>(lg.dtype));
        SetJoinInstr(mp.instructions[2], TENZZA_EOP_COLUMN, 2u, 2u, 0u, 0u, static_cast<uint8_t>(rg.dtype));
        SetJoinInstr(mp.instructions[3], TENZZA_EOP_CASE_WHEN, 3u, 0u, 1u, 2u, static_cast<uint8_t>(lg.dtype));
        std::vector<const DeviceColumn *> mi(3u); mi[0] = &is_lhs_col; mi[1] = &lg; mi[2] = &rg;
        out.columns.push_back(RunCompiledProgramOnGpu(state, mp, mi, node.output_types[c]));
    }
    return out;
}
} // namespace tenzza
} // namespace duckdb
