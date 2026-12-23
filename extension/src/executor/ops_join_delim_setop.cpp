// SPDX-License-Identifier: Apache-2.0
// Native GPU join node dispatch (SIP / RowId point lookup / late compaction),
// correlated DelimJoin / DelimGet, Materialized CTE / CTERef, Window, and SetOp operators.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/column_bridge.hpp"
#include "abi/nested_column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/join_runtime_aqe.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_window_ext.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_duck_bridge.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"

#include "executor/table_cache_invalidation.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/function/table/table_scan.hpp"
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
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

struct ScopedDelimStackGuard {
    std::vector<const DeviceTable *> &stack;

    ScopedDelimStackGuard(std::vector<const DeviceTable *> &st, const DeviceTable *tbl)
        : stack(st) {
        stack.push_back(tbl);
    }
    ~ScopedDelimStackGuard() {
        if (!stack.empty()) {
            stack.pop_back();
        }
    }
};

// Compacts ONLY columns referenced by `join_conditions` + `join_predicate` into `thin_out`,
// keeping unreferenced wide VARCHAR payload columns uncompacted for late gather after join.
bool TryLateCompactMaskedJoinSide(ExecRuntimeState &state, const ExecNode &node,
                                  size_t side_idx, DeviceTable &orig_tbl,
                                  DeviceTable &thin_out, DeviceBuffer &d_surv_ids_out,
                                  uint64_t &surviving_out) {
    if (!orig_tbl.has_filter_bitmask || orig_tbl.columns.size() < 2u ||
        node.join_conditions.empty()) {
        return false;
    }
    std::unordered_set<uint64_t> ref_binds;
    for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
        const Expression *ex = (side_idx == 0u) ? node.join_conditions[k].left.get()
                                                : node.join_conditions[k].right.get();
        if (!ex || !CollectJoinColRefBindings(*ex, ref_binds)) return false;
    }
    if (node.join_predicate != nullptr &&
        !CollectJoinColRefBindings(*node.join_predicate, ref_binds)) {
        return false;
    }
    if (ref_binds.empty()) return false;
    std::vector<size_t> ref_cols;
    for (size_t c = 0u; c < orig_tbl.bindings.size() && c < orig_tbl.columns.size(); ++c) {
        if (ref_binds.find(PackBindingKey(orig_tbl.bindings[c])) != ref_binds.end()) {
            ref_cols.push_back(c);
        }
    }
    if (ref_cols.empty() || ref_cols.size() >= orig_tbl.columns.size()) {
        return false;
    }
    surviving_out = 0ULL;
    if (orig_tbl.has_filter_surviving_count && orig_tbl.filter_surviving_count == 0ULL) {
        d_surv_ids_out.Reset();
    } else if (orig_tbl.has_filter_surviving_count && !orig_tbl.filter_surviving_row_ids.Empty()) {
        surviving_out = orig_tbl.filter_surviving_count;
        d_surv_ids_out = orig_tbl.filter_surviving_row_ids.Share();
    } else {
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        const uint64_t alloc_n = orig_tbl.has_filter_surviving_count
                                     ? std::max<uint64_t>(1ULL, orig_tbl.filter_surviving_count)
                                     : orig_tbl.row_count;
        d_surv_ids_out.Allocate(alloc_n * sizeof(uint32_t), state.device_id);
        CheckPrimStatus(papi.select_nonzero(nullptr, orig_tbl.filter_bitmask.As<uint64_t>(),
                                           orig_tbl.row_count, d_surv_ids_out.As<uint32_t>(),
                                           &surviving_out, state.device_id),
                       "ExecuteJoinNode:late_compact_select_nonzero");
        state.RecordKernelLaunch(1ULL);
    }
    if (surviving_out == orig_tbl.row_count) {
        orig_tbl.has_filter_bitmask = false;
        orig_tbl.filter_bitmask.Reset();
        orig_tbl.has_filter_surviving_count = false;
        return false;
    }
    thin_out.row_count = surviving_out;
    thin_out.device_id = state.device_id;
    thin_out.bindings.reserve(ref_cols.size());
    thin_out.columns.reserve(ref_cols.size());
    for (size_t i = 0u; i < ref_cols.size(); ++i) {
        const size_t c = ref_cols[i];
        thin_out.bindings.push_back(orig_tbl.bindings[c]);
        if (surviving_out == 0ULL) {
            thin_out.columns.push_back(AllocateDeviceColumn(
                orig_tbl.columns[c].logical_type, orig_tbl.columns[c].dtype, 0ULL, 0ULL, true,
                state.device_id));
        } else {
            thin_out.columns.push_back(GatherColumn(
                orig_tbl.columns[c], d_surv_ids_out.As<int32_t>(), surviving_out, false,
                state.device_id));
        }
    }
    return true;
}

enum : uint64_t { kRowIdPointLookupMaxBuildRows = 65536ULL };

struct RowIdProbeCandidate {
    size_t probe_side;
    size_t build_side;
    size_t cond_idx;
    const ExecNode *proj_node;
    const ExecNode *scan_node;
    std::shared_ptr<TzdbTableHandle> tz;
    DuckTableEntry *dt;
    uint64_t total_rows;
    std::vector<uint32_t> scan_col_indices;
    std::vector<StorageIndex> dt_storage_indices;

    RowIdProbeCandidate()
        : probe_side(0u),
          build_side(1u),
          cond_idx(0u),
          proj_node(nullptr),
          scan_node(nullptr),
          dt(nullptr),
          total_rows(0ULL) {}
};

bool ReadDuckTableRowsByRowIds(ClientContext &ctx, DuckTableEntry &dt,
                               const std::vector<uint32_t> &col_indices,
                               const std::vector<StorageIndex> &storage_indices,
                               const vector<LogicalType> &out_types,
                               const std::vector<uint64_t> &unique_rids,
                               ColumnDataCollection &out_coll) {
    if (col_indices.size() != out_types.size() || storage_indices.size() != out_types.size()) {
        return false;
    }
    if (unique_rids.empty()) {
        return true;
    }
    vector<StorageIndex> phys_cols;
    vector<LogicalType> phys_types;
    std::vector<size_t> phys_out_slots;
    phys_cols.reserve(col_indices.size());
    phys_types.reserve(col_indices.size());
    phys_out_slots.reserve(col_indices.size());
    for (size_t i = 0u; i < col_indices.size(); ++i) {
        if (col_indices[i] == TzdbTableHandle::kRowIdColSentinel ||
            col_indices[i] == TzdbTableHandle::kEmptyColSentinel) {
            continue;
        }
        phys_cols.push_back(storage_indices[i]);
        phys_types.push_back(out_types[i]);
        phys_out_slots.push_back(i);
    }
    auto &tx = DuckTransaction::Get(ctx, dt.catalog);
    ColumnFetchState fetch_pins;
    DataChunk phys_chunk;
    if (!phys_types.empty()) {
        phys_chunk.Initialize(ctx, phys_types);
    }
    DataChunk out_chunk;
    out_chunk.Initialize(ctx, out_types);

    const size_t total = unique_rids.size();
    for (size_t off = 0u; off < total; off += STANDARD_VECTOR_SIZE) {
        const size_t batch = std::min<size_t>(STANDARD_VECTOR_SIZE, total - off);
        Vector rowids(LogicalType::ROW_TYPE, static_cast<idx_t>(batch));
        row_t *rid_dst = FlatVector::GetData<row_t>(rowids);
        for (size_t k = 0u; k < batch; ++k) {
            rid_dst[k] = static_cast<row_t>(unique_rids[off + k]);
        }
        if (!phys_cols.empty()) {
            phys_chunk.Reset();
            dt.GetStorage().Fetch(tx, phys_chunk, phys_cols, rowids,
                                  static_cast<idx_t>(batch), fetch_pins);
            if (phys_chunk.size() != static_cast<idx_t>(batch)) {
                return false;
            }
        }
        out_chunk.Reset();
        for (size_t p = 0u; p < phys_out_slots.size(); ++p) {
            out_chunk.data[phys_out_slots[p]].Reference(phys_chunk.data[p]);
        }
        for (size_t i = 0u; i < col_indices.size(); ++i) {
            if (col_indices[i] == TzdbTableHandle::kRowIdColSentinel) {
                if (out_types[i].id() == LogicalTypeId::UBIGINT) {
                    uint64_t *dst = FlatVector::GetData<uint64_t>(out_chunk.data[i]);
                    for (size_t k = 0u; k < batch; ++k) {
                        dst[k] = unique_rids[off + k];
                    }
                } else {
                    int64_t *dst = FlatVector::GetData<int64_t>(out_chunk.data[i]);
                    for (size_t k = 0u; k < batch; ++k) {
                        dst[k] = static_cast<int64_t>(unique_rids[off + k]);
                    }
                }
            } else if (col_indices[i] == TzdbTableHandle::kEmptyColSentinel) {
                out_chunk.data[i].SetVectorType(VectorType::CONSTANT_VECTOR);
                ConstantVector::SetNull(out_chunk.data[i], true);
            }
        }
        out_chunk.SetCardinality(static_cast<idx_t>(batch));
        out_coll.Append(out_chunk);
    }
    return true;
}

std::shared_ptr<TzdbTableHandle> TryResolveTzdbHandleForScan(ExecRuntimeState &state,
                                                             const ExecNode &scan_node) {
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data) {
        return std::shared_ptr<TzdbTableHandle>();
    }
    std::shared_ptr<TzdbTableHandle> tz = GetTzdbHandleFromBindData(scan_node.bind_data.get());
    if (tz) {
        return tz;
    }
    if (scan_node.table_function.name == "seq_scan") {
        TableScanBindData &bind = scan_node.bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            DuckTableEntry &dt = bind.table.Cast<DuckTableEntry>();
            if (!IsTableCleanForGpuResidentCache(state.exec_ctx.client, dt)) {
                return std::shared_ptr<TzdbTableHandle>();
            }
            std::shared_ptr<TzdbTableHandle> companion =
                FindTzdbForDuckTable(state.exec_ctx.client, dt);
            if (companion &&
                static_cast<uint64_t>(dt.GetStorage().GetTotalRows()) == companion->total_rows()) {
                return companion;
            }
        }
    }
    return std::shared_ptr<TzdbTableHandle>();
}

bool TryMatchRowIdProbeSide(ExecRuntimeState &state, const ExecNode &join_node,
                            size_t probe_side, RowIdProbeCandidate &out_cand) {
    if (probe_side >= join_node.children.size() || !join_node.children[probe_side]) {
        return false;
    }
    const ExecNode *probe_root = join_node.children[probe_side].get();
    const ExecNode *proj_node = nullptr;
    const ExecNode *scan_node = probe_root;
    if (probe_root->kind == ExecNodeKind::PROJECTION) {
        if (probe_root->children.size() != 1u || !probe_root->children[0]) {
            return false;
        }
        if (probe_root->expressions.size() != probe_root->output_bindings.size() ||
            probe_root->expressions.size() != probe_root->output_types.size()) {
            return false;
        }
        for (size_t i = 0; i < probe_root->expressions.size(); ++i) {
            if (!probe_root->expressions[i] || probe_root->expressions[i]->IsVolatile() ||
                ExprContainsErrorFunction(*probe_root->expressions[i])) {
                return false;
            }
        }
        proj_node = probe_root;
        scan_node = probe_root->children[0].get();
    }
    if (!scan_node || scan_node->kind != ExecNodeKind::SEQ_SCAN) {
        return false;
    }
    if (!scan_node->table_function.projection_pushdown) {
        return false;
    }
    if ((scan_node->table_filters && !scan_node->table_filters->filters.empty()) ||
        !scan_node->expressions.empty()) {
        return false;
    }
    if (scan_node->column_ids.empty()) {
        return false;
    }

    std::shared_ptr<TzdbTableHandle> tz = TryResolveTzdbHandleForScan(state, *scan_node);
    DuckTableEntry *dt = nullptr;
    uint64_t total_rows = 0ULL;
    if (tz) {
        total_rows = tz->total_rows();
    } else if (scan_node->table_function.name == "seq_scan" && scan_node->bind_data) {
        TableScanBindData &bind = scan_node->bind_data->Cast<TableScanBindData>();
        if (bind.table.IsDuckTable()) {
            DuckTableEntry &dte = bind.table.Cast<DuckTableEntry>();
            if (IsTableCleanForGpuResidentCache(state.exec_ctx.client, dte)) {
                dt = &dte;
                total_rows = static_cast<uint64_t>(dte.GetStorage().GetTotalRows());
            }
        }
    }
    if (!tz && !dt) {
        return false;
    }

    const bool use_proj_ids = !scan_node->projection_ids.empty();
    const size_t scan_out_cols =
        use_proj_ids ? scan_node->projection_ids.size() : scan_node->column_ids.size();
    if (scan_out_cols == 0u || scan_node->output_bindings.size() != scan_out_cols ||
        scan_node->output_types.size() != scan_out_cols) {
        return false;
    }

    std::vector<uint32_t> scan_col_indices;
    scan_col_indices.reserve(scan_out_cols);
    std::vector<StorageIndex> dt_storage_indices;
    dt_storage_indices.reserve(scan_out_cols);
    std::vector<ColumnBinding> scan_rowid_bindings;
    std::vector<idx_t> scan_rowid_slots;

    for (size_t i = 0; i < scan_out_cols; ++i) {
        const idx_t rel_idx =
            use_proj_ids ? scan_node->projection_ids[i] : static_cast<idx_t>(i);
        if (rel_idx >= scan_node->column_ids.size()) {
            return false;
        }
        const ColumnIndex &ci = scan_node->column_ids[rel_idx];
        if (!ci.GetChildIndexes().empty()) {
            return false;
        }
        TenzzaDType bridge_dt = TENZZA_DTYPE_I64;
        if (!TryMapLogicalTypeToBridgeDType(scan_node->output_types[i], bridge_dt)) {
            return false;
        }
        if (ci.IsRowIdColumn()) {
            if (scan_node->output_types[i].id() != LogicalTypeId::BIGINT &&
                scan_node->output_types[i].id() != LogicalTypeId::UBIGINT) {
                return false;
            }
            scan_col_indices.push_back(TzdbTableHandle::kRowIdColSentinel);
            dt_storage_indices.push_back(StorageIndex(0));
            scan_rowid_bindings.push_back(scan_node->output_bindings[i]);
            scan_rowid_slots.push_back(static_cast<idx_t>(i));
        } else if (ci.IsEmptyColumn()) {
            scan_col_indices.push_back(TzdbTableHandle::kEmptyColSentinel);
            dt_storage_indices.push_back(StorageIndex(0));
        } else if (ci.IsVirtualColumn()) {
            return false;
        } else if (tz) {
            const idx_t primary_idx = ci.GetPrimaryIndex();
            if (primary_idx >= tz->num_cols()) {
                return false;
            }
            const uint32_t cidx = static_cast<uint32_t>(primary_idx);
            if (scan_node->output_types[i].InternalType() !=
                tz->duckdb_types()[cidx].InternalType()) {
                return false;
            }
            scan_col_indices.push_back(cidx);
            dt_storage_indices.push_back(StorageIndex(primary_idx));
        } else {
            const StorageIndex si = TzdbCpuResolveStorageIndex(*dt, ci);
            const idx_t primary_idx = si.GetPrimaryIndex();
            if (primary_idx >= dt->GetStorage().ColumnCount()) {
                return false;
            }
            if (scan_node->output_types[i].InternalType() !=
                dt->GetColumn(ci.ToLogical()).GetType().InternalType()) {
                return false;
            }
            scan_col_indices.push_back(static_cast<uint32_t>(primary_idx));
            dt_storage_indices.push_back(si);
        }
    }
    if (scan_rowid_bindings.empty()) {
        return false;
    }

    std::vector<ColumnBinding> probe_rowid_bindings;
    std::vector<idx_t> probe_rowid_slots;
    if (proj_node != nullptr) {
        for (size_t i = 0; i < proj_node->expressions.size(); ++i) {
            const Expression &pe = *proj_node->expressions[i];
            bool is_rowid_passthrough = false;
            if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const ColumnBinding &b = pe.Cast<BoundColumnRefExpression>().binding;
                for (size_t r = 0; r < scan_rowid_bindings.size(); ++r) {
                    if (scan_rowid_bindings[r] == b) {
                        is_rowid_passthrough = true;
                        break;
                    }
                }
            } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t slot = pe.Cast<BoundReferenceExpression>().index;
                for (size_t r = 0; r < scan_rowid_slots.size(); ++r) {
                    if (scan_rowid_slots[r] == slot) {
                        is_rowid_passthrough = true;
                        break;
                    }
                }
            }
            if (is_rowid_passthrough) {
                probe_rowid_bindings.push_back(proj_node->output_bindings[i]);
                probe_rowid_slots.push_back(static_cast<idx_t>(i));
            }
        }
        if (probe_rowid_bindings.empty()) {
            return false;
        }
    } else {
        probe_rowid_bindings = scan_rowid_bindings;
        probe_rowid_slots = scan_rowid_slots;
    }

    for (size_t k = 0; k < join_node.join_conditions.size(); ++k) {
        const ExecJoinCondSpec &cond = join_node.join_conditions[k];
        if (cond.comparison != ExpressionType::COMPARE_EQUAL || !cond.left || !cond.right) {
            continue;
        }
        const Expression &probe_expr = (probe_side == 0u) ? *cond.left : *cond.right;
        bool matches_rowid = false;
        if (probe_expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const ColumnBinding &b = probe_expr.Cast<BoundColumnRefExpression>().binding;
            for (size_t r = 0; r < probe_rowid_bindings.size(); ++r) {
                if (probe_rowid_bindings[r] == b) {
                    matches_rowid = true;
                    break;
                }
            }
        } else if (probe_expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const idx_t slot = probe_expr.Cast<BoundReferenceExpression>().index;
            for (size_t r = 0; r < probe_rowid_slots.size(); ++r) {
                if (probe_rowid_slots[r] == slot) {
                    matches_rowid = true;
                    break;
                }
            }
        }
        if (matches_rowid) {
            out_cand.probe_side = probe_side;
            out_cand.build_side = 1u - probe_side;
            out_cand.cond_idx = k;
            out_cand.proj_node = proj_node;
            out_cand.scan_node = scan_node;
            out_cand.tz = std::move(tz);
            out_cand.dt = dt;
            out_cand.total_rows = total_rows;
            out_cand.scan_col_indices = std::move(scan_col_indices);
            out_cand.dt_storage_indices = std::move(dt_storage_indices);
            return true;
        }
    }
    return false;
}

bool TrySelectRowIdProbeCandidate(ExecRuntimeState &state, const ExecNode &node,
                                  RowIdProbeCandidate &out_cand) {
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        node.join_conditions.empty()) {
        return false;
    }
    if (node.join_type == JoinType::SEMI) {
        if (TryMatchRowIdProbeSide(state, node, 0u, out_cand)) {
            return true;
        }
        return TryMatchRowIdProbeSide(state, node, 1u, out_cand);
    }
    if (node.join_type == JoinType::RIGHT_SEMI) {
        if (TryMatchRowIdProbeSide(state, node, 1u, out_cand)) {
            return true;
        }
        return TryMatchRowIdProbeSide(state, node, 0u, out_cand);
    }
    if (node.join_type == JoinType::INNER) {
        RowIdProbeCandidate c0;
        RowIdProbeCandidate c1;
        const bool m0 = TryMatchRowIdProbeSide(state, node, 0u, c0);
        const bool m1 = TryMatchRowIdProbeSide(state, node, 1u, c1);
        if (m0 && !m1) {
            out_cand = std::move(c0);
            return true;
        }
        if (m1 && !m0) {
            out_cand = std::move(c1);
            return true;
        }
        if (m0 && m1) {
            if (c1.total_rows > c0.total_rows ||
                (c1.total_rows == c0.total_rows &&
                 c1.scan_col_indices.size() > c0.scan_col_indices.size())) {
                out_cand = std::move(c1);
            } else {
                out_cand = std::move(c0);
            }
            return true;
        }
    }
    return false;
}

bool TryExtractUniqueBuildRowIds(ExecRuntimeState &state, const DeviceTable &build_table,
                                 const Expression &build_expr, uint64_t total_rows,
                                 std::vector<uint64_t> &unique_rids_out) {
    unique_rids_out.clear();
    if (build_table.row_count == 0ULL) {
        return true;
    }
    CheckNonBinaryCollationOrThrow(build_expr);
    DeviceColumn key_col =
        EvaluateExprOnGpu(state, build_table, build_expr, ExprLoweringSite::JOIN_RESIDUAL);
    if (key_col.row_count != build_table.row_count) {
        return false;
    }

    const LogicalTypeId tid = key_col.logical_type.id();
    if (tid == LogicalTypeId::SQLNULL) {
        return true;
    }
    if (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT ||
        tid == LogicalTypeId::INTEGER || tid == LogicalTypeId::UTINYINT ||
        tid == LogicalTypeId::USMALLINT || tid == LogicalTypeId::UINTEGER) {
        key_col = CastColumnOnGpu(state, key_col, LogicalType::BIGINT);
    } else if (tid != LogicalTypeId::BIGINT && tid != LogicalTypeId::UBIGINT) {
        return false;
    }

    if (key_col.dtype != TENZZA_DTYPE_I64 && key_col.dtype != TENZZA_DTYPE_U64) {
        return false;
    }
    if (key_col.IsStoreRef()) {
        EnsureFlatOnGpu(key_col, state.device_id);
    }

    const uint64_t n = key_col.row_count;
    std::vector<uint64_t> h_valid;
    const bool check_valid = !key_col.valid_bits.Empty();
    if (check_valid) {
        const uint64_t vwords = BitmaskWordCount(n);
        h_valid.resize(static_cast<size_t>(vwords), 0ULL);
        key_col.valid_bits.CopyToHost(h_valid.data(), vwords * sizeof(uint64_t));
    }
    auto is_row_valid = [&](uint64_t i) -> bool {
        if (!check_valid) {
            return true;
        }
        return ((h_valid[static_cast<size_t>(i >> 6u)] >> (i & 63ULL)) & 1ULL) != 0ULL;
    };

    unique_rids_out.reserve(static_cast<size_t>(n));
    if (key_col.dtype == TENZZA_DTYPE_U64) {
        std::vector<uint64_t> h_vals(static_cast<size_t>(n), 0ULL);
        key_col.data.CopyToHost(h_vals.data(), n * sizeof(uint64_t));
        for (uint64_t i = 0ULL; i < n; ++i) {
            if (!is_row_valid(i)) {
                continue;
            }
            const uint64_t rid = h_vals[static_cast<size_t>(i)];
            if (rid < total_rows) {
                unique_rids_out.push_back(rid);
            }
        }
    } else {
        std::vector<int64_t> h_vals(static_cast<size_t>(n), 0LL);
        key_col.data.CopyToHost(h_vals.data(), n * sizeof(int64_t));
        for (uint64_t i = 0ULL; i < n; ++i) {
            if (!is_row_valid(i)) {
                continue;
            }
            const int64_t rid = h_vals[static_cast<size_t>(i)];
            if (rid >= 0LL && static_cast<uint64_t>(rid) < total_rows) {
                unique_rids_out.push_back(static_cast<uint64_t>(rid));
            }
        }
    }

    if (unique_rids_out.size() > 1u) {
        std::sort(unique_rids_out.begin(), unique_rids_out.end());
        unique_rids_out.erase(std::unique(unique_rids_out.begin(), unique_rids_out.end()),
                              unique_rids_out.end());
    }
    return true;
}

} // namespace

// ============================================================================
// Join, Correlated DelimJoin / DelimGet, Materialized CTE / CTERef
// ============================================================================

DeviceTable ExecuteJoinNode(ExecRuntimeState &state, const ExecNode &node) {
    // F13: Fold 0/1-row scalar subquery RHS directly into GPU filters / constant broadcasts
    // (and enforce DuckDB's `> 1 row` InvalidInputException even when the probe side is empty).
    if (node.has_scalar_subquery_rhs) {
        DeviceTable sq_out;
        if (TryExecuteScalarSubqueryJoinRhs(state, node, sq_out)) {
            return sq_out;
        }
    }

    RowIdProbeCandidate cand;
    if (TrySelectRowIdProbeCandidate(state, node, cand)) {
        // Evaluate the build side first: when it returns <= 65536 rows (e.g. DuckDB's
        // LateMaterialization TOP_N/LIMIT SEMI join or selective INNER join on rowid), point-fetch
        // ONLY the matching row IDs from `.tzdb` and feed the tiny probe subset into the existing
        // GPU join executor for 100% exact semantics (including extra conditions & predicates).
        DeviceTable build_table = ExecuteExecNode(state, *node.children[cand.build_side]);
        EnsureHostTableUploadedToGpu(state, build_table);
        EnsureCompactedOnGpu(build_table, state.device_id);

        auto finish_join = [&](DeviceTable &probe_table) -> DeviceTable {
            if (cand.probe_side == 0u) {
                return ExecuteJoinOnTables(state, node, probe_table, build_table);
            }
            return ExecuteJoinOnTables(state, node, build_table, probe_table);
        };

        if (build_table.row_count == 0ULL) {
            if (cand.tz) {
                SetStorageBackend("tzdb");
                SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));
            } else {
                SetStorageBackend("duckdb");
            }
            if (state.forced_variant.empty()) {
                return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            }
            const ExecNode &probe_root = *node.children[cand.probe_side];
            DeviceTable empty_probe = MakeEmptyTableFromSchema(
                probe_root.output_types, probe_root.output_bindings, state.device_id);
            return finish_join(empty_probe);
        }

        if (build_table.row_count <= kRowIdPointLookupMaxBuildRows) {
            const ExecJoinCondSpec &cond = node.join_conditions[cand.cond_idx];
            const Expression &build_expr = (cand.probe_side == 0u) ? *cond.right : *cond.left;
            std::vector<uint64_t> unique_rids;
            if (TryExtractUniqueBuildRowIds(state, build_table, build_expr, cand.total_rows,
                                            unique_rids)) {
                if (unique_rids.empty()) {
                    if (cand.tz) {
                        SetStorageBackend("tzdb");
                        SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));
                    } else {
                        SetStorageBackend("duckdb");
                    }
                    if (state.forced_variant.empty()) {
                        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                         state.device_id);
                    }
                    const ExecNode &probe_root = *node.children[cand.probe_side];
                    DeviceTable empty_probe = MakeEmptyTableFromSchema(
                        probe_root.output_types, probe_root.output_bindings, state.device_id);
                    return finish_join(empty_probe);
                }

                shared_ptr<ColumnDataCollection> probe_coll =
                    make_shared_ptr<ColumnDataCollection>(state.exec_ctx.client,
                                                          cand.scan_node->output_types);
                std::string read_err;
                const bool read_ok = cand.tz
                    ? cand.tz->ReadRowsByRowIds(cand.scan_col_indices, cand.scan_node->output_types,
                                                unique_rids, *probe_coll, read_err)
                    : ReadDuckTableRowsByRowIds(state.exec_ctx.client, *cand.dt,
                                                cand.scan_col_indices, cand.dt_storage_indices,
                                                cand.scan_node->output_types, unique_rids,
                                                *probe_coll);
                if (read_ok &&
                    static_cast<uint64_t>(probe_coll->Count()) ==
                        static_cast<uint64_t>(unique_rids.size())) {
                    if (cand.tz) {
                        SetStorageBackend("tzdb");
                        SetStorageIoTransport(IoTransportKindToName(cand.tz->transport_kind()));
                    } else {
                        SetStorageBackend("duckdb");
                    }

                    // Zero-GPU-roundtrip host-direct fast path for tiny RowID SEMI/RIGHT_SEMI
                    // point-lookup joins: keep wide tiny results (<= 4096 rows) on host so
                    // downstream projections / tiny sorts / root output avoid hundreds of
                    // synchronous per-column H2D + D2H CUDA transfers.
                    const bool is_probe_semi =
                        (node.join_type == JoinType::SEMI && cand.probe_side == 0u) ||
                        (node.join_type == JoinType::RIGHT_SEMI && cand.probe_side == 1u);
                    if (is_probe_semi && unique_rids.size() <= 4096ULL &&
                        node.join_conditions.size() == 1u && !node.join_predicate &&
                        state.forced_variant.empty()) {
                        CheckNonBinaryCollationOrThrow(*cond.left);
                        CheckNonBinaryCollationOrThrow(*cond.right);
                        shared_ptr<ColumnDataCollection> cur_coll = probe_coll;
                        bool host_ok = true;
                        if (cand.proj_node != nullptr) {
                            shared_ptr<ColumnDataCollection> proj_coll =
                                make_shared_ptr<ColumnDataCollection>(
                                    state.exec_ctx.client, cand.proj_node->output_types);
                            if (TryExecuteHostProjectionOnCollection(
                                    state, *cand.proj_node, *cur_coll,
                                    cand.scan_node->output_bindings, *proj_coll)) {
                                cur_coll = proj_coll;
                            } else {
                                host_ok = false;
                            }
                        }
                        if (host_ok) {
                            const vector<idx_t> &pmap = (cand.probe_side == 0u)
                                                            ? node.left_projection_map
                                                            : node.right_projection_map;
                            shared_ptr<ColumnDataCollection> out_coll =
                                TryProjectHostCollectionByMap(state.exec_ctx.client, cur_coll,
                                                              pmap, node.output_types);
                            if (out_coll &&
                                out_coll->ColumnCount() == node.output_bindings.size()) {
                                return MakeHostBackedTable(state, out_coll,
                                                              node.output_bindings);
                            }
                        }
                    }

                    DeviceTable probe_table = UploadCollectionToTable(
                        *probe_coll, cand.scan_node->output_bindings, state.device_id);
                    if (cand.proj_node != nullptr) {
                        DeviceTable proj_table;
                        proj_table.row_count = probe_table.row_count;
                        proj_table.device_id = state.device_id;
                        proj_table.bindings = cand.proj_node->output_bindings;
                        proj_table.columns.reserve(cand.proj_node->expressions.size());
                        for (size_t i = 0; i < cand.proj_node->expressions.size(); ++i) {
                            proj_table.columns.push_back(EvaluateExprOnGpu(
                                state, probe_table, *cand.proj_node->expressions[i],
                                ExprLoweringSite::PROJECTION));
                        }
                        probe_table = std::move(proj_table);
                    }
                    return finish_join(probe_table);
                }
            }
        }

        // Fallthrough when build_table exceeds threshold or point-lookup was inapplicable:
        // reuse the already-evaluated build_table so zero work is wasted.
        DeviceTable probe_table = ExecuteExecNode(state, *node.children[cand.probe_side]);
        EnsureHostTableUploadedToGpu(state, probe_table);
        EnsureCompactedOnGpu(probe_table, state.device_id);
        return finish_join(probe_table);
    }

    // F5: Build-side Bloom + Min/Max SIP pushdown (`.tzdb` RG pruning + GPU Bloom bitmask).
    {
        DeviceTable sip_out;
        if (TryExecuteSipHashJoin(state, node, sip_out)) {
            return sip_out;
        }
    }

    // Intra-query Scan/Filter CSE for self-joins & repeated identical scan+filter subplans.
    DeviceTable lhs;
    DeviceTable rhs;
    if (!TryExecuteIdenticalScanFilterPair(state, *node.children[0], *node.children[1], lhs, rhs)) {
        lhs = ExecuteExecNode(state, *node.children[0]);
        rhs = ExecuteExecNode(state, *node.children[1]);
        EnsureHostTableUploadedToGpu(state, lhs);
        EnsureHostTableUploadedToGpu(state, rhs);
    }

    // Determine which side is logical probe vs build via observed surviving rows & GPU cost.
    const GpuHardwareCostProfile hw = QueryGpuHardwareCostProfile(state.device_id);
    size_t probe_side = 0u;
    if (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI) {
        probe_side = 1u;
    } else if (node.join_type == JoinType::INNER) {
        if (ShouldSwapInnerSidesAtRuntime(hw, lhs, rhs, node.join_type,
                                          RuntimeJoinSideForce::AUTO,
                                          static_cast<uint32_t>(node.join_conditions.size()))) {
            probe_side = 1u;
        }
    }
    const size_t build_side = 1u - probe_side;
    const DeviceTable &probe_cand = (probe_side == 0u) ? lhs : rhs;
    const DeviceTable &build_cand = (build_side == 0u) ? lhs : rhs;
    const uint64_t obs_build_rows = EffectiveObservedRows(build_cand);
    const bool sparse_masked_probe =
        probe_cand.has_filter_bitmask &&
        ((probe_cand.has_filter_surviving_count &&
          probe_cand.filter_surviving_count * 4ULL < probe_cand.row_count) ||
         ExceedsHardwareL2JoinBuildThreshold(
             hw, obs_build_rows, static_cast<uint32_t>(node.join_conditions.size())));
    const bool direct_probe_mask =
        CanDirectCoreProbeFilterMask(node, probe_side, state.forced_variant) &&
        !sparse_masked_probe;

    DeviceTable thin_lhs, thin_rhs;
    DeviceBuffer d_lhs_orig_ids, d_rhs_orig_ids;
    uint64_t lhs_surv = 0ULL, rhs_surv = 0ULL;
    bool use_thin_lhs = false, use_thin_rhs = false;
    LateProbePayloadOverride ov;
    bool have_ov = false;

    const bool lhs_emits_payloads =
        (node.join_type != JoinType::RIGHT_SEMI && node.join_type != JoinType::RIGHT_ANTI);
    const bool rhs_emits_payloads =
        (node.join_type != JoinType::SEMI && node.join_type != JoinType::ANTI &&
         node.join_type != JoinType::MARK);

    // Prepare LHS: leave uncompacted if it's the direct-mask Core probe side; otherwise
    // late-compact ONLY referenced key/residual columns (except MARK LHS which clones all cols).
    if (lhs.has_filter_bitmask) {
        const bool keep_lhs_mask = (probe_side == 0u && direct_probe_mask);
        if (!keep_lhs_mask) {
            if (node.join_type != JoinType::MARK &&
                TryLateCompactMaskedJoinSide(state, node, 0u, lhs, thin_lhs, d_lhs_orig_ids,
                                             lhs_surv)) {
                use_thin_lhs = true;
                if (lhs_emits_payloads) {
                    ov.orig_lhs = &lhs;
                    ov.d_lhs_orig_ids = &d_lhs_orig_ids;
                    ov.lhs_compacted_rows = lhs_surv;
                    have_ov = true;
                }
            } else {
                EnsureCompactedOnGpu(lhs, state.device_id);
            }
        }
    }

    // Prepare RHS: leave uncompacted if it's the direct-mask Core probe side; otherwise
    // late-compact ONLY referenced key/residual columns (never compacting wide dead payloads!).
    if (rhs.has_filter_bitmask) {
        const bool keep_rhs_mask = (probe_side == 1u && direct_probe_mask);
        if (!keep_rhs_mask) {
            if (TryLateCompactMaskedJoinSide(state, node, 1u, rhs, thin_rhs, d_rhs_orig_ids,
                                             rhs_surv)) {
                use_thin_rhs = true;
                if (rhs_emits_payloads) {
                    ov.orig_rhs = &rhs;
                    ov.d_rhs_orig_ids = &d_rhs_orig_ids;
                    ov.rhs_compacted_rows = rhs_surv;
                    have_ov = true;
                }
            } else {
                EnsureCompactedOnGpu(rhs, state.device_id);
            }
        }
    }
    (void)build_side;

    return ExecuteJoinOnTables(state, node, use_thin_lhs ? thin_lhs : lhs,
                               use_thin_rhs ? thin_rhs : rhs, have_ov ? &ov : nullptr);
}


bool SubtreeContainsDelimGet(const ExecNode &n) {
    if (n.kind == ExecNodeKind::DELIM_GET) {
        return true;
    }
    for (size_t i = 0u; i < n.children.size(); ++i) {
        if (n.children[i] && SubtreeContainsDelimGet(*n.children[i])) {
            return true;
        }
    }
    return false;
}

bool FlipJoinComparisonType(ExpressionType cmp, ExpressionType &flipped_out) {
    switch (cmp) {
    case ExpressionType::COMPARE_EQUAL:
    case ExpressionType::COMPARE_NOT_DISTINCT_FROM:
    case ExpressionType::COMPARE_NOTEQUAL:
    case ExpressionType::COMPARE_DISTINCT_FROM:
        flipped_out = cmp;
        return true;
    case ExpressionType::COMPARE_LESSTHAN:
        flipped_out = ExpressionType::COMPARE_GREATERTHAN;
        return true;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        flipped_out = ExpressionType::COMPARE_GREATERTHANOREQUALTO;
        return true;
    case ExpressionType::COMPARE_GREATERTHAN:
        flipped_out = ExpressionType::COMPARE_LESSTHAN;
        return true;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        flipped_out = ExpressionType::COMPARE_LESSTHANOREQUALTO;
        return true;
    default:
        return false;
    }
}

bool ResolveConsumerExprToDelimCol(const Expression *expr,
                                   const std::vector<const ExecNode *> &peeled,
                                   const std::unordered_map<uint64_t, size_t> &dg_bind_to_idx,
                                   size_t &dg_idx_out) {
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
                    if (pn->output_bindings[c] == cr.binding) {
                        slot = c;
                        break;
                    }
                }
            } else if (cur->GetExpressionClass() == ExpressionClass::BOUND_REF) {
                slot = static_cast<size_t>(cur->Cast<BoundReferenceExpression>().index);
            } else {
                return false;
            }
            if (slot >= pn->expressions.size() || !pn->expressions[slot]) {
                return false;
            }
            cur = pn->expressions[slot].get();
        } else if (pn->kind == ExecNodeKind::DISTINCT) {
            if (cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                return false;
            }
        } else {
            return false;
        }
    }
    if (!cur || cur->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
        return false;
    }
    const BoundColumnRefExpression &dg_cr = cur->Cast<BoundColumnRefExpression>();
    if (dg_cr.depth != 0) {
        return false;
    }
    std::unordered_map<uint64_t, size_t>::const_iterator it =
        dg_bind_to_idx.find(PackBindingKey(dg_cr.binding));
    if (it == dg_bind_to_idx.end()) {
        return false;
    }
    dg_idx_out = it->second;
    return true;
}

void RemapDelimGetRefsRecursive(unique_ptr<Expression> &expr,
                                const std::unordered_map<uint64_t, size_t> &dg_bind_to_idx,
                                const vector<unique_ptr<Expression>> &delim_exprs,
                                std::vector<uint8_t> &used_dg, bool &ok) {
    if (!expr || !ok) {
        return;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            ok = false;
            return;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            dg_bind_to_idx.find(PackBindingKey(cr.binding));
        if (it != dg_bind_to_idx.end()) {
            const size_t idx = it->second;
            if (idx >= delim_exprs.size() || !delim_exprs[idx] ||
                delim_exprs[idx]->return_type != cr.return_type) {
                ok = false;
                return;
            }
            used_dg[idx] = 1u;
            expr = delim_exprs[idx]->Copy();
        }
        return;
    }
    if (expr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        ok = false;
        return;
    }
    ExpressionIterator::EnumerateChildren(*expr, [&](unique_ptr<Expression> &child) {
        RemapDelimGetRefsRecursive(child, dg_bind_to_idx, delim_exprs, used_dg, ok);
    });
}

bool TryFlattenCorrelatedSemiAntiDelimJoin(ExecRuntimeState &state, const ExecNode &node,
                                           DeviceTable &out_table) {
    if (!state.forced_variant.empty() || state.disable_specializations) {
        return false;
    }
    if (node.children.size() != 2u || !node.children[0] || !node.children[1] ||
        node.join_predicate != nullptr || node.join_conditions.empty() ||
        node.duplicate_eliminated_columns.empty()) {
        return false;
    }

    const bool prod_is_right = node.delim_flipped;
    bool is_semi = false;
    if (!prod_is_right) {
        if (node.join_type == JoinType::SEMI) {
            is_semi = true;
        } else if (node.join_type == JoinType::ANTI) {
            is_semi = false;
        } else {
            return false;
        }
    } else {
        if (node.join_type == JoinType::RIGHT_SEMI) {
            is_semi = true;
        } else if (node.join_type == JoinType::RIGHT_ANTI) {
            is_semi = false;
        } else {
            return false;
        }
    }

    for (size_t i = 0u; i < node.duplicate_eliminated_columns.size(); ++i) {
        const unique_ptr<Expression> &de = node.duplicate_eliminated_columns[i];
        if (!de || de->IsVolatile() || de->HasSubquery() || ExprContainsErrorFunction(*de)) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*de);
    }

    const size_t producer_idx = prod_is_right ? 1u : 0u;
    const size_t consumer_idx = prod_is_right ? 0u : 1u;

    std::vector<const ExecNode *> peeled;
    const ExecNode *cur = node.children[consumer_idx].get();
    while (cur != nullptr && peeled.size() < 8u &&
           (cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::DISTINCT) &&
           cur->children.size() == 1u && cur->children[0]) {
        peeled.push_back(cur);
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::COMPARISON_JOIN ||
        cur->children.size() != 2u || !cur->children[0] || !cur->children[1]) {
        return false;
    }

    size_t dg_side = 2u;
    if (cur->children[0]->kind == ExecNodeKind::DELIM_GET) {
        dg_side = 0u;
    } else if (cur->children[1]->kind == ExecNodeKind::DELIM_GET) {
        dg_side = 1u;
    } else {
        return false;
    }
    const ExecNode *dg_node = cur->children[dg_side].get();
    const ExecNode *other_child = cur->children[1u - dg_side].get();
    if (SubtreeContainsDelimGet(*other_child)) {
        return false;
    }

    const bool valid_inner_type =
        (cur->join_type == JoinType::INNER) ||
        (cur->join_type == JoinType::SEMI && dg_side == 0u) ||
        (cur->join_type == JoinType::RIGHT_SEMI && dg_side == 1u);
    if (!valid_inner_type) {
        return false;
    }

    const size_t num_delim = node.duplicate_eliminated_columns.size();
    if (dg_node->output_bindings.size() != num_delim) {
        return false;
    }
    for (size_t j = 0u; j < num_delim && j < dg_node->output_types.size(); ++j) {
        if (dg_node->output_types[j] != node.duplicate_eliminated_columns[j]->return_type) {
            return false;
        }
    }

    std::unordered_map<uint64_t, size_t> dg_bind_to_idx;
    dg_bind_to_idx.reserve(num_delim);
    for (size_t j = 0u; j < num_delim; ++j) {
        dg_bind_to_idx[PackBindingKey(dg_node->output_bindings[j])] = j;
    }

    // For an INNER join between DELIM_GET and other_child, DuckDB's equivalence-set optimizer
    // may project `other_child.col` instead of `DELIM_GET.col` when `DELIM_GET.col = other_child.col`.
    // Keep this equivalence map strictly separate from `dg_bind_to_idx` so remapping never rewrites
    // `other_child` references inside the flattened join conditions.
    std::unordered_map<uint64_t, size_t> consumer_equiv_to_dg = dg_bind_to_idx;
    if (cur->join_type == JoinType::INNER) {
        for (size_t k = 0u; k < cur->join_conditions.size(); ++k) {
            const ExecJoinCondSpec &ic = cur->join_conditions[k];
            if ((ic.comparison != ExpressionType::COMPARE_EQUAL &&
                 ic.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) ||
                !ic.left || !ic.right) {
                continue;
            }
            const Expression *dg_e = (dg_side == 0u) ? ic.left.get() : ic.right.get();
            const Expression *ot_e = (dg_side == 0u) ? ic.right.get() : ic.left.get();
            if (dg_e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                ot_e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &dcr = dg_e->Cast<BoundColumnRefExpression>();
                const BoundColumnRefExpression &ocr = ot_e->Cast<BoundColumnRefExpression>();
                if (dcr.depth == 0 && ocr.depth == 0 && dcr.return_type == ocr.return_type) {
                    std::unordered_map<uint64_t, size_t>::const_iterator dit =
                        dg_bind_to_idx.find(PackBindingKey(dcr.binding));
                    if (dit != dg_bind_to_idx.end()) {
                        consumer_equiv_to_dg[PackBindingKey(ocr.binding)] = dit->second;
                    }
                }
            }
        }
    }

    std::vector<uint8_t> matched_dg(num_delim, 0u);
    for (size_t c = 0u; c < node.join_conditions.size(); ++c) {
        const ExecJoinCondSpec &oc = node.join_conditions[c];
        if (oc.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM || !oc.left || !oc.right) {
            return false;
        }
        const Expression *prod_e = prod_is_right ? oc.right.get() : oc.left.get();
        const Expression *cons_e = prod_is_right ? oc.left.get() : oc.right.get();
        size_t dg_idx = 0u;
        if (!ResolveConsumerExprToDelimCol(cons_e, peeled, consumer_equiv_to_dg, dg_idx)) {
            return false;
        }
        if (dg_idx >= num_delim || !prod_e->Equals(*node.duplicate_eliminated_columns[dg_idx])) {
            return false;
        }
        matched_dg[dg_idx] = 1u;
    }

    ExecNode flat_node;
    flat_node.kind = ExecNodeKind::COMPARISON_JOIN;
    flat_node.join_type = is_semi ? JoinType::SEMI : JoinType::ANTI;
    flat_node.output_bindings = node.output_bindings;
    flat_node.output_types = node.output_types;
    flat_node.left_projection_map =
        prod_is_right ? node.right_projection_map : node.left_projection_map;
    flat_node.join_conditions.reserve(cur->join_conditions.size());

    std::vector<uint8_t> used_dg(num_delim, 0u);
    bool remap_ok = true;
    for (size_t k = 0u; k < cur->join_conditions.size(); ++k) {
        const ExecJoinCondSpec &ic = cur->join_conditions[k];
        if (!ic.left || !ic.right) {
            return false;
        }
        ExecJoinCondSpec jc;
        if (dg_side == 0u) {
            jc.comparison = ic.comparison;
            jc.left = ic.left->Copy();
            jc.right = ic.right->Copy();
        } else {
            if (!FlipJoinComparisonType(ic.comparison, jc.comparison)) {
                return false;
            }
            jc.left = ic.right->Copy();
            jc.right = ic.left->Copy();
        }
        RemapDelimGetRefsRecursive(jc.left, dg_bind_to_idx, node.duplicate_eliminated_columns,
                                   used_dg, remap_ok);
        RemapDelimGetRefsRecursive(jc.right, dg_bind_to_idx, node.duplicate_eliminated_columns,
                                   used_dg, remap_ok);
        if (!remap_ok) {
            return false;
        }
        flat_node.join_conditions.push_back(std::move(jc));
    }
    if (cur->join_predicate != nullptr) {
        flat_node.join_predicate = cur->join_predicate->Copy();
        RemapDelimGetRefsRecursive(flat_node.join_predicate, dg_bind_to_idx,
                                   node.duplicate_eliminated_columns, used_dg, remap_ok);
        if (!remap_ok) {
            return false;
        }
    }
    if (flat_node.join_conditions.empty() && flat_node.join_predicate == nullptr) {
        return false;
    }
    for (size_t j = 0u; j < num_delim; ++j) {
        if (used_dg[j] != 0u && matched_dg[j] == 0u) {
            return false;
        }
    }

    DeviceTable producer_table = ExecuteExecNode(state, *node.children[producer_idx]);
    EnsureHostTableUploadedToGpu(state, producer_table);
    DeviceTable other_table = ExecuteExecNode(state, *other_child);
    EnsureHostTableUploadedToGpu(state, other_table);
    EnsureCompactedOnGpu(other_table, state.device_id);

    if (other_table.row_count == 0ULL) {
        if (is_semi) {
            out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            return true;
        }
        DeviceTable res;
        res.row_count = producer_table.row_count;
        res.device_id = state.device_id;
        res.bindings = node.output_bindings;
        AppendProjectedClonedCols(producer_table, flat_node.left_projection_map,
                                  state.device_id, res);
        ShareFilterBitmaskMeta(producer_table, res);
        out_table = std::move(res);
        return true;
    }

    if (producer_table.has_filter_bitmask &&
        !CanDirectCoreProbeFilterMask(flat_node, 0u, state.forced_variant)) {
        EnsureCompactedOnGpu(producer_table, state.device_id);
    }

    out_table = ExecuteJoinOnTables(state, flat_node, producer_table, other_table);
    return true;
}

DeviceTable ExecuteDelimJoinNode(ExecRuntimeState &state, const ExecNode &node) {
    {
        DeviceTable flat_out;
        if (TryFlattenCorrelatedSemiAntiDelimJoin(state, node, flat_out)) {
            return flat_out;
        }
    }
    const size_t producer_idx = node.delim_flipped ? 1u : 0u;
    const size_t consumer_idx = node.delim_flipped ? 0u : 1u;

    // 1. Evaluate the delim-producing child (preserve lazy filter_bitmask when safe!).
    DeviceTable producer_table = ExecuteExecNode(state, *node.children[producer_idx]);
    EnsureHostTableUploadedToGpu(state, producer_table);

    bool delim_exprs_direct = true;
    for (size_t i = 0u; i < node.duplicate_eliminated_columns.size(); ++i) {
        if (!node.duplicate_eliminated_columns[i]) {
            delim_exprs_direct = false;
            break;
        }
        const ExpressionClass cls = node.duplicate_eliminated_columns[i]->GetExpressionClass();
        if (cls != ExpressionClass::BOUND_COLUMN_REF && cls != ExpressionClass::BOUND_REF &&
            cls != ExpressionClass::BOUND_CONSTANT) {
            delim_exprs_direct = false;
            break;
        }
    }
    const bool keep_prod_mask =
        producer_table.has_filter_bitmask && delim_exprs_direct &&
        CanDirectCoreProbeFilterMask(node, producer_idx, state.forced_variant);
    if (producer_table.has_filter_bitmask && !keep_prod_mask) {
        EnsureCompactedOnGpu(producer_table, state.device_id);
    }

    // 2. Evaluate duplicate_eliminated_columns on the producer and deduplicate on GPU.
    DeviceTable raw_delim;
    raw_delim.row_count = producer_table.row_count;
    raw_delim.device_id = state.device_id;
    std::vector<idx_t> all_delim_cols;
    raw_delim.columns.reserve(node.duplicate_eliminated_columns.size());
    raw_delim.bindings.reserve(node.duplicate_eliminated_columns.size());
    all_delim_cols.reserve(node.duplicate_eliminated_columns.size());
    for (size_t i = 0; i < node.duplicate_eliminated_columns.size(); ++i) {
        CheckNonBinaryCollationOrThrow(*node.duplicate_eliminated_columns[i]);
        raw_delim.columns.push_back(EvaluateExprOnGpu(
            state, producer_table, *node.duplicate_eliminated_columns[i],
            ExprLoweringSite::GROUP_BY_KEY));
        raw_delim.bindings.push_back(ColumnBinding(0, i));
        all_delim_cols.push_back(static_cast<idx_t>(i));
    }
    if (producer_table.has_filter_bitmask) {
        ShareFilterBitmaskMeta(producer_table, raw_delim);
    }

    DeviceTable dedup_delim = DeduplicateTableOnGpu(state, raw_delim, all_delim_cols);

    // 3. Push deduplicated delim table onto the execution stack and evaluate consumer child.
    DeviceTable consumer_table;
    {
        ScopedDelimStackGuard guard(state.delim_stack, &dedup_delim);
        consumer_table = ExecuteExecNode(state, *node.children[consumer_idx]);
    }
    EnsureHostTableUploadedToGpu(state, consumer_table);
    EnsureCompactedOnGpu(consumer_table, state.device_id);

    // 4. Short-circuit empty consumer when valid (no forced variant).
    if (consumer_table.row_count == 0ULL && state.forced_variant.empty()) {
        const bool empty_out =
            (node.join_type == JoinType::INNER) ||
            (node.join_type == JoinType::SEMI && !node.delim_flipped) ||
            (node.join_type == JoinType::RIGHT_SEMI && node.delim_flipped);
        if (empty_out) {
            return MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                             state.device_id);
        }
        const bool pass_producer_anti =
            (node.join_type == JoinType::ANTI && !node.delim_flipped) ||
            (node.join_type == JoinType::RIGHT_ANTI && node.delim_flipped);
        if (pass_producer_anti) {
            DeviceTable res;
            res.row_count = producer_table.row_count;
            res.device_id = state.device_id;
            res.bindings = node.output_bindings;
            AppendProjectedClonedCols(
                producer_table,
                node.delim_flipped ? node.right_projection_map : node.left_projection_map,
                state.device_id, res);
            if (producer_table.has_filter_bitmask) {
                res.has_filter_bitmask = true;
                res.filter_bitmask = producer_table.filter_bitmask.Share();
                res.has_filter_surviving_count = producer_table.has_filter_surviving_count;
                res.filter_surviving_count = producer_table.filter_surviving_count;
            }
            return res;
        }
    }

    // 5. Optional L2-bounded SIP Bloom built on consumer_table for large producer_table.
    ScopedSipBloomFilter delim_bloom;
    const TenzzaJoinBloomFilterHandle *pass_bloom = nullptr;
    const NativeAnalyticalApiTable &api = GetNativeAnalyticalApi();
    const bool consumer_is_build =
        (!node.delim_flipped &&
         (node.join_type == JoinType::INNER || node.join_type == JoinType::SEMI ||
          node.join_type == JoinType::ANTI || node.join_type == JoinType::LEFT ||
          node.join_type == JoinType::RIGHT)) ||
        (node.delim_flipped &&
         (node.join_type == JoinType::RIGHT_SEMI || node.join_type == JoinType::RIGHT_ANTI));
    if (state.forced_variant.empty() && api.HasHashJoin() && consumer_is_build &&
        consumer_table.row_count > 4096ULL && producer_table.row_count >= consumer_table.row_count &&
        !node.join_conditions.empty() && node.join_conditions.size() <= TENZZA_JOIN_MAX_KEYS) {
        std::vector<DeviceColumn> bkeys;
        std::vector<TenzzaColumnView> bviews;
        std::vector<TenzzaJoinKeySpec> bspecs;
        bool ok_bloom = true;
        for (size_t k = 0u; k < node.join_conditions.size(); ++k) {
            const ExecJoinCondSpec &cond = node.join_conditions[k];
            if (!cond.left || !cond.right) { ok_bloom = false; break; }
            if (cond.comparison != ExpressionType::COMPARE_EQUAL &&
                cond.comparison != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
                continue;
            }
            if (cond.left->return_type != cond.right->return_type ||
                cond.left->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
                cond.right->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
                ok_bloom = false;
                break;
            }
            const Expression &bexpr = (consumer_idx == 0u) ? *cond.left : *cond.right;
            DeviceColumn bk =
                EvaluateExprOnGpu(state, consumer_table, bexpr, ExprLoweringSite::JOIN_RESIDUAL);
            if (JoinNeedsFlatKey(bk, state.device_id, false)) {
                EnsureFlatOnGpu(bk, state.device_id);
            }
            TenzzaJoinKeySpec ks;
            std::memset(&ks, 0, sizeof(ks));
            ks.build_col_idx = static_cast<uint32_t>(bviews.size());
            ks.probe_col_idx = ks.build_col_idx;
            ks.is_not_distinct_from =
                (cond.comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) ? 1u : 0u;
            ks.cmp_op = static_cast<uint8_t>(TENZZA_JOIN_CMP_EQ);
            bspecs.push_back(ks);
            bviews.push_back(bk.MakeViewAllowIndexed());
            bkeys.push_back(std::move(bk));
        }
        if (ok_bloom && !bspecs.empty()) {
            TenzzaTableDesc bdesc;
            std::memset(&bdesc, 0, sizeof(bdesc));
            bdesc.num_cols = static_cast<uint32_t>(bviews.size());
            bdesc.row_count = consumer_table.row_count;
            bdesc.cols = &bviews[0];
            const int32_t brc = api.join_bloom_build(
                &bdesc, &bspecs[0], static_cast<uint32_t>(bspecs.size()), &delim_bloom.handle,
                state.device_id);
            if (brc == TENZZA_JOIN_OK) {
                delim_bloom.active = true;
                state.RecordKernelLaunch(1ULL);
                if (delim_bloom.handle.bloom_fp_pct <= 50u) {
                    pass_bloom = &delim_bloom.handle;
                }
            }
        }
    }

    // 6. Execute outer join between LHS (child 0) and RHS (child 1).
    if (node.delim_flipped) {
        return ExecuteJoinOnTables(state, node, consumer_table, producer_table, nullptr, pass_bloom,
                                   true);
    }
    return ExecuteJoinOnTables(state, node, producer_table, consumer_table, nullptr, pass_bloom,
                               false);
}

DeviceTable ExecuteDelimGetNode(ExecRuntimeState &state, const ExecNode &node) {
    if (state.delim_stack.empty() || state.delim_stack.back() == nullptr) {
        throw InternalException("DELIM_GET executed without active DELIM_JOIN context");
    }
    const DeviceTable &active_delim = *state.delim_stack.back();
    DeviceTable out = ShareTable(active_delim);
    if (out.columns.size() != node.output_bindings.size()) {
        throw InternalException("DELIM_GET column count mismatch with active delim table");
    }
    for (size_t c = 0; c < out.columns.size() && c < node.output_types.size(); ++c) {
        if (out.columns[c].logical_type != node.output_types[c]) {
            out.columns[c] = CastColumnOnGpu(state, out.columns[c], node.output_types[c]);
        }
    }
    out.bindings = node.output_bindings;
    return out;
}

DeviceTable ExecuteMaterializedCteNode(ExecRuntimeState &state, const ExecNode &node) {
    DeviceTable body;
    {
        ScopedSuppressActiveSipBlooms suppress_sip(state);
        body = ExecuteExecNode(state, *node.children[0]);
    }
    EnsureHostTableUploadedToGpu(state, body);

    bool had_prev = false;
    DeviceTable prev_entry;
    std::unordered_map<idx_t, DeviceTable>::iterator it = state.cte_tables.find(node.cte_index);
    if (it != state.cte_tables.end()) {
        had_prev = true;
        prev_entry = std::move(it->second);
    }
    state.cte_tables[node.cte_index] = std::move(body);

    try {
        DeviceTable res = ExecuteExecNode(state, *node.children[1]);
        if (had_prev) {
            state.cte_tables[node.cte_index] = std::move(prev_entry);
        } else {
            state.cte_tables.erase(node.cte_index);
        }
        return res;
    } catch (...) {
        if (had_prev) {
            state.cte_tables[node.cte_index] = std::move(prev_entry);
        } else {
            state.cte_tables.erase(node.cte_index);
        }
        throw;
    }
}

DeviceTable ExecuteCteRefNode(ExecRuntimeState &state, const ExecNode &node) {
    std::unordered_map<idx_t, DeviceTable>::const_iterator it =
        state.cte_tables.find(node.cte_index);
    if (it == state.cte_tables.end()) {
        throw InternalException("CTE_REF references unmaterialized CTE index");
    }
    DeviceTable out = ShareTable(it->second);
    out.bindings = node.output_bindings;
    return out;
}

// ============================================================================
// Window Functions (NativeWindow)
// ============================================================================

DeviceTable ExecuteWindowNode(ExecRuntimeState &state, const ExecNode &node) {
    return ExecuteWindowExtNode(state, node);
}

// ============================================================================
// Set Operations (UNION / INTERSECT / EXCEPT [ALL])
// ============================================================================

DeviceTable ExecuteSetOpNode(ExecRuntimeState &state, const ExecNode &node) {
    DeviceTable lhs = ExecuteExecNode(state, *node.children[0]);
    DeviceTable rhs = ExecuteExecNode(state, *node.children[1]);
    EnsureHostTableUploadedToGpu(state, lhs);
    EnsureHostTableUploadedToGpu(state, rhs);
    EnsureCompactedOnGpu(lhs, state.device_id);
    EnsureCompactedOnGpu(rhs, state.device_id);

    const size_t ncols = node.output_types.size();
    if (!ncols || lhs.columns.size() != ncols || rhs.columns.size() != ncols)
        throw InternalException("Set operation input and output widths do not match");

    for (size_t c = 0; c < ncols; ++c) {
        CheckNonBinaryCollationInTypeOrThrow(node.output_types[c]);
        if (lhs.columns[c].logical_type != node.output_types[c]) {
            lhs.columns[c] = CastColumnOnGpu(state, lhs.columns[c], node.output_types[c]);
        }
        if (rhs.columns[c].logical_type != node.output_types[c]) {
            rhs.columns[c] = CastColumnOnGpu(state, rhs.columns[c], node.output_types[c]);
        }
    }

    TenzzaSetOpKind kind = TENZZA_SETOP_UNION;
    if (!TryMapSetOpKind(node.original_type, node.setop_all, kind)) {
        throw NotImplementedException("Unsupported SQL set operation kind");
    }

    if (kind == TENZZA_SETOP_UNION_ALL) {
        std::vector<DeviceTable> parts;
        parts.push_back(std::move(lhs));
        parts.push_back(std::move(rhs));
        auto out = ConcatDeviceTablesOnGpu(state, parts, node.output_types, node.output_bindings);
        state.RecordVariant("setop.native_gpu", "native_set_op");
        return out;
    }
    TenzzaSetOpSpec spec{};
    spec.setop_kind = static_cast<int32_t>(kind);

    const uint64_t cap = lhs.row_count + rhs.row_count;
    DeviceBuffer d_out_side(cap, state.device_id);
    DeviceBuffer d_out_ids(cap * sizeof(uint32_t), state.device_id);

    TenzzaSetOpResult res;
    std::memset(&res, 0, sizeof(res));
    res.capacity_rows = cap;
    res.d_out_side = d_out_side.As<uint8_t>();
    res.d_out_row_ids = d_out_ids.As<uint32_t>();

    EnsureTableFlatOnGpu(lhs, state.device_id);
    EnsureTableFlatOnGpu(rhs, state.device_id);

    {
        // Compare derived keys, then gather original values (including interval
        // components) by side and row ID. Never rank two domains separately.
        auto lk = ShareTable(lhs);
        auto rk = ShareTable(rhs);
        for (size_t c = 0; c < ncols; ++c) {
            if (lhs.columns[c].IsNativeNested()) {
                lk.columns[c] = EncodeNativeNestedSortKeyOnGpu(lhs.columns[c], state.device_id);
                rk.columns[c] = EncodeNativeNestedSortKeyOnGpu(rhs.columns[c], state.device_id);
            } else if (kind != TENZZA_SETOP_UNION_ALL &&
                       node.output_types[c].id() == LogicalTypeId::INTERVAL) {
                lk.columns[c] = MakeTemporalComparisonKey(state, lhs.columns[c]);
                rk.columns[c] = MakeTemporalComparisonKey(state, rhs.columns[c]);
            }
        }
        if (ncols > TENZZA_WINDOW_MAX_KEYS) {
            vector<LogicalType> concat_types;
            concat_types.reserve(ncols);
            for (size_t c = 0; c < ncols; ++c) {
                concat_types.push_back(lk.columns[c].logical_type);
            }
            std::vector<DeviceTable> parts;
            parts.push_back(std::move(lk));
            parts.push_back(std::move(rk));
            auto all = ConcatDeviceTablesOnGpu(state, parts, concat_types, node.output_bindings);
            DeviceTable codes;
            codes.row_count = cap;
            codes.device_id = state.device_id;
            codes.columns.push_back(RankCompositeKeys(state, all.columns, {}));
            lk = SliceTable(codes, 0, lhs.row_count, state.device_id);
            rk = SliceTable(codes, lhs.row_count, rhs.row_count, state.device_id);
        }
        spec.num_cols = static_cast<uint32_t>(lk.columns.size());
        std::vector<TenzzaColumnView> lv, rv;
        const auto left = lk.BuildTableDesc(lv);
        const auto right = rk.BuildTableDesc(rv);
        DispatchSetOp(left, right, spec, res, state.device_id);
    }
    state.RecordVariant("setop.native_gpu", "native_set_op");
    state.RecordKernelLaunch(1ULL);

    const uint64_t out_n = res.out_row_count;
    if (out_n == 0ULL) {
        return MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
    }

    // Build GPU side predicate (side == 0) and masked LHS / RHS gather index vectors.
    DeviceColumn side_col;
    side_col.logical_type = LogicalType::UTINYINT;
    side_col.dtype = TENZZA_DTYPE_U8;
    side_col.row_count = out_n;
    side_col.device_id = state.device_id;
    side_col.data = std::move(d_out_side);

    DeviceColumn rid_col;
    rid_col.logical_type = LogicalType::INTEGER;
    rid_col.dtype = TENZZA_DTYPE_I32;
    rid_col.row_count = out_n;
    rid_col.device_id = state.device_id;
    rid_col.data = std::move(d_out_ids);

    // is_lhs = (side == 0)
    TenzzaExprProgramDesc is_lhs_prog;
    std::memset(&is_lhs_prog, 0, sizeof(is_lhs_prog));
    is_lhs_prog.num_instructions = 3;
    is_lhs_prog.output_reg = 2;
    is_lhs_prog.output_dtype = TENZZA_DTYPE_BOOL;
    is_lhs_prog.num_inputs = 1;
    is_lhs_prog.max_live_regs = 3;
    SetJoinInstr(is_lhs_prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_U8);
    SetJoinInstr(is_lhs_prog.instructions[1], TENZZA_EOP_CONSTANT, 1, 0, 0, 0, TENZZA_DTYPE_U8, 0LL);
    SetJoinInstr(is_lhs_prog.instructions[2], TENZZA_EOP_EQUAL, 2, 0, 1, 0, TENZZA_DTYPE_BOOL);
    std::vector<const DeviceColumn *> side_in(1, &side_col);
    DeviceColumn is_lhs_col =
        RunCompiledProgramOnGpu(state, is_lhs_prog, side_in, LogicalType::BOOLEAN);

    // lhs_idx = CASE WHEN is_lhs THEN rid ELSE -1 END
    TenzzaExprProgramDesc mask_lhs_prog;
    std::memset(&mask_lhs_prog, 0, sizeof(mask_lhs_prog));
    mask_lhs_prog.num_instructions = 4;
    mask_lhs_prog.output_reg = 3;
    mask_lhs_prog.output_dtype = TENZZA_DTYPE_I32;
    mask_lhs_prog.num_inputs = 2;
    mask_lhs_prog.max_live_regs = 4;
    SetJoinInstr(mask_lhs_prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_BOOL);
    SetJoinInstr(mask_lhs_prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0, TENZZA_DTYPE_I32);
    SetJoinInstr(mask_lhs_prog.instructions[2], TENZZA_EOP_CONSTANT, 2, 0, 0, 0, TENZZA_DTYPE_I32, -1LL);
    SetJoinInstr(mask_lhs_prog.instructions[3], TENZZA_EOP_CASE_WHEN, 3, 0, 1, 2, TENZZA_DTYPE_I32);

    // rhs_idx = CASE WHEN is_lhs THEN -1 ELSE rid END
    TenzzaExprProgramDesc mask_rhs_prog = mask_lhs_prog;
    SetJoinInstr(mask_rhs_prog.instructions[3], TENZZA_EOP_CASE_WHEN, 3, 0, 2, 1, TENZZA_DTYPE_I32);

    std::vector<const DeviceColumn *> idx_in;
    idx_in.push_back(&is_lhs_col);
    idx_in.push_back(&rid_col);
    DeviceColumn lhs_idx_col =
        RunCompiledProgramOnGpu(state, mask_lhs_prog, idx_in, LogicalType::INTEGER);
    DeviceColumn rhs_idx_col =
        RunCompiledProgramOnGpu(state, mask_rhs_prog, idx_in, LogicalType::INTEGER);

    DeviceTable out;
    out.row_count = out_n;
    out.device_id = state.device_id;
    out.bindings = node.output_bindings;
    out.columns.reserve(ncols);

    for (size_t c = 0; c < ncols; ++c) {
        DeviceColumn lg = GatherColumn(lhs.columns[c], lhs_idx_col.data.As<int32_t>(), out_n,
                                             true, state.device_id);
        DeviceColumn rg = GatherColumn(rhs.columns[c], rhs_idx_col.data.As<int32_t>(), out_n,
                                             true, state.device_id);
        if (lg.IsNativeNested()) {
            out.columns.push_back(MuxNativeNestedColumnsOnGpu(is_lhs_col, lg, rg, state.device_id));
            continue;
        }

        TenzzaExprProgramDesc mux_prog;
        std::memset(&mux_prog, 0, sizeof(mux_prog));
        mux_prog.num_instructions = 4;
        mux_prog.output_reg = 3;
        mux_prog.output_dtype = static_cast<uint8_t>(lg.dtype);
        mux_prog.num_inputs = 3;
        mux_prog.max_live_regs = 4;
        if (lg.dtype == TENZZA_DTYPE_I128) {
            mux_prog.flags |= TENZZA_EXPR_PROG_FLAG_USES_INT128;
        }
        if (lg.dtype == TENZZA_DTYPE_VARCHAR) {
            mux_prog.flags |= TENZZA_EXPR_PROG_FLAG_PRODUCES_VARCHAR;
        }
        SetJoinInstr(mux_prog.instructions[0], TENZZA_EOP_COLUMN, 0, 0, 0, 0, TENZZA_DTYPE_BOOL);
        SetJoinInstr(mux_prog.instructions[1], TENZZA_EOP_COLUMN, 1, 1, 0, 0,
                     static_cast<uint8_t>(lg.dtype));
        SetJoinInstr(mux_prog.instructions[2], TENZZA_EOP_COLUMN, 2, 2, 0, 0,
                     static_cast<uint8_t>(rg.dtype));
        SetJoinInstr(mux_prog.instructions[3], TENZZA_EOP_CASE_WHEN, 3, 0, 1, 2,
                     static_cast<uint8_t>(lg.dtype));

        std::vector<const DeviceColumn *> mux_in;
        mux_in.push_back(&is_lhs_col);
        mux_in.push_back(&lg);
        mux_in.push_back(&rg);
        out.columns.push_back(
            RunCompiledProgramOnGpu(state, mux_prog, mux_in, node.output_types[c]));
    }

    return out;
}

} // namespace tenzza
} // namespace duckdb
