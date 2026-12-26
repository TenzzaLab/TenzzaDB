// SPDX-License-Identifier: Apache-2.0
// General early-stop streaming execution for unordered `SELECT DISTINCT ... LIMIT K [OFFSET M]`.
// Streams small row windows from the child GPU table, deduplicating incrementally and stopping as
// soon as `K + M` distinct rows are found (zero full-table decompression, works in Tier2Spec & Tier1Base).
// Strict -std=c++11; ZERO optimizer/ includes; ZERO SC-07 tier-flag tokens.
#pragma once

#include "abi/engine_loader.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/composite_keys.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_internal.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/tzdb_gpu_rg_loader.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {
namespace ops_detail {

inline void CollectReferencedColsForDistinctStream(const Expression &expr, const DeviceTable &child_tbl,
                                                   std::vector<uint8_t> &used_cols) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        idx_t ci = 0;
        if (child_tbl.FindColumnByBinding(expr.Cast<BoundColumnRefExpression>().binding, ci) && ci < used_cols.size()) used_cols[ci] = 1u;
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t ci = expr.Cast<BoundReferenceExpression>().index;
        if (ci < used_cols.size()) used_cols[ci] = 1u;
        return;
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { CollectReferencedColsForDistinctStream(ch, child_tbl, used_cols); });
}

inline bool ExprContainsBoundRefLocal(const Expression &expr) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) return true;
    bool found = false;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &ch) { if (!found && ExprContainsBoundRefLocal(ch)) found = true; });
    return found;
}

inline DeviceColumn AddScalarI32OffsetOnGpu(ExecRuntimeState &state, const DeviceBuffer &d_u32,
                                            uint64_t count, int32_t offset) {
    DeviceColumn in_col; in_col.logical_type = LogicalType::INTEGER; in_col.dtype = TENZZA_DTYPE_I32;
    in_col.row_count = count; in_col.device_id = state.device_id; in_col.has_nulls = false;
    in_col.data.Allocate(count * sizeof(int32_t), state.device_id);
    CheckPrimStatus(DeviceMemcpyD2D(GetPrimitivesApi(), in_col.data.Data(), d_u32.Data(), count * sizeof(int32_t), state.device_id),
                    "AddScalarI32OffsetOnGpu:copy_u32");
    TenzzaExprProgramDesc prog; std::memset(&prog, 0, sizeof(prog));
    prog.num_instructions = 3u; prog.output_reg = 2u; prog.output_dtype = TENZZA_DTYPE_I32; prog.num_inputs = 1u; prog.max_live_regs = 3u;
    prog.instructions[0].opcode = TENZZA_EOP_COLUMN; prog.instructions[0].dst_reg = 0u; prog.instructions[0].result_type = TENZZA_DTYPE_I32;
    prog.instructions[1].opcode = TENZZA_EOP_CONSTANT; prog.instructions[1].dst_reg = 1u; prog.instructions[1].result_type = TENZZA_DTYPE_I32; prog.instructions[1].imm_i64 = static_cast<int64_t>(offset);
    prog.instructions[2].opcode = TENZZA_EOP_ADD; prog.instructions[2].dst_reg = 2u; prog.instructions[2].src0_reg = 0u; prog.instructions[2].src1_reg = 1u; prog.instructions[2].result_type = TENZZA_DTYPE_I32;
    std::vector<const DeviceColumn *> ins(1u, &in_col);
    return RunCompiledProgramOnGpu(state, prog, ins, LogicalType::INTEGER);
}

inline DeviceTable DedupByKeyExprsOnGpu(ExecRuntimeState &state, const DeviceTable &src_tbl,
                                        const vector<unique_ptr<Expression>> &key_exprs,
                                        const vector<ColumnBinding> &out_bindings, bool allow_empty_out) {
    DeviceTable ktbl; ktbl.row_count = src_tbl.row_count; ktbl.device_id = state.device_id;
    std::vector<TenzzaAggKeySpec> key_specs;
    for (size_t k = 0u; k < key_exprs.size(); ++k) {
        ktbl.columns.push_back(EvaluateExprOnGpu(state, src_tbl, *key_exprs[k], ExprLoweringSite::GROUP_BY_KEY));
    }
    if (ktbl.columns.size() > TENZZA_AGG_MAX_KEYS) {
        DeviceColumn rank = AssignCompositeGroupIdsHash(state, ktbl.columns);
        ktbl.columns.clear(); ktbl.columns.push_back(std::move(rank));
        TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); key_specs.push_back(ks);
    } else {
        key_specs.reserve(ktbl.columns.size());
        for (size_t k = 0u; k < ktbl.columns.size(); ++k) {
            TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); ks.col_idx = static_cast<uint32_t>(k); key_specs.push_back(ks);
        }
    }
    std::vector<TenzzaAggSpec> agg_specs(1u); std::memset(&agg_specs[0], 0, sizeof(TenzzaAggSpec));
    agg_specs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> agg_types(1u, LogicalType::BIGINT);
    std::vector<TenzzaDType> agg_dtypes(1u, TENZZA_DTYPE_I64);
    std::vector<uint64_t> agg_vcaps(1u, 0ULL);
    DeviceBuffer rep_ids; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rdesc; std::memset(&rdesc, 0, sizeof(rdesc));
    RunGroupedAggWithRetry(state, ktbl, key_specs, agg_specs, agg_types, agg_dtypes, agg_vcaps,
                           TENZZA_AGG_VARIANT_AUTO, false, nullptr, rep_ids, ok, oa, rdesc);
    if (rdesc.out_num_groups == 0ULL && allow_empty_out) return DeviceTable();
    DeviceTable out = GatherTable(src_tbl, rep_ids.As<int32_t>(), rdesc.out_num_groups, false, state.device_id);
    out.bindings = out_bindings;
    return out;
}

inline DeviceTable DedupKeyColsOnlyOnGpu(ExecRuntimeState &state, DeviceTable &key_tbl,
                                         const vector<LogicalType> &out_types,
                                         const vector<ColumnBinding> &out_bindings) {
    const size_t nkeys = key_tbl.columns.size();
    std::vector<TenzzaAggKeySpec> key_specs;
    DeviceTable work; work.row_count = key_tbl.row_count; work.device_id = state.device_id;
    if (nkeys > TENZZA_AGG_MAX_KEYS) {
        work.columns.push_back(AssignCompositeGroupIdsHash(state, key_tbl.columns));
        TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); key_specs.push_back(ks);
    } else {
        key_specs.reserve(nkeys); work.columns.reserve(nkeys);
        for (size_t k = 0u; k < nkeys; ++k) {
            TenzzaAggKeySpec ks; std::memset(&ks, 0, sizeof(ks)); ks.col_idx = static_cast<uint32_t>(k);
            key_specs.push_back(ks); work.columns.push_back(ShareColumn(key_tbl.columns[k]));
        }
    }
    std::vector<TenzzaAggSpec> agg_specs(1u); std::memset(&agg_specs[0], 0, sizeof(TenzzaAggSpec));
    agg_specs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
    std::vector<LogicalType> agg_types(1u, LogicalType::BIGINT);
    std::vector<TenzzaDType> agg_dtypes(1u, TENZZA_DTYPE_I64);
    std::vector<uint64_t> agg_vcaps(1u, 0ULL);
    DeviceBuffer rep_ids; std::vector<DeviceColumn> ok, oa; TenzzaAggResultDesc rdesc; std::memset(&rdesc, 0, sizeof(rdesc));
    RunGroupedAggWithRetry(state, work, key_specs, agg_specs, agg_types, agg_dtypes, agg_vcaps,
                           TENZZA_AGG_VARIANT_AUTO, false, nullptr, rep_ids, ok, oa, rdesc);
    if (rdesc.out_num_groups == 0ULL) return MakeEmptyTableFromSchema(out_types, out_bindings, state.device_id);
    DeviceTable out = GatherTable(key_tbl, rep_ids.As<int32_t>(), rdesc.out_num_groups, false, state.device_id);
    for (size_t c = 0u; c < out.columns.size() && c < out_types.size(); ++c) {
        if (out.columns[c].logical_type != out_types[c]) out.columns[c] = CastColumnOnGpu(state, out.columns[c], out_types[c]);
    }
    out.bindings = out_bindings;
    return out;
}

inline void MergeDistinctBatchOnGpu(ExecRuntimeState &state, const ExecNode &cur,
                                    const vector<unique_ptr<Expression>> &key_exprs,
                                    const vector<ColumnBinding> &child_bindings,
                                    bool is_zero_agg_node, DeviceTable &&batch_in,
                                    DeviceTable &accum, bool &have_accum) {
    if (batch_in.row_count == 0ULL) return;
    DeviceTable batch_dedup;
    if (is_zero_agg_node) {
        DeviceTable ktbl; ktbl.row_count = batch_in.row_count; ktbl.device_id = state.device_id;
        ktbl.columns.reserve(key_exprs.size());
        for (size_t k = 0u; k < key_exprs.size(); ++k) {
            ktbl.columns.push_back(EvaluateExprOnGpu(state, batch_in, *key_exprs[k], ExprLoweringSite::GROUP_BY_KEY));
        }
        batch_dedup = DedupKeyColsOnlyOnGpu(state, ktbl, cur.output_types, cur.output_bindings);
    } else if (key_exprs.empty()) {
        std::vector<idx_t> all_cols(batch_in.columns.size());
        for (idx_t c = 0u; c < batch_in.columns.size(); ++c) all_cols[c] = c;
        batch_dedup = DeduplicateTableOnGpu(state, batch_in, all_cols);
        batch_dedup.bindings = cur.output_bindings;
    } else {
        batch_dedup = DedupByKeyExprsOnGpu(state, batch_in, key_exprs, cur.output_bindings, true);
    }
    if (batch_dedup.row_count == 0ULL) return;
    if (!have_accum) { accum = std::move(batch_dedup); have_accum = true; return; }
    std::vector<DeviceTable> pair_t;
    pair_t.push_back(std::move(accum));
    pair_t.push_back(std::move(batch_dedup));
    DeviceTable cat = ConcatDeviceTablesOnGpu(state, pair_t, cur.output_types, cur.output_bindings);
    pair_t.clear();
    if (is_zero_agg_node) accum = DedupKeyColsOnlyOnGpu(state, cat, cur.output_types, cur.output_bindings);
    else if (key_exprs.empty()) {
        std::vector<idx_t> all_cols(cat.columns.size());
        for (idx_t c = 0u; c < cat.columns.size(); ++c) all_cols[c] = c;
        accum = DeduplicateTableOnGpu(state, cat, all_cols); accum.bindings = cur.output_bindings;
    } else {
        cat.bindings = child_bindings;
        accum = DedupByKeyExprsOnGpu(state, cat, key_exprs, cur.output_bindings, false);
    }
}

// Direct general streaming early-stop over [0..2 PROJECTION] -> [0..1 FILTER] -> SEQ_SCAN(.tzdb)
// BEFORE calling ExecuteExecNode (works for ANY column type, cold or warm, DS=0 or DS=1):
//   - Warm resident: growing GPU slices (4K -> 32K -> 256K -> 2M) without scanning/filtering 100M rows!
//   - Cold .tzdb: tiny 512-row point-extract prefix (unfiltered) or 1-RG-at-a-time streaming (capped at 8 RGs)!
inline bool TryStreamDirectScanForDistinctLimit(ExecRuntimeState &state, const ExecNode &cur,
                                                const vector<unique_ptr<Expression>> &key_exprs,
                                                bool is_zero_agg_node, uint64_t target_rows,
                                                DeviceTable &accum_out, bool &have_accum_out) {
    have_accum_out = false;
    const ExecNode *ch = cur.children[0].get();
    std::vector<const ExecNode *> mid_projs;
    while (ch && ch->kind == ExecNodeKind::PROJECTION && mid_projs.size() < 2u) {
        if (ch->children.size() != 1u || !ch->children[0] || ch->expressions.size() != ch->output_bindings.size()) return false;
        for (size_t i = 0u; i < ch->expressions.size(); ++i) {
            if (!ch->expressions[i]) return false;
            CheckNonBinaryCollationOrThrow(*ch->expressions[i]);
            if (!pruner_helpers::IsNonThrowingPayloadExpr(*ch->expressions[i])) return false;
        }
        mid_projs.push_back(ch);
        ch = ch->children[0].get();
    }
    const ExecNode *flt_node = nullptr;
    if (ch && ch->kind == ExecNodeKind::FILTER && ch->children.size() == 1u && ch->children[0]) {
        flt_node = ch;
        ch = ch->children[0].get();
    }
    if (!ch || ch->kind != ExecNodeKind::SEQ_SCAN || !ch->bind_data || !ch->table_function.projection_pushdown) return false;
    const ExecNode &scan_node = *ch;
    for (size_t i = 0u; i < scan_node.output_types.size(); ++i) CheckNonBinaryCollationInTypeOrThrow(scan_node.output_types[i]);
    if (flt_node) {
        for (size_t i = 0u; i < flt_node->output_types.size(); ++i) CheckNonBinaryCollationInTypeOrThrow(flt_node->output_types[i]);
    }
    for (size_t i = 0u; i < scan_node.expressions.size(); ++i) {
        if (!scan_node.expressions[i]) continue;
        CheckNonBinaryCollationOrThrow(*scan_node.expressions[i]);
        if (ExprContainsErrorFunction(*scan_node.expressions[i]) ||
            !ast_analysis::IsNonThrowingExpr(*scan_node.expressions[i], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) {
            return false;
        }
    }
    if (flt_node) {
        for (size_t i = 0u; i < flt_node->expressions.size(); ++i) {
            if (!flt_node->expressions[i]) continue;
            CheckNonBinaryCollationOrThrow(*flt_node->expressions[i]);
            if (ExprContainsErrorFunction(*flt_node->expressions[i]) ||
                !ast_analysis::IsNonThrowingExpr(*flt_node->expressions[i], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) {
                return false;
            }
        }
    }
    std::shared_ptr<TzdbTableHandle> tz = ast_analysis::ResolveTzdbHandleForScan(state.exec_ctx.client, scan_node);
    if (!tz || tz->rg_count() == 0u || tz->total_rows() == 0ULL ||
        tz->total_rows() > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

    const bool use_proj_ids = !scan_node.projection_ids.empty();
    const size_t n_scan_out = scan_node.output_bindings.size();
    std::vector<idx_t> scan_out_rel(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) {
        if (use_proj_ids && i >= scan_node.projection_ids.size()) return false;
        const idx_t rc = use_proj_ids ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        if (rc >= scan_node.column_ids.size()) return false;
        scan_out_rel[i] = rc;
    }

    bool has_tf = false;
    if (scan_node.table_filters) {
        for (const auto &e : scan_node.table_filters->filters) if (e.second) { has_tf = true; break; }
    }
    const bool has_flt = has_tf || !scan_node.expressions.empty() || (flt_node && !flt_node->expressions.empty());
    const vector<ColumnBinding> &child_bindings = cur.children[0]->output_bindings;
    const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();

    // Collect needed columns for filter + distinct/agg keys (never decoding unused columns!).
    std::vector<TzdbGpuColSpec> needed_cols;
    std::unordered_map<idx_t, size_t> rel_to_nslot;
    auto reg_rel = [&](idx_t rel) -> bool {
        if (rel_to_nslot.count(rel)) return true;
        if (rel >= scan_node.column_ids.size()) return false;
        const ColumnIndex &ci = scan_node.column_ids[rel]; TzdbGpuColSpec sp;
        if (ci.IsRowIdColumn()) sp = TzdbGpuColSpec(StorageIndex(0u), 0xFFFFFFFFu, LogicalType::BIGINT, TENZZA_DTYPE_I64, false, true);
        else if (ci.IsVirtualColumn()) return false;
        else {
            const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex());
            if (cidx >= tz->num_cols() || tz->col_schema(cidx).logical_type == TZDB_TYPE_HUGEINT) return false;
            const LogicalType &lt = tz->duckdb_types()[cidx]; std::string coll; TenzzaDType dt = TENZZA_DTYPE_I64;
            if (HasNonBinaryVarcharCollationInType(lt, coll) || !TryMapLogicalTypeToBridgeDType(lt, dt) || dt == TENZZA_DTYPE_I128) return false;
            sp = TzdbGpuColSpec(StorageIndex(cidx), cidx, lt, dt, (tz->col_schema(cidx).logical_type == TZDB_TYPE_VARCHAR || dt == TENZZA_DTYPE_VARCHAR), false);
        }
        rel_to_nslot[rel] = needed_cols.size();
        needed_cols.push_back(sp);
        return true;
    };
    if (scan_node.table_filters) {
        for (const auto &e : scan_node.table_filters->filters) if (e.second && !reg_rel(e.first)) return false;
    }
    for (size_t i = 0u; i < n_scan_out; ++i) if (!reg_rel(scan_out_rel[i])) return false;

    std::vector<TzdbGpuColSpec> scan_out_specs; scan_out_specs.reserve(n_scan_out);
    for (size_t i = 0u; i < n_scan_out; ++i) scan_out_specs.push_back(needed_cols[rel_to_nslot[scan_out_rel[i]]]);

    std::vector<uint32_t> surviving_rgs; uint32_t pruned_rgs = 0u;
    ast_analysis::PruneTzdbRowGroupsForEarlyStop(*tz, scan_node, flt_node, needed_cols, scan_out_specs, rel_to_nslot, surviving_rgs, pruned_rgs);
    SetStorageBackend("tzdb"); SetStorageIoTransport(IoTransportKindToName(tz->transport_kind()));
    if (pruned_rgs > 0u) AddStorageRgPruned(static_cast<int64_t>(pruned_rgs));
    if (surviving_rgs.empty()) return true;

    vector<unique_ptr<Expression>> tf_exprs;
    if (scan_node.table_filters) {
        for (const auto &e : scan_node.table_filters->filters) {
            if (!e.second) continue;
            const size_t sl = rel_to_nslot[e.first];
            unique_ptr<Expression> ref = make_uniq<BoundReferenceExpression>(needed_cols[sl].logical_type, sl);
            tf_exprs.push_back(e.second->ToExpression(*ref));
        }
    }

    auto filter_and_project_window = [&](DeviceTable &raw_tbl, DeviceTable &child_out) -> bool {
        auto compact_preds = [&](DeviceTable &t, const vector<unique_ptr<Expression>> &ps) {
            if (t.row_count == 0ULL || ps.empty()) return;
            DeviceColumn pc = EvaluateConjunctionOnGpu(state, t, ps, ExprLoweringSite::WHERE_FILTER);
            if (pc.IsStoreRef()) EnsureFlatOnGpu(pc, state.device_id);
            if (pc.dtype != TENZZA_DTYPE_BOOL) pc = CastColumnOnGpu(state, pc, LogicalType::BOOLEAN);
            t.has_filter_bitmask = true; t.filter_bitmask = PackBoolColumnToBitmaskOnGpu(pc, state.device_id);
            t.has_filter_surviving_count = false; t.filter_surviving_count = 0ULL; t.filter_surviving_row_ids.Reset();
            EnsureCompactedOnGpu(t, state.device_id);
        };
        if (!tf_exprs.empty()) compact_preds(raw_tbl, tf_exprs);
        if (raw_tbl.row_count == 0ULL) { child_out = DeviceTable(); return true; }
        DeviceTable st; st.row_count = raw_tbl.row_count; st.device_id = state.device_id; st.bindings = scan_node.output_bindings;
        st.columns.reserve(n_scan_out);
        for (size_t i = 0u; i < n_scan_out; ++i) {
            DeviceColumn c = ShareColumn(raw_tbl.columns[rel_to_nslot[scan_out_rel[i]]]);
            if (i < scan_node.output_types.size() && c.logical_type != scan_node.output_types[i]) c = CastColumnOnGpu(state, c, scan_node.output_types[i]);
            st.columns.push_back(std::move(c));
        }
        if (!scan_node.expressions.empty()) compact_preds(st, scan_node.expressions);
        if (st.row_count == 0ULL) { child_out = DeviceTable(); return true; }
        if (flt_node) {
            if (!flt_node->expressions.empty()) compact_preds(st, flt_node->expressions);
            if (st.row_count == 0ULL) { child_out = DeviceTable(); return true; }
            if (!flt_node->projection_map.empty()) {
                DeviceTable mapped; mapped.row_count = st.row_count; mapped.device_id = state.device_id; mapped.bindings = flt_node->output_bindings;
                mapped.columns.reserve(flt_node->projection_map.size());
                for (size_t p = 0u; p < flt_node->projection_map.size(); ++p) mapped.columns.push_back(ShareColumn(st.columns[flt_node->projection_map[p]]));
                st = std::move(mapped);
            } else st.bindings = flt_node->output_bindings;
        }
        for (size_t mp = mid_projs.size(); mp > 0u; --mp) {
            st = ApplyProjectionOnTable(state, *mid_projs[mp - 1u], st);
        }
        child_out = std::move(st);
        return true;
    };

    bool all_warm = !needed_cols.empty() && (state.device_id == 0 && store != nullptr && store->has_col != nullptr);
    for (size_t c = 0u; all_warm && c < needed_cols.size(); ++c) {
        if (needed_cols[c].is_row_id ||
            store->has_col(TenzzaColKey{tz->table_hash(), tz->total_rows(), needed_cols[c].cidx, 0u}) == TENZZA_COL_ABSENT) {
            all_warm = false;
        }
    }

    // Fast Path D3: Warm resident growing-window streaming (4K -> 32K -> 256K -> 2M) without
    // running the filter over all 100M rows first!
#ifdef TENZZA_PACKED_VARCHAR_130
    if (all_warm) {
        StoreScanSource src;
        if (TryResolveStoreScanSource(state, scan_node, src)) {
            std::vector<StoreColSpec> nspecs; nspecs.reserve(needed_cols.size());
            for (size_t c = 0u; c < needed_cols.size(); ++c) {
                StoreColSpec sp; sp.cidx = needed_cols[c].cidx; sp.logical_type = needed_cols[c].logical_type;
                sp.dtype = needed_cols[c].dtype; sp.is_varchar = needed_cols[c].is_varchar; sp.is_row_id = needed_cols[c].is_row_id;
                nspecs.push_back(sp);
            }
            std::unordered_map<uint32_t, DeviceColumn> rrefs;
            if (EnsureStoreBaseColumnRefs(state, src, nspecs, rrefs)) {
                std::vector<std::pair<uint64_t, uint64_t>> spans;
                for (size_t i = 0u; i < surviving_rgs.size(); ++i) {
                    const uint64_t rs = tz->row_start(surviving_rgs[i]), rc = static_cast<uint64_t>(tz->row_count(surviving_rgs[i]));
                    if (!rc) continue;
                    if (!spans.empty() && spans.back().first + spans.back().second == rs) spans.back().second += rc;
                    else spans.push_back(std::make_pair(rs, rc));
                }
                static const uint64_t kWinSchedule[4] = {4096ULL, 32768ULL, 262144ULL, 2097152ULL};
                size_t sp_idx = 0u; uint64_t sp_off = 0ULL;
                bool win_ok = true;
                for (size_t wstep = 0u; wstep < 4u && sp_idx < spans.size(); ++wstep) {
                    CheckQueryCancelled(state.exec_ctx.client);
                    uint64_t want_w = std::max<uint64_t>(kWinSchedule[wstep], target_rows * 4ULL);
                    std::vector<std::pair<uint64_t, uint64_t>> sub_spans; uint64_t w_rows = 0ULL;
                    while (sp_idx < spans.size() && w_rows < want_w) {
                        const uint64_t avail = spans[sp_idx].second - sp_off;
                        const uint64_t take_s = std::min<uint64_t>(avail, want_w - w_rows);
                        sub_spans.push_back(std::make_pair(spans[sp_idx].first + sp_off, take_s));
                        w_rows += take_s; sp_off += take_s;
                        if (sp_off >= spans[sp_idx].second) { ++sp_idx; sp_off = 0ULL; }
                    }
                    if (!w_rows) break;
                    DeviceBuffer d_gids;
                    if (sub_spans.size() == 1u) {
                        d_gids = MakeArangeI32OnGpu(static_cast<int64_t>(sub_spans[0].first), sub_spans[0].second, state.device_id);
                        state.RecordKernelLaunch(1ULL);
                    } else if (GetPrimitivesApi().fill_spans_u32) {
                        std::vector<uint32_t> hs(sub_spans.size()), ho(sub_spans.size()), hl(sub_spans.size()); uint64_t run = 0ULL;
                        for (size_t s = 0u; s < sub_spans.size(); ++s) { hs[s] = static_cast<uint32_t>(sub_spans[s].first); ho[s] = static_cast<uint32_t>(run); hl[s] = static_cast<uint32_t>(sub_spans[s].second); run += sub_spans[s].second; }
                        d_gids.Allocate(run * sizeof(uint32_t), state.device_id);
                        CheckPrimStatus(GetPrimitivesApi().fill_spans_u32(&hs[0], &ho[0], &hl[0], static_cast<uint32_t>(sub_spans.size()), run, d_gids.As<uint32_t>(), state.device_id),
                                        "EarlyStopDistinct:fill_spans");
                        state.RecordKernelLaunch(1ULL);
                    } else { win_ok = false; break; }
                    std::vector<DeviceColumn> wcols;
                    if (!MaterializeSelectedStoreColsOnGpu(state, src, nspecs, d_gids.As<int32_t>(), w_rows, rrefs, wcols, &d_gids)) { win_ok = false; break; }
                    DeviceTable raw_w; raw_w.row_count = w_rows; raw_w.device_id = state.device_id; raw_w.columns = std::move(wcols);
                    DeviceTable batch_in;
                    filter_and_project_window(raw_w, batch_in);
                    MergeDistinctBatchOnGpu(state, cur, key_exprs, child_bindings, is_zero_agg_node, std::move(batch_in), accum_out, have_accum_out);
                    if (have_accum_out && accum_out.row_count >= target_rows) return true;
                }
                if (win_ok && sp_idx >= spans.size()) return true;
                // Low-NDV / rare-filter: fall back cleanly to standard full-table path.
                have_accum_out = false; accum_out = DeviceTable();
                return false;
            }
        }
    }
#endif

    // Fast Path D2a: Unfiltered cold .tzdb tiny 512-row point-extract probe (<1ms!)
    if (!has_flt && target_rows <= 256ULL) {
        std::vector<uint32_t> tz_cids; vector<LogicalType> tz_types; bool pt_ok = !n_scan_out ? false : true;
        for (size_t i = 0u; pt_ok && i < n_scan_out; ++i) {
            const ColumnIndex &ci = scan_node.column_ids[scan_out_rel[i]];
            if (ci.IsRowIdColumn()) { tz_cids.push_back(TzdbTableHandle::kRowIdColSentinel); tz_types.push_back(LogicalType::BIGINT); }
            else if (ci.IsVirtualColumn()) pt_ok = false;
            else { const uint32_t cidx = static_cast<uint32_t>(ci.GetPrimaryIndex()); tz_cids.push_back(cidx); tz_types.push_back(tz->duckdb_types()[cidx]); }
        }
        if (pt_ok) {
            const uint64_t probe_n = std::min<uint64_t>(tz->total_rows(), std::max<uint64_t>(512ULL, target_rows * 8ULL));
            std::vector<uint64_t> rids(static_cast<size_t>(probe_n));
            for (uint64_t i = 0ULL; i < probe_n; ++i) rids[static_cast<size_t>(i)] = i;
            ColumnDataCollection coll(state.exec_ctx.client, tz_types); std::string rerr;
            if (tz->ReadRowsByRowIds(tz_cids, tz_types, rids, coll, rerr) && static_cast<uint64_t>(coll.Count()) == probe_n) {
                DeviceTable batch_in = UploadCollectionToTable(coll, scan_node.output_bindings, state.device_id);
                for (size_t i = 0u; i < batch_in.columns.size() && i < scan_node.output_types.size(); ++i) {
                    if (batch_in.columns[i].logical_type != scan_node.output_types[i]) batch_in.columns[i] = CastColumnOnGpu(state, batch_in.columns[i], scan_node.output_types[i]);
                }
                if (flt_node && !flt_node->projection_map.empty()) {
                    DeviceTable mapped; mapped.row_count = batch_in.row_count; mapped.device_id = state.device_id; mapped.bindings = flt_node->output_bindings;
                    for (size_t p = 0u; p < flt_node->projection_map.size(); ++p) mapped.columns.push_back(ShareColumn(batch_in.columns[flt_node->projection_map[p]]));
                    batch_in = std::move(mapped);
                } else batch_in.bindings = flt_node ? flt_node->output_bindings : scan_node.output_bindings;
                for (size_t mp = mid_projs.size(); mp > 0u; --mp) {
                    batch_in = ApplyProjectionOnTable(state, *mid_projs[mp - 1u], batch_in);
                }
                MergeDistinctBatchOnGpu(state, cur, key_exprs, child_bindings, is_zero_agg_node, std::move(batch_in), accum_out, have_accum_out);
                if ((have_accum_out && accum_out.row_count >= target_rows) || probe_n >= tz->total_rows()) return true;
                have_accum_out = false; accum_out = DeviceTable();
            }
        }
    }

    // Fast Path D2b: Cold .tzdb 1-RG-at-a-time streaming (capped at 8 RGs so rare filters / tiny NDV fall back cleanly!)
    static const size_t kMaxColdDistinctRgs = 8u;
    size_t rg_cursor = 0u, batch_rgs = 1u, rgs_loaded = 0u;
    while (rg_cursor < surviving_rgs.size()) {
        CheckQueryCancelled(state.exec_ctx.client);
        if (rgs_loaded >= kMaxColdDistinctRgs) {
            have_accum_out = false; accum_out = DeviceTable();
            return false;
        }
        const size_t step = std::min<size_t>(batch_rgs, kMaxColdDistinctRgs - rgs_loaded);
        const size_t end = std::min<size_t>(rg_cursor + std::max<size_t>(1u, step), surviving_rgs.size());
        std::vector<uint32_t> cur_rgs(surviving_rgs.begin() + rg_cursor, surviving_rgs.begin() + end);
        rg_cursor = end; rgs_loaded += cur_rgs.size();
        uint64_t brows = 0ULL;
        for (size_t i = 0u; i < cur_rgs.size(); ++i) brows += static_cast<uint64_t>(tz->row_count(cur_rgs[i]));
        if (!brows) continue;
        DeviceTable raw_rg; raw_rg.row_count = brows; raw_rg.device_id = state.device_id; raw_rg.columns.reserve(needed_cols.size());
        for (size_t c = 0u; c < needed_cols.size(); ++c) {
            DeviceColumn col;
            if (!LoadTzdbColumnRgsToGpu(*tz, needed_cols[c], cur_rgs, brows, state.device_id, col)) {
                have_accum_out = false; accum_out = DeviceTable(); return false;
            }
            raw_rg.columns.push_back(std::move(col));
        }
        AddStorageRgLoaded(static_cast<int64_t>(cur_rgs.size())); state.RecordKernelLaunch(1ULL);
        DeviceTable batch_in;
        filter_and_project_window(raw_rg, batch_in);
        MergeDistinctBatchOnGpu(state, cur, key_exprs, child_bindings, is_zero_agg_node, std::move(batch_in), accum_out, have_accum_out);
        if (have_accum_out && accum_out.row_count >= target_rows) return true;
        if (batch_rgs < 4u) batch_rgs *= 2u;
    }
    return true;
}

// Streaming early-stop execution for:
//   LIMIT K [OFFSET M] -> [0..4 non-throwing PROJECTION] -> (DISTINCT | 0-agg AGGREGATE)
// Works cleanly in both Tier2Spec and Tier1Base without materializing full-table VARCHAR columns.
inline bool TryExecuteEarlyStopDistinctLimit(ExecRuntimeState &state, const ExecNode &limit_node,
                                             DeviceTable &out_table) {
    if (!state.forced_variant.empty() || limit_node.kind != ExecNodeKind::LIMIT || !limit_node.has_limit ||
        limit_node.limit_val <= 0LL || (limit_node.has_offset && limit_node.offset_val < 0LL) ||
        limit_node.children.size() != 1u || !limit_node.children[0]) return false;
    const uint64_t lim = static_cast<uint64_t>(limit_node.limit_val);
    const uint64_t off = (limit_node.has_offset && limit_node.offset_val > 0LL) ? static_cast<uint64_t>(limit_node.offset_val) : 0ULL;
    if (lim > 65536ULL || off > 65536ULL || lim + off > 65536ULL) return false;
    const uint64_t target_rows = lim + off;

    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = limit_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && proj_chain.size() < 4u) {
        if (cur->children.size() != 1u || !cur->children[0] || cur->expressions.size() != cur->output_bindings.size()) return false;
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) return false;
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
            if (!pruner_helpers::IsNonThrowingPayloadExpr(*cur->expressions[i])) return false;
        }
        proj_chain.push_back(cur); cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->children.size() != 1u || !cur->children[0]) return false;

    const bool is_distinct_node = (cur->kind == ExecNodeKind::DISTINCT && cur->orders.empty());
    const bool is_zero_agg_node = (cur->kind == ExecNodeKind::AGGREGATE && cur->expressions.empty() && !cur->groups.empty() &&
                                   !cur->has_grouping_sets && !cur->has_extended_aggs);
    if (!is_distinct_node && !is_zero_agg_node) return false;

    const vector<unique_ptr<Expression>> &key_exprs = is_zero_agg_node ? cur->groups : cur->expressions;
    for (size_t k = 0u; k < key_exprs.size(); ++k) {
        if (!key_exprs[k]) return false;
        CheckNonBinaryCollationOrThrow(*key_exprs[k]);
        if (!pruner_helpers::IsNonThrowingPayloadExpr(*key_exprs[k])) return false;
    }
    for (size_t c = 0u; c < cur->output_types.size(); ++c) CheckNonBinaryCollationInTypeOrThrow(cur->output_types[c]);

    struct ScopedPlanResetLocal {
        ExecRuntimeState &st; const PhysicalNodePlan *saved;
        ScopedPlanResetLocal(ExecRuntimeState &s, const PhysicalNodePlan *p) : st(s), saved(s.active_node_plan) { st.active_node_plan = p; }
        ~ScopedPlanResetLocal() noexcept { st.active_node_plan = saved; }
    };
    ScopedPlanResetLocal reset_limit_plan(state, nullptr);
    DeviceTable accum; bool have_accum = false;
    if (TryStreamDirectScanForDistinctLimit(state, *cur, key_exprs, is_zero_agg_node, target_rows, accum, have_accum)) {
        if (!have_accum || accum.row_count <= off) {
            out_table = MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
            return true;
        }
        DeviceTable stage = SliceTable(accum, off, std::min<uint64_t>(lim, accum.row_count - off), state.device_id);
        stage.bindings = cur->output_bindings;
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            ScopedPlanResetLocal pguard(state, proj_chain[p - 1u]->phys_plan.cost_selected ? &proj_chain[p - 1u]->phys_plan : nullptr);
            stage = ApplyProjectionOnTable(state, *proj_chain[p - 1u], stage);
        }
        stage.bindings = limit_node.output_bindings;
        if (state.EffectiveExecutionTier() != ExecutionTier::Tier1Base) {
            state.RecordVariant("agg.a8_unordered_limit", "grouped_agg_unordered_limit");
        }
        out_table = std::move(stage);
        return true;
    }

    DeviceTable child_tbl = ExecuteExecNode(state, *cur->children[0]);
    if (IsHostBackedTable(child_tbl)) EnsureHostTableUploadedToGpu(state, child_tbl);
    if (child_tbl.row_count == 0ULL) {
        out_table = MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
        return true;
    }
    if (child_tbl.row_count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;

    std::vector<uint8_t> used_cols(child_tbl.columns.size(), is_zero_agg_node ? 0u : 1u);
    if (is_zero_agg_node) {
        bool has_pos_ref = false;
        for (size_t k = 0u; k < key_exprs.size(); ++k) {
            CollectReferencedColsForDistinctStream(*key_exprs[k], child_tbl, used_cols);
            if (ExprContainsBoundRefLocal(*key_exprs[k])) has_pos_ref = true;
        }
        if (has_pos_ref) used_cols.assign(child_tbl.columns.size(), 1u);
    }

    const bool use_cached_ids = child_tbl.has_filter_bitmask && child_tbl.has_filter_surviving_count &&
        !child_tbl.filter_surviving_row_ids.Empty() && child_tbl.filter_surviving_count <= child_tbl.row_count &&
        child_tbl.filter_surviving_count * sizeof(uint32_t) <= child_tbl.filter_surviving_row_ids.SizeBytes();
    const uint64_t total_scan_len = use_cached_ids ? child_tbl.filter_surviving_count : child_tbl.row_count;
    const PrimitivesApiTable &papi = GetPrimitivesApi();
    if (child_tbl.has_filter_bitmask && !use_cached_ids && (!papi.library_loaded || papi.select_nonzero == nullptr)) return false;

    uint64_t batch_rows = std::min<uint64_t>(65536ULL, std::max<uint64_t>(4096ULL, ((target_rows * 16ULL + 63ULL) & ~63ULL)));
    const uint64_t max_batch_rows = 2097152ULL;
    accum = DeviceTable(); have_accum = false;

    for (uint64_t cursor = 0ULL; cursor < total_scan_len;) {
        const uint64_t win_n = std::min<uint64_t>(batch_rows, total_scan_len - cursor);
        DeviceBuffer d_ids_buf; DeviceColumn added_ids_col; const int32_t *gather_ids = nullptr; uint64_t gather_n = 0ULL;
        if (use_cached_ids) {
            gather_ids = child_tbl.filter_surviving_row_ids.As<int32_t>() + cursor; gather_n = win_n;
        } else if (child_tbl.has_filter_bitmask) {
            d_ids_buf.Allocate(win_n * sizeof(uint32_t), state.device_id); uint64_t surv = 0ULL;
            CheckPrimStatus(papi.select_nonzero(nullptr, child_tbl.filter_bitmask.As<uint64_t>() + (cursor >> 6u), win_n,
                                                d_ids_buf.As<uint32_t>(), &surv, state.device_id),
                            "TryExecuteEarlyStopDistinctLimit:select_nonzero");
            state.RecordKernelLaunch(1ULL);
            if (surv == 0ULL) {
                cursor += win_n;
                if (batch_rows < max_batch_rows) batch_rows = std::min<uint64_t>(batch_rows * 2ULL, max_batch_rows);
                continue;
            }
            if (cursor > 0ULL) { added_ids_col = AddScalarI32OffsetOnGpu(state, d_ids_buf, surv, static_cast<int32_t>(cursor)); gather_ids = added_ids_col.data.As<int32_t>(); }
            else gather_ids = d_ids_buf.As<int32_t>();
            gather_n = surv;
        } else {
            d_ids_buf = MakeArangeI32OnGpu(static_cast<int64_t>(cursor), win_n, state.device_id);
            gather_ids = d_ids_buf.As<int32_t>(); gather_n = win_n;
        }
        cursor += win_n;

        DeviceTable batch_in; batch_in.row_count = gather_n; batch_in.device_id = state.device_id;
        for (size_t c = 0u; c < child_tbl.columns.size(); ++c) {
            if (used_cols[c] == 0u) continue;
            batch_in.columns.push_back(GatherColumn(child_tbl.columns[c], gather_ids, gather_n, false, state.device_id));
            if (c < child_tbl.bindings.size()) batch_in.bindings.push_back(child_tbl.bindings[c]);
        }

        DeviceTable batch_dedup;
        if (is_zero_agg_node) {
            DeviceTable ktbl; ktbl.row_count = batch_in.row_count; ktbl.device_id = state.device_id; ktbl.columns.reserve(key_exprs.size());
            for (size_t k = 0u; k < key_exprs.size(); ++k) ktbl.columns.push_back(EvaluateExprOnGpu(state, batch_in, *key_exprs[k], ExprLoweringSite::GROUP_BY_KEY));
            batch_dedup = DedupKeyColsOnlyOnGpu(state, ktbl, cur->output_types, cur->output_bindings);
        } else if (key_exprs.empty()) {
            std::vector<idx_t> all_cols(batch_in.columns.size());
            for (idx_t c = 0u; c < batch_in.columns.size(); ++c) all_cols[c] = c;
            batch_dedup = DeduplicateTableOnGpu(state, batch_in, all_cols);
            batch_dedup.bindings = cur->output_bindings;
        } else {
            batch_dedup = DedupByKeyExprsOnGpu(state, batch_in, key_exprs, cur->output_bindings, true);
        }

        if (batch_dedup.row_count > 0ULL) {
            if (!have_accum) { accum = std::move(batch_dedup); have_accum = true; }
            else {
                std::vector<DeviceTable> pair_t; pair_t.push_back(std::move(accum)); pair_t.push_back(std::move(batch_dedup));
                DeviceTable cat = ConcatDeviceTablesOnGpu(state, pair_t, cur->output_types, cur->output_bindings);
                pair_t.clear();
                if (is_zero_agg_node) accum = DedupKeyColsOnlyOnGpu(state, cat, cur->output_types, cur->output_bindings);
                else if (key_exprs.empty()) {
                    std::vector<idx_t> all_cols(cat.columns.size());
                    for (idx_t c = 0u; c < cat.columns.size(); ++c) all_cols[c] = c;
                    accum = DeduplicateTableOnGpu(state, cat, all_cols); accum.bindings = cur->output_bindings;
                } else {
                    cat.bindings = child_tbl.bindings;
                    accum = DedupByKeyExprsOnGpu(state, cat, key_exprs, cur->output_bindings, false);
                }
            }
            if (accum.row_count >= target_rows) break;
        }
        if (batch_rows < max_batch_rows) batch_rows = std::min<uint64_t>(batch_rows * 2ULL, max_batch_rows);
    }

    if (!have_accum || accum.row_count <= off) {
        out_table = MakeEmptyTableFromSchema(limit_node.output_types, limit_node.output_bindings, state.device_id);
        return true;
    }
    DeviceTable stage = SliceTable(accum, off, lim, state.device_id);
    stage.bindings = cur->output_bindings;
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        ScopedPlanResetLocal pguard(state, proj_chain[p - 1u]->phys_plan.cost_selected ? &proj_chain[p - 1u]->phys_plan : nullptr);
        stage = ApplyProjectionOnTable(state, *proj_chain[p - 1u], stage);
    }
    stage.bindings = limit_node.output_bindings;
    if (state.EffectiveExecutionTier() != ExecutionTier::Tier1Base) {
        state.RecordVariant("agg.a8_unordered_limit", "grouped_agg_unordered_limit");
    }
    out_table = std::move(stage);
    return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
