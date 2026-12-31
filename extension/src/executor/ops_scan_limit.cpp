// SPDX-License-Identifier: Apache-2.0
// Native GPU operator for:
//   - Filter + inline E3 expression sort key + Top-N / Order-By via
//     `tenzza_sort_multi_key_expr_filtered`
// Strict -std=c++11; ZERO optimizer/ includes; ZERO static estimates (SC-19b);
// ZERO non-alias Try* defs (SC-19a).

#include "executor/ops_scan_limit.hpp"

#include "abi/engine_loader.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/gpu_micro_ops.hpp"
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "executor/ops_internal.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_store_ops.hpp"
#include "tenzza_storage_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

bool IsHostBackedTable(const DeviceTable &tbl);
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);
DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);

namespace {

using fused_stage_op::SaturatingMulU64;

bool IsWarmResidentOrNonTzdbScan(ExecRuntimeState &state, const ExecNode &sn) {
    if (sn.kind != ExecNodeKind::SEQ_SCAN || !sn.bind_data) return true;
    std::shared_ptr<TzdbTableHandle> tz = ast_analysis::ResolveTzdbHandleForScan(state.exec_ctx.client, sn);
    if (!tz) return true;
    const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (state.device_id != 0 || !store || !store->has_col) return false;
    const bool up = !sn.projection_ids.empty();
    for (size_t i = 0u; i < sn.output_bindings.size(); ++i) {
        if (up && i >= sn.projection_ids.size()) return false;
        const idx_t rc = up ? sn.projection_ids[i] : static_cast<idx_t>(i);
        if (rc >= sn.column_ids.size()) return false;
        const ColumnIndex &ci = sn.column_ids[rc]; if (ci.IsRowIdColumn()) continue;
        if (ci.IsVirtualColumn() || store->has_col(TenzzaColKey{tz->table_hash(), tz->total_rows(), static_cast<uint32_t>(ci.GetPrimaryIndex()), 0u}) == TENZZA_COL_ABSENT) return false;
    }
    return true;
}

bool ExecuteLazyFilterForTopN(ExecRuntimeState &state, const ExecNode &fn, DeviceTable &out) {
    if (fn.kind != ExecNodeKind::FILTER || fn.children.size() != 1u || !fn.children[0] || fn.expressions.empty()) return false;
    for (size_t i = 0u; i < fn.expressions.size(); ++i) if (fn.expressions[i] && ExprContainsErrorFunction(*fn.expressions[i])) return false;
    const ExecNode &ch = *fn.children[0];
    if (ch.kind != ExecNodeKind::SEQ_SCAN || (ch.table_filters && !ch.table_filters->filters.empty()) || !ch.expressions.empty() ||
        ch.scan_lowering.has_virtual_or_rowid_output || !IsWarmResidentOrNonTzdbScan(state, ch)) return false;
    DeviceTable st; { window_sort_setop_detail::ScopedWssActivePlanGuard cg(state, nullptr); st = ExecuteExecNode(state, ch); }
    if (IsHostBackedTable(st)) EnsureHostTableUploadedToGpu(state, st);
    if (!st.row_count) { out = ops_detail::MakeEmptyTableFromSchema(fn.output_types, fn.output_bindings, state.device_id); return true; }
    window_sort_setop_detail::ScopedWssActivePlanGuard fg(state, &fn.phys_plan);
    DeviceColumn pc;
    auto eval_c = [&]() -> bool { EnsureCompactedOnGpu(st, state.device_id); if (!st.row_count) { out = ops_detail::MakeEmptyTableFromSchema(fn.output_types, fn.output_bindings, state.device_id); return true; } pc = EvaluateConjunctionOnGpu(state, st, fn.expressions, ExprLoweringSite::WHERE_FILTER); return false; };
    if (st.has_filter_bitmask) { try { pc = EvaluateConjunctionOnGpu(state, st, fn.expressions, ExprLoweringSite::WHERE_FILTER); } catch (const OutOfRangeException &) { if (eval_c()) return true; } catch (const ConversionException &) { if (eval_c()) return true; } }
    else pc = EvaluateConjunctionOnGpu(state, st, fn.expressions, ExprLoweringSite::WHERE_FILTER);
    if (pc.IsStoreRef()) EnsureFlatOnGpu(pc, state.device_id);
    if (pc.dtype != TENZZA_DTYPE_BOOL) pc = CastColumnOnGpu(state, pc, LogicalType::BOOLEAN);
    DeviceBuffer fb = PackBoolColumnToBitmaskOnGpu(pc, state.device_id); state.RecordKernelLaunch(1ULL);
    if (st.has_filter_bitmask) { fb = IntersectBitmasksOnGpu(st.filter_bitmask, fb, st.row_count, state.device_id); state.RecordKernelLaunch(1ULL); }
    if (fn.projection_map.empty()) { out = std::move(st); out.bindings = fn.output_bindings; }
    else { out = DeviceTable(); out.row_count = st.row_count; out.device_id = state.device_id; out.bindings = fn.output_bindings; out.columns.reserve(fn.projection_map.size()); for (size_t i = 0u; i < fn.projection_map.size(); ++i) out.columns.push_back(std::move(st.columns[fn.projection_map[i]])); }
    uint64_t sc = 0ULL; const bool cnt = (out.row_count >= 65536ULL) && ops_detail::CountBitmaskSetBitsOnGpu(state, fb, out.row_count, sc);
    out.has_filter_bitmask = true; out.filter_bitmask = std::move(fb); out.has_filter_surviving_count = cnt; out.filter_surviving_count = cnt ? sc : 0ULL; out.filter_surviving_row_ids.Reset();
    return true;
}

bool ResolveDirectSlotInTable(const Expression &expr, const DeviceTable &tbl, idx_t &slot_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) { const auto &cr = expr.Cast<BoundColumnRefExpression>(); return cr.depth == 0 && tbl.FindColumnByBinding(cr.binding, slot_out); }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) { const auto &br = expr.Cast<BoundReferenceExpression>(); if (br.index < tbl.columns.size()) { slot_out = br.index; return true; } }
    return false;
}

bool CanProbeLowerOrderExpr(const Expression &expr) {
    ExprLoweringOptions opts; opts.site = ExprLoweringSite::PROJECTION; const LoweredExprProgram p = ExprProgramLowerer::LowerExpression(expr, opts);
    return p.ok && !p.uses_int128 && !p.produces_varchar && p.string_ops.empty() && p.program.collation_is_non_binary == 0u &&
           p.program.output_dtype != TENZZA_DTYPE_I128 && p.program.output_dtype != TENZZA_DTYPE_VARCHAR;
}

void ApplyProjectedOutputMap(ExecRuntimeState &state, const ExecNode &node, DeviceTable &&in, DeviceTable &out) {
    if (node.projection_map.empty()) { in.bindings = node.output_bindings; out = std::move(in); return; }
    out = DeviceTable(); out.row_count = in.row_count; out.device_id = state.device_id; out.bindings = node.output_bindings;
    for (size_t i = 0u; i < node.projection_map.size(); ++i) out.columns.push_back(ShareColumn(in.columns[node.projection_map[i]]));
}

ExecNode MakeSynthTopNNode(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan, const std::vector<const Expression *> &ord_ptrs) {
    ExecNode sy; sy.kind = ExecNodeKind::TOP_N; sy.has_limit = node.has_limit; sy.limit_val = node.limit_val; sy.has_offset = node.has_offset; sy.offset_val = node.offset_val;
    sy.phys_plan.execution_tier = window_sort_setop_detail::EffectiveWssTier(state, &plan); sy.phys_plan.set_disable_spec_expr_flag = plan.set_disable_spec_expr_flag;
    for (size_t k = 0u; k < ord_ptrs.size(); ++k) { ExecOrderSpec os; os.type = node.orders[k].type; os.null_order = node.orders[k].null_order; os.expression = ord_ptrs[k]->Copy(); sy.orders.push_back(std::move(os)); }
    return sy;
}

bool AllOrderExprsNonThrowing(const std::vector<const Expression *> &ord_ptrs) {
    for (size_t k = 0u; k < ord_ptrs.size(); ++k)
        if (!ord_ptrs[k] || ExprContainsErrorFunction(*ord_ptrs[k]) ||
            !ast_analysis::IsNonThrowingExpr(*ord_ptrs[k], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) return false;
    return true;
}

bool PeelTopNProjAndInlineOrders(ExecRuntimeState &state, const ExecNode &node, const ExecNode &proj,
                                 std::vector<unique_ptr<Expression>> &istore, std::vector<const Expression *> &iptrs,
                                 bool &any_non_bare, bool &all_e3_ok, bool &any_computed_payload) {
    if (proj.kind != ExecNodeKind::PROJECTION || proj.is_scalar_subquery_error_guard ||
        proj.children.size() != 1u || !proj.children[0] || (state.dag_cte_cache && state.dag_cte_cache->FindBinding(proj))) return false;
    std::vector<uint8_t> oslot(proj.expressions.size(), 0u);
    any_non_bare = false; all_e3_ok = (node.orders.size() <= TENZZA_SORT_MAX_KEYS); any_computed_payload = false;
    for (size_t k = 0u; k < node.orders.size(); ++k) {
        if (!node.orders[k].expression) return false;
        size_t ps = 0u; if (ast_analysis::ResolveExprColSlotAst(*node.orders[k].expression, proj.output_bindings, oslot.size(), ps)) oslot[ps] = 1u;
        unique_ptr<Expression> cp = node.orders[k].expression->Copy();
        if (!ast_analysis::InlineSingleProjLayer(cp, proj) || cp->IsVolatile() || cp->HasSubquery() || ExprContainsErrorFunction(*cp)) return false;
        if (!ast_analysis::IsBareColOrBoundRef(*cp)) { if (!CanProbeLowerOrderExpr(*cp)) all_e3_ok = false; any_non_bare = true; }
        iptrs.push_back(cp.get()); istore.push_back(std::move(cp));
    }
    for (size_t p = 0u; p < proj.expressions.size(); ++p) {
        if (!proj.expressions[p]) return false;
        CheckNonBinaryCollationOrThrow(*proj.expressions[p]);
        if (oslot[p]) continue;
        if (!ast_analysis::IsNonThrowingExpr(*proj.expressions[p], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) return false;
        if (!ast_analysis::IsBareColOrBoundRef(*proj.expressions[p])) any_computed_payload = true;
    }
    return true;
}

bool HasTemporalOrderExpr(const std::vector<const Expression *> &os) {
    for (size_t k = 0u; k < os.size(); ++k) if (os[k] && (os[k]->return_type.id() == LogicalTypeId::INTERVAL || os[k]->return_type.id() == LogicalTypeId::TIME_TZ)) return true;
    return false;
}

bool ExecuteFusedExprSortCore(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &base_table,
                              const std::vector<const Expression *> &order_exprs, const ExecNode *peeled_proj_or_null,
                              DeviceTable &out_table, const PhysicalNodePlan *plan_opt, bool allow_all_plain_topn = false) {
    if (order_exprs.empty() || order_exprs.size() != node.orders.size() || order_exprs.size() > TENZZA_SORT_MAX_KEYS ||
        HasTemporalOrderExpr(order_exprs) || !GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered() || IsHostBackedTable(base_table)) return false;
    const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const uint64_t offset_m = (is_topn && node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t limit_k = (is_topn && node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : base_table.row_count;
    const uint64_t tk_win = window_sort_setop_detail::SaturatingAddU64(offset_m, limit_k);
    const bool use_topn_mode = is_topn && (state.forced_variant != "sort.v2_multi_key_gpu") && (state.forced_variant == "sort.v2_topn_gpu" || tk_win <= 65536ULL);
    auto record_sort_variant = [&]() { state.RecordVariant(use_topn_mode ? "sort.v2_topn_gpu" : "sort.v2_multi_key_gpu", use_topn_mode ? "sort_v2_topn" : "sort_multi_key"); };
    if (base_table.row_count == 0ULL) { record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    const bool all_ord_non_throwing = AllOrderExprsNonThrowing(order_exprs);
    if (is_topn && (limit_k == 0ULL || offset_m >= base_table.row_count)) {
        if (!all_ord_non_throwing) return false;
        for (size_t k = 0u; k < order_exprs.size(); ++k) CheckNonBinaryCollationOrThrow(*order_exprs[k]);
        record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true;
    }
    std::vector<TenzzaDType> base_dtypes(base_table.columns.size()); std::vector<uint8_t> base_nested(base_table.columns.size(), 0u);
    for (size_t c = 0u; c < base_table.columns.size(); ++c) { base_dtypes[c] = base_table.columns[c].dtype; base_nested[c] = base_table.columns[c].IsNativeNested() ? 1u : 0u; }
    std::vector<idx_t> compact_base_slots; std::unordered_map<idx_t, uint32_t> base_to_compact;
    std::vector<TenzzaSortKeySpec> key_specs(order_exprs.size()); std::vector<LoweredExprProgram> lowered_progs(order_exprs.size());
    std::vector<uint8_t> is_expr_key(order_exprs.size(), 0u); bool any_expr_key = false;
    for (size_t k = 0u; k < order_exprs.size(); ++k) {
        const Expression *oe = order_exprs[k]; if (!oe || ExprContainsErrorFunction(*oe)) return false;
        CheckNonBinaryCollationOrThrow(*oe); std::memset(&key_specs[k], 0, sizeof(TenzzaSortKeySpec));
        key_specs[k].order_flags = gpu_micro::EncodeOrderFlags(node.orders[k].type, node.orders[k].null_order); idx_t direct_slot = 0;
        if (ast_analysis::IsBareColOrBoundRef(*oe) && ResolveDirectSlotInTable(*oe, base_table, direct_slot)) {
            auto it = base_to_compact.find(direct_slot); uint32_t cidx = 0u;
            if (it != base_to_compact.end()) cidx = it->second;
            else { if (compact_base_slots.size() >= 255u) return false; cidx = static_cast<uint32_t>(compact_base_slots.size()); compact_base_slots.push_back(direct_slot); base_to_compact[direct_slot] = cidx; }
            key_specs[k].col_idx = cidx;
        } else {
            if (!ast_analysis::TryLowerOrderExprToCompactProgram(*oe, base_table.bindings, base_dtypes, base_nested, true, compact_base_slots, base_to_compact, nullptr, lowered_progs[k])) return false;
            is_expr_key[k] = 1u; any_expr_key = true;
        }
    }
    if ((!any_expr_key && !(allow_all_plain_topn && is_topn)) || (compact_base_slots.empty() && !any_expr_key)) return false;
    if (use_topn_mode && order_exprs.size() > 1u && !all_ord_non_throwing)
        for (size_t k = 1u; k < order_exprs.size(); ++k)
            if (is_expr_key[k] && !ast_analysis::IsNonThrowingExpr(*order_exprs[k], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) return false;
    bool used_compacted_filter = false; DeviceBuffer d_surv_ids; uint64_t eff_rows = base_table.row_count;
    const uint64_t *d_filter = base_table.has_filter_bitmask ? base_table.filter_bitmask.As<uint64_t>() : nullptr;
    if (base_table.has_filter_bitmask && base_table.row_count > 0ULL) {
        bool has_surv_cnt = base_table.has_filter_surviving_count; uint64_t surv_cnt = base_table.filter_surviving_count;
        if (!has_surv_cnt && base_table.row_count >= 65536ULL) has_surv_cnt = ops_detail::CountBitmaskSetBitsOnGpu(state, base_table.filter_bitmask, base_table.row_count, surv_cnt);
        if (has_surv_cnt && surv_cnt == 0ULL) { record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
        if (has_surv_cnt && SaturatingMulU64(surv_cnt, 8ULL) < base_table.row_count) {
            uint64_t actual_surv = 0ULL;
            if (base_table.device_id == state.device_id && !base_table.filter_surviving_row_ids.Empty() && surv_cnt <= base_table.row_count &&
                SaturatingMulU64(surv_cnt, sizeof(uint32_t)) <= base_table.filter_surviving_row_ids.SizeBytes()) { d_surv_ids = base_table.filter_surviving_row_ids.Share(); actual_surv = surv_cnt; }
            else {
                d_surv_ids.Allocate(SaturatingMulU64(std::max<uint64_t>(1ULL, surv_cnt), sizeof(uint32_t)), state.device_id);
                CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, base_table.filter_bitmask.As<uint64_t>(), base_table.row_count, d_surv_ids.As<uint32_t>(), &actual_surv, state.device_id), "ExecuteFusedExprSortCore:compact_selective_filter");
                state.RecordKernelLaunch(1ULL);
            }
            if (actual_surv == 0ULL) { record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
            eff_rows = actual_surv; d_filter = nullptr; used_compacted_filter = true;
        }
    }
    if (is_topn && !all_ord_non_throwing && (limit_k == 0ULL || offset_m >= eff_rows)) return false;
    DeviceTable compact_table; compact_table.row_count = eff_rows; compact_table.device_id = state.device_id; compact_table.columns.reserve(compact_base_slots.size());
    for (size_t i = 0u; i < compact_base_slots.size(); ++i)
        compact_table.columns.push_back(used_compacted_filter ? GatherColumn(base_table.columns[compact_base_slots[i]], d_surv_ids.As<int32_t>(), eff_rows, false, state.device_id) : ShareColumn(base_table.columns[compact_base_slots[i]]));
    const bool disable_expr_spec = window_sort_setop_detail::IsWssTier1Base(state, plan_opt) || (plan_opt != nullptr && plan_opt->set_disable_spec_expr_flag);
    std::vector<uint8_t> compact_used_by_expr(compact_table.columns.size(), 0u); std::vector<const TenzzaExprProgramDesc *> prog_ptrs(order_exprs.size(), nullptr);
    for (size_t k = 0u; k < order_exprs.size(); ++k) {
        if (!is_expr_key[k]) continue;
        lowered_progs[k].program.num_inputs = static_cast<uint8_t>(compact_table.columns.size());
        if (disable_expr_spec) lowered_progs[k].program.flags |= TENZZA_EXPR_FLAG_DISABLE_SPECIALIZATIONS;
        prog_ptrs[k] = &lowered_progs[k].program;
        for (uint16_t pc = 0u; pc < lowered_progs[k].program.num_instructions; ++pc) { const TenzzaExprInstr &ins = lowered_progs[k].program.instructions[pc]; if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < compact_used_by_expr.size()) compact_used_by_expr[ins.src0_reg] = 1u; }
    }
    std::vector<TenzzaColumnView> compact_views; compact_views.reserve(compact_table.columns.size());
    for (size_t c = 0u; c < compact_table.columns.size(); ++c) {
        DeviceColumn &col = compact_table.columns[c]; if (col.IsNativeNested()) return false;
        if (col.IsTransientDict() || (col.IsIndexedStoreRef() && (compact_used_by_expr[c] || !col.CanUseIndexedFlexStr()))) EnsureFlatOnGpu(col, state.device_id);
        compact_views.push_back(col.MakeViewAllowIndexed());
    }
    TenzzaTableDesc compact_desc{}; compact_desc.num_cols = static_cast<uint32_t>(compact_views.size()); compact_desc.row_count = compact_table.row_count; compact_desc.cols = compact_views.empty() ? nullptr : &compact_views[0];
    const uint64_t out_cap = use_topn_mode ? ((offset_m >= eff_rows) ? 0ULL : std::min<uint64_t>(limit_k, eff_rows - offset_m)) : eff_rows;
    TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(key_specs.size()); plan.stable_tiebreak = 1u; plan.has_limit = use_topn_mode ? 1u : 0u; plan.limit_k = use_topn_mode ? out_cap : 0ULL; plan.offset_m = use_topn_mode ? offset_m : 0ULL; plan.keys = &key_specs[0];
    DeviceBuffer d_out_ids(SaturatingMulU64(std::max<uint64_t>(1ULL, out_cap), sizeof(uint32_t)), state.device_id); uint64_t out_count = 0ULL;
    const int32_t rc = TryDispatchSortMultiKeyExprFiltered(compact_desc, plan, &prog_ptrs[0], d_filter, d_out_ids.As<uint32_t>(), &out_count, state.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) return false;
    ThrowOnSortStatus(rc); record_sort_variant(); state.RecordKernelLaunch(1ULL);
    const uint64_t goff = (is_topn && !use_topn_mode) ? offset_m : 0ULL, gcnt = (is_topn && !use_topn_mode) ? ((goff >= out_count) ? 0ULL : std::min<uint64_t>(limit_k, out_count - goff)) : out_count;
    if (!out_count || !gcnt) { out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    if (used_compacted_filter) { d_out_ids = std::move(GatherColumn(gpu_micro::WrapI32Buf(d_surv_ids.Share(), eff_rows, state.device_id), d_out_ids.As<int32_t>() + goff, gcnt, false, state.device_id).data); state.RecordKernelLaunch(1ULL); }
    else if (goff > 0ULL || gcnt < out_count) { DeviceBuffer sl(gcnt * sizeof(uint32_t), state.device_id); CheckPrimStatus(DeviceMemcpyD2D(GetPrimitivesApi(), sl.Data(), d_out_ids.As<uint32_t>() + goff, gcnt * sizeof(uint32_t), state.device_id), "FusedSort:slice_ids"); d_out_ids = std::move(sl); }
    out_count = gcnt;
    if (peeled_proj_or_null != nullptr) { ApplyProjectedOutputMap(state, node, window_sort_setop_detail::ExecuteWssProjWithInput(state, *peeled_proj_or_null, GatherTableProjected(base_table, vector<idx_t>(), &d_out_ids, d_out_ids.As<int32_t>(), out_count, false, state.device_id, out_count <= 4096ULL)), out_table); record_sort_variant(); return true; }
    out_table = GatherTableProjected(base_table, node.projection_map, &d_out_ids, d_out_ids.As<int32_t>(), out_count, false, state.device_id, out_count <= 4096ULL); out_table.bindings = node.output_bindings; return true;
}

} // namespace

namespace window_sort_setop_detail {

#ifdef TENZZA_PACKED_VARCHAR_130

bool PrepareColdStoreKeyTable(ExecRuntimeState &state, const ExecNode &ch, const std::vector<uint8_t> &early_mask, const std::vector<uint8_t> *out_need, ColdStoreDeferredState &cs, DeviceTable &kt, bool &empty_out) {
    empty_out = false;
    if (state.device_id != 0 || scan_source_detail::ReadConfiguredMorselRows(state.exec_ctx.client) > 0ULL) return false;
    const ExecNode *flt = nullptr, *sn = &ch;
    if (sn->kind == ExecNodeKind::FILTER) {
        if (sn->has_qualify_topk || sn->children.size() != 1u || !sn->children[0]) return false;
        for (size_t i = 0u; i < sn->expressions.size(); ++i) if (sn->expressions[i] && ExprContainsErrorFunction(*sn->expressions[i])) return false;
        flt = sn; sn = sn->children[0].get();
    }
    if (!sn || sn->kind != ExecNodeKind::SEQ_SCAN || (state.dag_cte_cache && (state.dag_cte_cache->FindBinding(*sn) || (flt && state.dag_cte_cache->FindBinding(*flt))))) return false;
    std::vector<StoreColSpec> sspecs;
    if (!scan_source_detail::ResolveStoreScanSourceCore(state, *sn, cs.src) || !cs.src.total_rows || cs.src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) || !ResolveScanOutputSpecsStorage(cs.src, *sn, sspecs)) return false;
    if (flt && !flt->projection_map.empty()) { for (size_t i = 0u; i < flt->projection_map.size(); ++i) { if (flt->projection_map[i] >= sspecs.size()) return false; cs.base_specs.push_back(sspecs[flt->projection_map[i]]); } } else cs.base_specs = sspecs;
    cs.base_binds = flt ? flt->output_bindings : sn->output_bindings;
    if (cs.base_specs.size() != early_mask.size() || cs.base_binds.size() != cs.base_specs.size()) return false;
    bool any_cold = false;
    for (size_t c = 0u; !any_cold && c < cs.base_specs.size(); ++c) any_cold = (!out_need || (*out_need)[c]) && !early_mask[c] && !cs.base_specs[c].is_row_id && !IsStoreColResident(cs.src, cs.base_specs[c], nullptr);
    if (!any_cold) return false;
    cs.pin_guard.reset(new ScopedScanStorePinGuard(cs.src.store));
    bool hsel = false; DeviceBuffer d_surv; uint64_t surv = cs.src.total_rows;
    if (!scan_source_detail::EvalStoreScanFiltersToSelectionCore(state, cs.src, *sn, flt, sspecs, cs.rrefs, hsel, d_surv, surv, nullptr, false, false, false, nullptr, &sn->phys_plan)) return false;
    if (hsel && !surv) { if (cs.src.tz) SetTzdbStorageStatsMeta(*cs.src.tz); empty_out = true; return true; }
    cs.rrefs.clear(); std::unordered_set<uint32_t> sk;
    for (size_t c = 0u; c < cs.base_specs.size(); ++c) {
        const StoreColSpec &sp = cs.base_specs[c];
        if (!early_mask[c] || sp.is_row_id || !sk.insert(sp.cidx).second) continue;
        std::vector<TzdbGpuColSpec> one(1u, TzdbGpuColSpec(sp.storage_idx, sp.cidx, sp.logical_type, sp.dtype, sp.is_varchar, false));
        if (!EnsureStoreBaseColumnRefsStorage(state.exec_ctx.client, state.device_id, cs.src.tz.get(), cs.src.dt, cs.src.store, cs.src.table_hash, cs.src.total_rows, one, cs.rrefs)) return false;
        auto rit = cs.rrefs.find(sp.cidx); if (rit == cs.rrefs.end() || !cs.pin_guard->PinStoreRefColumn(cs.src, rit->second)) return false;
    }
    const bool cmp = hsel && !d_surv.Empty(); const uint64_t on = cmp ? surv : cs.src.total_rows;
    auto cfn = [&](const DeviceColumn &c, const LogicalType &t) { return CastColumnOnGpu(state, c, t); };
    kt = DeviceTable(); kt.row_count = on; kt.device_id = state.device_id; kt.bindings = cs.base_binds; kt.columns.reserve(cs.base_specs.size());
    for (size_t c = 0u; c < cs.base_specs.size(); ++c) {
        const StoreColSpec &sp = cs.base_specs[c];
        if (!early_mask[c]) { kt.columns.push_back(AllocateDeviceColumn(sp.logical_type, sp.dtype, 0ULL, 0ULL, false, state.device_id)); continue; }
        if (sp.is_row_id) { uint64_t kl = 0ULL; DeviceColumn rc = BuildStoreRowIdColumnOnGpuStorage(state.device_id, cmp ? &d_surv : nullptr, on, cfn, &kl); if (kl) state.RecordKernelLaunch(kl); kt.columns.push_back(rc.logical_type != sp.logical_type ? CastColumnOnGpu(state, rc, sp.logical_type) : std::move(rc)); continue; }
        DeviceColumn col = ShareColumn(cs.rrefs[sp.cidx]); col.logical_type = sp.logical_type; kt.columns.push_back(cmp ? GatherColumn(col, d_surv.As<int32_t>(), on, false, state.device_id) : std::move(col));
    }
    if (cmp) { cs.has_surv_map = true; cs.d_surv_ids = std::move(d_surv); }
    if (cs.src.tz) SetTzdbStorageStatsMeta(*cs.src.tz);
    return true;
}

bool MaterializeColdStoreSelectedCols(ExecRuntimeState &state, ColdStoreDeferredState &cs, const std::vector<size_t> &slots, const DeviceBuffer *db, const int32_t *dp, uint64_t nr, bool map_s, std::vector<DeviceColumn> &out) {
    out.clear(); out.resize(slots.size());
    if (!nr) { for (size_t i = 0u; i < slots.size(); ++i) out[i] = AllocateDeviceColumn(cs.base_specs[slots[i]].logical_type, cs.base_specs[slots[i]].dtype, 0ULL, 0ULL, false, state.device_id); return true; }
    DeviceColumn mp; const DeviceBuffer *eb = db; const int32_t *ep = dp;
    if (map_s && cs.has_surv_map) { mp = GatherColumn(gpu_micro::WrapI32Buf(cs.d_surv_ids.Share(), cs.d_surv_ids.SizeBytes() / sizeof(int32_t), state.device_id), dp, nr, false, state.device_id); state.RecordKernelLaunch(1ULL); eb = &mp.data; ep = mp.data.As<int32_t>(); }
    const uint64_t hr = QueryLiveArbitratorHeadroomBytes(state.device_id); const bool tight = (hr != plan::MemoryBoundedPolicy::kHeadroomUnknown && hr < (256ULL << 20));
    auto cfn = [&](const DeviceColumn &c, const LogicalType &t) { return CastColumnOnGpu(state, c, t); };
    auto fin = [&](DeviceColumn &c, const StoreColSpec &sp) { if (c.logical_type != sp.logical_type || c.dtype != sp.dtype) c = CastColumnOnGpu(state, c, sp.logical_type); if (c.IsStoreRef()) EnsureFlatOnGpu(c, state.device_id); };
    std::vector<size_t> cpos; std::vector<TzdbGpuColSpec> ctz; std::unordered_set<uint32_t> sc;
    for (size_t i = 0u; i < slots.size(); ++i) {
        const StoreColSpec &sp = cs.base_specs[slots[i]]; auto rit = cs.rrefs.find(sp.cidx);
        if (sp.is_row_id) { uint64_t kl = 0ULL; out[i] = BuildStoreRowIdColumnOnGpuStorage(state.device_id, eb, nr, cfn, &kl); if (kl) state.RecordKernelLaunch(kl); fin(out[i], sp); }
        else if (rit != cs.rrefs.end()) { out[i] = GatherColumn(rit->second, ep, nr, false, state.device_id); state.RecordKernelLaunch(1ULL); fin(out[i], sp); }
        else { cpos.push_back(i); if (cs.src.tz && sc.insert(sp.cidx).second) ctz.emplace_back(sp.storage_idx, sp.cidx, sp.logical_type, sp.dtype, sp.is_varchar, false); }
    }
    if (!map_s) { cs.rrefs.clear(); if (cs.pin_guard) cs.pin_guard->ReleaseOwnedPins(); }
    std::unordered_map<uint32_t, DeviceColumn> sf; std::vector<uint32_t> rc;
    if (cs.src.tz && !ctz.empty()) (void)SelectiveFetchColdTzdbColsOnGpu(state.exec_ctx.client, state.device_id, *cs.src.tz, cs.src.store, cs.src.total_rows, ctz, ep, nr, sf, rc);
    for (size_t k = 0u; k < cpos.size(); ++k) {
        const size_t i = cpos[k]; const StoreColSpec &sp = cs.base_specs[slots[i]]; auto fit = sf.find(sp.cidx);
        if (fit != sf.end()) { out[i] = ShareColumn(fit->second); fin(out[i], sp); continue; }
        std::vector<TzdbGpuColSpec> one(1u, TzdbGpuColSpec(sp.storage_idx, sp.cidx, sp.logical_type, sp.dtype, sp.is_varchar, false)); std::unordered_map<uint32_t, DeviceColumn> oref;
        if (!EnsureStoreBaseColumnRefsStorage(state.exec_ctx.client, state.device_id, cs.src.tz.get(), cs.src.dt, cs.src.store, cs.src.table_hash, cs.src.total_rows, one, oref)) { if (tight) throw OutOfMemoryException("Cold-store payload exceeds VRAM budget"); return false; }
        ScopedScanStorePinGuard cp(cs.src.store); auto rit = oref.find(sp.cidx);
        if (rit == oref.end() || !cp.PinStoreRefColumn(cs.src, rit->second)) { if (tight) throw OutOfMemoryException("Cold-store payload pin exceeds VRAM budget"); return false; }
        out[i] = GatherColumn(rit->second, ep, nr, false, state.device_id); state.RecordKernelLaunch(1ULL); fin(out[i], sp); sf[sp.cidx] = ShareColumn(out[i]);
    }
    if (cs.src.tz) SetTzdbStorageStatsMeta(*cs.src.tz);
    return true;
}

bool ExecuteColdStoreDeferredTopN(ExecRuntimeState &state, const ExecNode &node, const PhysicalNodePlan &plan, DeviceTable &out) {
    if (node.kind != ExecNodeKind::TOP_N || !node.has_limit || node.limit_val <= 0LL || (node.has_offset && node.offset_val < 0LL) || node.orders.empty() || node.children.size() != 1u || !node.children[0]) return false;
    const ExecNode *proj = nullptr, *under = node.children[0].get(); std::vector<unique_ptr<Expression>> ost; std::vector<const Expression *> ops; bool a1 = false, a2 = false, a3 = false;
    if (under->kind == ExecNodeKind::PROJECTION) { if (!PeelTopNProjAndInlineOrders(state, node, *under, ost, ops, a1, a2, a3)) return false; proj = under; under = under->children[0].get(); }
    else for (size_t k = 0u; k < node.orders.size(); ++k) { if (!node.orders[k].expression || node.orders[k].expression->IsVolatile() || node.orders[k].expression->HasSubquery() || ExprContainsErrorFunction(*node.orders[k].expression)) return false; ops.push_back(node.orders[k].expression.get()); }
    const size_t nb = under->output_bindings.size(); std::vector<uint8_t> km(nb, 0u), on(nb, 0u);
    for (size_t k = 0u; k < ops.size(); ++k) { std::unordered_set<size_t> sl; if (!ast_analysis::CollectExprReferencedSlots(under->output_bindings, nb, *ops[k], true, sl)) return false; for (auto s : sl) km[s] = 1u; }
    if (proj) { for (size_t p = 0u; p < proj->expressions.size(); ++p) { std::unordered_set<size_t> sl; if (!ast_analysis::CollectExprReferencedSlots(under->output_bindings, nb, *proj->expressions[p], true, sl)) { on.assign(nb, 1u); break; } for (auto s : sl) on[s] = 1u; } }
    else if (!node.projection_map.empty()) { for (size_t i = 0u; i < node.projection_map.size(); ++i) if (node.projection_map[i] < nb) on[node.projection_map[i]] = 1u; } else on.assign(nb, 1u);
    ColdStoreDeferredState cs; DeviceTable kt; bool emp = false;
    if (!PrepareColdStoreKeyTable(state, *under, km, &on, cs, kt, emp)) return false;
    if (emp) { const bool mk = (state.forced_variant == "sort.v2_multi_key_gpu"); state.RecordVariant(mk ? "sort.v2_multi_key_gpu" : "sort.v2_topn_gpu", mk ? "sort_multi_key" : "sort_v2_topn"); out = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    const ColumnBinding rb(std::numeric_limits<idx_t>::max(), 0u);
    kt.columns.push_back(cs.has_surv_map ? gpu_micro::WrapI32Buf(cs.d_surv_ids.Share(), kt.row_count, state.device_id) : gpu_micro::MakeArangeI32(state, kt.row_count)); kt.bindings.push_back(rb);
    ExecNode sy = MakeSynthTopNNode(state, node, plan, ops); sy.projection_map.push_back(kt.columns.size() - 1u); sy.output_types.push_back(LogicalType::INTEGER); sy.output_bindings.push_back(rb);
    DeviceTable wt = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, sy, std::move(kt), &sy.phys_plan);
    const std::string sv = state.stats.executed_variants.empty() ? std::string() : state.stats.executed_variants.back();
    if (!wt.row_count) { out = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
    DeviceColumn &wids = wt.columns[0]; EnsureFlatOnGpu(wids, state.device_id);
    std::vector<size_t> slots; if (!proj && !node.projection_map.empty()) for (auto m : node.projection_map) slots.push_back(static_cast<size_t>(m)); else for (size_t c = 0u; c < nb; ++c) if (on[c]) slots.push_back(c);
    std::vector<DeviceColumn> wcols;
    if (!MaterializeColdStoreSelectedCols(state, cs, slots, &wids.data, wids.data.As<int32_t>(), wids.row_count, false, wcols)) throw NotImplementedException("Cold-store Top-N payload materialization failed");
    if (!proj) { out = DeviceTable(); out.row_count = wids.row_count; out.device_id = state.device_id; out.bindings = node.output_bindings; out.columns = std::move(wcols); }
    else {
        DeviceTable wb; wb.row_count = wids.row_count; wb.device_id = state.device_id; wb.bindings = cs.base_binds; wb.columns.resize(nb);
        for (size_t c = 0u; c < nb; ++c) if (!on[c]) wb.columns[c] = AllocateDeviceColumn(cs.base_specs[c].logical_type, cs.base_specs[c].dtype, 0ULL, 0ULL, false, state.device_id);
        for (size_t i = 0u; i < slots.size(); ++i) wb.columns[slots[i]] = std::move(wcols[i]);
        ApplyProjectedOutputMap(state, node, ExecuteWssProjWithInput(state, *proj, std::move(wb)), out);
    }
    if (state.profiler && !sv.empty()) state.profiler->RecordVariantOnActiveNode(sv);
    return true;
}

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace window_sort_setop_detail

// Filter + Inline E3 Expr Sort Key + Top-N / Order-By (active in both DS=0 & DS=1)
bool ExecuteFusedExprSortTopN(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table, DeviceTable *fallback_child_table_out, bool *has_fallback_child_out, const PhysicalNodePlan *plan_opt) {
    if (has_fallback_child_out != nullptr) *has_fallback_child_out = false;
    const PhysicalNodePlan &plan = (plan_opt != nullptr) ? *plan_opt : node.phys_plan;
    if ((node.kind != ExecNodeKind::TOP_N && node.kind != ExecNodeKind::ORDER_BY) || node.orders.empty() || node.children.size() != 1u || !node.children[0]) return false;
    const ExecNode &child = *node.children[0]; const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const bool sort_variant_ok = state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu" || state.forced_variant == "sort.v2_multi_key_gpu";
    if (child.kind == ExecNodeKind::FILTER && is_topn && sort_variant_ok && node.orders.size() <= TENZZA_SORT_MAX_KEYS) {
        std::vector<const Expression *> order_ptrs; order_ptrs.reserve(node.orders.size());
        for (size_t k = 0u; k < node.orders.size(); ++k) {
            if (!node.orders[k].expression || ExprContainsErrorFunction(*node.orders[k].expression)) return false;
            const Expression &oe = *node.orders[k].expression; if (!ast_analysis::IsBareColOrBoundRef(oe) && !CanProbeLowerOrderExpr(oe)) return false;
            order_ptrs.push_back(&oe);
        }
        DeviceTable lazy_filtered; if (!ExecuteLazyFilterForTopN(state, child, lazy_filtered)) return false;
        window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, &plan);
        if (ExecuteFusedExprSortCore(state, node, lazy_filtered, order_ptrs, nullptr, out_table, &plan, true)) return true;
        if (fallback_child_table_out && has_fallback_child_out) { *fallback_child_table_out = std::move(lazy_filtered); *has_fallback_child_out = true; }
        return false;
    }
    std::vector<unique_ptr<Expression>> inlined_storage; std::vector<const Expression *> inlined_ptrs;
    bool any_non_bare = false, all_e3_ok = false, any_computed_payload = false;
    if (!PeelTopNProjAndInlineOrders(state, node, child, inlined_storage, inlined_ptrs, any_non_bare, all_e3_ok, any_computed_payload)) return false;
    const ExecNode &under_proj = *child.children[0];
    const bool allow_all_plain_topn = is_topn && sort_variant_ok && (any_computed_payload || under_proj.kind == ExecNodeKind::FILTER);
    if ((!any_non_bare || !all_e3_ok) && !allow_all_plain_topn) return false;
    DeviceTable base_table;
    if (!(is_topn && ExecuteLazyFilterForTopN(state, under_proj, base_table))) { window_sort_setop_detail::ScopedWssActivePlanGuard cg(state, nullptr); base_table = ExecuteExecNode(state, under_proj); }
    {
        window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, &plan);
        if (all_e3_ok && !IsHostBackedTable(base_table) && ExecuteFusedExprSortCore(state, node, base_table, inlined_ptrs, &child, out_table, &plan, allow_all_plain_topn)) return true;
        if (is_topn && any_computed_payload && sort_variant_ok && !IsHostBackedTable(base_table)) {
            ExecNode sy = MakeSynthTopNNode(state, node, plan, inlined_ptrs); sy.output_bindings = base_table.bindings;
            for (size_t c = 0u; c < base_table.columns.size(); ++c) sy.output_types.push_back(base_table.columns[c].logical_type);
            DeviceTable wb = GpuSortTopNSink::ExecuteSortOrTopNOnTable(state, sy, std::move(base_table), &sy.phys_plan);
            const std::string sv = state.stats.executed_variants.empty() ? std::string() : state.stats.executed_variants.back();
            if (!wb.row_count) { out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
            ApplyProjectedOutputMap(state, node, window_sort_setop_detail::ExecuteWssProjWithInput(state, child, std::move(wb)), out_table);
            if (state.profiler && !sv.empty()) state.profiler->RecordVariantOnActiveNode(sv);
            return true;
        }
    }
    if (fallback_child_table_out && has_fallback_child_out) { window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, &child.phys_plan); *fallback_child_table_out = ExecuteProjectionNodeWithInput(state, child, std::move(base_table)); *has_fallback_child_out = true; }
    return false;
}

bool ExecuteFusedExprSortOnTable(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &input,
                                 DeviceTable &out_table, const PhysicalNodePlan *plan_opt) {
    const PhysicalNodePlan &plan = (plan_opt != nullptr) ? *plan_opt : node.phys_plan;
    if ((node.kind != ExecNodeKind::TOP_N && node.kind != ExecNodeKind::ORDER_BY) ||
        node.orders.empty() || node.orders.size() > TENZZA_SORT_MAX_KEYS) return false;
    std::vector<const Expression *> order_ptrs; order_ptrs.reserve(node.orders.size());
    for (size_t k = 0u; k < node.orders.size(); ++k) { if (!node.orders[k].expression) return false; order_ptrs.push_back(node.orders[k].expression.get()); }
    window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, &plan);
    return ExecuteFusedExprSortCore(state, node, input, order_ptrs, nullptr, out_table, &plan);
}

} // namespace tenzza
} // namespace duckdb
