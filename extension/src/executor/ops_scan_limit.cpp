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
#include "executor/operators/fused_stage_op.hpp"
#include "executor/operators/window_sort_setop_sink.hpp"
#include "executor/ops_internal.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "storage/tzdb_store.hpp"
#include "tenzza_storage_api.h"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckdb {
namespace tenzza {

bool IsHostBackedTable(const DeviceTable &tbl);
void EnsureHostTableUploadedToGpu(ExecRuntimeState &state, DeviceTable &tbl);
DeviceTable ExecuteProjectionNodeWithInput(ExecRuntimeState &state, const ExecNode &node, DeviceTable input);

namespace {

using fused_stage_op::SaturatingMulU64;

bool IsWarmResidentOrNonTzdbScan(ExecRuntimeState &state, const ExecNode &scan_node) {
    if (scan_node.kind != ExecNodeKind::SEQ_SCAN || !scan_node.bind_data) return true;
    std::shared_ptr<TzdbTableHandle> tz = ast_analysis::ResolveTzdbHandleForScan(state.exec_ctx.client, scan_node);
    if (!tz) return true;
    const TenzzaColumnStoreAPI *store = NativeEngineBackend::FastGpuColumnStoreAPI();
    if (state.device_id != 0 || store == nullptr || store->has_col == nullptr) return false;
    const bool use_proj_ids = !scan_node.projection_ids.empty();
    for (size_t i = 0u; i < scan_node.output_bindings.size(); ++i) {
        if (use_proj_ids && i >= scan_node.projection_ids.size()) return false;
        const idx_t rel_col = use_proj_ids ? scan_node.projection_ids[i] : static_cast<idx_t>(i);
        if (rel_col >= scan_node.column_ids.size()) return false;
        const ColumnIndex &ci = scan_node.column_ids[rel_col];
        if (ci.IsRowIdColumn()) continue;
        if (ci.IsVirtualColumn()) return false;
        if (store->has_col(TenzzaColKey{tz->table_hash(), tz->total_rows(), static_cast<uint32_t>(ci.GetPrimaryIndex()), 0u}) == TENZZA_COL_ABSENT) return false;
    }
    return true;
}

bool ExecuteLazyFilterForTopN(ExecRuntimeState &state, const ExecNode &flt_node, DeviceTable &out_table) {
    if (flt_node.kind != ExecNodeKind::FILTER || flt_node.children.size() != 1u || !flt_node.children[0] || flt_node.expressions.empty()) return false;
    for (size_t i = 0u; i < flt_node.expressions.size(); ++i)
        if (flt_node.expressions[i] && ExprContainsErrorFunction(*flt_node.expressions[i])) return false;
    const ExecNode &flt_child = *flt_node.children[0];
    if (flt_child.kind != ExecNodeKind::SEQ_SCAN ||
        (flt_child.table_filters && !flt_child.table_filters->filters.empty()) ||
        !flt_child.expressions.empty() ||
        flt_child.scan_lowering.has_virtual_or_rowid_output ||
        !IsWarmResidentOrNonTzdbScan(state, flt_child)) return false;

    DeviceTable scan_tbl;
    { window_sort_setop_detail::ScopedWssActivePlanGuard cg(state, nullptr); scan_tbl = ExecuteExecNode(state, flt_child); }
    if (IsHostBackedTable(scan_tbl)) EnsureHostTableUploadedToGpu(state, scan_tbl);
    if (scan_tbl.row_count == 0ULL) { out_table = ops_detail::MakeEmptyTableFromSchema(flt_node.output_types, flt_node.output_bindings, state.device_id); return true; }

    window_sort_setop_detail::ScopedWssActivePlanGuard fg(state, &flt_node.phys_plan);
    DeviceColumn pred_col;
    if (scan_tbl.has_filter_bitmask) {
        auto retry_compacted = [&]() -> bool {
            EnsureCompactedOnGpu(scan_tbl, state.device_id);
            if (scan_tbl.row_count == 0ULL) { out_table = ops_detail::MakeEmptyTableFromSchema(flt_node.output_types, flt_node.output_bindings, state.device_id); return true; }
            pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions, ExprLoweringSite::WHERE_FILTER);
            return false;
        };
        try { pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions, ExprLoweringSite::WHERE_FILTER); }
        catch (const OutOfRangeException &) { if (retry_compacted()) return true; }
        catch (const ConversionException &) { if (retry_compacted()) return true; }
    } else {
        pred_col = EvaluateConjunctionOnGpu(state, scan_tbl, flt_node.expressions, ExprLoweringSite::WHERE_FILTER);
    }
    if (pred_col.IsStoreRef()) EnsureFlatOnGpu(pred_col, state.device_id);
    if (pred_col.dtype != TENZZA_DTYPE_BOOL) pred_col = CastColumnOnGpu(state, pred_col, LogicalType::BOOLEAN);
    DeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
    state.RecordKernelLaunch(1ULL);
    if (scan_tbl.has_filter_bitmask) {
        fbits = IntersectBitmasksOnGpu(scan_tbl.filter_bitmask, fbits, scan_tbl.row_count, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }
    if (flt_node.projection_map.empty()) { out_table = std::move(scan_tbl); out_table.bindings = flt_node.output_bindings; }
    else {
        out_table = DeviceTable(); out_table.row_count = scan_tbl.row_count; out_table.device_id = state.device_id;
        out_table.bindings = flt_node.output_bindings; out_table.columns.reserve(flt_node.projection_map.size());
        for (size_t i = 0u; i < flt_node.projection_map.size(); ++i) out_table.columns.push_back(std::move(scan_tbl.columns[flt_node.projection_map[i]]));
    }
    uint64_t surv_cnt = 0ULL;
    const bool counted = (out_table.row_count >= 65536ULL) && ops_detail::CountBitmaskSetBitsOnGpu(state, fbits, out_table.row_count, surv_cnt);
    out_table.has_filter_bitmask = true; out_table.filter_bitmask = std::move(fbits);
    out_table.has_filter_surviving_count = counted; out_table.filter_surviving_count = counted ? surv_cnt : 0ULL;
    out_table.filter_surviving_row_ids.Reset();
    return true;
}

bool ResolveDirectSlotInTable(const Expression &expr, const DeviceTable &tbl, idx_t &slot_out) {
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const auto &cr = expr.Cast<BoundColumnRefExpression>();
        return cr.depth == 0 && tbl.FindColumnByBinding(cr.binding, slot_out);
    }
    if (expr.GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const auto &br = expr.Cast<BoundReferenceExpression>();
        if (br.index < tbl.columns.size()) { slot_out = br.index; return true; }
    }
    return false;
}

bool CanProbeLowerOrderExpr(const Expression &expr) {
    ExprLoweringOptions opts; opts.site = ExprLoweringSite::PROJECTION;
    const LoweredExprProgram p = ExprProgramLowerer::LowerExpression(expr, opts);
    return p.ok && !p.uses_int128 && !p.produces_varchar && p.string_ops.empty() && p.program.collation_is_non_binary == 0u &&
           p.program.output_dtype != TENZZA_DTYPE_I128 && p.program.output_dtype != TENZZA_DTYPE_VARCHAR;
}

bool ExecuteFusedExprSortCore(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &base_table,
                              const std::vector<const Expression *> &order_exprs, const ExecNode *peeled_proj_or_null,
                              DeviceTable &out_table, bool allow_all_plain_topn = false) {
    if (order_exprs.empty() || order_exprs.size() != node.orders.size() || order_exprs.size() > TENZZA_SORT_MAX_KEYS ||
        !GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered() || IsHostBackedTable(base_table)) return false;

    const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const bool use_topn_mode = is_topn && (state.forced_variant != "sort.v2_multi_key_gpu");
    auto record_sort_variant = [&]() {
        if (use_topn_mode) state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        else state.RecordVariant("sort.v2_multi_key_gpu", "sort_multi_key");
    };
    const uint64_t offset_m = (is_topn && node.has_offset && node.offset_val > 0LL) ? static_cast<uint64_t>(node.offset_val) : 0ULL;
    const uint64_t limit_k = (is_topn && node.has_limit && node.limit_val >= 0LL) ? static_cast<uint64_t>(node.limit_val) : base_table.row_count;
    if (base_table.row_count == 0ULL || (is_topn && limit_k == 0ULL)) {
        record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true;
    }
    if (is_topn && offset_m >= base_table.row_count) return false;

    std::vector<TenzzaDType> base_dtypes(base_table.columns.size()); std::vector<uint8_t> base_nested(base_table.columns.size(), 0u);
    for (size_t c = 0u; c < base_table.columns.size(); ++c) { base_dtypes[c] = base_table.columns[c].dtype; base_nested[c] = base_table.columns[c].IsNativeNested() ? 1u : 0u; }

    std::vector<idx_t> compact_base_slots; std::unordered_map<idx_t, uint32_t> base_to_compact;
    std::vector<TenzzaSortKeySpec> key_specs(order_exprs.size()); std::vector<LoweredExprProgram> lowered_progs(order_exprs.size());
    std::vector<uint8_t> is_expr_key(order_exprs.size(), 0u); bool any_expr_key = false;

    for (size_t k = 0u; k < order_exprs.size(); ++k) {
        const Expression *oe = order_exprs[k]; if (!oe || ExprContainsErrorFunction(*oe)) return false;
        CheckNonBinaryCollationOrThrow(*oe);
        std::memset(&key_specs[k], 0, sizeof(TenzzaSortKeySpec));
        key_specs[k].order_flags = ((node.orders[k].type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
            ((node.orders[k].null_order == OrderByNullType::NULLS_LAST || node.orders[k].null_order == OrderByNullType::ORDER_DEFAULT) ? TENZZA_ORDER_NULLS_LAST : TENZZA_ORDER_NULLS_FIRST);
        idx_t direct_slot = 0;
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

    bool used_compacted_filter = false; DeviceBuffer d_surv_ids; uint64_t eff_rows = base_table.row_count;
    const uint64_t *d_filter = base_table.has_filter_bitmask ? base_table.filter_bitmask.As<uint64_t>() : nullptr;
    if (base_table.has_filter_bitmask && base_table.row_count > 0ULL) {
        bool has_surv_cnt = base_table.has_filter_surviving_count; uint64_t surv_cnt = base_table.filter_surviving_count;
        if (!has_surv_cnt && base_table.row_count >= 65536ULL) has_surv_cnt = ops_detail::CountBitmaskSetBitsOnGpu(state, base_table.filter_bitmask, base_table.row_count, surv_cnt);
        if (has_surv_cnt && surv_cnt == 0ULL) { record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
        if (has_surv_cnt && SaturatingMulU64(surv_cnt, 8ULL) < base_table.row_count) {
            uint64_t actual_surv = 0ULL;
            if (base_table.device_id == state.device_id && !base_table.filter_surviving_row_ids.Empty() && surv_cnt <= base_table.row_count &&
                SaturatingMulU64(surv_cnt, sizeof(uint32_t)) <= base_table.filter_surviving_row_ids.SizeBytes()) {
                d_surv_ids = base_table.filter_surviving_row_ids.Share(); actual_surv = surv_cnt;
            } else {
                d_surv_ids.Allocate(SaturatingMulU64(std::max<uint64_t>(1ULL, surv_cnt), sizeof(uint32_t)), state.device_id);
                CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, base_table.filter_bitmask.As<uint64_t>(), base_table.row_count, d_surv_ids.As<uint32_t>(), &actual_surv, state.device_id),
                                "ExecuteFusedExprSortCore:compact_selective_filter");
                state.RecordKernelLaunch(1ULL);
            }
            if (actual_surv == 0ULL) { record_sort_variant(); out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }
            eff_rows = actual_surv; d_filter = nullptr; used_compacted_filter = true;
        }
    }

    DeviceTable compact_table; compact_table.row_count = eff_rows; compact_table.device_id = state.device_id; compact_table.columns.reserve(compact_base_slots.size());
    for (size_t i = 0u; i < compact_base_slots.size(); ++i)
        compact_table.columns.push_back(used_compacted_filter ? GatherColumn(base_table.columns[compact_base_slots[i]], d_surv_ids.As<int32_t>(), eff_rows, false, state.device_id)
                                                              : ShareColumn(base_table.columns[compact_base_slots[i]]));

    std::vector<uint8_t> compact_used_by_expr(compact_table.columns.size(), 0u);
    std::vector<const TenzzaExprProgramDesc *> prog_ptrs(order_exprs.size(), nullptr);
    for (size_t k = 0u; k < order_exprs.size(); ++k) {
        if (is_expr_key[k] == 0u) continue;
        lowered_progs[k].program.num_inputs = static_cast<uint8_t>(compact_table.columns.size()); prog_ptrs[k] = &lowered_progs[k].program;
        for (uint16_t pc = 0u; pc < lowered_progs[k].program.num_instructions; ++pc) {
            const TenzzaExprInstr &ins = lowered_progs[k].program.instructions[pc];
            if (ins.opcode == TENZZA_EOP_COLUMN && ins.src0_reg < compact_used_by_expr.size()) compact_used_by_expr[ins.src0_reg] = 1u;
        }
    }
    for (size_t c = 0u; c < compact_table.columns.size(); ++c) {
        DeviceColumn &col = compact_table.columns[c];
        if (col.IsNativeNested()) return false;
        if (col.IsTransientDict() || (col.IsIndexedStoreRef() && (compact_used_by_expr[c] != 0u || !col.CanUseIndexedFlexStr()))) EnsureFlatOnGpu(col, state.device_id);
    }

    std::vector<TenzzaColumnView> compact_views; compact_views.reserve(compact_table.columns.size());
    for (size_t c = 0u; c < compact_table.columns.size(); ++c) compact_views.push_back(compact_table.columns[c].MakeViewAllowIndexed());
    TenzzaTableDesc compact_desc{}; compact_desc.num_cols = static_cast<uint32_t>(compact_views.size()); compact_desc.row_count = compact_table.row_count;
    compact_desc.cols = compact_views.empty() ? nullptr : &compact_views[0];

    const uint64_t out_cap = use_topn_mode ? ((offset_m >= eff_rows) ? 0ULL : std::min<uint64_t>(limit_k, eff_rows - offset_m)) : eff_rows;
    TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(key_specs.size()); plan.stable_tiebreak = 1u;
    plan.has_limit = use_topn_mode ? 1u : 0u; plan.limit_k = use_topn_mode ? out_cap : 0ULL; plan.offset_m = use_topn_mode ? offset_m : 0ULL; plan.keys = &key_specs[0];

    DeviceBuffer d_out_ids(SaturatingMulU64(std::max<uint64_t>(1ULL, out_cap), sizeof(uint32_t)), state.device_id); uint64_t out_count = 0ULL;
    const int32_t rc = TryDispatchSortMultiKeyExprFiltered(compact_desc, plan, &prog_ptrs[0], d_filter, d_out_ids.As<uint32_t>(), &out_count, state.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) return false;
    ThrowOnSortStatus(rc); record_sort_variant(); state.RecordKernelLaunch(1ULL);
    if (out_count == 0ULL) { out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id); return true; }

    if (used_compacted_filter) {
        DeviceColumn sc; sc.logical_type = LogicalType::UINTEGER; sc.dtype = TENZZA_DTYPE_U32; sc.row_count = eff_rows; sc.device_id = state.device_id; sc.data = d_surv_ids.Share();
        DeviceColumn mapped_ids = GatherColumn(sc, d_out_ids.As<int32_t>(), out_count, false, state.device_id);
        state.RecordKernelLaunch(1ULL); d_out_ids = std::move(mapped_ids.data);
    }

    auto finish_slice = [&](DeviceTable &&tbl, bool ensure_gpu) {
        if (is_topn && !use_topn_mode) {
            if (offset_m >= tbl.row_count) out_table = ops_detail::MakeEmptyTableFromSchema(node.output_types, node.output_bindings, state.device_id);
            else {
                const uint64_t take = std::min<uint64_t>(limit_k, tbl.row_count - offset_m);
                if (ensure_gpu) EnsureHostTableUploadedToGpu(state, tbl);
                out_table = SliceTable(tbl, offset_m, take, state.device_id); out_table.bindings = node.output_bindings;
            }
        } else out_table = std::move(tbl);
    };

    if (peeled_proj_or_null != nullptr) {
        DeviceTable projected;
        {
            window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, &peeled_proj_or_null->phys_plan);
            projected = ExecuteProjectionNodeWithInput(state, *peeled_proj_or_null, GatherTable(base_table, d_out_ids.As<int32_t>(), out_count, false, state.device_id));
        }
        if (!node.projection_map.empty()) {
            DeviceTable mapped; mapped.row_count = projected.row_count; mapped.device_id = state.device_id; mapped.bindings = node.output_bindings;
            mapped.columns.reserve(node.projection_map.size());
            for (size_t i = 0u; i < node.projection_map.size(); ++i) mapped.columns.push_back(ShareColumn(projected.columns[node.projection_map[i]]));
            projected = std::move(mapped);
        } else projected.bindings = node.output_bindings;
        finish_slice(std::move(projected), true); return true;
    }

    DeviceTable sorted; sorted.row_count = out_count; sorted.device_id = state.device_id; sorted.bindings = node.output_bindings;
    const size_t n_out = node.projection_map.empty() ? base_table.columns.size() : node.projection_map.size();
    sorted.columns.reserve(n_out);
    for (size_t i = 0u; i < n_out; ++i) {
        const idx_t src_c = node.projection_map.empty() ? static_cast<idx_t>(i) : node.projection_map[i];
        sorted.columns.push_back(GatherColumn(base_table.columns[src_c], d_out_ids.As<int32_t>(), out_count, false, state.device_id));
    }
    finish_slice(std::move(sorted), false); return true;
}

} // namespace

// Filter + Inline E3 Expr Sort Key + Top-N / Order-By
bool ExecuteFusedExprSortTopN(ExecRuntimeState &state, const ExecNode &node, DeviceTable &out_table,
                              DeviceTable *fallback_child_table_out, bool *has_fallback_child_out,
                              const PhysicalNodePlan *plan_opt) {
    if (has_fallback_child_out != nullptr) *has_fallback_child_out = false;
    const PhysicalNodePlan &plan = (plan_opt != nullptr) ? *plan_opt : node.phys_plan;
    if (window_sort_setop_detail::IsWssTier1Base(state, &plan) ||
        (node.kind != ExecNodeKind::TOP_N && node.kind != ExecNodeKind::ORDER_BY) || node.orders.empty() ||
        node.orders.size() > TENZZA_SORT_MAX_KEYS || node.children.size() != 1u || !node.children[0] ||
        !GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered()) return false;

    const ExecNode &child = *node.children[0]; const bool is_topn = (node.kind == ExecNodeKind::TOP_N);
    const bool sort_variant_ok = state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu" || state.forced_variant == "sort.v2_multi_key_gpu";

    if (child.kind == ExecNodeKind::FILTER && is_topn && sort_variant_ok) {
        std::vector<const Expression *> order_ptrs; order_ptrs.reserve(node.orders.size());
        for (size_t k = 0u; k < node.orders.size(); ++k) {
            if (!node.orders[k].expression || ExprContainsErrorFunction(*node.orders[k].expression)) return false;
            const Expression &oe = *node.orders[k].expression;
            if (!ast_analysis::IsBareColOrBoundRef(oe) && !CanProbeLowerOrderExpr(oe)) return false;
            order_ptrs.push_back(&oe);
        }
        DeviceTable lazy_filtered;
        if (!ExecuteLazyFilterForTopN(state, child, lazy_filtered)) return false;
        window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, &plan);
        if (ExecuteFusedExprSortCore(state, node, lazy_filtered, order_ptrs, nullptr, out_table, true)) return true;
        if (fallback_child_table_out && has_fallback_child_out) { *fallback_child_table_out = std::move(lazy_filtered); *has_fallback_child_out = true; }
        return false;
    }

    if (child.kind != ExecNodeKind::PROJECTION || child.children.size() != 1u || !child.children[0]) return false;
    std::vector<unique_ptr<Expression>> inlined_storage; std::vector<const Expression *> inlined_ptrs;
    inlined_storage.reserve(node.orders.size()); inlined_ptrs.reserve(node.orders.size());
    std::vector<uint8_t> proj_slot_is_order_key(child.expressions.size(), 0u); bool any_non_bare = false;
    for (size_t k = 0u; k < node.orders.size(); ++k) {
        if (!node.orders[k].expression) return false;
        const Expression &orig = *node.orders[k].expression; size_t ps = 0u;
        if (ast_analysis::ResolveExprColSlotAst(orig, child.output_bindings, proj_slot_is_order_key.size(), ps)) proj_slot_is_order_key[ps] = 1u;
        unique_ptr<Expression> cp = orig.Copy();
        if (!ast_analysis::InlineSingleProjLayer(cp, child) || ExprContainsErrorFunction(*cp)) return false;
        if (!ast_analysis::IsBareColOrBoundRef(*cp)) { if (!CanProbeLowerOrderExpr(*cp)) return false; any_non_bare = true; }
        inlined_ptrs.push_back(cp.get()); inlined_storage.push_back(std::move(cp));
    }

    bool any_computed_payload = false;
    for (size_t p = 0u; p < child.expressions.size(); ++p) {
        if (!child.expressions[p]) return false;
        CheckNonBinaryCollationOrThrow(*child.expressions[p]);
        if (proj_slot_is_order_key[p] != 0u) continue;
        if (!ast_analysis::IsNonThrowingExpr(*child.expressions[p], ast_analysis::NonThrowingProofMode::SCAN_LIMIT_PROJ)) return false;
        if (!ast_analysis::IsBareColOrBoundRef(*child.expressions[p])) any_computed_payload = true;
    }
    const ExecNode &under_proj = *child.children[0];
    const bool allow_all_plain_topn = is_topn && sort_variant_ok && (any_computed_payload || under_proj.kind == ExecNodeKind::FILTER);
    if (!any_non_bare && !allow_all_plain_topn) return false;

    DeviceTable base_table;
    if (!(is_topn && ExecuteLazyFilterForTopN(state, under_proj, base_table))) {
        window_sort_setop_detail::ScopedWssActivePlanGuard cg(state, nullptr);
        base_table = ExecuteExecNode(state, under_proj);
    }
    {
        window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, &plan);
        if (!IsHostBackedTable(base_table) && ExecuteFusedExprSortCore(state, node, base_table, inlined_ptrs, &child, out_table, allow_all_plain_topn)) return true;
    }
    if (fallback_child_table_out && has_fallback_child_out) {
        window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, &child.phys_plan);
        *fallback_child_table_out = ExecuteProjectionNodeWithInput(state, child, std::move(base_table));
        *has_fallback_child_out = true;
    }
    return false;
}

bool ExecuteFusedExprSortOnTable(ExecRuntimeState &state, const ExecNode &node, const DeviceTable &input,
                                 DeviceTable &out_table, const PhysicalNodePlan *plan_opt) {
    const PhysicalNodePlan &plan = (plan_opt != nullptr) ? *plan_opt : node.phys_plan;
    if (window_sort_setop_detail::IsWssTier1Base(state, &plan) ||
        (node.kind != ExecNodeKind::TOP_N && node.kind != ExecNodeKind::ORDER_BY) ||
        node.orders.empty() || node.orders.size() > TENZZA_SORT_MAX_KEYS) return false;
    std::vector<const Expression *> order_ptrs; order_ptrs.reserve(node.orders.size());
    for (size_t k = 0u; k < node.orders.size(); ++k) { if (!node.orders[k].expression) return false; order_ptrs.push_back(node.orders[k].expression.get()); }
    window_sort_setop_detail::ScopedWssActivePlanGuard pg(state, &plan);
    return ExecuteFusedExprSortCore(state, node, input, order_ptrs, nullptr, out_table);
}

} // namespace tenzza
} // namespace duckdb
