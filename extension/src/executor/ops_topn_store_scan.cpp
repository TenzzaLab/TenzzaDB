// SPDX-License-Identifier: Apache-2.0
// Fused bounded Top-N directly over GpuColumnStore scan with RG ZoneMap pruning.
// Strict -std=c++11.

#include "executor/ops_internal.hpp"
#include "planner/fragment_tpch_ops.hpp"
#include "planner/column_type.hpp"
#include "planner/expr_cast_policy.hpp"
#include "abi/ops_dispatch.hpp"
#include "storage/gpu_column_store_loader_internal.hpp"
#include "abi/column_bridge.hpp"
#include "executor/composite_keys.hpp"
#include "executor/expr_eval.hpp"
#include "executor/fragment_executor.hpp"
#include "executor/case_enum_key.hpp"
#include "executor/chunked_varchar_ops.hpp"
#include "executor/ops_agg_ext.hpp"
#include "executor/ops_join_sip.hpp"
#include "executor/ops_scan_limit.hpp"
#include "executor/ops_window_ext.hpp"
#include "executor/ops_pruner_helpers.hpp"
#include "abi/primitives_loader.hpp"
#include "storage/tzdb_cpu_plan.hpp"
#include "storage/tzdb_store.hpp"
#include "storage/tzdb_table_function.hpp"
#include "storage/duckdb_storage_stats.hpp"
#include "storage/row_group_pruner.hpp"
#include "tenzza_storage_api.h"
#include "tenzza_types.h"

#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/function/table/table_scan.hpp"

#include "duckdb/common/allocator.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/common/operator/add.hpp"
#include "duckdb/common/operator/multiply.hpp"
#include "duckdb/common/operator/subtract.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/decimal.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/optional_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif


namespace duckdb {
namespace tenzza {

using namespace ops_detail;

#ifdef TENZZA_PACKED_VARCHAR_130

namespace {

static const size_t kMaxInlinedOrderExprNodes = 256u;

// Marks slots of `layer_bindings` that are unconditionally evaluated when `expr` is evaluated
// (i.e. stops recursion before short-circuiting CASE / AND / OR / COALESCE / NULLIF).
void MarkUnconditionallyEvaluatedRefs(
    const Expression &expr,
    const std::unordered_map<uint64_t, size_t> &layer_bind_to_slot,
    std::vector<uint8_t> &strictly_used_out) {
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth == 0) {
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                layer_bind_to_slot.find(PackBindingKey(cr.binding));
            if (it != layer_bind_to_slot.end() && it->second < strictly_used_out.size()) {
                strictly_used_out[it->second] = 1u;
            }
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr.Cast<BoundReferenceExpression>().index;
        if (idx < strictly_used_out.size()) {
            strictly_used_out[static_cast<size_t>(idx)] = 1u;
        }
        return;
    }
    if (cls == ExpressionClass::BOUND_CASE || cls == ExpressionClass::BOUND_CONJUNCTION) {
        return;
    }
    if (cls == ExpressionClass::BOUND_OPERATOR) {
        const ExpressionType et = expr.Cast<BoundOperatorExpression>().GetExpressionType();
        if (et == ExpressionType::OPERATOR_COALESCE) {
            return;
        }
    }
    if (cls == ExpressionClass::BOUND_FUNCTION) {
        const std::string lname =
            StringUtil::Lower(expr.Cast<BoundFunctionExpression>().function.name);
        if (lname == "nullif") {
            return;
        }
    }
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        MarkUnconditionallyEvaluatedRefs(child, layer_bind_to_slot, strictly_used_out);
    });
}

bool InlineSingleMidProjLayer(unique_ptr<Expression> &expr_ptr,
                              const ExecNode &proj_node,
                              const std::unordered_map<uint64_t, size_t> &proj_bind_to_slot,
                              size_t &node_budget) {
    if (!expr_ptr || node_budget == 0u) {
        return false;
    }
    --node_budget;
    const ExpressionClass cls = expr_ptr->GetExpressionClass();
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr_ptr->Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        std::unordered_map<uint64_t, size_t>::const_iterator it =
            proj_bind_to_slot.find(PackBindingKey(cr.binding));
        if (it == proj_bind_to_slot.end() || it->second >= proj_node.expressions.size() ||
            !proj_node.expressions[it->second]) {
            return false;
        }
        expr_ptr = proj_node.expressions[it->second]->Copy();
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= proj_node.expressions.size() || !proj_node.expressions[idx]) {
            return false;
        }
        expr_ptr = proj_node.expressions[idx]->Copy();
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !InlineSingleMidProjLayer(child, proj_node, proj_bind_to_slot, node_budget)) {
            ok = false;
        }
    });
    return ok;
}

bool NormalizeBaseBoundRefsToColRefs(unique_ptr<Expression> &expr_ptr,
                                     const std::vector<StoreColSpec> &base_specs,
                                     const vector<ColumnBinding> &base_bindings) {
    if (!expr_ptr) {
        return false;
    }
    if (expr_ptr->GetExpressionClass() == ExpressionClass::BOUND_REF) {
        const idx_t idx = expr_ptr->Cast<BoundReferenceExpression>().index;
        if (idx >= base_specs.size() || idx >= base_bindings.size()) {
            return false;
        }
        expr_ptr = make_uniq<BoundColumnRefExpression>(
            base_specs[static_cast<size_t>(idx)].logical_type,
            base_bindings[static_cast<size_t>(idx)]);
        return true;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(*expr_ptr, [&](unique_ptr<Expression> &child) {
        if (ok && !NormalizeBaseBoundRefsToColRefs(child, base_specs, base_bindings)) {
            ok = false;
        }
    });
    return ok;
}

// Lowers inline E3 sort-key programs (mixing bare store-ref keys and computed expression keys)
// and dispatches `tenzza_sort_multi_key_expr_filtered` with optional Mode F0 filter bitmask so
// filtered-out rows are never evaluated or sorted. Returns false cleanly on unsupported ops/types
// or checked arithmetic overflow so caller falls back to checked evaluation without data loss.
bool TryDispatchInlineExprStoreTopN(ExecRuntimeState &state, const ExecNode &topn_node,
                                    const vector<unique_ptr<Expression>> &inlined_orders,
                                    DeviceTable &ord_in_table,
                                    const uint64_t *d_filter_bits_or_null, uint64_t limit_k,
                                    uint64_t offset_m, uint64_t eff_rows,
                                    DeviceBuffer &d_out_rids_out, uint64_t &out_count_out) {
    if (!GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered()) {
        return false;
    }
    if (!state.forced_variant.empty() && state.forced_variant != "sort.v2_topn_gpu") {
        return false;
    }
    const size_t nkeys = topn_node.orders.size();
    if (nkeys == 0u || nkeys != inlined_orders.size() || nkeys > TENZZA_SORT_MAX_KEYS ||
        ord_in_table.row_count == 0ULL || offset_m >= eff_rows || limit_k == 0ULL) {
        return false;
    }
    if (ord_in_table.columns.size() > 255u) {
        return false;
    }

    std::vector<TenzzaSortKeySpec> key_specs(nkeys);
    std::vector<LoweredExprProgram> lowered_progs(nkeys);
    std::vector<uint8_t> is_expr_key(nkeys, 0u);
    std::vector<uint8_t> col_used_by_expr(ord_in_table.columns.size(), 0u);
    bool any_expr_key = false;

    for (size_t k = 0u; k < nkeys; ++k) {
        if (!inlined_orders[k] || ExprContainsErrorFunction(*inlined_orders[k])) {
            return false;
        }
        const Expression &oe = *inlined_orders[k];
        CheckNonBinaryCollationOrThrow(oe);

        std::memset(&key_specs[k], 0, sizeof(TenzzaSortKeySpec));
        uint32_t fl = (topn_node.orders[k].type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC
                                                                          : TENZZA_ORDER_ASC;
        if (topn_node.orders[k].null_order == OrderByNullType::NULLS_LAST ||
            topn_node.orders[k].null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TENZZA_ORDER_NULLS_LAST;
        } else {
            fl |= TENZZA_ORDER_NULLS_FIRST;
        }
        key_specs[k].order_flags = fl;

        idx_t direct_slot = 0;
        bool is_bare_direct = false;
        if (oe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = oe.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0 && ord_in_table.FindColumnByBinding(cr.binding, direct_slot) &&
                direct_slot < ord_in_table.columns.size() &&
                ord_in_table.columns[direct_slot].logical_type == oe.return_type) {
                is_bare_direct = true;
            }
        }
        if (is_bare_direct) {
            key_specs[k].col_idx = static_cast<uint32_t>(direct_slot);
            is_expr_key[k] = 0u;
        } else {
            ExprLoweringOptions lopts;
            lopts.site = ExprLoweringSite::PROJECTION;
            LoweredExprProgram lowered = ExprProgramLowerer::LowerExpression(oe, lopts);
            if (!lowered.ok || lowered.uses_int128 || lowered.produces_varchar ||
                !lowered.string_ops.empty() || lowered.program.collation_is_non_binary != 0u) {
                return false;
            }
            const uint8_t out_dt = lowered.program.output_dtype;
            if (out_dt == TENZZA_DTYPE_I128 || out_dt == TENZZA_DTYPE_VARCHAR ||
                lowered.program.num_instructions == 0u ||
                lowered.program.num_instructions > TENZZA_EXPR_MAX_INSTRUCTIONS) {
                return false;
            }
            std::vector<uint8_t> slot_remap(lowered.inputs.size(), 0u);
            for (size_t i = 0u; i < lowered.inputs.size(); ++i) {
                const ExprInputColumn &inp = lowered.inputs[i];
                idx_t col_slot = 0;
                if (inp.is_bound_ref) {
                    if (inp.ref_index >= ord_in_table.columns.size()) {
                        return false;
                    }
                    col_slot = inp.ref_index;
                } else if (!ord_in_table.FindColumnByBinding(inp.binding, col_slot)) {
                    return false;
                }
                const DeviceColumn &icol = ord_in_table.columns[col_slot];
                if (icol.dtype == TENZZA_DTYPE_I128 || icol.dtype == TENZZA_DTYPE_VARCHAR ||
                    icol.IsNativeNested()) {
                    return false;
                }
                slot_remap[i] = static_cast<uint8_t>(col_slot);
                col_used_by_expr[col_slot] = 1u;
            }
            for (uint16_t pc = 0u; pc < lowered.program.num_instructions; ++pc) {
                TenzzaExprInstr &ins = lowered.program.instructions[pc];
                if (ins.opcode == TENZZA_EOP_STRING_PRED_REF) {
                    return false;
                }
                if (ins.opcode == TENZZA_EOP_COLUMN) {
                    if (ins.src0_reg >= slot_remap.size()) {
                        return false;
                    }
                    ins.src0_reg = slot_remap[ins.src0_reg];
                }
            }
            lowered.program.num_inputs = static_cast<uint8_t>(ord_in_table.columns.size());
            lowered_progs[k] = std::move(lowered);
            is_expr_key[k] = 1u;
            any_expr_key = true;
            key_specs[k].col_idx = 0u;
        }
    }

    if (ord_in_table.columns.empty() && !any_expr_key) {
        return false;
    }

    for (size_t c = 0u; c < ord_in_table.columns.size(); ++c) {
        DeviceColumn &col = ord_in_table.columns[c];
        if (col.IsNativeNested()) {
            return false;
        }
        if (col_used_by_expr[c] != 0u) {
            if (col.IsTransientDict() || col.IsIndexedStoreRef()) {
                EnsureFlatOnGpu(col, state.device_id);
            }
        } else {
            if (col.IsTransientDict() && !col.dict_is_canonical) {
                col = CanonicalizeTransientDictOnGpu(col, state.device_id);
            } else if (col.IsIndexedStoreRef() && !col.CanUseIndexedFlexStr()) {
                EnsureFlatOnGpu(col, state.device_id);
            }
        }
    }

    std::vector<TenzzaColumnView> ord_views;
    ord_views.reserve(ord_in_table.columns.size());
    for (size_t c = 0u; c < ord_in_table.columns.size(); ++c) {
        ord_views.push_back(ord_in_table.columns[c].MakeViewAllowIndexed());
    }
    TenzzaTableDesc ord_desc;
    std::memset(&ord_desc, 0, sizeof(ord_desc));
    ord_desc.num_cols = static_cast<uint32_t>(ord_views.size());
    ord_desc.row_count = ord_in_table.row_count;
    ord_desc.cols = ord_views.empty() ? nullptr : &ord_views[0];

    std::vector<const TenzzaExprProgramDesc *> prog_ptrs(nkeys, nullptr);
    for (size_t k = 0u; k < nkeys; ++k) {
        if (is_expr_key[k] != 0u) {
            prog_ptrs[k] = &lowered_progs[k].program;
        }
    }

    const uint64_t out_cap = std::min<uint64_t>(limit_k, eff_rows - offset_m);
    TenzzaSortPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(nkeys);
    plan.stable_tiebreak = 1u;
    plan.has_limit = 1u;
    plan.limit_k = out_cap;
    plan.offset_m = offset_m;
    plan.keys = &key_specs[0];

    d_out_rids_out.Allocate(std::max<uint64_t>(1ULL, out_cap) * sizeof(uint32_t), state.device_id);
    out_count_out = 0ULL;
    const int32_t rc = TryDispatchSortMultiKeyExprFiltered(
        ord_desc, plan, any_expr_key ? &prog_ptrs[0] : nullptr, d_filter_bits_or_null,
        d_out_rids_out.As<uint32_t>(), &out_count_out, state.device_id);
    if (rc == TENZZA_SORT_ERR_UNSUPPORTED) {
        return false;
    }
    ThrowOnSortStatus(rc);
    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
    state.RecordKernelLaunch(1ULL);
    return true;
}

} // namespace

namespace ops_detail {

// Fused Late-Materialization Top-N over `[PROJECTION] -> [FILTER] -> SEQ_SCAN`:
//   1. Evaluates filter columns directly on compressed store-refs.
//   2. When `tenzza_sort_multi_key_filtered` is available, passes the 1-bit/row filter bitmask
//      straight into SortV2 over zero-copy store-ref sort keys (no intermediate compaction!).
//   3. Decodes/fetches wide payload columns ONLY for the `<= limit_k` winning rows!
bool TryExecuteTopNOverStoreScan(ExecRuntimeState &state, const ExecNode &topn_node,
                                 DeviceTable &out_table) {
    if (state.disable_specializations || topn_node.kind != ExecNodeKind::TOP_N ||
        !topn_node.has_limit || topn_node.limit_val < 0LL || topn_node.orders.empty() ||
        topn_node.orders.size() > TENZZA_SORT_MAX_KEYS || topn_node.children.size() != 1u ||
        !topn_node.children[0]) {
        return false;
    }
    if (state.forced_variant == "sort.v2_multi_key_gpu") {
        return false;
    }

    std::vector<const ExecNode *> mid_projs;
    const ExecNode *mid_filter = nullptr;
    const ExecNode *cur_child = topn_node.children[0].get();
    while (cur_child && cur_child->kind == ExecNodeKind::PROJECTION && mid_projs.size() < 4u) {
        if (cur_child->children.size() != 1u || !cur_child->children[0] ||
            cur_child->expressions.size() != cur_child->output_bindings.size()) {
            return false;
        }
        mid_projs.push_back(cur_child);
        cur_child = cur_child->children[0].get();
    }
    if (cur_child && cur_child->kind == ExecNodeKind::FILTER) {
        if (cur_child->children.size() != 1u || !cur_child->children[0]) {
            return false;
        }
        mid_filter = cur_child;
        cur_child = cur_child->children[0].get();
    }
    const ExecNode *scan_node = cur_child;
    if (!scan_node || scan_node->kind != ExecNodeKind::SEQ_SCAN) {
        return false;
    }

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }

    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }

    // Build base schema below optional PROJECTION stack (allowing non-throwing computed payload
    // expressions to be evaluated late ONLY on the `<= limit_k` winning base rows!).
    std::vector<StoreColSpec> base_specs;
    const vector<ColumnBinding> *cur_bindings_ptr =
        mid_filter ? &mid_filter->output_bindings : &scan_node->output_bindings;
    if (mid_filter && !mid_filter->projection_map.empty()) {
        base_specs.reserve(mid_filter->projection_map.size());
        for (size_t i = 0; i < mid_filter->projection_map.size(); ++i) {
            const idx_t idx = mid_filter->projection_map[i];
            if (idx >= scan_out_specs.size()) {
                return false;
            }
            base_specs.push_back(scan_out_specs[idx]);
        }
    } else {
        base_specs = scan_out_specs;
    }
    if (base_specs.size() != cur_bindings_ptr->size()) {
        return false;
    }
    const vector<ColumnBinding> base_bindings = *cur_bindings_ptr;

    // Build per-layer binding maps for `mid_projs[0..P-1]` (top-down from `topn_node` to base)
    // and track which `mid_projs` slots are unconditionally evaluated by `topn_node.orders` so
    // checked arithmetic ORDER BY expressions (e.g. `a * b + c`) can be inlined cleanly without
    // suppressing SQL overflow exceptions on non-winning payload-only slots.
    std::vector<std::unordered_map<uint64_t, size_t>> mid_proj_bmaps(mid_projs.size());
    std::vector<std::vector<uint8_t>> mid_proj_strict_ord(mid_projs.size());
    for (size_t p = 0u; p < mid_projs.size(); ++p) {
        const ExecNode *mp = mid_projs[p];
        mid_proj_bmaps[p].reserve(mp->output_bindings.size());
        for (size_t i = 0u; i < mp->output_bindings.size(); ++i) {
            mid_proj_bmaps[p][PackBindingKey(mp->output_bindings[i])] = i;
        }
        mid_proj_strict_ord[p].assign(mp->expressions.size(), 0u);
    }
    if (!mid_projs.empty()) {
        for (size_t k = 0u; k < topn_node.orders.size(); ++k) {
            if (!topn_node.orders[k].expression) {
                return false;
            }
            MarkUnconditionallyEvaluatedRefs(*topn_node.orders[k].expression, mid_proj_bmaps[0],
                                             mid_proj_strict_ord[0]);
        }
        for (size_t p = 0u; p + 1u < mid_projs.size(); ++p) {
            const ExecNode *mp = mid_projs[p];
            for (size_t i = 0u; i < mp->expressions.size(); ++i) {
                if (mid_proj_strict_ord[p][i] != 0u && mp->expressions[i]) {
                    MarkUnconditionallyEvaluatedRefs(*mp->expressions[i], mid_proj_bmaps[p + 1u],
                                                     mid_proj_strict_ord[p + 1u]);
                }
            }
        }
    }

    std::vector<int> cur_base_slot(base_specs.size(), -1);
    for (size_t i = 0u; i < base_specs.size(); ++i) {
        cur_base_slot[i] = static_cast<int>(i);
    }
    bool has_late_mid_projs = false;
    bool has_throwing_order_proj = false;
    for (size_t p = mid_projs.size(); p > 0u; --p) {
        const size_t pidx = p - 1u;
        const ExecNode *mp = mid_projs[pidx];
        std::unordered_map<uint64_t, size_t> prev_bind_to_slot;
        prev_bind_to_slot.reserve(cur_bindings_ptr->size());
        for (size_t i = 0u; i < cur_bindings_ptr->size(); ++i) {
            prev_bind_to_slot[PackBindingKey((*cur_bindings_ptr)[i])] = i;
        }
        std::vector<int> next_base_slot(mp->expressions.size(), -1);
        for (size_t i = 0u; i < mp->expressions.size(); ++i) {
            if (!mp->expressions[i]) {
                return false;
            }
            const Expression &pe = *mp->expressions[i];
            CheckNonBinaryCollationOrThrow(pe);
            bool is_pass = false;
            size_t slot = 0u;
            if (pe.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = pe.Cast<BoundColumnRefExpression>();
                if (cr.depth == 0) {
                    std::unordered_map<uint64_t, size_t>::const_iterator bit =
                        prev_bind_to_slot.find(PackBindingKey(cr.binding));
                    if (bit != prev_bind_to_slot.end()) {
                        slot = bit->second;
                        is_pass = true;
                    }
                }
            } else if (pe.GetExpressionClass() == ExpressionClass::BOUND_REF) {
                const idx_t idx = pe.Cast<BoundReferenceExpression>().index;
                if (idx < cur_base_slot.size()) {
                    slot = static_cast<size_t>(idx);
                    is_pass = true;
                }
            }
            if (is_pass && cur_base_slot[slot] >= 0 &&
                base_specs[static_cast<size_t>(cur_base_slot[slot])].logical_type ==
                    pe.return_type) {
                next_base_slot[i] = cur_base_slot[slot];
            } else {
                if (!pruner_helpers::IsNonThrowingPayloadExpr(pe)) {
                    if (mid_proj_strict_ord[pidx][i] == 0u || pe.IsVolatile() ||
                        pe.HasSubquery() || ExprContainsErrorFunction(pe)) {
                        return false;
                    }
                    has_throwing_order_proj = true;
                }
                next_base_slot[i] = -1;
                has_late_mid_projs = true;
            }
        }
        cur_base_slot = std::move(next_base_slot);
        cur_bindings_ptr = &mp->output_bindings;
        if (cur_base_slot.size() != cur_bindings_ptr->size()) {
            return false;
        }
    }

    // Inline `mid_projs` (`0..4` layers) directly into each ORDER BY expression so computed
    // projection sort keys resolve straight to base scan columns (Scan -> Filter -> Expr -> TopN).
    std::unordered_map<uint64_t, size_t> base_bind_to_slot;
    base_bind_to_slot.reserve(base_bindings.size());
    for (size_t i = 0u; i < base_bindings.size(); ++i) {
        base_bind_to_slot[PackBindingKey(base_bindings[i])] = i;
    }

    vector<unique_ptr<Expression>> inlined_orders;
    inlined_orders.reserve(topn_node.orders.size());
    std::unordered_set<uint64_t> ord_binds;
    std::unordered_set<idx_t> ord_refs;
    bool bad_ref = false;
    bool orders_have_error_fn = false;
    bool has_any_expr_order = false;
    for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
        if (!topn_node.orders[i].expression) {
            return false;
        }
        unique_ptr<Expression> ord_expr = topn_node.orders[i].expression->Copy();
        size_t node_budget = kMaxInlinedOrderExprNodes;
        for (size_t p = 0u; p < mid_projs.size(); ++p) {
            if (!InlineSingleMidProjLayer(ord_expr, *mid_projs[p], mid_proj_bmaps[p],
                                          node_budget)) {
                return false;
            }
        }
        if (!NormalizeBaseBoundRefsToColRefs(ord_expr, base_specs, base_bindings) ||
            ord_expr->IsVolatile() || ord_expr->HasSubquery()) {
            return false;
        }
        if (!CollectExprRefsRecursive(*ord_expr, ord_binds, ord_refs, bad_ref) || bad_ref ||
            !ord_refs.empty()) {
            return false;
        }
        CheckNonBinaryCollationOrThrow(*ord_expr);
        if (ExprContainsErrorFunction(*ord_expr)) {
            orders_have_error_fn = true;
        }
        const ExpressionClass ocls = ord_expr->GetExpressionClass();
        if (ocls != ExpressionClass::BOUND_COLUMN_REF) {
            has_any_expr_order = true;
        } else {
            const BoundColumnRefExpression &cr = ord_expr->Cast<BoundColumnRefExpression>();
            std::unordered_map<uint64_t, size_t>::const_iterator bit =
                base_bind_to_slot.find(PackBindingKey(cr.binding));
            if (bit == base_bind_to_slot.end() ||
                base_specs[bit->second].logical_type != ord_expr->return_type) {
                has_any_expr_order = true;
            }
        }
        inlined_orders.push_back(std::move(ord_expr));
    }

    // Collect ONLY the unique base scan columns referenced by inlined ORDER BY expressions.
    std::vector<StoreColSpec> ord_col_specs;
    vector<ColumnBinding> ord_col_bindings;
    ord_col_specs.reserve(ord_binds.size());
    ord_col_bindings.reserve(ord_binds.size());
    bool any_ord_rowid = false;
    for (std::unordered_set<uint64_t>::const_iterator it = ord_binds.begin(); it != ord_binds.end();
         ++it) {
        std::unordered_map<uint64_t, size_t>::const_iterator bit = base_bind_to_slot.find(*it);
        if (bit == base_bind_to_slot.end()) {
            return false;
        }
        const StoreColSpec &bsp = base_specs[bit->second];
        if (bsp.is_row_id) {
            any_ord_rowid = true;
        }
        ord_col_specs.push_back(bsp);
        ord_col_bindings.push_back(base_bindings[bit->second]);
    }

    // Determine direct passthrough final output specs (used when !has_late_mid_projs).
    std::vector<StoreColSpec> final_specs;
    if (!has_late_mid_projs) {
        if (topn_node.projection_map.empty()) {
            final_specs.reserve(cur_base_slot.size());
            for (size_t i = 0u; i < cur_base_slot.size(); ++i) {
                final_specs.push_back(base_specs[static_cast<size_t>(cur_base_slot[i])]);
            }
        } else {
            final_specs.reserve(topn_node.projection_map.size());
            for (size_t i = 0; i < topn_node.projection_map.size(); ++i) {
                const idx_t src_c = topn_node.projection_map[i];
                if (src_c >= cur_base_slot.size() || cur_base_slot[src_c] < 0) {
                    return false;
                }
                final_specs.push_back(base_specs[static_cast<size_t>(cur_base_slot[src_c])]);
            }
        }
    } else if (!topn_node.projection_map.empty()) {
        for (size_t i = 0; i < topn_node.projection_map.size(); ++i) {
            if (topn_node.projection_map[i] >= cur_base_slot.size()) {
                return false;
            }
        }
    }

    const uint64_t offset_m =
        (topn_node.has_offset && topn_node.offset_val > 0LL)
            ? static_cast<uint64_t>(topn_node.offset_val)
            : 0ULL;
    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    if (offset_m >= src.total_rows || limit_k == 0ULL) {
        if (has_throwing_order_proj && src.total_rows > 0ULL) {
            return false;
        }
        if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") {
            state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        }
        out_table =
            MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                     state.device_id);
        return true;
    }

    const SortV2FilteredApi &filtered_sort_api = GetSortV2FilteredApi();
    const bool has_any_filter =
        (scan_node->table_filters && !scan_node->table_filters->filters.empty()) ||
        !scan_node->expressions.empty() ||
        (mid_filter != nullptr && !mid_filter->expressions.empty());

    std::unordered_map<uint32_t, DeviceColumn> resident_refs;

    // Unified late materialization of `<= limit_k` winning base row IDs (supports both direct
    // passthrough payload fetch and late evaluation of non-throwing computed `mid_projs`).
    auto materialize_winning_rows = [&](const int32_t *rid_ptr, const DeviceBuffer *rid_buf,
                                        uint64_t out_count, const char *host_tag,
                                        DeviceTable &dst_out) -> bool {
        if (out_count == 0ULL) {
            dst_out = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                               state.device_id);
            return true;
        }
        if (!has_late_mid_projs) {
            if (TryMaterializeTinyTzdbRowsToHostTable(state, src, final_specs,
                                                      topn_node.output_types,
                                                      topn_node.output_bindings, rid_ptr, out_count,
                                                      host_tag, dst_out)) {
                return true;
            }
            std::vector<DeviceColumn> final_cols;
            if (!MaterializeSelectedStoreColsOnGpu(state, src, final_specs, rid_ptr, out_count,
                                                   resident_refs, final_cols, rid_buf)) {
                return false;
            }
            dst_out = DeviceTable();
            dst_out.row_count = out_count;
            dst_out.device_id = state.device_id;
            dst_out.bindings = topn_node.output_bindings;
            dst_out.columns = std::move(final_cols);
            return true;
        }
        std::vector<DeviceColumn> base_cols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, base_specs, rid_ptr, out_count,
                                               resident_refs, base_cols, rid_buf)) {
            return false;
        }
        DeviceTable stage;
        stage.row_count = out_count;
        stage.device_id = state.device_id;
        stage.bindings = base_bindings;
        stage.columns = std::move(base_cols);
        for (size_t p = mid_projs.size(); p > 0u; --p) {
            stage = ExecuteProjectionNodeWithInput(state, *mid_projs[p - 1u], std::move(stage));
        }
        if (!topn_node.projection_map.empty()) {
            DeviceTable mapped;
            mapped.row_count = stage.row_count;
            mapped.device_id = state.device_id;
            mapped.bindings = topn_node.output_bindings;
            mapped.columns.reserve(topn_node.projection_map.size());
            for (size_t i = 0u; i < topn_node.projection_map.size(); ++i) {
                mapped.columns.push_back(
                    ShareColumn(stage.columns[topn_node.projection_map[i]]));
            }
            dst_out = std::move(mapped);
            return true;
        }
        stage.bindings = topn_node.output_bindings;
        dst_out = std::move(stage);
        return true;
    };

    // F9: RG Zone-Map Top-K Pruning (best-first RowGroup ordering + metadata horizon pruning +
    // tie-safe progressive early termination on monotonic primary sort key `key0`).
    const uint64_t target_window =
        (limit_k <= 65536ULL && offset_m <= 65536ULL - limit_k) ? (offset_m + limit_k) : 0ULL;
    if (target_window >= 1ULL && target_window <= 65536ULL && !orders_have_error_fn &&
        !has_throwing_order_proj && !any_ord_rowid &&
        (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") &&
        src.total_rows <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) &&
        inlined_orders[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &ord0_cr =
            inlined_orders[0]->Cast<BoundColumnRefExpression>();
        std::unordered_map<uint64_t, size_t>::const_iterator o0_it =
            (ord0_cr.depth == 0) ? base_bind_to_slot.find(PackBindingKey(ord0_cr.binding))
                                 : base_bind_to_slot.end();
        if (o0_it != base_bind_to_slot.end() &&
            base_specs[o0_it->second].logical_type == inlined_orders[0]->return_type) {
            const StoreColSpec &ord0_spec = base_specs[o0_it->second];
            const PhysicalType o0_phys = ord0_spec.logical_type.InternalType();
            const bool o0_zm_type_ok =
                !ord0_spec.is_row_id && !ord0_spec.is_varchar &&
                (o0_phys == PhysicalType::BOOL || o0_phys == PhysicalType::INT8 ||
                 o0_phys == PhysicalType::INT16 || o0_phys == PhysicalType::INT32 ||
                 o0_phys == PhysicalType::INT64 || o0_phys == PhysicalType::UINT8 ||
                 o0_phys == PhysicalType::UINT16 || o0_phys == PhysicalType::UINT32 ||
                 o0_phys == PhysicalType::UINT64);
            if (o0_zm_type_ok && ((src.tz && src.tz->rg_count() >= 2u) || (!has_any_filter && src.dt))) {
                const bool ord0_desc = (topn_node.orders[0].type == OrderType::DESCENDING);
                const bool ord0_nulls_first =
                    (topn_node.orders[0].null_order == OrderByNullType::NULLS_FIRST);
                std::vector<RowGroupInfo> rgs;
                size_t pre_pruned = 0u;
                bool rgs_ready = false;
                bool filter_eval_needed = false;
                std::vector<StoreColSpec> rg_fspecs;
                vector<ColumnBinding> rg_fbindings;
                vector<unique_ptr<Expression>> rg_fpreds;
                std::vector<uint8_t> rg_fslot_used;

                if (!has_any_filter) {
                    if (src.tz) {
                        rgs.reserve(src.tz->rg_count());
                        for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
                            const uint32_t rc = src.tz->row_count(rg);
                            if (rc == 0u) continue;
                            RowGroupInfo info;
                            info.rg_idx = rg;
                            info.row_start = src.tz->row_start(rg);
                            info.row_count = rc;
                            rgs.push_back(info);
                        }
                        rgs_ready =
                            (rgs.size() >= 2u) &&
                            RowGroupPruner::OrderRowGroupsForTopKTzdb(
                                *src.tz, ord0_spec.cidx, ord0_spec.logical_type, ord0_desc,
                                ord0_nulls_first, rgs);
                    } else if (src.dt != nullptr) {
                        RowGroupCollectionView rg_view;
                        std::vector<StorageIndex> empty_cols;
                        vector<StorageIndex> empty_sids;
                        vector<LogicalType> empty_stypes;
                        RowGroupPruneResult all_pr;
                        if (rg_view.Init(state.exec_ctx.client, *src.dt, empty_cols) &&
                            RowGroupPruner::PruneRowGroupsFromTableFiltersView(
                                rg_view, nullptr, empty_sids, empty_stypes, all_pr) &&
                            all_pr.surviving.size() >= 2u &&
                            RowGroupPruner::OrderRowGroupsForTopKView(
                                rg_view, ord0_spec.cidx, ord0_spec.logical_type, ord0_desc,
                                ord0_nulls_first, all_pr.surviving)) {
                            rgs = std::move(all_pr.surviving);
                            rgs_ready = true;
                        }
                    }
                    if (rgs_ready) {
                        pre_pruned = pruner_helpers::PruneUnfilteredTopKRowGroupsByZoneMap(
                            src.tz.get(), ord0_spec.cidx, target_window, ord0_desc,
                            ord0_nulls_first, rgs);
                    }
                } else if (src.tz &&
                           CollectStoreScanFilterSpecsAndPreds(
                               src, *scan_node, mid_filter, scan_out_specs, rg_fspecs,
                               rg_fbindings, rg_fpreds, rg_fslot_used)) {
                    for (size_t i = 0u; i < rg_fpreds.size(); ++i) {
                        if (rg_fpreds[i]) {
                            CheckNonBinaryCollationOrThrow(*rg_fpreds[i]);
                        }
                    }
                    if (rg_fpreds.empty()) {
                        rgs.reserve(src.tz->rg_count());
                        for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
                            const uint32_t rc = src.tz->row_count(rg);
                            if (rc == 0u) continue;
                            RowGroupInfo info;
                            info.rg_idx = rg;
                            info.row_start = src.tz->row_start(rg);
                            info.row_count = rc;
                            rgs.push_back(info);
                        }
                        if (rgs.size() >= 2u &&
                            RowGroupPruner::OrderRowGroupsForTopKTzdb(
                                *src.tz, ord0_spec.cidx, ord0_spec.logical_type, ord0_desc,
                                ord0_nulls_first, rgs)) {
                            pre_pruned = pruner_helpers::PruneUnfilteredTopKRowGroupsByZoneMap(
                                src.tz.get(), ord0_spec.cidx, target_window, ord0_desc,
                                ord0_nulls_first, rgs);
                            rgs_ready = true;
                        }
                    } else {
                        RowGroupPruneResult zm_pr;
                        if (TryPruneTzdbRowGroupsFromGpuPreds(*src.tz, rg_fspecs, rg_fbindings,
                                                              rg_fpreds, zm_pr)) {
                            if (zm_pr.surviving.empty()) {
                                if (zm_pr.pruned_rgs > 0u) {
                                    AddStorageRgPruned(static_cast<int64_t>(zm_pr.pruned_rgs));
                                }
                                SetStorageBackend("tzdb");
                                SetStorageIoTransport(
                                    IoTransportKindToName(src.tz->transport_kind()));
                                state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                                out_table = MakeEmptyTableFromSchema(
                                    topn_node.output_types, topn_node.output_bindings,
                                    state.device_id);
                                return true;
                            }
                            rgs = std::move(zm_pr.surviving);
                            pre_pruned = zm_pr.pruned_rgs;
                        } else {
                            rgs.reserve(src.tz->rg_count());
                            for (uint32_t rg = 0u; rg < src.tz->rg_count(); ++rg) {
                                const uint32_t rc = src.tz->row_count(rg);
                                if (rc == 0u) continue;
                                RowGroupInfo info;
                                info.rg_idx = rg;
                                info.row_start = src.tz->row_start(rg);
                                info.row_count = rc;
                                rgs.push_back(info);
                            }
                        }
                        rgs_ready =
                            (rgs.size() >= 2u) &&
                            RowGroupPruner::OrderRowGroupsForTopKTzdb(
                                *src.tz, ord0_spec.cidx, ord0_spec.logical_type, ord0_desc,
                                ord0_nulls_first, rgs);
                        filter_eval_needed = true;
                    }
                }

                bool zm_separated = false;
                if (rgs_ready && rgs.size() >= 2u && rgs[0].has_order_minmax &&
                    rgs.back().has_order_minmax) {
                    // Require genuine ZoneMap separation between early and tail RGs so
                    // progressive early-termination actually skips substantial work.
                    const size_t early_i = std::min<size_t>(rgs.size() / 8u, 7u);
                    const size_t tail_i = (rgs.size() * 3u) / 4u;
                    if (rgs[early_i].has_order_minmax && rgs[tail_i].has_order_minmax) {
                        zm_separated =
                            ord0_desc ? (rgs[tail_i].order_max < rgs[early_i].order_min)
                                      : (rgs[tail_i].order_min > rgs[early_i].order_max);
                    }
                }
                bool ord_cols_all_warm = !ord_col_specs.empty();
                for (size_t oi = 0u; ord_cols_all_warm && oi < ord_col_specs.size(); ++oi) {
                    const StoreColSpec &osp = ord_col_specs[oi];
                    const TenzzaColKey ock{
                        src.table_hash, src.total_rows, osp.cidx, 0u};
                    TenzzaColumnStorageKind osk = TENZZA_STORAGE_FLAT;
                    if (!src.store ||
                        !MapStoreLayoutToStorageKind(src.store->has_col(ock), osp.is_varchar,
                                                     osk)) {
                        ord_cols_all_warm = false;
                    }
                }
                const size_t total_rgs = rgs.size() + pre_pruned;
                const bool warm_skip_prog =
                    ord_cols_all_warm && (pre_pruned * 2u < total_rgs);
                const bool zm_informative =
                    rgs_ready && !rgs.empty() && !warm_skip_prog &&
                    (zm_separated || pre_pruned > rgs.size() / 4u);

                if (zm_informative) {
                    const PrimitivesApiTable &papi = GetPrimitivesApi();
                    auto run_topk_on_rids = [&](const DeviceBuffer &cand_rids, uint64_t cand_cnt,
                                                DeviceBuffer &win_rids_out, uint64_t &win_cnt_out,
                                                bool &have_kth_out, bool &kth_null_out,
                                                int64_t &kth_val_out) -> bool {
                        have_kth_out = false;
                        kth_null_out = false;
                        kth_val_out = 0LL;
                        if (cand_cnt == 0ULL) {
                            win_rids_out.Reset();
                            win_cnt_out = 0ULL;
                            return true;
                        }
                        std::vector<DeviceColumn> ocols;
                        if (!MaterializeSelectedStoreColsOnGpu(
                                state, src, ord_col_specs, cand_rids.As<int32_t>(), cand_cnt,
                                resident_refs, ocols, &cand_rids)) {
                            return false;
                        }
                        DeviceTable oin;
                        oin.row_count = cand_cnt;
                        oin.device_id = state.device_id;
                        oin.bindings = ord_col_bindings;
                        oin.columns = std::move(ocols);

                        DeviceTable ktbl;
                        ktbl.row_count = cand_cnt;
                        ktbl.device_id = state.device_id;
                        std::vector<TenzzaSortKeySpec> kspecs;
                        kspecs.reserve(topn_node.orders.size());
                        for (size_t i = 0u; i < topn_node.orders.size(); ++i) {
                            const ExecOrderSpec &ord = topn_node.orders[i];
                            DeviceColumn kcol = EvaluateExprOnGpu(
                                state, oin, *inlined_orders[i], ExprLoweringSite::PROJECTION);
                            TenzzaSortKeySpec ks;
                            std::memset(&ks, 0, sizeof(ks));
                            ks.col_idx = static_cast<uint32_t>(ktbl.columns.size());
                            uint32_t fl = (ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC
                                                                              : TENZZA_ORDER_ASC;
                            fl |= (ord.null_order == OrderByNullType::NULLS_FIRST)
                                      ? TENZZA_ORDER_NULLS_FIRST
                                      : TENZZA_ORDER_NULLS_LAST;
                            ks.order_flags = fl;
                            ktbl.columns.push_back(std::move(kcol));
                            kspecs.push_back(ks);
                        }
                        std::vector<TenzzaColumnView> kviews;
                        const TenzzaTableDesc kdesc = BuildSortOrKeyTableDescFlexSafe(ktbl, state.device_id, kviews);
                        const uint64_t want = std::min<uint64_t>(target_window, cand_cnt);
                        TenzzaSortPlanDesc plan;
                        std::memset(&plan, 0, sizeof(plan));
                        plan.num_keys = static_cast<uint32_t>(kspecs.size());
                        plan.stable_tiebreak = 1u;
                        plan.has_limit = 1u;
                        plan.limit_k = want;
                        plan.offset_m = 0ULL;
                        plan.keys = &kspecs[0];

                        DeviceBuffer d_pos(want * sizeof(uint32_t), state.device_id);
                        uint64_t out_c = 0ULL;
                        DispatchSortMultiKey(kdesc, plan, d_pos.As<uint32_t>(), &out_c,
                                               state.device_id);
                        state.RecordKernelLaunch(1ULL);
                        if (out_c == 0ULL) {
                            win_rids_out.Reset();
                            win_cnt_out = 0ULL;
                            return true;
                        }
                        win_rids_out.Allocate(out_c * sizeof(uint32_t), state.device_id);
                        TenzzaColumnView sv;
                        std::memset(&sv, 0, sizeof(sv));
                        sv.d_data = cand_rids.Data();
                        sv.row_count = cand_cnt;
                        sv.dtype = TENZZA_DTYPE_U32;
                        sv.storage_kind = TENZZA_STORAGE_FLAT;
                        TenzzaColumnView mv;
                        std::memset(&mv, 0, sizeof(mv));
                        mv.d_data = win_rids_out.Data();
                        mv.row_count = out_c;
                        mv.dtype = TENZZA_DTYPE_U32;
                        mv.storage_kind = TENZZA_STORAGE_FLAT;
                        CheckPrimStatus(papi.gather(&sv, d_pos.As<int32_t>(), out_c, 0u, &mv,
                                                   state.device_id),
                                       "TopNZoneMap:map_win_rids");
                        state.RecordKernelLaunch(1ULL);
                        win_cnt_out = out_c;
                        if (out_c >= target_window) {
                            DeviceColumn kth_col = GatherColumn(
                                ktbl.columns[0], d_pos.As<int32_t>() + (target_window - 1ULL),
                                1ULL, false, state.device_id);
                            Vector one_vec(kth_col.logical_type, 1);
                            DownloadColumnToVector(kth_col, 0ULL, 1ULL, state.device_id,
                                                      one_vec);
                            have_kth_out = pruner_helpers::ExtractTopKKeyInt64(
                                one_vec.GetValue(0), kth_col.logical_type, kth_null_out,
                                kth_val_out);
                        }
                        return true;
                    };

                    size_t loaded_end = 0u;
                    const size_t initial_rgs = rgs.size();
                    size_t upper_bound_end = initial_rgs;
                    size_t batch_sz = 1u;
                    size_t batch_idx = 0u;
                    DeviceBuffer carry_rids;
                    uint64_t carry_cnt = 0ULL;
                    bool rg_ok = true;
                    const size_t bail_limit = filter_eval_needed ? 16u : 32u;

                    while (loaded_end < upper_bound_end) {
                        if (pre_pruned == 0u && loaded_end >= bail_limit &&
                            (upper_bound_end - loaded_end) > bail_limit) {
                            rg_ok = false;
                            break;
                        }
                        const size_t next_end = std::min<size_t>(upper_bound_end, loaded_end + batch_sz);
                        std::vector<RowGroupInfo> batch_rgs(rgs.begin() + loaded_end,
                                                            rgs.begin() + next_end);
                        DeviceBuffer d_batch_rids;
                        uint64_t batch_cnt = 0ULL;
                        if (!pruner_helpers::BuildRowIdsFromRowGroupsOnGpu(
                                state, batch_rgs, d_batch_rids, batch_cnt)) {
                            rg_ok = false;
                            break;
                        }
                        if (filter_eval_needed && batch_cnt > 0ULL) {
                            std::vector<StoreColSpec> active_fspecs;
                            std::vector<size_t> active_fslots;
                            for (size_t fi = 0u; fi < rg_fspecs.size(); ++fi) {
                                if (fi < rg_fslot_used.size() && rg_fslot_used[fi] == 0u) continue;
                                active_fspecs.push_back(rg_fspecs[fi]);
                                active_fslots.push_back(fi);
                            }
                            std::vector<DeviceColumn> fcols;
                            if (!MaterializeSelectedStoreColsOnGpu(
                                    state, src, active_fspecs, d_batch_rids.As<int32_t>(),
                                    batch_cnt, resident_refs, fcols, &d_batch_rids)) {
                                rg_ok = false;
                                break;
                            }
                            DeviceTable ftbl;
                            ftbl.row_count = batch_cnt;
                            ftbl.device_id = state.device_id;
                            ftbl.bindings = rg_fbindings;
                            ftbl.columns.resize(rg_fspecs.size());
                            for (size_t fi = 0u; fi < rg_fspecs.size(); ++fi) {
                                ftbl.columns[fi].logical_type = rg_fspecs[fi].logical_type;
                                ftbl.columns[fi].dtype = rg_fspecs[fi].dtype;
                                ftbl.columns[fi].row_count = batch_cnt;
                                ftbl.columns[fi].device_id = state.device_id;
                            }
                            for (size_t ai = 0u; ai < active_fslots.size(); ++ai) {
                                ftbl.columns[active_fslots[ai]] = std::move(fcols[ai]);
                            }
                            DeviceColumn fpred;
                            try {
                                fpred = EvaluateConjunctionOnGpu(state, ftbl, rg_fpreds,
                                                                 ExprLoweringSite::WHERE_FILTER);
                            } catch (const OutOfRangeException &) {
                                rg_ok = false;
                                break;
                            } catch (const ConversionException &) {
                                rg_ok = false;
                                break;
                            } catch (const InvalidInputException &) {
                                rg_ok = false;
                                break;
                            }
                            if (fpred.IsStoreRef()) EnsureFlatOnGpu(fpred, state.device_id);
                            if (fpred.dtype != TENZZA_DTYPE_BOOL) {
                                fpred = CastColumnOnGpu(state, fpred, LogicalType::BOOLEAN);
                            }
                            DeviceBuffer d_sub_pos(batch_cnt * sizeof(uint32_t), state.device_id);
                            uint64_t sub_surv = 0ULL;
                            CheckPrimStatus(
                                papi.select_nonzero(
                                    fpred.data.As<uint8_t>(),
                                    fpred.has_nulls ? fpred.valid_bits.As<uint64_t>() : nullptr,
                                    batch_cnt, d_sub_pos.As<uint32_t>(), &sub_surv,
                                    state.device_id),
                                "TopNZoneMap:batch_filter_select");
                            state.RecordKernelLaunch(1ULL);
                            if (sub_surv == 0ULL) {
                                batch_cnt = 0ULL;
                                d_batch_rids.Reset();
                            } else if (sub_surv < batch_cnt) {
                                DeviceBuffer d_mapped(sub_surv * sizeof(uint32_t),
                                                         state.device_id);
                                TenzzaColumnView sv, mv;
                                std::memset(&sv, 0, sizeof(sv));
                                sv.d_data = d_batch_rids.Data();
                                sv.row_count = batch_cnt;
                                sv.dtype = TENZZA_DTYPE_U32;
                                sv.storage_kind = TENZZA_STORAGE_FLAT;
                                std::memset(&mv, 0, sizeof(mv));
                                mv.d_data = d_mapped.Data();
                                mv.row_count = sub_surv;
                                mv.dtype = TENZZA_DTYPE_U32;
                                mv.storage_kind = TENZZA_STORAGE_FLAT;
                                CheckPrimStatus(papi.gather(&sv, d_sub_pos.As<int32_t>(), sub_surv,
                                                           0u, &mv, state.device_id),
                                               "TopNZoneMap:batch_filter_map");
                                state.RecordKernelLaunch(1ULL);
                                d_batch_rids = std::move(d_mapped);
                                batch_cnt = sub_surv;
                            }
                        }

                        bool have_kth = false;
                        bool kth_null = false;
                        int64_t kth_val = 0LL;
                        if (batch_cnt > 0ULL) {
                            DeviceBuffer cand_rids;
                            uint64_t cand_cnt = 0ULL;
                            if (carry_cnt == 0ULL) {
                                cand_rids = std::move(d_batch_rids);
                                cand_cnt = batch_cnt;
                            } else {
                                cand_cnt = carry_cnt + batch_cnt;
                                cand_rids.Allocate(cand_cnt * sizeof(uint32_t), state.device_id);
                                TenzzaColumnView lv, rv, dv;
                                std::memset(&lv, 0, sizeof(lv));
                                std::memset(&rv, 0, sizeof(rv));
                                std::memset(&dv, 0, sizeof(dv));
                                lv.d_data = carry_rids.Data();
                                lv.row_count = carry_cnt;
                                lv.dtype = TENZZA_DTYPE_U32;
                                lv.storage_kind = TENZZA_STORAGE_FLAT;
                                rv.d_data = d_batch_rids.Data();
                                rv.row_count = batch_cnt;
                                rv.dtype = TENZZA_DTYPE_U32;
                                rv.storage_kind = TENZZA_STORAGE_FLAT;
                                dv.d_data = cand_rids.Data();
                                dv.row_count = cand_cnt;
                                dv.dtype = TENZZA_DTYPE_U32;
                                dv.storage_kind = TENZZA_STORAGE_FLAT;
                                CheckPrimStatus(papi.elementwise_where(
                                                   TENZZA_EW_CAT, nullptr, &lv, &rv, 0LL, 0LL,
                                                   &dv, state.device_id),
                                               "TopNZoneMap:cat_carry_batch_rids");
                                state.RecordKernelLaunch(1ULL);
                            }
                            DeviceBuffer next_carry;
                            uint64_t next_cnt = 0ULL;
                            try {
                                if (!run_topk_on_rids(cand_rids, cand_cnt, next_carry, next_cnt,
                                                      have_kth, kth_null, kth_val)) {
                                    rg_ok = false;
                                    break;
                                }
                            } catch (const OutOfRangeException &) {
                                rg_ok = false;
                                break;
                            } catch (const ConversionException &) {
                                rg_ok = false;
                                break;
                            } catch (const InvalidInputException &) {
                                rg_ok = false;
                                break;
                            }
                            carry_rids = std::move(next_carry);
                            carry_cnt = next_cnt;
                        }

                        loaded_end = next_end;
                        batch_sz = std::min<size_t>(batch_sz * 2u, 16u);
                        if (have_kth) {
                            while (upper_bound_end > loaded_end &&
                                   RowGroupPruner::CanTerminateTopKBeforeRowGroup(
                                       carry_cnt, target_window, kth_null, kth_val,
                                       rgs[upper_bound_end - 1u], ord0_desc, ord0_nulls_first)) {
                                --upper_bound_end;
                            }
                        }
                        ++batch_idx;
                        if (batch_idx >= 3u && loaded_end < upper_bound_end) {
                            const size_t total_after_loaded = initial_rgs - loaded_end;
                            const size_t pruned_tail = initial_rgs - upper_bound_end;
                            if (pruned_tail * 4u < total_after_loaded &&
                                (upper_bound_end - loaded_end) > 4u) {
                                rg_ok = false;
                                break;
                            }
                        }
                    }

                    if (rg_ok) {
                        const size_t total_pruned = pre_pruned + (rgs.size() - loaded_end);
                        if (total_pruned > 0u) {
                            AddStorageRgPruned(static_cast<int64_t>(total_pruned));
                        }
                        if (src.tz) {
                            SetStorageBackend("tzdb");
                            SetStorageIoTransport(IoTransportKindToName(src.tz->transport_kind()));
                        }
                        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                        if (carry_cnt <= offset_m) {
                            out_table = MakeEmptyTableFromSchema(
                                topn_node.output_types, topn_node.output_bindings, state.device_id);
                            return true;
                        }
                        const uint64_t final_cnt =
                            std::min<uint64_t>(limit_k, carry_cnt - offset_m);
                        DeviceBuffer d_sliced;
                        const DeviceBuffer *final_buf = &carry_rids;
                        if (offset_m > 0ULL) {
                            d_sliced.Allocate(final_cnt * sizeof(uint32_t), state.device_id);
                            DeviceBuffer d_seq = MakeArangeI32OnGpu(
                                static_cast<int64_t>(offset_m), final_cnt, state.device_id);
                            TenzzaColumnView sv, dv;
                            std::memset(&sv, 0, sizeof(sv));
                            sv.d_data = carry_rids.Data();
                            sv.row_count = carry_cnt;
                            sv.dtype = TENZZA_DTYPE_U32;
                            sv.storage_kind = TENZZA_STORAGE_FLAT;
                            std::memset(&dv, 0, sizeof(dv));
                            dv.d_data = d_sliced.Data();
                            dv.row_count = final_cnt;
                            dv.dtype = TENZZA_DTYPE_U32;
                            dv.storage_kind = TENZZA_STORAGE_FLAT;
                            CheckPrimStatus(papi.gather(&sv, d_seq.As<int32_t>(), final_cnt, 0u, &dv,
                                                       state.device_id),
                                           "TopNZoneMap:slice_offset_rids");
                            state.RecordKernelLaunch(2ULL);
                            final_buf = &d_sliced;
                        }
                        if (materialize_winning_rows(final_buf->As<int32_t>(), final_buf, final_cnt,
                                                     "TryExecuteTopNOverStoreScan:rg_topk_d2h",
                                                     out_table)) {
                            return true;
                        }
                        return false;
                    }
                }
            }
        }
    }

    bool ord_has_varchar = false;
    bool ord_cold_exceeds_budget = false;
    bool ord_all_resident = !ord_col_specs.empty();
    {
        const uint64_t budget_bytes =
            (has_any_filter && src.tz) ? EstimateCoordinatedStoreBudgetBytes() : 0ULL;
        uint64_t total_ord_needed =
            (has_any_filter && src.tz) ? GetStoreResidentBytesSafe(src) : 0ULL;
        for (size_t i = 0u; i < ord_col_specs.size(); ++i) {
            if (ord_col_specs[i].is_varchar) {
                ord_has_varchar = true;
            }
            if (ord_col_specs[i].is_row_id) {
                ord_all_resident = false;
                continue;
            }
            const TenzzaColKey ck{
                src.table_hash, src.total_rows, ord_col_specs[i].cidx, 0u};
            TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
            const bool is_res =
                (src.store != nullptr) &&
                MapStoreLayoutToStorageKind(src.store->has_col(ck), ord_col_specs[i].is_varchar, sk);
            if (!is_res) {
                ord_all_resident = false;
                if (has_any_filter && src.tz && budget_bytes > 0ULL) {
                    const uint64_t est_b = EstimateTzdbFullColGpuBytes(*src.tz, ord_col_specs[i]);
                    if (est_b <= std::numeric_limits<uint64_t>::max() - total_ord_needed) {
                        total_ord_needed += est_b;
                    } else {
                        total_ord_needed = std::numeric_limits<uint64_t>::max();
                    }
                    if (total_ord_needed > budget_bytes) {
                        ord_cold_exceeds_budget = true;
                    }
                }
            }
        }
    }

    // Use bitmask-filtered SortV2 directly over zero-copy store-refs whenever order keys include
    // VARCHAR (avoiding large flat string gathers), >2 sort columns, >250M rows, or all sort keys
    // are already resident in GpuColumnStore for a bounded Top-K (skips 400 MiB d_surv_ids +
    // 100M-row select_nonzero + sort-key gather via direct WhereValidKernel bitmask packing).
    const bool fusion_scan_expr_topn =
        (topn_node.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_SCAN_EXPR_TOPN);
    const bool expr_sort_avail = GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered();
    const bool bounded_hot_topk =
        ord_all_resident && src.total_rows >= 131072ULL && offset_m <= 65536ULL &&
        limit_k <= 65536ULL - offset_m;
    const bool try_filtered_sort_direct =
        has_any_filter && (filtered_sort_api.Available() || expr_sort_avail) &&
        !orders_have_error_fn && !any_ord_rowid && !ord_cold_exceeds_budget &&
        (ord_has_varchar || ord_col_specs.size() > 2u || src.total_rows > 250000000ULL ||
         bounded_hot_topk || ((has_any_expr_order || fusion_scan_expr_topn) && expr_sort_avail));

    // Step 1: Evaluate filter predicates on ONLY filter columns.
    bool has_sel = false;
    DeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    DeviceColumn pred_col;
    DeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(
            state, src, *scan_node, mid_filter, scan_out_specs, resident_refs, has_sel, d_surv_ids,
            surviving, &pred_col, try_filtered_sort_direct, ord_has_varchar, false,
            &direct_bitmask)) {
        return false;
    }

    // Zero-copy bitmask-filtered TopN fast path (avoids select_nonzero + string/sort-key gather!).
    const bool have_direct_mask =
        !direct_bitmask.Empty() ||
        (pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL);
    if (try_filtered_sort_direct && has_sel && have_direct_mask) {
        DeviceBuffer d_filter_bits;
        if (!direct_bitmask.Empty()) {
            d_filter_bits = std::move(direct_bitmask);
        } else {
            d_filter_bits = PackBoolColumnToBitmaskOnGpu(pred_col, state.device_id);
            state.RecordKernelLaunch(1ULL);
        }

        uint64_t pop_surv = 0ULL;
        const bool have_pop =
            !d_filter_bits.Empty() &&
            TryCountBitmaskSetBitsOnGpu(state, d_filter_bits, src.total_rows, pop_surv);
        if (have_pop && pop_surv == 0ULL) {
            if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") {
                state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
            }
            out_table = MakeEmptyTableFromSchema(
                topn_node.output_types, topn_node.output_bindings, state.device_id);
            return true;
        }
        if (have_pop && (offset_m >= pop_surv || limit_k == 0ULL)) {
            if (has_throwing_order_proj) {
                return false;
            }
            if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") {
                state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
            }
            out_table = MakeEmptyTableFromSchema(
                topn_node.output_types, topn_node.output_bindings, state.device_id);
            return true;
        }
        // Compact fixed-key Top-K only when BOTH highly selective (<6.25%) and compact (<=4M rows)
        // AND not an inline E3 expression sort (inline E3 already skips masked-out rows cleanly).
        const bool prefer_compact_fixed_topn =
            have_pop && !ord_has_varchar && !has_any_expr_order && !fusion_scan_expr_topn &&
            pop_surv <= 4194304ULL && pop_surv * 16ULL < src.total_rows;

        std::vector<DeviceColumn> ord_in_cols;
        if (!prefer_compact_fixed_topn &&
            MaterializeSelectedStoreColsOnGpu(state, src, ord_col_specs, nullptr, src.total_rows,
                                              resident_refs, ord_in_cols)) {
            DeviceTable ord_in_table;
            ord_in_table.row_count = src.total_rows;
            ord_in_table.device_id = state.device_id;
            ord_in_table.bindings = ord_col_bindings;
            ord_in_table.columns = std::move(ord_in_cols);

            // Fused Scan -> Filter -> Expr -> TopN: pass inline E3 sort-key programs + Mode F0
            // filter bitmask directly into `tenzza_sort_multi_key_expr_filtered` so filtered-out
            // rows are NEVER evaluated or sorted and wide payloads materialize ONLY for `<= K`!
            if ((has_any_expr_order || fusion_scan_expr_topn) && expr_sort_avail &&
                !d_filter_bits.Empty()) {
                DeviceBuffer d_expr_rids;
                uint64_t expr_out_count = 0ULL;
                const uint64_t eff_rows = have_pop ? pop_surv : src.total_rows;
                if (TryDispatchInlineExprStoreTopN(
                        state, topn_node, inlined_orders, ord_in_table,
                        d_filter_bits.As<uint64_t>(), limit_k, offset_m, eff_rows,
                        d_expr_rids, expr_out_count)) {
                    if (expr_out_count == 0ULL) {
                        out_table = MakeEmptyTableFromSchema(
                            topn_node.output_types, topn_node.output_bindings, state.device_id);
                        return true;
                    }
                    return materialize_winning_rows(
                        d_expr_rids.As<int32_t>(), &d_expr_rids, expr_out_count,
                        "TryExecuteTopNOverStoreScan:expr_filtered_rids_d2h", out_table);
                }
            }

            if (filtered_sort_api.Available()) {
                DeviceTable key_table;
                key_table.row_count = src.total_rows;
                key_table.device_id = state.device_id;
                std::vector<TenzzaSortKeySpec> key_specs;
                key_specs.reserve(topn_node.orders.size());

                bool keys_ok = true;
                try {
                    for (size_t i = 0; i < topn_node.orders.size(); ++i) {
                        const ExecOrderSpec &ord = topn_node.orders[i];
                        CheckNonBinaryCollationOrThrow(*inlined_orders[i]);
                        DeviceColumn kcol = EvaluateExprOnGpu(
                            state, ord_in_table, *inlined_orders[i], ExprLoweringSite::PROJECTION);
                        TenzzaSortKeySpec ks;
                        std::memset(&ks, 0, sizeof(ks));
                        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
                        uint32_t fl = (ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC
                                                                          : TENZZA_ORDER_ASC;
                        if (ord.null_order == OrderByNullType::NULLS_LAST ||
                            ord.null_order == OrderByNullType::ORDER_DEFAULT) {
                            fl |= TENZZA_ORDER_NULLS_LAST;
                        } else {
                            fl |= TENZZA_ORDER_NULLS_FIRST;
                        }
                        ks.order_flags = fl;
                        key_table.columns.push_back(std::move(kcol));
                        key_specs.push_back(ks);
                    }
                } catch (const OutOfRangeException &) {
                    keys_ok = false;
                } catch (const ConversionException &) {
                    keys_ok = false;
                } catch (const InvalidInputException &) {
                    keys_ok = false;
                }

                if (keys_ok) {
                    std::vector<TenzzaColumnView> key_views;
                    const TenzzaTableDesc key_desc =
                        BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);
                    const uint64_t out_cap =
                        std::min<uint64_t>(limit_k, src.total_rows - offset_m);

                    TenzzaSortPlanDesc plan;
                    std::memset(&plan, 0, sizeof(plan));
                    plan.num_keys = static_cast<uint32_t>(key_specs.size());
                    plan.stable_tiebreak = 1u;
                    plan.has_limit = 1u;
                    plan.limit_k = out_cap;
                    plan.offset_m = offset_m;
                    plan.keys = &key_specs[0];

                    DeviceBuffer d_topn_rids(out_cap * sizeof(uint32_t), state.device_id);
                    uint64_t out_count = 0ULL;
                    const int32_t rc = filtered_sort_api.multi_key_filtered(
                        &key_desc, &plan, d_filter_bits.As<uint64_t>(), d_topn_rids.As<uint32_t>(),
                        &out_count, state.device_id);
                    if (rc == TENZZA_SORT_OK) {
                        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
                        state.RecordKernelLaunch(1ULL);
                        if (out_count == 0ULL) {
                            out_table = MakeEmptyTableFromSchema(
                                topn_node.output_types, topn_node.output_bindings, state.device_id);
                            return true;
                        }
                        return materialize_winning_rows(
                            d_topn_rids.As<int32_t>(), &d_topn_rids, out_count,
                            "TryExecuteTopNOverStoreScan:host_direct_rids_d2h", out_table);
                    }
                }
            }
        }

        // Filtered TopN declined, selective fixed-key compaction preferred, or order key threw
        // on masked row: reuse `d_filter_bits` (or `pred_col`) with zero duplicate filter eval.
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        if (!d_filter_bits.Empty()) {
            uint64_t alloc_rows = src.total_rows;
            if (have_pop) {
                alloc_rows = std::min<uint64_t>(pop_surv, src.total_rows);
            }
            d_surv_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
            CheckPrimStatus(papi.select_nonzero(nullptr, d_filter_bits.As<uint64_t>(),
                                               src.total_rows, d_surv_ids.As<uint32_t>(),
                                               &surviving, state.device_id),
                           "TryExecuteTopNOverStoreScan:fallback_select_nonzero_bits");
        } else {
            d_surv_ids.Allocate(src.total_rows * sizeof(uint32_t), state.device_id);
            CheckPrimStatus(
                papi.select_nonzero(pred_col.data.As<uint8_t>(),
                                    pred_col.has_nulls ? pred_col.valid_bits.As<uint64_t>()
                                                       : nullptr,
                                    src.total_rows, d_surv_ids.As<uint32_t>(), &surviving,
                                    state.device_id),
                "TryExecuteTopNOverStoreScan:fallback_select_nonzero");
        }
        state.RecordKernelLaunch(1ULL);
        has_sel = (surviving < src.total_rows);
    }

    if (surviving == 0ULL) {
        if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") {
            state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        }
        out_table =
            MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                     state.device_id);
        return true;
    }
    if (offset_m >= surviving || limit_k == 0ULL) {
        if (has_throwing_order_proj) {
            return false;
        }
        if (state.forced_variant.empty() || state.forced_variant == "sort.v2_topn_gpu") {
            state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
        }
        out_table =
            MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings,
                                     state.device_id);
        return true;
    }

    // When a high-selectivity filter feeds a VARCHAR sort key (>10M surviving rows), avoid >4 GiB
    // flat VARCHAR gather by sorting directly over zero-copy store-refs with a prepended U8
    // `is_surviving` DESC primary key (valid when all ORDER BY expressions are direct col refs).
    bool any_ord_varchar = false;
    for (size_t i = 0; i < ord_col_specs.size(); ++i) {
        if (ord_col_specs[i].is_varchar) {
            any_ord_varchar = true;
            break;
        }
    }
    bool all_orders_direct_col = !has_any_expr_order;
    const bool use_zero_copy_masked_sort =
        has_sel && any_ord_varchar && surviving > 10000000ULL && all_orders_direct_col &&
        pred_col.row_count == src.total_rows && pred_col.dtype == TENZZA_DTYPE_BOOL &&
        topn_node.orders.size() < TENZZA_SORT_MAX_KEYS;

    // Step 2: Load ONLY sort-key columns (zero-copy store-refs directly into SortV2!).
    std::vector<DeviceColumn> ord_in_cols;
    if (!MaterializeSelectedStoreColsOnGpu(
            state, src, ord_col_specs,
            (has_sel && !use_zero_copy_masked_sort) ? d_surv_ids.As<int32_t>() : nullptr,
            (has_sel && !use_zero_copy_masked_sort) ? surviving : src.total_rows, resident_refs,
            ord_in_cols, (has_sel && !use_zero_copy_masked_sort) ? &d_surv_ids : nullptr)) {
        return false;
    }

    DeviceTable ord_in_table;
    ord_in_table.row_count = (has_sel && !use_zero_copy_masked_sort) ? surviving : src.total_rows;
    ord_in_table.device_id = state.device_id;
    ord_in_table.bindings = ord_col_bindings;
    ord_in_table.columns = std::move(ord_in_cols);

    // Inline E3 sort-key dispatch for unfiltered or compacted Scan -> [Filter] -> Expr -> TopN
    // (zero intermediate key column materialization; falls back cleanly on VARCHAR / overflow).
    if ((has_any_expr_order || fusion_scan_expr_topn) && !use_zero_copy_masked_sort &&
        !orders_have_error_fn && expr_sort_avail) {
        DeviceBuffer d_expr_pos;
        uint64_t expr_out_count = 0ULL;
        if (TryDispatchInlineExprStoreTopN(state, topn_node, inlined_orders, ord_in_table, nullptr,
                                           limit_k, offset_m, ord_in_table.row_count, d_expr_pos,
                                           expr_out_count)) {
            if (expr_out_count == 0ULL) {
                out_table = MakeEmptyTableFromSchema(
                    topn_node.output_types, topn_node.output_bindings, state.device_id);
                return true;
            }
            DeviceBuffer d_mapped_rids;
            const int32_t *rid_ptr = d_expr_pos.As<int32_t>();
            const DeviceBuffer *rid_buf = &d_expr_pos;
            if (has_sel) {
                d_mapped_rids.Allocate(expr_out_count * sizeof(uint32_t), state.device_id);
                TenzzaColumnView surv_view;
                std::memset(&surv_view, 0, sizeof(surv_view));
                surv_view.d_data = d_surv_ids.Data();
                surv_view.row_count = surviving;
                surv_view.dtype = TENZZA_DTYPE_U32;
                surv_view.storage_kind = TENZZA_STORAGE_FLAT;
                TenzzaColumnView mapped_view;
                std::memset(&mapped_view, 0, sizeof(mapped_view));
                mapped_view.d_data = d_mapped_rids.Data();
                mapped_view.row_count = expr_out_count;
                mapped_view.dtype = TENZZA_DTYPE_U32;
                mapped_view.storage_kind = TENZZA_STORAGE_FLAT;
                const PrimitivesApiTable &papi = GetPrimitivesApi();
                CheckPrimStatus(papi.gather(&surv_view, d_expr_pos.As<int32_t>(), expr_out_count,
                                           0u, &mapped_view, state.device_id),
                               "TryExecuteTopNOverStoreScan:map_expr_rids");
                state.RecordKernelLaunch(1ULL);
                rid_ptr = d_mapped_rids.As<int32_t>();
                rid_buf = &d_mapped_rids;
            }
            return materialize_winning_rows(
                rid_ptr, rid_buf, expr_out_count,
                "TryExecuteTopNOverStoreScan:expr_rids_d2h", out_table);
        }
    }

    DeviceTable key_table;
    key_table.row_count = ord_in_table.row_count;
    key_table.device_id = state.device_id;
    std::vector<TenzzaSortKeySpec> key_specs;
    key_specs.reserve(topn_node.orders.size() + (use_zero_copy_masked_sort ? 1u : 0u));

    if (use_zero_copy_masked_sort) {
        // Key 0: non-null U8 (1 for surviving rows, 0 for filtered-out/NULL rows), DESC so all
        // `surviving` rows strictly precede filtered-out rows; [offset_m, offset_m + clamped_limit)
        // is guaranteed to return only surviving base row IDs directly.
        TenzzaExprProgramDesc flag_prog;
        std::memset(&flag_prog, 0, sizeof(flag_prog));
        flag_prog.num_instructions = 4u;
        flag_prog.output_reg = 3u;
        flag_prog.output_dtype = TENZZA_DTYPE_U8;
        flag_prog.num_inputs = 1u;
        flag_prog.max_live_regs = 4u;
        flag_prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
        flag_prog.instructions[0].dst_reg = 0u;
        flag_prog.instructions[0].src0_reg = 0u;
        flag_prog.instructions[0].result_type = TENZZA_DTYPE_BOOL;
        flag_prog.instructions[1].opcode = TENZZA_EOP_CONSTANT;
        flag_prog.instructions[1].dst_reg = 1u;
        flag_prog.instructions[1].result_type = TENZZA_DTYPE_U8;
        flag_prog.instructions[1].imm_i64 = 1LL;
        flag_prog.instructions[2].opcode = TENZZA_EOP_CONSTANT;
        flag_prog.instructions[2].dst_reg = 2u;
        flag_prog.instructions[2].result_type = TENZZA_DTYPE_U8;
        flag_prog.instructions[2].imm_i64 = 0LL;
        flag_prog.instructions[3].opcode = TENZZA_EOP_CASE_WHEN;
        flag_prog.instructions[3].dst_reg = 3u;
        flag_prog.instructions[3].src0_reg = 0u;
        flag_prog.instructions[3].src1_reg = 1u;
        flag_prog.instructions[3].src2_reg = 2u;
        flag_prog.instructions[3].result_type = TENZZA_DTYPE_U8;
        std::vector<const DeviceColumn *> flag_in(1u, &pred_col);
        DeviceColumn surv_flag =
            RunCompiledProgramOnGpu(state, flag_prog, flag_in, LogicalType::UTINYINT);
        TenzzaSortKeySpec ks0;
        std::memset(&ks0, 0, sizeof(ks0));
        ks0.col_idx = 0u;
        ks0.order_flags = TENZZA_ORDER_DESC | TENZZA_ORDER_NULLS_LAST;
        key_table.columns.push_back(std::move(surv_flag));
        key_specs.push_back(ks0);
    }

    for (size_t i = 0; i < topn_node.orders.size(); ++i) {
        const ExecOrderSpec &ord = topn_node.orders[i];
        CheckNonBinaryCollationOrThrow(*inlined_orders[i]);
        DeviceColumn kcol = EvaluateExprOnGpu(state, ord_in_table, *inlined_orders[i],
                                              ExprLoweringSite::PROJECTION);
        TenzzaSortKeySpec ks;
        std::memset(&ks, 0, sizeof(ks));
        ks.col_idx = static_cast<uint32_t>(key_table.columns.size());
        uint32_t fl = (ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC;
        if (ord.null_order == OrderByNullType::NULLS_LAST ||
            ord.null_order == OrderByNullType::ORDER_DEFAULT) {
            fl |= TENZZA_ORDER_NULLS_LAST;
        } else {
            fl |= TENZZA_ORDER_NULLS_FIRST;
        }
        ks.order_flags = fl;
        key_table.columns.push_back(std::move(kcol));
        key_specs.push_back(ks);
    }

    std::vector<TenzzaColumnView> key_views;
    const TenzzaTableDesc key_desc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, key_views);

    const uint64_t clamped_limit = std::min<uint64_t>(limit_k, surviving - offset_m);
    TenzzaSortPlanDesc plan;
    std::memset(&plan, 0, sizeof(plan));
    plan.num_keys = static_cast<uint32_t>(key_specs.size());
    plan.stable_tiebreak = 1u;
    plan.has_limit = 1u;
    plan.limit_k = clamped_limit;
    plan.offset_m = offset_m;
    plan.keys = &key_specs[0];

    const uint64_t out_cap = clamped_limit;
    DeviceBuffer d_topn_pos(out_cap * sizeof(uint32_t), state.device_id);
    uint64_t out_count = 0ULL;
    DispatchSortMultiKey(key_desc, plan, d_topn_pos.As<uint32_t>(), &out_count, state.device_id);
    state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn");
    state.RecordKernelLaunch(1ULL);

    // Step 3: Map winning positions back to base table row IDs purely on GPU.
    DeviceBuffer d_final_rids;
    const int32_t *final_rid_ptr = d_topn_pos.As<int32_t>();
    if (has_sel && !use_zero_copy_masked_sort && out_count > 0ULL) {
        d_final_rids.Allocate(out_count * sizeof(uint32_t), state.device_id);
        TenzzaColumnView surv_view;
        std::memset(&surv_view, 0, sizeof(surv_view));
        surv_view.d_data = d_surv_ids.Data();
        surv_view.row_count = surviving;
        surv_view.dtype = TENZZA_DTYPE_U32;
        surv_view.storage_kind = TENZZA_STORAGE_FLAT;

        TenzzaColumnView mapped_view;
        std::memset(&mapped_view, 0, sizeof(mapped_view));
        mapped_view.d_data = d_final_rids.Data();
        mapped_view.row_count = out_count;
        mapped_view.dtype = TENZZA_DTYPE_U32;
        mapped_view.storage_kind = TENZZA_STORAGE_FLAT;

        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.gather(&surv_view, d_topn_pos.As<int32_t>(), out_count, 0u,
                                   &mapped_view, state.device_id),
                       "TryExecuteTopNOverStoreScan:map_rids");
        state.RecordKernelLaunch(1ULL);
        final_rid_ptr = d_final_rids.As<int32_t>();
    }

    // Step 4: Decode/fetch ALL output payload columns (and evaluate late `mid_projs` if any)
    // ONLY for the `out_count` winning rows!
    const DeviceBuffer *final_rid_buf =
        (has_sel && !use_zero_copy_masked_sort && out_count > 0ULL) ? &d_final_rids : &d_topn_pos;
    return materialize_winning_rows(final_rid_ptr, final_rid_buf, out_count,
                                    "TryExecuteTopNOverStoreScan:host_direct_rids2_d2h", out_table);
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

} // namespace tenzza
} // namespace duckdb
