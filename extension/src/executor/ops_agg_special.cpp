// SPDX-License-Identifier: Apache-2.0
// Fused conditional CASE aggregate input preparation and composite COUNT(DISTINCT) aggregation.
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

namespace ops_detail {

// Single-pass fused input preparation for `AGGREGATE -> [0..2 PROJECTION] -> [FILTER]? -> SEQ_SCAN`
// when at least one group key is a conditional zero-literal VARCHAR CASE expression
// (`CASE WHEN <cond> THEN <str_col> ELSE ''|NULL END` or symmetric) whose source VARCHAR column
// is not needed unmasked elsewhere: evaluates filters to compact row IDs, skips eager
// materialization of `<str_col>`, replays needed projection columns strictly on surviving rows,
// and computes each conditional key with ONE conditional `GatherColumn` over the store-ref.
bool TryPrepareFusedCondCaseAggInput(ExecRuntimeState &state, const ExecNode &agg_node,
                                     DeviceTable &input_out,
                                     std::vector<DeviceColumn> &pre_eval_keys_out,
                                     std::vector<uint8_t> &has_pre_eval_key_out,
                                     bool &empty_result_out) {
    empty_result_out = false;
    pre_eval_keys_out.clear();
    has_pre_eval_key_out.clear();

    if (!state.forced_variant.empty() || agg_node.groups.empty() ||
        agg_node.children.size() != 1u || !agg_node.children[0]) {
        return false;
    }

    // Peel 0..2 PROJECTION nodes and an optional FILTER node down to a resident SEQ_SCAN.
    std::vector<const ExecNode *> proj_chain;
    const ExecNode *cur = agg_node.children[0].get();
    while (cur != nullptr && cur->kind == ExecNodeKind::PROJECTION && proj_chain.size() < 2u) {
        if (cur->children.size() != 1u || !cur->children[0] ||
            cur->expressions.size() != cur->output_bindings.size()) {
            return false;
        }
        for (size_t i = 0u; i < cur->expressions.size(); ++i) {
            if (!cur->expressions[i]) {
                return false;
            }
            CheckNonBinaryCollationOrThrow(*cur->expressions[i]);
            if (cur->expressions[i]->IsVolatile() || cur->expressions[i]->HasSubquery() ||
                ExprContainsErrorFunction(*cur->expressions[i])) {
                return false;
            }
        }
        proj_chain.push_back(cur);
        cur = cur->children[0].get();
    }

    const ExecNode *extra_filter = nullptr;
    if (cur != nullptr && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
        cur->children[0]) {
        extra_filter = cur;
        cur = cur->children[0].get();
    }
    if (cur == nullptr || cur->kind != ExecNodeKind::SEQ_SCAN || !cur->table_function.function) {
        return false;
    }
    const ExecNode *scan_node = cur;

    StoreScanSource src;
    if (!TryResolveStoreScanSource(state, *scan_node, src)) {
        return false;
    }
    if (src.total_rows == 0ULL ||
        src.total_rows > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }

    std::vector<StoreColSpec> scan_out_specs;
    if (!ResolveScanOutputSpecs(src, *scan_node, scan_out_specs)) {
        return false;
    }
    std::vector<StoreColSpec> final_out_specs;
    const vector<ColumnBinding> &final_bindings =
        extra_filter ? extra_filter->output_bindings : scan_node->output_bindings;
    if (extra_filter && !extra_filter->projection_map.empty()) {
        final_out_specs.reserve(extra_filter->projection_map.size());
        for (size_t i = 0u; i < extra_filter->projection_map.size(); ++i) {
            const idx_t src_i = extra_filter->projection_map[i];
            if (src_i >= scan_out_specs.size()) {
                return false;
            }
            final_out_specs.push_back(scan_out_specs[src_i]);
        }
    } else {
        final_out_specs = scan_out_specs;
    }
    if (final_out_specs.size() != final_bindings.size()) {
        return false;
    }

    std::unordered_map<uint64_t, size_t> scan_bmap;
    scan_bmap.reserve(final_bindings.size());
    for (size_t i = 0u; i < final_bindings.size(); ++i) {
        scan_bmap[PackBindingKey(final_bindings[i])] = i;
    }

    std::vector<std::unordered_map<uint64_t, size_t>> proj_bmaps(proj_chain.size());
    for (size_t p = 0u; p < proj_chain.size(); ++p) {
        const ExecNode &pn = *proj_chain[p];
        proj_bmaps[p].reserve(pn.output_bindings.size());
        for (size_t i = 0u; i < pn.output_bindings.size(); ++i) {
            proj_bmaps[p][PackBindingKey(pn.output_bindings[i])] = i;
        }
    }

    auto try_zero_lit = [](const Expression *ex, bool &is_null_out) -> bool {
        if (ex == nullptr) {
            is_null_out = true;
            return true;
        }
        if (ex->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
            const Value &v = ex->Cast<BoundConstantExpression>().value;
            if (v.IsNull()) {
                is_null_out = true;
                return true;
            }
            if (v.type().id() == LogicalTypeId::VARCHAR && StringValue::Get(v).empty()) {
                is_null_out = false;
                return true;
            }
        }
        return false;
    };

    auto resolve_bare_slot = [](const Expression *ex,
                                const std::unordered_map<uint64_t, size_t> &bmap,
                                size_t num_cols, size_t &slot_out) -> bool {
        if (ex == nullptr) {
            return false;
        }
        const ExpressionClass cls = ex->GetExpressionClass();
        if (cls == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = ex->Cast<BoundColumnRefExpression>();
            if (cr.depth != 0) {
                return false;
            }
            std::unordered_map<uint64_t, size_t>::const_iterator it =
                bmap.find(PackBindingKey(cr.binding));
            if (it == bmap.end() || it->second >= num_cols) {
                return false;
            }
            slot_out = it->second;
            return true;
        }
        if (cls == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = ex->Cast<BoundReferenceExpression>();
            if (br.index >= num_cols) {
                return false;
            }
            slot_out = static_cast<size_t>(br.index);
            return true;
        }
        return false;
    };

    // Trace a bare column reference through `proj_chain` (passthroughs only) to a VARCHAR store col.
    auto trace_varchar_store_slot = [&](const Expression *ex, const LogicalType &expected_type,
                                        size_t &scan_slot_out) -> bool {
        const Expression *cur_ex = ex;
        for (size_t p = 0u; p < proj_chain.size(); ++p) {
            size_t slot = 0u;
            if (!resolve_bare_slot(cur_ex, proj_bmaps[p], proj_chain[p]->expressions.size(),
                                   slot)) {
                return false;
            }
            const Expression *pe = proj_chain[p]->expressions[slot].get();
            if (pe == nullptr || pe->return_type != expected_type) {
                return false;
            }
            cur_ex = pe;
        }
        size_t sslot = 0u;
        if (!resolve_bare_slot(cur_ex, scan_bmap, final_out_specs.size(), sslot)) {
            return false;
        }
        const StoreColSpec &sp = final_out_specs[sslot];
        if (!sp.is_varchar || sp.is_row_id || sp.logical_type != expected_type) {
            return false;
        }
        scan_slot_out = sslot;
        return true;
    };

    auto mark_expr_slots = [](const Expression &expr,
                              const std::unordered_map<uint64_t, size_t> &bmap,
                              std::vector<uint8_t> &needed) -> bool {
        std::unordered_set<uint64_t> binds;
        std::unordered_set<idx_t> refs;
        bool bad = false;
        if (!CollectExprRefsRecursive(expr, binds, refs, bad) || bad) {
            return false;
        }
        for (std::unordered_set<uint64_t>::const_iterator it = binds.begin(); it != binds.end();
             ++it) {
            std::unordered_map<uint64_t, size_t>::const_iterator sit = bmap.find(*it);
            if (sit == bmap.end() || sit->second >= needed.size()) {
                return false;
            }
            needed[sit->second] = 1u;
        }
        for (std::unordered_set<idx_t>::const_iterator it = refs.begin(); it != refs.end(); ++it) {
            if (*it >= needed.size()) {
                return false;
            }
            needed[*it] = 1u;
        }
        return true;
    };

    const size_t num_keys = agg_node.groups.size();
    std::vector<CondZeroLitVarcharCaseSpec> case_specs(num_keys);
    bool any_candidate_case = false;

    const std::unordered_map<uint64_t, size_t> &top_bmap =
        proj_chain.empty() ? scan_bmap : proj_bmaps[0];
    const size_t top_ncols =
        proj_chain.empty() ? final_out_specs.size() : proj_chain[0]->expressions.size();
    std::vector<uint8_t> top_needed(top_ncols, 0u);

    for (size_t k = 0u; k < num_keys; ++k) {
        if (!agg_node.groups[k]) {
            return false;
        }
        const Expression &ke = *agg_node.groups[k];
        CheckNonBinaryCollationOrThrow(ke);
        if (ExprContainsErrorFunction(ke)) {
            return false;
        }
        bool matched = false;
        if (ke.GetExpressionClass() == ExpressionClass::BOUND_CASE &&
            ke.return_type.id() == LogicalTypeId::VARCHAR) {
            const BoundCaseExpression &ce = ke.Cast<BoundCaseExpression>();
            if (ce.case_checks.size() == 1u && ce.case_checks[0].when_expr &&
                ce.case_checks[0].then_expr && !ce.case_checks[0].when_expr->IsVolatile() &&
                !ce.case_checks[0].when_expr->HasSubquery()) {
                size_t vslot = 0u;
                bool lit_null = false;
                if (trace_varchar_store_slot(ce.case_checks[0].then_expr.get(), ce.return_type,
                                             vslot) &&
                    try_zero_lit(ce.else_expr.get(), lit_null)) {
                    case_specs[k].active = true;
                    case_specs[k].when_expr = ce.case_checks[0].when_expr.get();
                    case_specs[k].src_slot = vslot;
                    case_specs[k].col_on_then = true;
                    case_specs[k].lit_is_null = lit_null;
                    matched = true;
                } else if (try_zero_lit(ce.case_checks[0].then_expr.get(), lit_null) &&
                           trace_varchar_store_slot(ce.else_expr.get(), ce.return_type, vslot)) {
                    case_specs[k].active = true;
                    case_specs[k].when_expr = ce.case_checks[0].when_expr.get();
                    case_specs[k].src_slot = vslot;
                    case_specs[k].col_on_then = false;
                    case_specs[k].lit_is_null = lit_null;
                    matched = true;
                }
            }
        }
        if (matched) {
            if (!mark_expr_slots(*case_specs[k].when_expr, top_bmap, top_needed)) {
                return false;
            }
            any_candidate_case = true;
        } else {
            if (!mark_expr_slots(ke, top_bmap, top_needed)) {
                return false;
            }
        }
    }
    if (!any_candidate_case) {
        return false;
    }

    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] ||
            agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            agg_node.expressions[a]->Cast<BoundAggregateExpression>();
        for (size_t c = 0u; c < agg.children.size(); ++c) {
            if (agg.children[c] && !mark_expr_slots(*agg.children[c], top_bmap, top_needed)) {
                return false;
            }
        }
        if (agg.filter && !mark_expr_slots(*agg.filter, top_bmap, top_needed)) {
            return false;
        }
    }

    std::vector<std::vector<uint8_t>> proj_needed(proj_chain.size());
    std::vector<uint8_t> direct_needed_slot(final_out_specs.size(), 0u);
    auto propagate_needed = [&]() -> bool {
        direct_needed_slot.assign(final_out_specs.size(), 0u);
        if (proj_chain.empty()) {
            direct_needed_slot = top_needed;
            return true;
        }
        proj_needed[0] = top_needed;
        for (size_t p = 1u; p < proj_chain.size(); ++p) {
            proj_needed[p].assign(proj_chain[p]->expressions.size(), 0u);
        }
        for (size_t p = 0u; p < proj_chain.size(); ++p) {
            const ExecNode &pn = *proj_chain[p];
            const std::unordered_map<uint64_t, size_t> &next_bmap =
                (p + 1u < proj_chain.size()) ? proj_bmaps[p + 1u] : scan_bmap;
            std::vector<uint8_t> &next_needed =
                (p + 1u < proj_chain.size()) ? proj_needed[p + 1u] : direct_needed_slot;
            for (size_t s = 0u; s < pn.expressions.size(); ++s) {
                if (pn.expressions[s]->CanThrow()) {
                    proj_needed[p][s] = 1u;
                }
                if (proj_needed[p][s] != 0u) {
                    if (!mark_expr_slots(*pn.expressions[s], next_bmap, next_needed)) {
                        return false;
                    }
                }
            }
        }
        return true;
    };
    if (!propagate_needed()) {
        return false;
    }

    // Disable fusion for any CASE key whose source VARCHAR column is also needed unmasked.
    bool any_fused_case = false;
    bool disabled_any = false;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) {
            continue;
        }
        if (direct_needed_slot[case_specs[k].src_slot] != 0u) {
            case_specs[k].active = false;
            if (!mark_expr_slots(*agg_node.groups[k], top_bmap, top_needed)) {
                return false;
            }
            disabled_any = true;
        } else {
            any_fused_case = true;
        }
    }
    if (!any_fused_case) {
        return false;
    }
    if (disabled_any && !propagate_needed()) {
        return false;
    }

    // Step 1: Evaluate scan/filter predicates to compact surviving row IDs.
    std::unordered_map<uint32_t, DeviceColumn> resident_refs;
    bool has_sel = false;
    DeviceBuffer d_surv_ids;
    uint64_t surviving = src.total_rows;
    DeviceBuffer direct_bitmask;
    if (!TryEvalStoreScanFiltersToSelection(state, src, *scan_node, extra_filter, scan_out_specs,
                                            resident_refs, has_sel, d_surv_ids, surviving, nullptr,
                                            false, /*allow_varchar_lazy_mask=*/false,
                                            /*defer_select_nonzero_for_lazy_mask=*/true,
                                            &direct_bitmask)) {
        return false;
    }

    if (has_sel && surviving == 0ULL) {
        empty_result_out = true;
        return true;
    }
    if (has_sel && !direct_bitmask.Empty() && surviving > src.total_rows / 4ULL &&
        surviving > kMaxDirectRowIdsCompactVarcharRows) {
        std::vector<DeviceColumn> full_cols;
        if (!MaterializeSelectedStoreColsOnGpu(state, src, final_out_specs, nullptr, src.total_rows,
                                               resident_refs, full_cols)) {
            return false;
        }
        DeviceTable cur_tbl;
        cur_tbl.row_count = src.total_rows;
        cur_tbl.device_id = state.device_id;
        cur_tbl.bindings = final_bindings;
        cur_tbl.columns = std::move(full_cols);
        cur_tbl.filter_bitmask = std::move(direct_bitmask);
        cur_tbl.has_filter_bitmask = true;
        cur_tbl.has_filter_surviving_count = true;
        cur_tbl.filter_surviving_count = surviving;
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            cur_tbl = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(cur_tbl));
        }
        input_out = std::move(cur_tbl);
        return true;
    }
    if (has_sel && d_surv_ids.Empty() && surviving > 0ULL) {
        if (direct_bitmask.Empty()) {
            return false;
        }
        const uint64_t alloc_rows =
            (surviving <= src.total_rows) ? surviving : src.total_rows;
        d_surv_ids.Allocate(alloc_rows * sizeof(uint32_t), state.device_id);
        const PrimitivesApiTable &papi = GetPrimitivesApi();
        CheckPrimStatus(papi.select_nonzero(nullptr, direct_bitmask.As<uint64_t>(), src.total_rows,
                                           d_surv_ids.As<uint32_t>(), &surviving, state.device_id),
                       "FusedCondCaseAgg:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surviving == 0ULL) {
            empty_result_out = true;
            return true;
        }
        has_sel = (surviving < src.total_rows);
    }

    const uint64_t out_rows = has_sel ? surviving : src.total_rows;

    auto finish_standard_with_sel = [&]() -> bool {
        std::vector<DeviceColumn> full_cols;
        try {
            if (!MaterializeSelectedStoreColsOnGpu(
                    state, src, final_out_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr,
                    out_rows, resident_refs, full_cols, has_sel ? &d_surv_ids : nullptr)) {
                return false;
            }
        } catch (const OutOfRangeException &) {
            return false;
        }
        DeviceTable cur_tbl;
        cur_tbl.row_count = out_rows;
        cur_tbl.device_id = state.device_id;
        cur_tbl.bindings = final_bindings;
        cur_tbl.columns = std::move(full_cols);
        for (size_t p = proj_chain.size(); p > 0u; --p) {
            cur_tbl = ExecuteProjectionNodeWithInput(state, *proj_chain[p - 1u], std::move(cur_tbl));
        }
        pre_eval_keys_out.clear();
        has_pre_eval_key_out.clear();
        input_out = std::move(cur_tbl);
        return true;
    };

    // Step 2: Ensure every fused conditional VARCHAR source column is a resident store-ref.
    std::vector<StoreColSpec> fused_ensure_specs;
    std::unordered_set<uint32_t> fused_seen_cidx;
    const uint64_t budget_bytes = EstimateCoordinatedStoreBudgetBytes();
    const uint64_t cur_resident = GetStoreResidentBytesSafe(src);
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) {
            continue;
        }
        const StoreColSpec &sp = final_out_specs[case_specs[k].src_slot];
        if (fused_seen_cidx.find(sp.cidx) != fused_seen_cidx.end()) {
            continue;
        }
        fused_seen_cidx.insert(sp.cidx);
        if (resident_refs.find(sp.cidx) != resident_refs.end()) {
            continue;
        }
        const TenzzaColKey key{src.table_hash, src.total_rows, sp.cidx, 0u};
        TenzzaColumnStorageKind sk = TENZZA_STORAGE_FLAT;
        if (MapStoreLayoutToStorageKind(src.store->has_col(key), true, sk)) {
            resident_refs[sp.cidx] = MakeStoreRefColumn(
                sp.logical_type, sp.dtype, sk, src.table_hash, src.total_rows, sp.cidx, true,
                state.device_id);
        } else {
            uint64_t est_b = 0ULL;
            if (has_sel && src.tz &&
                ShouldSelectiveFetchColdTzdbCol(src, sp, out_rows, cur_resident, budget_bytes,
                                                est_b)) {
                return finish_standard_with_sel();
            }
            fused_ensure_specs.push_back(sp);
        }
    }
    if (!fused_ensure_specs.empty() &&
        !EnsureStoreBaseColumnRefs(state, src, fused_ensure_specs, resident_refs)) {
        return finish_standard_with_sel();
    }
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) {
            continue;
        }
        const uint32_t cidx = final_out_specs[case_specs[k].src_slot].cidx;
        std::unordered_map<uint32_t, DeviceColumn>::const_iterator rit =
            resident_refs.find(cidx);
        if (rit == resident_refs.end() || !rit->second.IsStoreRef() ||
            rit->second.dtype != TENZZA_DTYPE_VARCHAR) {
            return finish_standard_with_sel();
        }
    }

    // Step 3: Materialize ONLY directly-needed scan columns (skipping fused conditional VARCHARs).
    std::vector<StoreColSpec> direct_specs;
    std::vector<size_t> direct_slot_indices;
    direct_specs.reserve(final_out_specs.size());
    direct_slot_indices.reserve(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        if (direct_needed_slot[s] != 0u) {
            direct_specs.push_back(final_out_specs[s]);
            direct_slot_indices.push_back(s);
        }
    }
    std::vector<DeviceColumn> direct_cols;
    try {
        if (!MaterializeSelectedStoreColsOnGpu(
                state, src, direct_specs, has_sel ? d_surv_ids.As<int32_t>() : nullptr, out_rows,
                resident_refs, direct_cols, has_sel ? &d_surv_ids : nullptr)) {
            return finish_standard_with_sel();
        }
    } catch (const OutOfRangeException &) {
        return finish_standard_with_sel();
    }

    DeviceTable cur_tbl;
    cur_tbl.row_count = out_rows;
    cur_tbl.device_id = state.device_id;
    cur_tbl.bindings = final_bindings;
    cur_tbl.columns.resize(final_out_specs.size());
    for (size_t s = 0u; s < final_out_specs.size(); ++s) {
        cur_tbl.columns[s].logical_type = final_out_specs[s].logical_type;
        cur_tbl.columns[s].dtype = final_out_specs[s].dtype;
        cur_tbl.columns[s].row_count = out_rows;
        cur_tbl.columns[s].device_id = state.device_id;
    }
    for (size_t j = 0u; j < direct_slot_indices.size(); ++j) {
        cur_tbl.columns[direct_slot_indices[j]] = std::move(direct_cols[j]);
    }

    // Step 4: Replay needed slots of `proj_chain` strictly on the compact `out_rows` table.
    for (size_t p = proj_chain.size(); p > 0u; --p) {
        const ExecNode &pn = *proj_chain[p - 1u];
        const std::vector<uint8_t> &pneed = proj_needed[p - 1u];
        DeviceTable next_tbl;
        next_tbl.row_count = cur_tbl.row_count;
        next_tbl.device_id = state.device_id;
        next_tbl.bindings = pn.output_bindings;
        next_tbl.columns.reserve(pn.expressions.size());
        std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> cse_cache;
        cse_cache.reserve(pn.expressions.size());
        for (size_t s = 0u; s < pn.expressions.size(); ++s) {
            const Expression &e = *pn.expressions[s];
            if (pneed[s] == 0u) {
                DeviceColumn placeholder;
                placeholder.logical_type = e.return_type;
                TenzzaDType pdt = TENZZA_DTYPE_I64;
                TryMapLogicalTypeToBridgeDType(e.return_type, pdt);
                placeholder.dtype = pdt;
                placeholder.row_count = cur_tbl.row_count;
                placeholder.device_id = state.device_id;
                next_tbl.columns.push_back(std::move(placeholder));
                continue;
            }
            const bool cse_ok = IsExprEligibleForCse(e);
            if (cse_ok) {
                std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                                   CseExprKeyEqual>::const_iterator cit = cse_cache.find(&e);
                if (cit != cse_cache.end()) {
                    next_tbl.columns.push_back(ShareColumn(next_tbl.columns[cit->second]));
                    continue;
                }
            }
            const ExpressionClass ecls = e.GetExpressionClass();
            if (ecls == ExpressionClass::BOUND_COLUMN_REF) {
                const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
                idx_t col_idx = 0;
                if (cur_tbl.FindColumnByBinding(cr.binding, col_idx) &&
                    col_idx < cur_tbl.columns.size() &&
                    cur_tbl.columns[col_idx].logical_type == cr.return_type) {
                    DeviceColumn shared = ShareColumn(cur_tbl.columns[col_idx]);
                    shared.logical_type = cr.return_type;
                    const size_t out_idx = next_tbl.columns.size();
                    next_tbl.columns.push_back(std::move(shared));
                    if (cse_ok) {
                        cse_cache[&e] = out_idx;
                    }
                    continue;
                }
            } else if (ecls == ExpressionClass::BOUND_REF) {
                const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
                if (br.index < cur_tbl.columns.size() &&
                    cur_tbl.columns[br.index].logical_type == br.return_type) {
                    DeviceColumn shared = ShareColumn(cur_tbl.columns[br.index]);
                    shared.logical_type = br.return_type;
                    const size_t out_idx = next_tbl.columns.size();
                    next_tbl.columns.push_back(std::move(shared));
                    if (cse_ok) {
                        cse_cache[&e] = out_idx;
                    }
                    continue;
                }
            }
            const size_t out_idx = next_tbl.columns.size();
            next_tbl.columns.push_back(
                EvaluateExprOnGpu(state, cur_tbl, e, ExprLoweringSite::PROJECTION));
            if (cse_ok) {
                cse_cache[&e] = out_idx;
            }
        }
        cur_tbl = std::move(next_tbl);
    }

    // Step 5: Evaluate each fused conditional VARCHAR CASE group key with ONE conditional gather.
    DeviceColumn base_rids_col;
    base_rids_col.logical_type = LogicalType::INTEGER;
    base_rids_col.dtype = TENZZA_DTYPE_I32;
    base_rids_col.row_count = out_rows;
    base_rids_col.device_id = state.device_id;
    if (has_sel) {
        base_rids_col.data = d_surv_ids.Share();
    } else {
        base_rids_col.data = MakeArangeI32OnGpu(0LL, out_rows, state.device_id);
        state.RecordKernelLaunch(1ULL);
    }

    auto is_store_col_all_valid = [&](const StoreColSpec &sp,
                                      const DeviceColumn &ref_col) -> bool {
        if (!ref_col.has_nulls) {
            return true;
        }
        if (src.tz && sp.cidx < src.tz->num_cols()) {
            const uint32_t nrgs = src.tz->rg_count();
            for (uint32_t rg = 0u; rg < nrgs; ++rg) {
                const TzdbChunkDesc &cd = src.tz->chunk(sp.cidx, rg);
                if (cd.row_count > 0u &&
                    (cd.validity_mode != TZDB_VAL_ALL_VALID || cd.zone_map.null_count != 0ULL)) {
                    return false;
                }
            }
            return true;
        }
        return false;
    };

    pre_eval_keys_out.resize(num_keys);
    has_pre_eval_key_out.assign(num_keys, 0u);
    std::unordered_map<const Expression *, size_t, CseExprKeyHash, CseExprKeyEqual> key_cse;
    for (size_t k = 0u; k < num_keys; ++k) {
        if (!case_specs[k].active) {
            continue;
        }
        const Expression &ke = *agg_node.groups[k];
        const bool cse_ok = IsExprEligibleForCse(ke);
        if (cse_ok) {
            std::unordered_map<const Expression *, size_t, CseExprKeyHash,
                               CseExprKeyEqual>::const_iterator cit = key_cse.find(&ke);
            if (cit != key_cse.end()) {
                pre_eval_keys_out[k] = ShareColumn(pre_eval_keys_out[cit->second]);
                has_pre_eval_key_out[k] = 1u;
                continue;
            }
        }
        const CondZeroLitVarcharCaseSpec &fc = case_specs[k];
        DeviceColumn cond =
            EvaluateExprOnGpu(state, cur_tbl, *fc.when_expr, ExprLoweringSite::GROUP_BY_KEY);
        if (cond.IsStoreRef()) {
            EnsureFlatOnGpu(cond, state.device_id);
        }
        if (cond.dtype != TENZZA_DTYPE_BOOL) {
            cond = CastColumnOnGpu(state, cond, LogicalType::BOOLEAN);
        }

        TenzzaExprProgramDesc idx_prog;
        std::memset(&idx_prog, 0, sizeof(idx_prog));
        idx_prog.num_instructions = 4u;
        idx_prog.output_reg = 3u;
        idx_prog.output_dtype = TENZZA_DTYPE_I32;
        idx_prog.num_inputs = 2u;
        idx_prog.max_live_regs = 4u;

        idx_prog.instructions[0].opcode = TENZZA_EOP_COLUMN;
        idx_prog.instructions[0].dst_reg = 0u;
        idx_prog.instructions[0].src0_reg = 0u;
        idx_prog.instructions[0].result_type = TENZZA_DTYPE_I32;

        idx_prog.instructions[1].opcode = TENZZA_EOP_COLUMN;
        idx_prog.instructions[1].dst_reg = 1u;
        idx_prog.instructions[1].src0_reg = 1u;
        idx_prog.instructions[1].result_type = TENZZA_DTYPE_BOOL;

        idx_prog.instructions[2].opcode = TENZZA_EOP_CONSTANT;
        idx_prog.instructions[2].dst_reg = 2u;
        idx_prog.instructions[2].result_type = TENZZA_DTYPE_I32;
        idx_prog.instructions[2].imm_i64 = -1LL;

        idx_prog.instructions[3].opcode = TENZZA_EOP_CASE_WHEN;
        idx_prog.instructions[3].dst_reg = 3u;
        idx_prog.instructions[3].src0_reg = 1u;
        idx_prog.instructions[3].src1_reg = fc.col_on_then ? 0u : 2u;
        idx_prog.instructions[3].src2_reg = fc.col_on_then ? 2u : 0u;
        idx_prog.instructions[3].result_type = TENZZA_DTYPE_I32;

        std::vector<const DeviceColumn *> idx_ins;
        idx_ins.reserve(2u);
        idx_ins.push_back(&base_rids_col);
        idx_ins.push_back(&cond);
        DeviceColumn gather_idx =
            RunCompiledProgramOnGpu(state, idx_prog, idx_ins, LogicalType::INTEGER);

        const StoreColSpec &src_sp = final_out_specs[fc.src_slot];
        const DeviceColumn &store_ref = resident_refs[src_sp.cidx];
        DeviceColumn res;
        try {
            res = GatherColumn(store_ref, gather_idx.data.As<int32_t>(), out_rows,
                                  /*allow_null_sentinel=*/true, state.device_id);
        } catch (const OutOfRangeException &) {
            return finish_standard_with_sel();
        }
        state.RecordKernelLaunch(1ULL);
        res.logical_type = ke.return_type;
        if (!fc.lit_is_null) {
            if (res.IsIndexedStoreRef()) {
                EnsureFlatOnGpu(res, state.device_id);
            }
            if (is_store_col_all_valid(src_sp, store_ref)) {
                res.has_nulls = false;
                res.valid_bits.Reset();
            } else if (res.has_nulls && !res.valid_bits.Empty()) {
                UnionValidBitmaskForCondEmptyStrOnGpu(state, res, cond, fc.col_on_then);
            }
        }
        pre_eval_keys_out[k] = std::move(res);
        has_pre_eval_key_out[k] = 1u;
        if (cse_ok) {
            key_cse[&ke] = k;
        }
    }

    input_out = std::move(cur_tbl);
    return true;
}

} // namespace ops_detail

#endif // TENZZA_PACKED_VARCHAR_130

namespace ops_detail {

//  - Handles both direct `row(...)` inside `agg.children[0]` and child `PROJECTION` emitting a
//    STRUCT slot (peeling the PROJECTION before `ExecuteProjectionNode` rejects STRUCT).
//  - Fast Path 1 (ungrouped single COUNT(DISTINCT row(...)), m <= 16): runs grouped_agg_v2 on
//    keys = [a, b, ...] with materialize_keys=false and emits BIGINT constant out_num_groups.
//  - Fast Path 2 (grouped or multi-agg with decomposable siblings COUNT/SUM/MIN/MAX, |g|+m <= 16):
//    Stage 1 grouped_agg_v2 on [g..., a, b, ...] + siblings -> Stage 2 grouped_agg_v2 on [g...]
//    with COUNT_STAR + rolled-up siblings. (2-field packable fixed tuples also handled in 1 pass.)
bool TryExecuteCompositeCountDistinctAgg(ExecRuntimeState &state, const ExecNode &node,
                                         const DeviceTable *precomputed_input_or_null,
                                         const GroupedAggExecOptions *override_opts,
                                         DeviceTable &out_table) {
    if (node.expressions.empty() || node.has_grouping_sets || override_opts != nullptr ||
        !state.forced_variant.empty()) {
        return false;
    }
    const size_t num_keys = node.groups.size();
    const size_t num_aggs = node.expressions.size();

    const ExecNode *peeled_proj = nullptr;
    std::unordered_map<uint64_t, size_t> proj_bmap;
    if (precomputed_input_or_null == nullptr && node.children.size() == 1u && node.children[0] &&
        node.children[0]->kind == ExecNodeKind::PROJECTION &&
        node.children[0]->children.size() == 1u && node.children[0]->children[0] &&
        node.children[0]->expressions.size() == node.children[0]->output_bindings.size()) {
        peeled_proj = node.children[0].get();
        proj_bmap.reserve(peeled_proj->output_bindings.size());
        for (size_t i = 0u; i < peeled_proj->output_bindings.size(); ++i) {
            proj_bmap[PackBindingKey(peeled_proj->output_bindings[i])] = i;
        }
    }

    auto resolve_struct_expr = [&](const Expression &e, const Expression *&struct_expr_out,
                                   bool &via_proj_out) -> bool {
        struct_expr_out = nullptr;
        via_proj_out = false;
        if (e.return_type.id() != LogicalTypeId::STRUCT) return false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            struct_expr_out = &e;
            return true;
        }
        if (peeled_proj == nullptr) return false;
        size_t ps = 0u;
        bool found = false;
        if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
            const BoundColumnRefExpression &cr = e.Cast<BoundColumnRefExpression>();
            if (cr.depth == 0) {
                std::unordered_map<uint64_t, size_t>::const_iterator it =
                    proj_bmap.find(PackBindingKey(cr.binding));
                if (it != proj_bmap.end()) { ps = it->second; found = true; }
            }
        } else if (e.GetExpressionClass() == ExpressionClass::BOUND_REF) {
            const BoundReferenceExpression &br = e.Cast<BoundReferenceExpression>();
            if (br.index < peeled_proj->expressions.size()) { ps = br.index; found = true; }
        }
        if (found && peeled_proj->expressions[ps] &&
            peeled_proj->expressions[ps]->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
            struct_expr_out = peeled_proj->expressions[ps].get();
            via_proj_out = true;
            return true;
        }
        return false;
    };

    size_t comp_agg_idx = num_aggs;
    size_t comp_agg_count = 0u;
    std::vector<const Expression *> comp_fields;
    const Expression *comp_filter = nullptr;
    bool comp_via_proj = false;
    bool any_non_decomposable = false;
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &agg =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        if (agg.order_bys && !agg.order_bys->orders.empty()) return false;
        const std::string lname = StringUtil::Lower(agg.function.name);
        if (lname == "count" && agg.IsDistinct() && agg.children.size() == 1u && agg.children[0]) {
            const Expression *sexpr = nullptr;
            bool via_p = false;
            std::vector<const Expression *> flds;
            if (resolve_struct_expr(*agg.children[0], sexpr, via_p) &&
                TryMatchRowStructPackExpr(*sexpr, flds)) {
                ++comp_agg_count;
                comp_agg_idx = a;
                comp_fields = flds;
                comp_filter = agg.filter.get();
                comp_via_proj = via_p;
                continue;
            }
        }
        if (agg.IsDistinct() || agg.filter != nullptr ||
            (lname != "count_star" && lname != "count" && lname != "sum" &&
             lname != "sum_no_overflow" && lname != "min" && lname != "max")) {
            any_non_decomposable = true;
        }
    }
    if (comp_agg_count != 1u || comp_fields.size() < 2u) {
        return false;
    }
    const size_t M = comp_fields.size();
    if (num_keys + M > TENZZA_AGG_MAX_KEYS) {
        return false;
    }
    if (num_aggs > 1u && (any_non_decomposable || comp_filter != nullptr)) {
        return false;
    }
    if (num_keys > 0u && comp_filter != nullptr) {
        return false;
    }

    // Resolve input table: if the STRUCT was produced by a child PROJECTION, execute the
    // projection's child and evaluate non-STRUCT projection columns alongside the peeled fields.
    DeviceTable base_input;
    DeviceTable agg_input;
    if (comp_via_proj && peeled_proj != nullptr) {
        base_input = ExecuteExecNode(state, *peeled_proj->children[0]);
        EnsureHostTableUploadedToGpu(state, base_input);
        agg_input.row_count = base_input.row_count;
        agg_input.device_id = state.device_id;
        agg_input.bindings = peeled_proj->output_bindings;
        ShareFilterBitmaskMeta(base_input, agg_input);
        agg_input.columns.resize(peeled_proj->expressions.size());
        for (size_t s = 0u; s < peeled_proj->expressions.size(); ++s) {
            if (peeled_proj->expressions[s] &&
                peeled_proj->expressions[s]->return_type.id() != LogicalTypeId::STRUCT) {
                agg_input.columns[s] = EvaluateExprOnGpu(state, base_input,
                                                         *peeled_proj->expressions[s],
                                                         ExprLoweringSite::PROJECTION);
            }
        }
    } else if (precomputed_input_or_null != nullptr) {
        agg_input = ShareTable(*precomputed_input_or_null);
        base_input = ShareTable(agg_input);
    } else {
        agg_input = ExecuteExecNode(state, *node.children[0]);
        EnsureHostTableUploadedToGpu(state, agg_input);
        base_input = ShareTable(agg_input);
    }

    if (agg_input.row_count == 0ULL) {
        if (num_keys > 0u) {
            out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            return true;
        }
        out_table = DeviceTable();
        out_table.row_count = 1ULL;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        out_table.columns.reserve(num_aggs);
        for (size_t a = 0u; a < num_aggs; ++a) {
            const BoundAggregateExpression &agg =
                node.expressions[a]->Cast<BoundAggregateExpression>();
            const std::string lname = StringUtil::Lower(agg.function.name);
            if (lname == "count" || lname == "count_star") {
                out_table.columns.push_back(MakeConstantColumnOnGpu(
                    Value::BIGINT(0LL), node.output_types[a], 1ULL, state.device_id));
            } else {
                out_table.columns.push_back(
                    MakeAllNullColumnOnGpu(node.output_types[a], 1ULL, state.device_id));
            }
        }
        return true;
    }

    const DeviceTable &field_src = comp_via_proj ? base_input : agg_input;

    // Fast Path 1: Ungrouped single COUNT(DISTINCT row(a, b, ...)) -> 1 grouped_agg_v2 pass,
    // materialize_keys = false, emit BIGINT constant out_num_groups (zero D2H/H2D!).
    if (num_keys == 0u && num_aggs == 1u) {
        DeviceTable work;
        work.row_count = field_src.row_count;
        work.device_id = state.device_id;
        ShareFilterBitmaskMeta(field_src, work);
        if (comp_filter != nullptr) {
            DeviceColumn fbool =
                EvaluateExprOnGpu(state, agg_input, *comp_filter, ExprLoweringSite::AGG_INPUT);
            if (fbool.dtype != TENZZA_DTYPE_BOOL) {
                fbool = CastColumnOnGpu(state, fbool, LogicalType::BOOLEAN);
            }
            DeviceBuffer fbits = PackBoolColumnToBitmaskOnGpu(fbool, state.device_id);
            if (work.has_filter_bitmask && !work.filter_bitmask.Empty()) {
                work.filter_bitmask = IntersectBitmasksOnGpu(work.filter_bitmask, fbits,
                                                             work.row_count, state.device_id);
            } else {
                work.filter_bitmask = std::move(fbits);
                work.has_filter_bitmask = true;
            }
            work.has_filter_surviving_count = false;
        }
        work.columns.reserve(M);
        std::vector<TenzzaAggKeySpec> kspecs(M);
        for (size_t i = 0u; i < M; ++i) {
            DeviceColumn fc =
                EvaluateExprOnGpu(state, field_src, *comp_fields[i], ExprLoweringSite::GROUP_BY_KEY);
            work.columns.push_back(MakeTemporalComparisonKey(state, fc));
            std::memset(&kspecs[i], 0, sizeof(TenzzaAggKeySpec));
            kspecs[i].col_idx = static_cast<uint32_t>(i);
        }
        std::vector<TenzzaAggSpec> aspecs(1u);
        std::memset(&aspecs[0], 0, sizeof(TenzzaAggSpec));
        aspecs[0].agg_op = TENZZA_AGG_OP_COUNT_STAR;
        std::vector<LogicalType> atypes(1u, LogicalType::BIGINT);
        std::vector<TenzzaDType> adtypes(1u, TENZZA_DTYPE_I64);
        std::vector<uint64_t> avcaps(1u, 0ULL);

        GroupedAggExecOptions fp1_opts;
        const ExecNode *fp1_child =
            (comp_via_proj && peeled_proj != nullptr)
                ? peeled_proj->children[0].get()
                : ((!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr);
        const uint64_t fp1_rows =
            (work.has_filter_bitmask && work.has_filter_surviving_count &&
             work.filter_surviving_count <= work.row_count)
                ? work.filter_surviving_count
                : work.row_count;
        fp1_opts.estimated_ndv = EstimateKeyExprsNdv(state, fp1_child, comp_fields, fp1_rows, 0ULL);
        if (fp1_rows >= 1048576ULL && M >= 2u &&
            (fp1_opts.estimated_ndv == 0ULL || fp1_opts.estimated_ndv > 1024ULL)) {
            fp1_opts.estimated_ndv = std::max<uint64_t>(fp1_opts.estimated_ndv, fp1_rows / 4ULL);
        }

        DeviceBuffer d_rep;
        std::vector<DeviceColumn> out_k, out_a;
        TenzzaAggResultDesc res_desc;
        std::memset(&res_desc, 0, sizeof(res_desc));
        RunGroupedAggWithRetry(state, work, kspecs, aspecs, atypes, adtypes, avcaps,
                               TENZZA_AGG_VARIANT_AUTO, /*materialize_keys=*/false, &fp1_opts, d_rep,
                               out_k, out_a, res_desc);
        out_table = DeviceTable();
        out_table.row_count = 1ULL;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        out_table.columns.push_back(MakeConstantColumnOnGpu(
            Value::BIGINT(static_cast<int64_t>(res_desc.out_num_groups)), node.output_types[0],
            1ULL, state.device_id));
        return true;
    }

    // Fast Path 2a: Grouped/multi-agg 2-field packable fixed tuple -> single-pass U64 distinct!
    // Defer to ExecuteAggregateNodeImpl's single-pass U64 packer when !comp_via_proj and m == 2
    // and both fields are <=32-bit fixed ints/dates (avoids 2-stage hash when 1 pass suffices).
    std::vector<DeviceColumn> eval_fields;
    eval_fields.reserve(M);
    for (size_t i = 0u; i < M; ++i) {
        DeviceColumn fc =
            EvaluateExprOnGpu(state, field_src, *comp_fields[i], ExprLoweringSite::GROUP_BY_KEY);
        eval_fields.push_back(MakeTemporalComparisonKey(state, fc));
    }
    if (!comp_via_proj && M == 2u) {
        DeviceColumn packed_u64;
        if (TryPackTwoFieldStructToU64OnGpu(state, eval_fields[0], eval_fields[1], packed_u64)) {
            return false; // Single-pass ExecuteAggregateNodeImpl handles packed U64 directly.
        }
    }

    // Fast Path 2b: General 2-stage grouped_agg_v2 on keys = [g..., a, b, ...] -> [g...].
    DeviceTable s1_work;
    s1_work.row_count = agg_input.row_count;
    s1_work.device_id = state.device_id;
    ShareFilterBitmaskMeta(agg_input, s1_work);
    s1_work.columns.reserve(num_keys + M + num_aggs);

    std::vector<TenzzaAggKeySpec> s1_kspecs(num_keys + M);
    for (size_t k = 0u; k < num_keys; ++k) {
        DeviceColumn kc =
            EvaluateExprOnGpu(state, agg_input, *node.groups[k], ExprLoweringSite::GROUP_BY_KEY);
        s1_work.columns.push_back(MakeTemporalComparisonKey(state, kc));
        std::memset(&s1_kspecs[k], 0, sizeof(TenzzaAggKeySpec));
        s1_kspecs[k].col_idx = static_cast<uint32_t>(k);
    }
    for (size_t i = 0u; i < M; ++i) {
        s1_work.columns.push_back(std::move(eval_fields[i]));
        std::memset(&s1_kspecs[num_keys + i], 0, sizeof(TenzzaAggKeySpec));
        s1_kspecs[num_keys + i].col_idx = static_cast<uint32_t>(num_keys + i);
    }

    std::vector<TenzzaAggSpec> s1_aspecs;
    std::vector<LogicalType> s1_atypes;
    std::vector<TenzzaDType> s1_adtypes;
    std::vector<uint64_t> s1_avcaps;
    std::vector<size_t> sib_to_s1_agg(num_aggs, 0u);
    std::vector<int32_t> s2_rollup_ops(num_aggs, TENZZA_AGG_OP_COUNT_STAR);
    for (size_t a = 0u; a < num_aggs; ++a) {
        if (a == comp_agg_idx) continue;
        const BoundAggregateExpression &agg =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        const std::string lname = StringUtil::Lower(agg.function.name);
        TenzzaAggSpec as;
        std::memset(&as, 0, sizeof(as));
        LogicalType at = agg.return_type;
        TenzzaDType adt = TENZZA_DTYPE_I64;
        uint64_t vcap = 0ULL;
        if (lname == "count_star" || (lname == "count" && agg.children.empty())) {
            as.agg_op = TENZZA_AGG_OP_COUNT_STAR; at = LogicalType::BIGINT; adt = TENZZA_DTYPE_I64;
            s2_rollup_ops[a] = TENZZA_AGG_OP_SUM_I128;
        } else if (lname == "count") {
            as.agg_op = TENZZA_AGG_OP_COUNT; at = LogicalType::BIGINT; adt = TENZZA_DTYPE_I64;
            DeviceColumn vc = EvaluateExprOnGpu(state, agg_input, *agg.children[0], ExprLoweringSite::AGG_INPUT);
            as.value_col_idx = static_cast<uint32_t>(s1_work.columns.size());
            s1_work.columns.push_back(std::move(vc));
            s2_rollup_ops[a] = TENZZA_AGG_OP_SUM_I128;
        } else if (lname == "sum" || lname == "sum_no_overflow") {
            DeviceColumn vc = EvaluateExprOnGpu(state, agg_input, *agg.children[0], ExprLoweringSite::AGG_INPUT);
            const bool is_f = (agg.return_type.id() == LogicalTypeId::DOUBLE ||
                               agg.return_type.id() == LogicalTypeId::FLOAT);
            if (is_f && vc.logical_type.id() == LogicalTypeId::DECIMAL &&
                DecimalType::GetScale(vc.logical_type) > 0u) {
                vc = CastColumnOnGpu(state, vc, LogicalType::DOUBLE);
            }
            as.agg_op = is_f ? TENZZA_AGG_OP_SUM_F64 : TENZZA_AGG_OP_SUM_I128;
            at = is_f ? LogicalType::DOUBLE : LogicalType::HUGEINT;
            adt = is_f ? TENZZA_DTYPE_F64 : TENZZA_DTYPE_I128;
            as.value_col_idx = static_cast<uint32_t>(s1_work.columns.size());
            s1_work.columns.push_back(std::move(vc));
            s2_rollup_ops[a] = static_cast<int32_t>(as.agg_op);
        } else {
            as.agg_op = (lname == "min") ? TENZZA_AGG_OP_MIN : TENZZA_AGG_OP_MAX;
            if (!TryMapLogicalTypeToBridgeDType(agg.return_type, adt)) return false;
            DeviceColumn vc = EvaluateExprOnGpu(state, agg_input, *agg.children[0], ExprLoweringSite::AGG_INPUT);
            if (adt == TENZZA_DTYPE_VARCHAR) {
                vcap = vc.IsStoreRef() ? 0ULL : std::max<uint64_t>(16ULL, vc.byte_count);
            }
            as.value_col_idx = static_cast<uint32_t>(s1_work.columns.size());
            s1_work.columns.push_back(std::move(vc));
            s2_rollup_ops[a] = static_cast<int32_t>(as.agg_op);
        }
        sib_to_s1_agg[a] = s1_aspecs.size();
        s1_aspecs.push_back(as);
        s1_atypes.push_back(at);
        s1_adtypes.push_back(adt);
        s1_avcaps.push_back(vcap);
    }
    if (s1_aspecs.empty()) {
        TenzzaAggSpec dummy;
        std::memset(&dummy, 0, sizeof(dummy));
        dummy.agg_op = TENZZA_AGG_OP_COUNT_STAR;
        s1_aspecs.push_back(dummy);
        s1_atypes.push_back(LogicalType::BIGINT);
        s1_adtypes.push_back(TENZZA_DTYPE_I64);
        s1_avcaps.push_back(0ULL);
    }

    GroupedAggExecOptions s1_opts;
    const uint64_t s1_rows =
        (s1_work.has_filter_bitmask && s1_work.has_filter_surviving_count &&
         s1_work.filter_surviving_count <= s1_work.row_count)
            ? s1_work.filter_surviving_count
            : s1_work.row_count;
    const ExecNode *s1_fchild =
        (comp_via_proj && peeled_proj != nullptr)
            ? peeled_proj->children[0].get()
            : ((!node.children.empty() && node.children[0]) ? node.children[0].get() : nullptr);
    const uint64_t est_comp_ndv = EstimateKeyExprsNdv(state, s1_fchild, comp_fields, s1_rows, 0ULL);
    const uint64_t est_grp_ndv =
        (num_keys > 0u) ? EstimateGroupedAggNdv(state, node, s1_rows) : 1ULL;
    s1_opts.estimated_ndv = std::max<uint64_t>(est_comp_ndv, est_grp_ndv);
    if (s1_rows >= 1048576ULL && M >= 2u &&
        (s1_opts.estimated_ndv == 0ULL || s1_opts.estimated_ndv > 1024ULL)) {
        s1_opts.estimated_ndv = std::max<uint64_t>(s1_opts.estimated_ndv, s1_rows / 4ULL);
    }

    DeviceBuffer s1_rep;
    std::vector<DeviceColumn> s1_out_k, s1_out_a;
    TenzzaAggResultDesc s1_res;
    std::memset(&s1_res, 0, sizeof(s1_res));
    RunGroupedAggWithRetry(state, s1_work, s1_kspecs, s1_aspecs, s1_atypes, s1_adtypes, s1_avcaps,
                           TENZZA_AGG_VARIANT_AUTO, /*materialize_keys=*/(num_keys > 0u), &s1_opts,
                           s1_rep, s1_out_k, s1_out_a, s1_res);

    const uint64_t s1_groups = s1_res.out_num_groups;
    if (s1_groups == 0ULL) {
        if (num_keys > 0u) {
            out_table = MakeEmptyTableFromSchema(node.output_types, node.output_bindings,
                                                 state.device_id);
            return true;
        }
        out_table = DeviceTable();
        out_table.row_count = 1ULL;
        out_table.device_id = state.device_id;
        out_table.bindings = node.output_bindings;
        for (size_t a = 0u; a < num_aggs; ++a) {
            const std::string lname =
                StringUtil::Lower(node.expressions[a]->Cast<BoundAggregateExpression>().function.name);
            if (lname == "count" || lname == "count_star") {
                out_table.columns.push_back(MakeConstantColumnOnGpu(
                    Value::BIGINT(0LL), node.output_types[a], 1ULL, state.device_id));
            } else {
                out_table.columns.push_back(
                    MakeAllNullColumnOnGpu(node.output_types[a], 1ULL, state.device_id));
            }
        }
        return true;
    }

    // Stage 2: roll up [g...] -> COUNT_STAR for composite distinct + rolled-up siblings.
    DeviceTable s2_work;
    s2_work.row_count = s1_groups;
    s2_work.device_id = state.device_id;
    std::vector<TenzzaAggKeySpec> s2_kspecs(num_keys);
    for (size_t k = 0u; k < num_keys; ++k) {
        s2_work.columns.push_back(std::move(s1_out_k[k]));
        std::memset(&s2_kspecs[k], 0, sizeof(TenzzaAggKeySpec));
        s2_kspecs[k].col_idx = static_cast<uint32_t>(k);
    }
    const size_t s2_agg_base = s2_work.columns.size();
    for (size_t i = 0u; i < s1_out_a.size(); ++i) {
        s2_work.columns.push_back(std::move(s1_out_a[i]));
    }
    std::vector<TenzzaAggSpec> s2_aspecs(num_aggs);
    std::vector<LogicalType> s2_atypes(num_aggs);
    std::vector<TenzzaDType> s2_adtypes(num_aggs);
    std::vector<uint64_t> s2_avcaps(num_aggs, 0ULL);
    for (size_t a = 0u; a < num_aggs; ++a) {
        std::memset(&s2_aspecs[a], 0, sizeof(TenzzaAggSpec));
        if (a == comp_agg_idx) {
            s2_aspecs[a].agg_op = TENZZA_AGG_OP_COUNT_STAR;
            s2_atypes[a] = LogicalType::BIGINT;
            s2_adtypes[a] = TENZZA_DTYPE_I64;
        } else {
            const size_t si = sib_to_s1_agg[a];
            s2_aspecs[a].agg_op = static_cast<int32_t>(s2_rollup_ops[a]);
            s2_aspecs[a].value_col_idx = static_cast<uint32_t>(s2_agg_base + si);
            s2_atypes[a] = (s2_rollup_ops[a] == TENZZA_AGG_OP_SUM_I128)
                               ? LogicalType::HUGEINT
                               : s1_atypes[si];
            s2_adtypes[a] = (s2_rollup_ops[a] == TENZZA_AGG_OP_SUM_I128)
                                ? TENZZA_DTYPE_I128
                                : s1_adtypes[si];
            if (s2_adtypes[a] == TENZZA_DTYPE_VARCHAR) {
                s2_avcaps[a] = std::max<uint64_t>(16ULL, s2_work.columns[s2_agg_base + si].byte_count);
            }
        }
    }

    GroupedAggExecOptions s2_opts;
    s2_opts.estimated_ndv =
        std::min<uint64_t>(s1_groups, EstimateGroupedAggNdv(state, node, s1_groups));

    DeviceBuffer s2_rep;
    std::vector<DeviceColumn> s2_out_k, s2_out_a;
    TenzzaAggResultDesc s2_res;
    std::memset(&s2_res, 0, sizeof(s2_res));
    RunGroupedAggWithRetry(state, s2_work, s2_kspecs, s2_aspecs, s2_atypes, s2_adtypes, s2_avcaps,
                           TENZZA_AGG_VARIANT_AUTO, /*materialize_keys=*/true, &s2_opts, s2_rep,
                           s2_out_k, s2_out_a, s2_res);

    out_table = DeviceTable();
    out_table.row_count = s2_res.out_num_groups;
    out_table.device_id = state.device_id;
    out_table.bindings = node.output_bindings;
    out_table.columns.reserve(num_keys + num_aggs);
    for (size_t k = 0u; k < num_keys; ++k) {
        DeviceColumn kc = std::move(s2_out_k[k]);
        if (k < node.output_types.size() && kc.logical_type != node.output_types[k]) {
            kc = CastColumnOnGpu(state, kc, node.output_types[k]);
        }
        out_table.columns.push_back(std::move(kc));
    }
    for (size_t a = 0u; a < num_aggs; ++a) {
        DeviceColumn ac = std::move(s2_out_a[a]);
        const LogicalType &target_t = node.output_types[num_keys + a];
        TenzzaDType target_dt = ac.dtype;
        TryMapLogicalTypeToBridgeDType(target_t, target_dt);
        if (ac.dtype != target_dt) {
            ac = CastColumnOnGpu(state, ac, target_t);
        } else {
            ac.logical_type = target_t;
        }
        out_table.columns.push_back(std::move(ac));
    }
    return true;
}

} // namespace ops_detail

} // namespace tenzza
} // namespace duckdb
