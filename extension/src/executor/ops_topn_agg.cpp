// SPDX-License-Identifier: Apache-2.0
// Fused bounded Top-N over Aggregate (`agg.a7_bloom_topk`) and
// HAVING residual lazy-bitmask SortV2 Top-N late-materialization.
// Strict -std=c++11; ZERO SC-07 tier-flag tokens; ZERO SC-08 raw function.name lowering.

#include "executor/ops_internal.hpp"
#include "executor/dag_cte_cache.hpp"
#include "executor/operators/agg_sink.hpp"
#include "executor/operators/scan_source.hpp"
#include "executor/ops_window_partitioned.hpp"
#include "abi/ops_dispatch.hpp"
#include "abi/primitives_loader.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/expr_ast_analysis.hpp"
#include "planner/expr_program_lowerer.hpp"
#include "planner/fragment_tpch_ops.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/exception/conversion_exception.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace duckdb {
namespace tenzza {

using namespace ops_detail;

namespace {

static const size_t kMaxHavingTopNProjDepth = 4u;
static const size_t kMaxHavingTopNInlinedNodes = 256u;

inline uint32_t BuildSortOrderFlags(const ExecOrderSpec &ord) {
    return ((ord.type == OrderType::DESCENDING) ? TENZZA_ORDER_DESC : TENZZA_ORDER_ASC) |
           ((ord.null_order == OrderByNullType::NULLS_LAST || ord.null_order == OrderByNullType::ORDER_DEFAULT) ? TENZZA_ORDER_NULLS_LAST : TENZZA_ORDER_NULLS_FIRST);
}
inline TenzzaSortPlanDesc BuildTopNSortPlanDesc(const std::vector<TenzzaSortKeySpec> &kspecs, uint64_t limit_k, uint64_t offset_m = 0ULL) {
    TenzzaSortPlanDesc plan{}; plan.num_keys = static_cast<uint32_t>(kspecs.size()); plan.stable_tiebreak = 1u;
    plan.has_limit = 1u; plan.limit_k = limit_k; plan.offset_m = offset_m; plan.keys = kspecs.empty() ? nullptr : &kspecs[0]; return plan;
}
inline DeviceTable ApplyProjectionMapOrRebind(DeviceTable &&stage, const vector<idx_t> &proj_map, const vector<ColumnBinding> &out_bindings, int32_t device_id) {
    if (proj_map.empty()) { stage.bindings = out_bindings; return std::move(stage); }
    DeviceTable mapped; mapped.row_count = stage.row_count; mapped.device_id = device_id; mapped.bindings = out_bindings; mapped.columns.reserve(proj_map.size());
    for (size_t i = 0u; i < proj_map.size(); ++i) mapped.columns.push_back(ShareColumn(stage.columns[proj_map[i]]));
    return mapped;
}
inline DeviceTable ApplyProjChain(ExecRuntimeState &state, const std::vector<const ExecNode *> &projs, DeviceTable stage, bool upload_each = false) {
    for (size_t p = projs.size(); p > 0u; --p) { stage = ApplyProjectionOnTable(state, *projs[p - 1u], stage); if (upload_each) EnsureHostTableUploadedToGpu(state, stage); }
    return stage;
}
inline DeviceColumn EvalFilterPredBoolOnGpu(ExecRuntimeState &state, const DeviceTable &tbl, const vector<unique_ptr<Expression>> &exprs) {
    DeviceColumn pred = EvaluateConjunctionOnGpu(state, tbl, exprs, ExprLoweringSite::WHERE_FILTER);
    if (pred.IsStoreRef()) EnsureFlatOnGpu(pred, state.device_id);
    if (pred.dtype != TENZZA_DTYPE_BOOL) pred = CastColumnOnGpu(state, pred, LogicalType::BOOLEAN);
    return pred;
}

inline bool IsNodeCteCachedTopNAgg(const ExecRuntimeState &state, const ExecNode &node) {
    return state.dag_cte_cache != nullptr && state.dag_cte_cache->FindBinding(node) != nullptr;
}

bool AnyPostAggProjMayThrow(ClientContext &client, const ExecNode &agg_node,
                            const std::vector<const ExecNode *> &lower_projs,
                            const ExecNode *having_filter,
                            const std::vector<const ExecNode *> &upper_projs) {
    if (lower_projs.empty() && upper_projs.empty()) return false;
    std::unordered_map<size_t, ast_analysis::ExactSignedIntBounds> bounds;
    ast_analysis::CollectTzdbAggGroupBoundsAst(&client, agg_node, bounds);
    vector<ColumnBinding> cur_binds = agg_node.output_bindings;
    if (ast_analysis::ProjChainMayThrowWithBoundsAst(lower_projs, bounds, cur_binds)) return true;
    if (having_filter) ast_analysis::RemapBoundsThroughFilterAst(*having_filter, bounds, cur_binds);
    return ast_analysis::ProjChainMayThrowWithBoundsAst(upper_projs, bounds, cur_binds);
}

bool IsNonScanPipelineBreakerChild(const ExecNode *node) {
    const ExecNode *cur = node;
    for (size_t d = 0u; cur && d < 16u; ++d) {
        if (cur->kind == ExecNodeKind::PROJECTION || cur->kind == ExecNodeKind::FILTER) {
            if (cur->children.size() != 1u || !cur->children[0]) return false;
            cur = cur->children[0].get();
            continue;
        }
        return cur->kind != ExecNodeKind::SEQ_SCAN &&
               cur->kind != ExecNodeKind::DIRECT_STORAGE_SCAN &&
               cur->kind != ExecNodeKind::CHUNK_GET &&
               cur->kind != ExecNodeKind::DUMMY_SCAN &&
               cur->kind != ExecNodeKind::EMPTY_RESULT &&
               cur->kind != ExecNodeKind::EXPRESSION_GET &&
               cur->kind != ExecNodeKind::DELIM_GET;
    }
    return false;
}

uint64_t ExtractHavingMinCountMultiProj(const ExecNode &agg_node, const std::vector<const ExecNode *> &lower_projs,
                                        const vector<unique_ptr<Expression>> &filter_exprs) {
    if (lower_projs.empty()) return ExtractHavingMinGroupCount(agg_node, nullptr, filter_exprs);
    if (lower_projs.size() == 1u) return ExtractHavingMinGroupCount(agg_node, lower_projs[0], filter_exprs);
    vector<unique_ptr<Expression>> inlined;
    for (size_t i = 0u; i < filter_exprs.size(); ++i) {
        if (!filter_exprs[i]) continue;
        unique_ptr<Expression> cp = filter_exprs[i]->Copy(); size_t budget = kMaxHavingTopNInlinedNodes; bool ok = true;
        for (size_t p = 0u; p + 1u < lower_projs.size() && ok; ++p) ok = ast_analysis::InlineSingleProjLayer(cp, *lower_projs[p], nullptr, nullptr, nullptr, &budget, false);
        if (ok) inlined.push_back(std::move(cp));
    }
    return ExtractHavingMinGroupCount(agg_node, lower_projs.back(), inlined);
}

DeviceTable ApplyHavingFilterOnTable(ExecRuntimeState &state, const ExecNode &having_filter, DeviceTable input) {
    if (input.row_count == 0ULL) return MakeEmptyTableFromSchema(having_filter.output_types, having_filter.output_bindings, state.device_id);
    if (!having_filter.expressions.empty()) {
        EnsureHostTableUploadedToGpu(state, input);
        DeviceColumn pred = EvalFilterPredBoolOnGpu(state, input, having_filter.expressions);
        DeviceBuffer d_ids(input.row_count * sizeof(uint32_t), state.device_id); uint64_t surv = 0ULL;
        CheckPrimStatus(GetPrimitivesApi().select_nonzero(pred.data.As<uint8_t>(), pred.has_nulls ? pred.valid_bits.As<uint64_t>() : nullptr,
                                                          input.row_count, d_ids.As<uint32_t>(), &surv, state.device_id), "ApplyHavingFilterOnTable:select_nonzero");
        state.RecordKernelLaunch(1ULL);
        if (surv == 0ULL) return MakeEmptyTableFromSchema(having_filter.output_types, having_filter.output_bindings, state.device_id);
        if (surv < input.row_count) input = GatherTable(input, d_ids.As<int32_t>(), surv, false, state.device_id);
    }
    return ApplyProjectionMapOrRebind(std::move(input), having_filter.projection_map, having_filter.output_bindings, state.device_id);
}

bool ExecuteHavingResidualTopNFused(ExecRuntimeState &state, const ExecNode &topn_node, const std::vector<const ExecNode *> &upper_projs,
                                    const ExecNode &having_filter, const std::vector<const ExecNode *> &lower_projs,
                                    const ExecNode &agg_node, uint64_t min_cnt, DeviceTable &out_table) {
    if (topn_node.orders.size() > TENZZA_SORT_MAX_KEYS) return false;
    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t offset_m = (topn_node.has_offset && topn_node.offset_val > 0LL) ? static_cast<uint64_t>(topn_node.offset_val) : 0ULL;
    auto return_empty = [&]() -> bool { out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id); return true; };

    GroupedAggExecOptions agg_opts; agg_opts.min_group_count = min_cnt; agg_opts.has_limit = false;
    if (AnyPostAggProjMayThrow(state.exec_ctx.client, agg_node, lower_projs, nullptr, {})) agg_opts.min_group_count = 0ULL;
    DeviceTable stage = ExecuteAggregateNodeImpl(state, agg_node, &agg_opts);
    if (stage.row_count == 0ULL) return return_empty();
    EnsureHostTableUploadedToGpu(state, stage);
    if (stage.has_filter_bitmask) { EnsureCompactedOnGpu(stage, state.device_id); if (stage.row_count == 0ULL) return return_empty(); }
    stage = ApplyProjChain(state, lower_projs, std::move(stage), true);

    DeviceBuffer d_having_bits; bool has_having_mask = false, have_surv_cnt = false; uint64_t surv_groups = stage.row_count;
    if (!having_filter.expressions.empty()) {
        DeviceColumn pred = EvalFilterPredBoolOnGpu(state, stage, having_filter.expressions);
        d_having_bits = PackBoolColumnToBitmaskOnGpu(pred, state.device_id); state.RecordKernelLaunch(1ULL); has_having_mask = true;
        have_surv_cnt = CountBitmaskSetBitsOnGpu(state, d_having_bits, stage.row_count, surv_groups);
        if (have_surv_cnt && surv_groups == 0ULL) return return_empty();
    }
    for (size_t i = 0u; i < having_filter.projection_map.size(); ++i) if (having_filter.projection_map[i] >= stage.columns.size()) return false;
    DeviceTable post_having = ApplyProjectionMapOrRebind(std::move(stage), having_filter.projection_map, having_filter.output_bindings, state.device_id);

    auto fallback_compacted_topn = [&]() -> bool {
        DeviceTable cur_tbl;
        if (has_having_mask) {
            DeviceBuffer d_surv(std::max<uint64_t>(1ULL, have_surv_cnt ? surv_groups : post_having.row_count) * sizeof(uint32_t), state.device_id); uint64_t actual_surv = 0ULL;
            CheckPrimStatus(GetPrimitivesApi().select_nonzero(nullptr, d_having_bits.As<uint64_t>(), post_having.row_count, d_surv.As<uint32_t>(), &actual_surv, state.device_id),
                            "ExecuteHavingResidualTopNFused:fallback_compact");
            state.RecordKernelLaunch(1ULL); if (actual_surv == 0ULL) return return_empty();
            cur_tbl = GatherTable(post_having, d_surv.As<int32_t>(), actual_surv, false, state.device_id); cur_tbl.bindings = post_having.bindings;
        } else cur_tbl = std::move(post_having);
        out_table = ExecuteSortOrTopNOnTable(state, topn_node, ApplyProjChain(state, upper_projs, std::move(cur_tbl))); return true;
    };

    bool has_throwing_upper_ord = false;
    if (!ast_analysis::CanDeferUpperProjsForTopN(topn_node, upper_projs, has_throwing_upper_ord)) return fallback_compacted_topn();

    vector<LogicalType> ph_types; ph_types.reserve(post_having.columns.size());
    for (size_t c = 0u; c < post_having.columns.size(); ++c) ph_types.push_back(post_having.columns[c].logical_type);
    vector<unique_ptr<Expression>> inlined_orders; bool any_expr_ord = false;
    for (size_t k = 0u; k < topn_node.orders.size(); ++k) {
        if (!topn_node.orders[k].expression || ExprContainsErrorFunction(*topn_node.orders[k].expression) ||
            topn_node.orders[k].expression->return_type.id() == LogicalTypeId::INTERVAL ||
            topn_node.orders[k].expression->return_type.id() == LogicalTypeId::TIME_TZ) return fallback_compacted_topn();
        unique_ptr<Expression> cp = topn_node.orders[k].expression->Copy(); size_t budget = kMaxHavingTopNInlinedNodes;
        for (size_t p = 0u; p < upper_projs.size(); ++p)
            if (!ast_analysis::InlineSingleProjLayer(cp, *upper_projs[p], nullptr, nullptr, nullptr, &budget, false)) return fallback_compacted_topn();
        if (!ast_analysis::NormalizeBoundRefsToColRefs(cp, ph_types, post_having.bindings) || cp->IsVolatile() || cp->HasSubquery() || ExprContainsErrorFunction(*cp)) return fallback_compacted_topn();
        CheckNonBinaryCollationOrThrow(*cp);
        idx_t slot = 0;
        if (cp->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
            !post_having.FindColumnByBinding(cp->Cast<BoundColumnRefExpression>().binding, slot) ||
            slot >= post_having.columns.size() || post_having.columns[slot].logical_type != cp->return_type) any_expr_ord = true;
        inlined_orders.push_back(std::move(cp));
    }

    const uint64_t eff_groups = have_surv_cnt ? surv_groups : post_having.row_count;
    const uint64_t out_cap = (limit_k == 0ULL || offset_m >= eff_groups) ? 0ULL : std::min<uint64_t>(limit_k, eff_groups - offset_m);
    if (out_cap == 0ULL) return has_throwing_upper_ord ? fallback_compacted_topn() : return_empty();

    const uint64_t *d_mask_ptr = has_having_mask ? d_having_bits.As<uint64_t>() : nullptr;
    DeviceBuffer d_win_ids(out_cap * sizeof(uint32_t), state.device_id); uint64_t out_count = 0ULL; bool sorted_ok = false;
    auto check_sort_rc = [&](int32_t rc) -> bool {
        if (rc == TENZZA_ERR_CANCELLED) throw InterruptException();
        if (rc != TENZZA_SORT_OK) return false;
        state.RecordVariant("sort.v2_topn_gpu", "sort_v2_topn"); state.RecordKernelLaunch(1ULL); return true;
    };

    if (any_expr_ord && GetNativeAnalyticalApi().HasSortMultiKeyExprFiltered() && post_having.columns.size() <= 255u) {
        const size_t nkeys = inlined_orders.size();
        std::vector<TenzzaDType> ph_dtypes(post_having.columns.size()); std::vector<uint8_t> ph_nested(post_having.columns.size(), 0u), col_in_expr(post_having.columns.size(), 0u);
        for (size_t c = 0u; c < post_having.columns.size(); ++c) { ph_dtypes[c] = post_having.columns[c].dtype; ph_nested[c] = post_having.columns[c].IsNativeNested() ? 1u : 0u; }
        std::vector<TenzzaSortKeySpec> kspecs(nkeys); std::vector<LoweredExprProgram> progs(nkeys); std::vector<uint8_t> is_ek(nkeys, 0u);
        std::vector<idx_t> dummy_slots; std::unordered_map<idx_t, uint32_t> dummy_map; bool lower_ok = true;
        for (size_t k = 0u; k < nkeys && lower_ok; ++k) {
            std::memset(&kspecs[k], 0, sizeof(TenzzaSortKeySpec)); kspecs[k].order_flags = BuildSortOrderFlags(topn_node.orders[k]);
            idx_t dslot = 0;
            if (inlined_orders[k]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
                post_having.FindColumnByBinding(inlined_orders[k]->Cast<BoundColumnRefExpression>().binding, dslot) &&
                dslot < post_having.columns.size() && post_having.columns[dslot].logical_type == inlined_orders[k]->return_type) { kspecs[k].col_idx = static_cast<uint32_t>(dslot); continue; }
            if (ast_analysis::TryLowerOrderExprToCompactProgram(*inlined_orders[k], post_having.bindings, ph_dtypes, ph_nested, false, dummy_slots, dummy_map, &col_in_expr, progs[k])) is_ek[k] = 1u;
            else lower_ok = false;
        }
        bool views_ok = lower_ok;
        for (size_t c = 0u; views_ok && c < post_having.columns.size(); ++c) {
            if (post_having.columns[c].IsNativeNested()) views_ok = false;
            else if (col_in_expr[c] && (post_having.columns[c].IsTransientDict() || post_having.columns[c].IsIndexedStoreRef())) EnsureFlatOnGpu(post_having.columns[c], state.device_id);
        }
        if (views_ok) {
            std::vector<TenzzaColumnView> pviews; const TenzzaTableDesc pdesc = BuildSortOrKeyTableDescFlexSafe(post_having, state.device_id, pviews);
            std::vector<const TenzzaExprProgramDesc *> pptrs(nkeys, nullptr); for (size_t k = 0u; k < nkeys; ++k) if (is_ek[k]) pptrs[k] = &progs[k].program;
            const TenzzaSortPlanDesc splan = BuildTopNSortPlanDesc(kspecs, out_cap, offset_m);
            sorted_ok = check_sort_rc(TryDispatchSortMultiKeyExprFiltered(pdesc, splan, &pptrs[0], d_mask_ptr, d_win_ids.As<uint32_t>(), &out_count, state.device_id));
        }
    }

    const SortV2FilteredApi &fapi = GetSortV2FilteredApi();
    if (!sorted_ok && fapi.Available()) {
        DeviceTable key_table; key_table.row_count = post_having.row_count; key_table.device_id = state.device_id;
        std::vector<TenzzaSortKeySpec> kspecs; bool keys_ok = true;
        try {
            for (size_t k = 0u; k < inlined_orders.size(); ++k) {
                TenzzaSortKeySpec ks{}; ks.col_idx = static_cast<uint32_t>(key_table.columns.size()); ks.order_flags = BuildSortOrderFlags(topn_node.orders[k]);
                key_table.columns.push_back(EvaluateExprOnGpu(state, post_having, *inlined_orders[k], ExprLoweringSite::PROJECTION)); kspecs.push_back(ks);
            }
        } catch (const OutOfRangeException &) { keys_ok = false; } catch (const ConversionException &) { keys_ok = false; } catch (const InvalidInputException &) { keys_ok = false; }
        if (keys_ok) {
            std::vector<TenzzaColumnView> kviews; const TenzzaTableDesc kdesc = BuildSortOrKeyTableDescFlexSafe(key_table, state.device_id, kviews);
            const TenzzaSortPlanDesc splan = BuildTopNSortPlanDesc(kspecs, out_cap, offset_m);
            sorted_ok = check_sort_rc(fapi.multi_key_filtered(&kdesc, &splan, d_mask_ptr, d_win_ids.As<uint32_t>(), &out_count, state.device_id));
        }
    }
    if (!sorted_ok) return fallback_compacted_topn();
    if (out_count == 0ULL) return return_empty();

    if (upper_projs.empty()) {
        DeviceTable res; res.row_count = out_count; res.device_id = state.device_id; res.bindings = topn_node.output_bindings;
        const size_t nout = topn_node.projection_map.empty() ? post_having.columns.size() : topn_node.projection_map.size(); res.columns.reserve(nout);
        for (size_t i = 0u; i < nout; ++i) {
            const idx_t sc = topn_node.projection_map.empty() ? static_cast<idx_t>(i) : topn_node.projection_map[i];
            res.columns.push_back(GatherColumn(post_having.columns[sc], d_win_ids.As<int32_t>(), out_count, false, state.device_id));
        }
        out_table = std::move(res); return true;
    }
    DeviceTable win_tbl = GatherTable(post_having, d_win_ids.As<int32_t>(), out_count, false, state.device_id);
    win_tbl.bindings = post_having.bindings; win_tbl = ApplyProjChain(state, upper_projs, std::move(win_tbl));
    out_table = ApplyProjectionMapOrRebind(std::move(win_tbl), topn_node.projection_map, topn_node.output_bindings, state.device_id); return true;
}

bool ShouldYieldDistinctTopNToPartitioned(ExecRuntimeState &state, const ExecNode &topn_node,
                                          const std::vector<const ExecNode *> &upper_projs,
                                          const ExecNode *having_filter,
                                          const std::vector<const ExecNode *> &lower_projs,
                                          const ExecNode &agg_node) {
    if (!state.forced_variant.empty() || agg_node.children.size() != 1u || !agg_node.children[0]) return false;
    const bool agg_tier1 = agg_sink_detail::IsAggTier1Base(state, &agg_node.phys_plan);
    bool has_dist = false, touches_v = false, has_vx = false;
    for (size_t a = 0u; a < agg_node.expressions.size(); ++a) {
        if (!agg_node.expressions[a] || agg_node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) continue;
        const auto &ba = agg_node.expressions[a]->Cast<BoundAggregateExpression>(); if (ba.IsDistinct()) has_dist = true;
        if (!has_vx && ExprHasComputedVarcharTransform(ba, false, agg_tier1)) has_vx = true;
        for (size_t c = 0u; !touches_v && c < ba.children.size(); ++c) if (ba.children[c] && ba.children[c]->return_type.id() == LogicalTypeId::VARCHAR) touches_v = true;
    }
    if (!has_dist) return false;
    for (size_t k = 0u; k < agg_node.groups.size(); ++k) {
        if (!agg_node.groups[k]) continue;
        if (agg_node.groups[k]->return_type.id() == LogicalTypeId::VARCHAR) touches_v = true;
        if (!has_vx && ExprHasComputedVarcharTransform(*agg_node.groups[k], false, agg_tier1)) has_vx = true;
    }
    const ExecNode *bc = agg_node.children[0].get();
    for (size_t bd = 0u; bc && bc->kind == ExecNodeKind::PROJECTION && bd < 4u && bc->children.size() == 1u && bc->children[0]; ++bd, bc = bc->children[0].get())
        for (size_t i = 0u; !has_vx && i < bc->expressions.size(); ++i) if (bc->expressions[i] && ExprHasComputedVarcharTransform(*bc->expressions[i], false, agg_tier1)) has_vx = true;
    if (!has_vx && !agg_tier1 && topn_node.has_limit && topn_node.limit_val > 0LL &&
        !topn_node.orders.empty() && topn_node.orders[0].expression) {
        const uint64_t lim = static_cast<uint64_t>(topn_node.limit_val);
        const uint64_t off = (topn_node.has_offset && topn_node.offset_val > 0LL) ? static_cast<uint64_t>(topn_node.offset_val) : 0ULL;
        size_t rslot = 0u;
        if (lim <= 2048ULL && off <= 2048ULL - lim &&
            ast_analysis::ResolveOrderExprToAggSlot(topn_node.orders[0].expression.get(), upper_projs, having_filter, lower_projs, agg_node, 1, rslot) &&
            rslot >= agg_node.groups.size() && (rslot - agg_node.groups.size()) < agg_node.expressions.size() &&
            agg_node.expressions[rslot - agg_node.groups.size()] &&
            agg_node.expressions[rslot - agg_node.groups.size()]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
            const auto &oa = agg_node.expressions[rslot - agg_node.groups.size()]->Cast<BoundAggregateExpression>();
            const std::string oc = CanonicalFuncName(oa);
            const OrderType ot = topn_node.orders[0].type;
            if (!oa.IsDistinct() && !oa.filter && (oc == "count_star" || oc == "count") &&
                (ot == OrderType::DESCENDING || (!having_filter && ot == OrderType::ASCENDING))) {
                return false;
            }
            if (oa.IsDistinct() && oc == "count" && !having_filter && ot == OrderType::DESCENDING &&
                !oa.children.empty() && oa.children[0] && oa.children[0]->return_type.id() != LogicalTypeId::VARCHAR) {
                return false;
            }
        }
    }
    uint64_t exact_leaf_rows = 0ULL;
#ifdef TENZZA_PACKED_VARCHAR_130
    const ExecNode *rc = agg_node.children[0].get();
    for (size_t rd = 0u; rc && rd < 8u; ++rd) {
        if (rc->kind == ExecNodeKind::SEQ_SCAN) {
            StoreScanSource src;
            if (scan_source_detail::ResolveStoreScanSourceCore(state, *rc, src)) exact_leaf_rows = src.total_rows;
            break;
        }
        if ((rc->kind != ExecNodeKind::PROJECTION && rc->kind != ExecNodeKind::FILTER) ||
            rc->children.size() != 1u || !rc->children[0]) break;
        rc = rc->children[0].get();
    }
#endif
    const uint64_t live_hr = QueryLiveArbitratorHeadroomBytes(state.device_id);
    const bool hr_known = (live_hr != plan::MemoryBoundedPolicy::kHeadroomUnknown);
    const bool tight_for_rows =
        hr_known && live_hr < plan::MemoryBoundedPolicy::kTightHeadroom7GiB &&
        (exact_leaf_rows == 0ULL || exact_leaf_rows > 16000000ULL || exact_leaf_rows > live_hr / 256ULL);
    return (has_vx && (agg_tier1 || tight_for_rows)) || (touches_v && tight_for_rows);
}

} // namespace

namespace ops_detail {

bool ExecuteTopNOverAggregate(ExecRuntimeState &state, const ExecNode &topn_node, DeviceTable &out_table) {
    if (agg_sink_detail::IsAggTier1Base(state, &topn_node.phys_plan) || topn_node.kind != ExecNodeKind::TOP_N ||
        !topn_node.has_limit || topn_node.limit_val < 0LL || topn_node.orders.empty() || topn_node.children.size() != 1u ||
        !topn_node.children[0] || state.forced_variant == "sort.v2_multi_key_gpu" || state.forced_variant == "sort.v2_topn_gpu") return false;
    int32_t forced_agg = TENZZA_AGG_VARIANT_AUTO;
    if (ParseForcedAggVariant(state.forced_variant, forced_agg) && forced_agg != TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) return false;

    std::vector<const ExecNode *> upper_projs, lower_projs; const ExecNode *having_filter = nullptr, *cur_node = topn_node.children[0].get();
    auto peel_projs = [&](std::vector<const ExecNode *> &dst) -> bool {
        while (cur_node && cur_node->kind == ExecNodeKind::PROJECTION && dst.size() < kMaxHavingTopNProjDepth) {
            if (cur_node->children.size() != 1u || !cur_node->children[0] || IsNodeCteCachedTopNAgg(state, *cur_node)) return false;
            dst.push_back(cur_node); cur_node = cur_node->children[0].get();
        }
        return true;
    };
    if (!peel_projs(upper_projs)) return false;
    if (cur_node && cur_node->kind == ExecNodeKind::FILTER) {
        if (cur_node->children.size() != 1u || !cur_node->children[0] || IsNodeCteCachedTopNAgg(state, *cur_node)) return false;
        having_filter = cur_node; cur_node = cur_node->children[0].get(); if (!peel_projs(lower_projs)) return false;
    }
    const ExecNode *agg_node = cur_node;
    if (!agg_node || agg_node->kind != ExecNodeKind::AGGREGATE || agg_node->groups.empty() || agg_node->has_extended_aggs ||
        agg_node->has_grouping_sets || agg_node->expressions.empty() || agg_node->expressions.size() > TENZZA_AGG_MAX_AGGS ||
        IsNodeCteCachedTopNAgg(state, *agg_node)) return false;
    if (AnyPostAggProjMayThrow(state.exec_ctx.client, *agg_node, lower_projs, having_filter, upper_projs)) return false;
    if (ShouldYieldDistinctTopNToPartitioned(state, topn_node, upper_projs, having_filter, lower_projs, *agg_node)) return false;

    uint64_t having_min_cnt = 0ULL; bool having_subsumed = false; uint32_t having_cs_idx = std::numeric_limits<uint32_t>::max();
    if (having_filter) {
        for (size_t fi = 0u; fi < having_filter->expressions.size(); ++fi) {
            if (!having_filter->expressions[fi]) continue;
            const Expression &fe = *having_filter->expressions[fi]; CheckNonBinaryCollationOrThrow(fe);
            if (fe.IsVolatile() || fe.HasSubquery() || ExprContainsErrorFunction(fe)) return false;
        }
        having_min_cnt = ExtractHavingMinCountMultiProj(*agg_node, lower_projs, having_filter->expressions);
        having_subsumed = having_filter->expressions.empty() ||
                          ast_analysis::IsHavingStrictlySubsumedByCountStarMin(*agg_node, lower_projs, having_filter->expressions, having_min_cnt, having_cs_idx);
    }

    const ExecOrderSpec &ord0 = topn_node.orders[0]; if (!ord0.expression) return false;
    const size_t num_keys = agg_node->groups.size(); uint32_t order_agg_idx = std::numeric_limits<uint32_t>::max(); size_t resolved_slot = 0u;
    if (ast_analysis::ResolveOrderExprToAggSlot(ord0.expression.get(), upper_projs, having_filter, lower_projs, *agg_node, 1, resolved_slot) && resolved_slot >= num_keys)
        order_agg_idx = static_cast<uint32_t>(resolved_slot - num_keys);

    auto exec_residual_having = [&]() -> bool {
        return (having_filter && forced_agg != TENZZA_AGG_VARIANT_A7_BLOOM_TOPK) &&
               ExecuteHavingResidualTopNFused(state, topn_node, upper_projs, *having_filter, lower_projs, *agg_node, having_min_cnt, out_table);
    };
    const bool having_case_a_exact = !having_filter || having_filter->expressions.empty() || (having_subsumed && order_agg_idx == having_cs_idx && ord0.type == OrderType::DESCENDING);
    if ((having_filter && !having_case_a_exact) || order_agg_idx == std::numeric_limits<uint32_t>::max()) return exec_residual_having();

    bool order_agg_never_null = false;
    if (agg_node->expressions[order_agg_idx] && agg_node->expressions[order_agg_idx]->GetExpressionClass() == ExpressionClass::BOUND_AGGREGATE) {
        const std::string oc = CanonicalFuncName(agg_node->expressions[order_agg_idx]->Cast<BoundAggregateExpression>());
        order_agg_never_null = (oc == "count_star" || oc == "count");
    }
    if ((!order_agg_never_null && ord0.null_order != OrderByNullType::NULLS_LAST && ord0.null_order != OrderByNullType::ORDER_DEFAULT) ||
        agg_node->expressions[order_agg_idx]->return_type.id() == LogicalTypeId::FLOAT) return exec_residual_having();

    const uint64_t limit_k = static_cast<uint64_t>(topn_node.limit_val);
    const uint64_t offset_m = (topn_node.has_offset && topn_node.offset_val > 0LL) ? static_cast<uint64_t>(topn_node.offset_val) : 0ULL;
    auto return_empty = [&]() -> bool { out_table = MakeEmptyTableFromSchema(topn_node.output_types, topn_node.output_bindings, state.device_id); return true; };
    if (limit_k == 0ULL) return return_empty();
    const bool multi_key = (topn_node.orders.size() > 1u);
    if (multi_key && (offset_m > 16384ULL || limit_k > 16384ULL)) return exec_residual_having();

    bool sec_tiebreak_exact = false; uint8_t sec_tb_flags = 0u, sec_tb_key_idx = 0u;
    if (topn_node.orders.size() == 2u && topn_node.orders[1].expression && num_keys <= 255u) {
        const ExecOrderSpec &ord1 = topn_node.orders[1]; size_t rk = num_keys; TenzzaDType sec_dt = TENZZA_DTYPE_I64;
        if (ast_analysis::ResolveOrderExprToAggSlot(ord1.expression.get(), upper_projs, having_filter, lower_projs, *agg_node, 0, rk) &&
            rk < num_keys && rk < agg_node->output_types.size() && ord1.expression->return_type == agg_node->output_types[rk] &&
            TryMapLogicalTypeToBridgeDType(agg_node->output_types[rk], sec_dt) && sec_dt <= TENZZA_DTYPE_VARCHAR) {
            sec_tiebreak_exact = true; sec_tb_key_idx = static_cast<uint8_t>(rk);
            sec_tb_flags = static_cast<uint8_t>(0x01u | ((ord1.type == OrderType::DESCENDING) ? 0x02u : 0u) | ((ord1.null_order == OrderByNullType::NULLS_FIRST) ? 0x04u : 0u));
        }
    }

    GroupedAggExecOptions a7_opts; a7_opts.has_limit = true; a7_opts.order_by_agg_idx = order_agg_idx;
    a7_opts.order_desc = (ord0.type == OrderType::DESCENDING); a7_opts.min_group_count = having_min_cnt;
    const uint64_t need_top = (limit_k <= std::numeric_limits<uint64_t>::max() - offset_m) ? (limit_k + offset_m) : std::numeric_limits<uint64_t>::max();
    const bool use_direct_a7_limit = !multi_key || sec_tiebreak_exact;
    const uint64_t cand_k = use_direct_a7_limit ? limit_k : std::max<uint64_t>(need_top + 256ULL, need_top * 4ULL);
    a7_opts.limit_k = cand_k; a7_opts.offset_m = use_direct_a7_limit ? offset_m : 0ULL;
    a7_opts.sec_tiebreak_flags = sec_tiebreak_exact ? sec_tb_flags : 0u; a7_opts.sec_tiebreak_key_idx = sec_tiebreak_exact ? sec_tb_key_idx : 0u;

    const std::vector<std::string> prev_variants = state.stats.executed_variants;
    const std::string prev_primary = state.stats.primary_variant, prev_family = state.stats.primary_operator_family;

    const bool reuse_breaker_child =
        !use_direct_a7_limit && agg_node->children.size() == 1u && agg_node->children[0] &&
        IsNonScanPipelineBreakerChild(agg_node->children[0].get());

    DeviceTable pre_in;
    std::unique_ptr<ScopedStoreRefPinGuard> pre_pin;
    DeviceTable agg_out;
    bool a7_overflow_fallback = false;
    if (reuse_breaker_child) {
        try {
            pre_in = ExecuteExecNode(state, *agg_node->children[0]);
            EnsureHostTableUploadedToGpu(state, pre_in);
        } catch (const FlatVarcharOverflowException &) {
            return false;
        }
        if (pre_in.row_count == 0ULL) {
            RecordEmptyGroupedAggVariant(state, &a7_opts);
            return return_empty();
        }
        pre_pin.reset(new ScopedStoreRefPinGuard(pre_in, nullptr));
        DeviceTable pre_copy = ShareTable(pre_in);
        try {
            agg_out = ExecuteAggregateNodeImpl(state, *agg_node, &a7_opts, nullptr, &pre_copy);
        } catch (const FlatVarcharOverflowException &) {
            a7_overflow_fallback = true;
        }
    } else {
        agg_out = ExecuteAggregateNodeImpl(state, *agg_node, &a7_opts, nullptr);
    }
    if (!a7_overflow_fallback && agg_out.row_count == 0ULL) return return_empty();

    auto apply_post_agg_chain = [&](DeviceTable stage) {
        stage = ApplyProjChain(state, lower_projs, std::move(stage));
        if (having_filter) stage = ApplyHavingFilterOnTable(state, *having_filter, std::move(stage));
        return ApplyProjChain(state, upper_projs, std::move(stage));
    };
    if (use_direct_a7_limit) {
        DeviceTable stage = apply_post_agg_chain(std::move(agg_out)); if (stage.row_count == 0ULL) return return_empty();
        out_table = ApplyProjectionMapOrRebind(std::move(stage), topn_node.projection_map, topn_node.output_bindings, state.device_id); return true;
    }

    bool need_exact_fallback = a7_overflow_fallback;
    if (!need_exact_fallback && agg_out.row_count >= cand_k && need_top > 0ULL && need_top < agg_out.row_count) {
        const DeviceColumn &pri_col = agg_out.columns[num_keys + order_agg_idx];
        Vector v_cut(pri_col.logical_type), v_last(pri_col.logical_type);
        DownloadColumnToVector(pri_col, need_top - 1ULL, 1ULL, state.device_id, v_cut);
        DownloadColumnToVector(pri_col, agg_out.row_count - 1ULL, 1ULL, state.device_id, v_last);
        const Value cut_val = v_cut.GetValue(0);
        const bool plateau_excluded = (having_filter && having_min_cnt > 1ULL && !cut_val.IsNull() && cut_val.GetValue<int64_t>() < static_cast<int64_t>(having_min_cnt));
        if (!plateau_excluded && ast_analysis::ValuesOrderEqual(cut_val, v_last.GetValue(0))) {
            need_exact_fallback = true;
        }
    }
    if (need_exact_fallback) {
        state.stats.executed_variants = prev_variants; state.stats.primary_variant = prev_primary; state.stats.primary_operator_family = prev_family;
        if (!reuse_breaker_child) return false;
        agg_out = ExecuteAggregateNodeImpl(state, *agg_node, nullptr, nullptr, &pre_in);
        pre_pin.reset();
        pre_in = DeviceTable();
        if (agg_out.row_count == 0ULL) return return_empty();
    } else if (reuse_breaker_child) {
        pre_pin.reset();
        pre_in = DeviceTable();
    }
    DeviceTable stage = apply_post_agg_chain(std::move(agg_out));
    if (stage.row_count == 0ULL) return return_empty();
    out_table = ExecuteSortOrTopNOnTable(state, topn_node, std::move(stage)); return true;
}

} // namespace ops_detail
} // namespace tenzza
} // namespace duckdb
