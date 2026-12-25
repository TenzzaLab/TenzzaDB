// SPDX-License-Identifier: Apache-2.0
// Phase-2 Cost-Based Selectors 3 & 5 (strict -std=c++11; ZERO executor/ includes):
//   - Selector 3: AggStrategy, Star-ZeroMat hint, & AqeFallbackPolicy agg candidates
//   - Selector 5: Top-down Pipeline Stage slicing & FusionBoundary classification
// SC-08 compliant (uses CanonicalFuncName; zero raw StringUtil::Lower on function.name).

#include "optimizer/physical/physical_plan_selector.hpp"

#include "common/duckdb_type_bridge.hpp"
#include "optimizer/cost/gpu_cost_profile.hpp"
#include "plan/func_alias_canonical.hpp"
#include "plan/memory_bounded_policy.hpp"
#include "planner/gpu_cost_model.hpp"
#include "planner/gpu_fusion_boundary_planner.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>

namespace duckdb {
namespace tenzza {
namespace physical_selectors {

namespace {

static const int kMaxAggWalkDepth = 128;

uint64_t NodeEstRows(const ExecNode &node) {
    if (node.est_stats.populated) {
        return node.est_stats.est_rows;
    }
    if (node.has_estimated_cardinality) {
        return node.estimated_cardinality;
    }
    if (node.kind == ExecNodeKind::EMPTY_RESULT) {
        return 0ULL;
    }
    if (node.kind == ExecNodeKind::DUMMY_SCAN) {
        return 1ULL;
    }
    return 65536ULL;
}

bool IsStarEquiJoinNode(const ExecNode &node) {
    if (node.kind != ExecNodeKind::COMPARISON_JOIN || node.children.size() != 2u ||
        !node.children[0] || !node.children[1] || node.join_conditions.empty() ||
        node.join_predicate != nullptr) {
        return false;
    }
    for (size_t i = 0u; i < node.join_conditions.size(); ++i) {
        const ExpressionType cmp = node.join_conditions[i].comparison;
        if (cmp != ExpressionType::COMPARE_EQUAL &&
            cmp != ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
            return false;
        }
    }
    switch (node.join_type) {
    case JoinType::INNER:
    case JoinType::SEMI:
    case JoinType::RIGHT_SEMI:
    case JoinType::ANTI:
    case JoinType::RIGHT_ANTI:
    case JoinType::LEFT:
    case JoinType::RIGHT:
    case JoinType::MARK:
        return true;
    default:
        return false;
    }
}

uint64_t PackAggBindingKey(const ColumnBinding &b) {
    return (static_cast<uint64_t>(b.table_index) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(b.column_index));
}

bool CollectAggGroupKeyBindingsRec(const Expression &expr,
                                   const std::vector<const ExecNode *> &peeled_projs,
                                   size_t proj_idx,
                                   std::unordered_set<uint64_t> &bindings_out,
                                   int depth) {
    if (depth > 32) {
        return false;
    }
    const ExpressionClass cls = expr.GetExpressionClass();
    if (cls == ExpressionClass::BOUND_CONSTANT) {
        return true;
    }
    if (cls == ExpressionClass::BOUND_COLUMN_REF) {
        const BoundColumnRefExpression &cr = expr.Cast<BoundColumnRefExpression>();
        if (cr.depth != 0) {
            return false;
        }
        for (size_t p = proj_idx; p < peeled_projs.size(); ++p) {
            const ExecNode *pn = peeled_projs[p];
            if (!pn) {
                continue;
            }
            for (size_t i = 0u; i < pn->output_bindings.size() && i < pn->expressions.size(); ++i) {
                if (pn->output_bindings[i] == cr.binding) {
                    if (!pn->expressions[i]) {
                        return false;
                    }
                    return CollectAggGroupKeyBindingsRec(*pn->expressions[i], peeled_projs, p + 1u,
                                                         bindings_out, depth + 1);
                }
            }
        }
        bindings_out.insert(PackAggBindingKey(cr.binding));
        return true;
    }
    if (cls == ExpressionClass::BOUND_REF || cls == ExpressionClass::BOUND_SUBQUERY ||
        cls == ExpressionClass::BOUND_LAMBDA || cls == ExpressionClass::BOUND_LAMBDA_REF ||
        cls == ExpressionClass::BOUND_PARAMETER) {
        return false;
    }
    bool ok = true;
    ExpressionIterator::EnumerateChildren(expr, [&](const Expression &child) {
        if (ok && !CollectAggGroupKeyBindingsRec(child, peeled_projs, proj_idx, bindings_out,
                                                 depth + 1)) {
            ok = false;
        }
    });
    return ok;
}

uint32_t EstimateAggSlotBytes(const ExecNode &node);

bool IsAggEligibleForStarZeroMatShape(const ExecNode &agg_node) {
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0] || agg_node.has_extended_aggs || agg_node.has_grouping_sets ||
        agg_node.has_agg_filters || agg_node.groups.size() > TENZZA_AGG_MAX_KEYS ||
        agg_node.expressions.empty() || agg_node.expressions.size() > TENZZA_AGG_MAX_AGGS) {
        return false;
    }
    for (size_t i = 0u; i < agg_node.extended_agg_specs.size(); ++i) {
        const ExecExtendedAggSpec &sp = agg_node.extended_agg_specs[i];
        if (sp.is_extended_op || sp.is_distinct || sp.is_quantile || sp.is_m4_general_agg) {
            return false;
        }
    }
    for (size_t i = 0u; i < agg_node.expressions.size(); ++i) {
        if (!agg_node.expressions[i] ||
            agg_node.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba =
            agg_node.expressions[i]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() || ba.filter != nullptr ||
            (ba.order_bys && !ba.order_bys->orders.empty())) {
            return false;
        }
        const std::string cname = CanonicalFuncName(ba);
        if (cname != "count_star" && cname != "count" && cname != "sum" &&
            cname != "sum_no_overflow" && cname != "avg" && cname != "min" && cname != "max") {
            return false;
        }
    }
    return true;
}

bool ShouldMarkStarZeroMatOnAgg(const GpuHardwareCostProfile &hw,
                                const ExecNode &agg_node,
                                std::vector<ExecNode *> &star_joins_out,
                                bool allow_post_join_filter = false) {
    star_joins_out.clear();
    if (!IsAggEligibleForStarZeroMatShape(agg_node)) {
        return false;
    }
    if (!agg_node.groups.empty() &&
        (agg_node.phys_plan.agg_strategy == AggStrategy::HashGroupedPartitioned ||
         agg_node.phys_plan.agg_strategy == AggStrategy::ChunkedVarcharGrouped ||
         agg_node.phys_plan.agg_strategy == AggStrategy::RollupFromCachedProducer ||
         agg_node.phys_plan.agg_strategy == AggStrategy::SubtreeMultiAgg)) {
        return false;
    }

    std::vector<const ExecNode *> peeled_projs;
    ExecNode *cur = agg_node.children[0].get();
    for (int hop = 0; hop < 4 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
                      cur->children.size() == 1u && cur->children[0];
         ++hop) {
        peeled_projs.push_back(cur);
        cur = cur->children[0].get();
    }
    bool saw_post_join_filter = false;
    if (allow_post_join_filter && cur != nullptr && cur->kind == ExecNodeKind::FILTER &&
        cur->children.size() == 1u && cur->children[0] && !cur->has_qualify_topk) {
        saw_post_join_filter = true;
        cur = cur->children[0].get();
        for (int hop = 0; hop < 4 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
                          cur->children.size() == 1u && cur->children[0];
             ++hop) {
            peeled_projs.push_back(cur);
            cur = cur->children[0].get();
        }
    }
    if (cur == nullptr || !IsStarEquiJoinNode(*cur)) {
        return false;
    }
    if (saw_post_join_filter && cur->join_type != JoinType::INNER) {
        return false;
    }

    uint32_t dim_joins = 0u;
    uint64_t total_build_rows = 0ULL;
    const ExecNode *probe_leaf = nullptr;
    std::unordered_set<uint64_t> build_bindings;
    uint64_t dim_domain_bound = 1ULL;
    bool dim_domain_valid = true;

    while (cur != nullptr && dim_joins < 8u && IsStarEquiJoinNode(*cur)) {
        ExecNode *lhs = cur->children[0].get();
        ExecNode *rhs = cur->children[1].get();
        const uint64_t l_rows = NodeEstRows(*lhs);
        const uint64_t r_rows = NodeEstRows(*rhs);

        bool build_is_left = cur->phys_plan.swap_join_sides;
        if (!build_is_left) {
            if (cur->join_type == JoinType::RIGHT_SEMI ||
                cur->join_type == JoinType::RIGHT_ANTI ||
                cur->join_type == JoinType::RIGHT) {
                build_is_left = true;
            } else if (cur->join_type == JoinType::INNER) {
                const bool lhs_join = IsStarEquiJoinNode(*lhs);
                const bool rhs_join = IsStarEquiJoinNode(*rhs);
                if (rhs_join && !lhs_join) {
                    build_is_left = true;
                } else if (!lhs_join && !rhs_join && l_rows < r_rows) {
                    build_is_left = true;
                }
            }
        }

        const ExecNode *build_child = build_is_left ? lhs : rhs;
        const uint64_t stage_build_rows = build_is_left ? l_rows : r_rows;
        const uint64_t stage_probe_rows = build_is_left ? r_rows : l_rows;
        if (stage_build_rows > stage_probe_rows) {
            star_joins_out.clear();
            return false;
        }
        for (size_t i = 0u; i < build_child->output_bindings.size(); ++i) {
            build_bindings.insert(PackAggBindingKey(build_child->output_bindings[i]));
        }
        if (stage_build_rows == 0ULL) {
            dim_domain_valid = false;
        } else if (dim_domain_valid) {
            const uint64_t cap_b = std::min<uint64_t>(stage_build_rows, 1048576ULL);
            if (dim_domain_bound > 1048576ULL / std::max<uint64_t>(1ULL, cap_b)) {
                dim_domain_valid = false;
            } else {
                dim_domain_bound *= cap_b;
            }
        }
        star_joins_out.push_back(cur);
        total_build_rows += stage_build_rows;
        ++dim_joins;
        ExecNode *next_probe = build_is_left ? rhs : lhs;
        probe_leaf = next_probe;

        ExecNode *next = next_probe;
        while (next != nullptr && next->kind == ExecNodeKind::PROJECTION &&
               next->children.size() == 1u && next->children[0]) {
            peeled_projs.push_back(next);
            next = next->children[0].get();
        }
        cur = (next != nullptr && IsStarEquiJoinNode(*next)) ? next : nullptr;
    }

    if (dim_joins == 0u || probe_leaf == nullptr) {
        star_joins_out.clear();
        return false;
    }
    const uint64_t probe_rows = NodeEstRows(*probe_leaf);

    StarZeroMatCostInput zm;
    zm.probe_rows = probe_rows;
    zm.total_build_rows = total_build_rows;
    zm.est_join_out_rows =
        (!agg_node.children.empty() && agg_node.children[0])
            ? NodeEstRows(*agg_node.children[0])
            : 0ULL;
    zm.num_dimension_joins = dim_joins;
    zm.num_group_keys = static_cast<uint32_t>(agg_node.groups.size());
    zm.num_aggs = std::max<uint32_t>(1u, static_cast<uint32_t>(agg_node.expressions.size()));
    zm.agg_slot_bytes = EstimateAggSlotBytes(agg_node);

    bool all_dim = !agg_node.groups.empty();
    for (size_t g = 0u; g < agg_node.groups.size(); ++g) {
        if (!agg_node.groups[g]) {
            all_dim = false;
            continue;
        }
        const LogicalType &gt = agg_node.groups[g]->return_type;
        if (gt.id() == LogicalTypeId::VARCHAR || gt.id() == LogicalTypeId::BLOB) {
            zm.has_varchar_group_key = true;
        }
        if (all_dim) {
            std::unordered_set<uint64_t> refs;
            if (!CollectAggGroupKeyBindingsRec(*agg_node.groups[g], peeled_projs, 0u, refs, 0)) {
                all_dim = false;
            } else {
                for (std::unordered_set<uint64_t>::const_iterator it = refs.begin();
                     it != refs.end(); ++it) {
                    if (build_bindings.count(*it) == 0u) {
                        all_dim = false;
                        break;
                    }
                }
            }
        }
    }

    zm.all_keys_bounded_by_dim = all_dim;
    zm.ndv_is_verified =
        (agg_node.est_stats.populated && agg_node.est_stats.from_runtime_aqe) ||
        (all_dim && dim_domain_valid);
    if (!agg_node.groups.empty()) {
        uint64_t est_ndv =
            (agg_node.est_stats.populated && agg_node.est_stats.est_ndv > 0ULL)
                ? agg_node.est_stats.est_ndv
                : std::max<uint64_t>(1ULL, NodeEstRows(agg_node));
        if (all_dim && dim_domain_valid &&
            !(agg_node.est_stats.populated && agg_node.est_stats.from_runtime_aqe)) {
            est_ndv = std::min<uint64_t>(est_ndv, dim_domain_bound);
        }
        zm.est_ndv = est_ndv;
    }

    if (!EvaluateStarZeroMatBenefit(hw, zm)) {
        star_joins_out.clear();
        return false;
    }
    return true;
}

void ClearStarZeroMatSpineRecursive(ExecNode &node, uint32_t stage_id, int depth) {
    if (depth > kMaxAggWalkDepth || node.opt_pipeline_stage_id != stage_id) {
        return;
    }
    node.opt_prefer_zeromat_star = false;
    if (node.opt_fusion_boundary == GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG) {
        node.opt_fusion_boundary = GpuFusionBoundaryKind::FUSION_NONE;
    }
    if (node.phys_plan.fusion_boundary == GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG) {
        node.phys_plan.fusion_boundary = GpuFusionBoundaryKind::FUSION_NONE;
    }
    if (node.phys_plan.fusion_kind == FusionBoundaryPlanKind::JoinProbeExprAgg) {
        node.phys_plan.fusion_kind = FusionBoundaryPlanKind::None;
    }
    if (node.phys_plan.join_strategy == JoinStrategy::HashJoinZeroMatStar) {
        node.phys_plan.join_strategy = JoinStrategy::HashJoinMaterialized;
        if (node.phys_plan.selected_variant == "join.partitioned_zeromat") {
            node.phys_plan.selected_variant = "join.j2_chained";
        }
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c] && node.children[c]->opt_pipeline_stage_id == stage_id) {
            ClearStarZeroMatSpineRecursive(*node.children[c], stage_id, depth + 1);
        }
    }
}

void CollectApprovedStarAggNodesRec(const ExecNode &node,
                                    std::unordered_set<const ExecNode *> &approved_out,
                                    int depth) {
    if (depth > kMaxAggWalkDepth) {
        return;
    }
    if (node.kind == ExecNodeKind::AGGREGATE && node.opt_prefer_zeromat_star) {
        approved_out.insert(&node);
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            CollectApprovedStarAggNodesRec(*node.children[c], approved_out, depth + 1);
        }
    }
}

bool HasVerifiedOrBoundedGroupNdv(const ExecNode &agg_node, uint64_t input_rows) {
    if (agg_node.est_stats.populated && agg_node.est_stats.from_runtime_aqe) {
        return true;
    }
    if (input_rows <= 65536ULL) {
        return true;
    }
    bool all_cols_have_ndv = !agg_node.groups.empty();
    for (size_t g = 0u; g < agg_node.groups.size(); ++g) {
        if (g >= agg_node.est_stats.col_stats.size() ||
            !agg_node.est_stats.col_stats[g].has_stats ||
            !agg_node.est_stats.col_stats[g].has_distinct_count) {
            all_cols_have_ndv = false;
            break;
        }
    }
    if (all_cols_have_ndv) {
        return true;
    }
    // Single-table linear Scan -> [Filter/Proj] -> Agg without post-join cardinality blowup.
    const ExecNode *cur =
        (!agg_node.children.empty() && agg_node.children[0]) ? agg_node.children[0].get() : nullptr;
    for (int hop = 0; hop < 8 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN ||
            cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            return true;
        }
        if ((cur->kind == ExecNodeKind::FILTER || cur->kind == ExecNodeKind::PROJECTION) &&
            cur->children.size() == 1u && cur->children[0]) {
            cur = cur->children[0].get();
            continue;
        }
        return false;
    }
    return false;
}

bool HasUpsideDownFixedDirStarJoin(const ExecNode &agg_node, bool &peeled_filter_out) {
    peeled_filter_out = false;
    if (agg_node.kind != ExecNodeKind::AGGREGATE || agg_node.children.size() != 1u ||
        !agg_node.children[0]) {
        return false;
    }
    const ExecNode *cur = agg_node.children[0].get();
    for (int hop = 0; hop < 4 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
                      cur->children.size() == 1u && cur->children[0];
         ++hop) {
        cur = cur->children[0].get();
    }
    if (cur != nullptr && cur->kind == ExecNodeKind::FILTER && cur->children.size() == 1u &&
        cur->children[0]) {
        peeled_filter_out = true;
        cur = cur->children[0].get();
        for (int hop = 0; hop < 4 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION &&
                          cur->children.size() == 1u && cur->children[0];
             ++hop) {
            cur = cur->children[0].get();
        }
    }
    uint32_t dim_joins = 0u;
    while (cur != nullptr && dim_joins < 8u && IsStarEquiJoinNode(*cur)) {
        const ExecNode *lhs = cur->children[0].get();
        const ExecNode *rhs = cur->children[1].get();
        const uint64_t l_rows = NodeEstRows(*lhs);
        const uint64_t r_rows = NodeEstRows(*rhs);
        bool build_is_left = cur->phys_plan.swap_join_sides;
        if (!build_is_left) {
            if (cur->join_type == JoinType::RIGHT_SEMI ||
                cur->join_type == JoinType::RIGHT_ANTI ||
                cur->join_type == JoinType::RIGHT) {
                build_is_left = true;
            } else if (cur->join_type == JoinType::INNER) {
                const bool lhs_join = IsStarEquiJoinNode(*lhs);
                const bool rhs_join = IsStarEquiJoinNode(*rhs);
                if (rhs_join && !lhs_join) {
                    build_is_left = true;
                } else if (!lhs_join && !rhs_join && l_rows < r_rows) {
                    build_is_left = true;
                }
            }
        }
        const uint64_t stage_build_rows = build_is_left ? l_rows : r_rows;
        const uint64_t stage_probe_rows = build_is_left ? r_rows : l_rows;
        if (cur->join_type != JoinType::INNER && stage_build_rows > stage_probe_rows) {
            return true;
        }
        ++dim_joins;
        const ExecNode *next = build_is_left ? rhs : lhs;
        while (next != nullptr && next->kind == ExecNodeKind::PROJECTION &&
               next->children.size() == 1u && next->children[0]) {
            next = next->children[0].get();
        }
        cur = (next != nullptr && IsStarEquiJoinNode(*next)) ? next : nullptr;
    }
    return false;
}

uint32_t EstimateAggSlotBytes(const ExecNode &node) {
    uint32_t key_bytes = 0u;
    for (size_t g = 0u; g < node.groups.size(); ++g) {
        if (!node.groups[g]) {
            continue;
        }
        const size_t w = DuckDbScalarByteWidth(node.groups[g]->return_type);
        key_bytes += (w > 0u) ? static_cast<uint32_t>(w) : 24u;
    }
    if (key_bytes < 8u) {
        key_bytes = 8u;
    }
    uint32_t agg_bytes = 0u;
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        uint32_t w = 16u;
        if (a < node.extended_agg_specs.size() &&
            (node.extended_agg_specs[a].is_extended_op ||
             node.extended_agg_specs[a].is_distinct ||
             node.extended_agg_specs[a].is_quantile ||
             node.extended_agg_specs[a].is_m4_general_agg)) {
            w = 32u;
        }
        agg_bytes += w;
    }
    if (agg_bytes < 8u) {
        agg_bytes = 8u;
    }
    return key_bytes + agg_bytes;
}

bool ChildIsCompressedScanHint(const ExecNode &node) {
    if (node.children.empty() || !node.children[0]) {
        return false;
    }
    const ExecNode &c = *node.children[0];
    if (c.kind == ExecNodeKind::SEQ_SCAN || c.kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
        return true;
    }
    if ((c.kind == ExecNodeKind::FILTER || c.kind == ExecNodeKind::PROJECTION) &&
        !c.children.empty() && c.children[0] &&
        (c.children[0]->kind == ExecNodeKind::SEQ_SCAN ||
         c.children[0]->kind == ExecNodeKind::DIRECT_STORAGE_SCAN)) {
        return true;
    }
    return false;
}

bool IsTier2OnlyAggForcedVariant(const std::string &fv) {
    return fv == "agg.a0_tree_rle" || fv == "agg.a1_smem_direct" || fv == "agg.a2_smem_spill" ||
           fv == "agg.a2_subtree_multi" || fv == "agg.a3_compressed_preagg" ||
           fv == "agg.a6_sort_radix257" || fv == "agg.a7_bloom_topk" ||
           fv == "agg.a8_unordered_limit" || fv == "agg.l2_radix_bitmask_distinct" ||
           fv == "agg.e5_fused_jit" || fv == "str.short_key128";
}

bool HasLinearScanFilterProjChild(const ExecNode &agg_node, bool &has_filter_or_proj_out) {
    has_filter_or_proj_out = false;
    if (agg_node.children.size() != 1u || !agg_node.children[0]) {
        return false;
    }
    const ExecNode *cur = agg_node.children[0].get();
    for (int hop = 0; hop < 8 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::SEQ_SCAN || cur->kind == ExecNodeKind::DIRECT_STORAGE_SCAN) {
            return true;
        }
        if (cur->kind == ExecNodeKind::FILTER || cur->kind == ExecNodeKind::PROJECTION) {
            has_filter_or_proj_out = true;
            if (cur->children.size() != 1u || !cur->children[0]) {
                return false;
            }
            cur = cur->children[0].get();
            continue;
        }
        return false;
    }
    return false;
}

bool ChildFilterOrProjEligibleForAggTinyAlu(const ExecNode &agg_node) {
    if (agg_node.children.size() != 1u || !agg_node.children[0]) {
        return false;
    }
    const ExecNode *cur = agg_node.children[0].get();
    for (int hop = 0; hop < 6 && cur != nullptr; ++hop) {
        if (cur->kind == ExecNodeKind::FILTER || cur->kind == ExecNodeKind::PROJECTION) {
            if (cur->phys_plan.aot_template == AotTemplateId::TinyAlu ||
                cur->phys_plan.aot_template == AotTemplateId::AggTinyAlu ||
                cur->phys_plan.aot_template == AotTemplateId::CondAffineSum ||
                cur->phys_plan.aot_template == AotTemplateId::DecimalDiscountRevenue ||
                cur->phys_plan.aot_template == AotTemplateId::ExtractYear ||
                cur->phys_plan.aot_template == AotTemplateId::DateTruncMin ||
                cur->phys_plan.aot_template == AotTemplateId::RleEvalLift ||
                cur->phys_plan.expr_tier == ExprExecTier::AotCompiled ||
                cur->phys_plan.expr_tier == ExprExecTier::E5WholeStageJit) {
                return true;
            }
            if (cur->children.size() == 1u && cur->children[0]) {
                cur = cur->children[0].get();
                continue;
            }
            break;
        }
        if (cur->kind == ExecNodeKind::SEQ_SCAN &&
            ((cur->table_filters && !cur->table_filters->filters.empty()) ||
             !cur->expressions.empty())) {
            return true;
        }
        break;
    }
    return false;
}

bool IsUngroupedFixedWidthE5Eligible(const ExecNode &node) {
    if (node.kind != ExecNodeKind::AGGREGATE || !node.groups.empty() ||
        node.has_grouping_sets || node.has_extended_aggs || node.has_agg_filters ||
        node.expressions.empty() || node.expressions.size() > 16u ||
        node.children.empty() || !node.children[0]) {
        return false;
    }
    if (NodeEstRows(*node.children[0]) < 250000ULL) {
        return false;
    }
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (!node.expressions[a] ||
            node.expressions[a]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            return false;
        }
        const BoundAggregateExpression &ba =
            node.expressions[a]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct() || ba.filter != nullptr ||
            (ba.order_bys && !ba.order_bys->orders.empty())) {
            return false;
        }
        const std::string cname = CanonicalFuncName(ba);
        if (cname == "count_star" || (cname == "count" && ba.children.empty())) {
            continue;
        }
        if (cname != "count" && cname != "sum" && cname != "sum_no_overflow" &&
            cname != "avg" && cname != "min" && cname != "max") {
            return false;
        }
        if (ba.children.size() != 1u || !ba.children[0]) {
            return false;
        }
        const LogicalType &vt = ba.children[0]->return_type;
        if (vt.IsNested()) {
            return false;
        }
        const LogicalTypeId id = vt.id();
        if (id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BLOB ||
            id == LogicalTypeId::INTERVAL || id == LogicalTypeId::TIME_TZ ||
            id == LogicalTypeId::BIT) {
            return false;
        }
    }
    return true;
}

const ExecNode *PeelTopNToAggNode(const ExecNode &topn_node) {
    if (topn_node.kind != ExecNodeKind::TOP_N || topn_node.children.size() != 1u ||
        !topn_node.children[0]) {
        return nullptr;
    }
    const ExecNode *cur = topn_node.children[0].get();
    for (int hop = 0; hop < 6 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION; ++hop) {
        if (cur->children.size() != 1u || !cur->children[0]) {
            return nullptr;
        }
        cur = cur->children[0].get();
    }
    if (cur != nullptr && cur->kind == ExecNodeKind::FILTER) {
        if (cur->children.size() != 1u || !cur->children[0]) {
            return nullptr;
        }
        cur = cur->children[0].get();
        for (int hop = 0; hop < 6 && cur != nullptr && cur->kind == ExecNodeKind::PROJECTION;
             ++hop) {
            if (cur->children.size() != 1u || !cur->children[0]) {
                return nullptr;
            }
            cur = cur->children[0].get();
        }
    }
    return (cur != nullptr && cur->kind == ExecNodeKind::AGGREGATE) ? cur : nullptr;
}

void ApplyForcedGroupedAggVariant(ExecNode &node,
                                  ExecutionTier tier,
                                  const std::string &forced_variant,
                                  PhysicalPlanSelectionReport &report) {
    if (forced_variant.empty()) {
        return;
    }
    if (tier == ExecutionTier::Tier1Base && IsTier2OnlyAggForcedVariant(forced_variant)) {
        report.ok = false;
        report.error = "INELIGIBLE_FORCED_VARIANT: '" + forced_variant +
                       "' is a Tier-2 specialization and cannot run under Tier1Base";
        return;
    }
    if (forced_variant == "agg.a4_global_hash") {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        node.phys_plan.selected_variant = "agg.a4_global_hash";
    } else if (forced_variant == "agg.a5_radix_partitioned") {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedPartitioned;
        node.phys_plan.selected_variant = "agg.a5_radix_partitioned";
    } else if (forced_variant == "agg.string_list_t1" ||
               forced_variant == "agg.multi_quantile_mode_t1") {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        node.phys_plan.selected_variant = forced_variant;
    } else if (tier == ExecutionTier::Tier2Spec) {
        if (forced_variant == "agg.a1_smem_direct" || forced_variant == "agg.a2_smem_spill" ||
            forced_variant == "agg.a7_bloom_topk" || forced_variant == "agg.a8_unordered_limit") {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
            node.phys_plan.selected_variant = forced_variant;
        } else if (forced_variant == "agg.a3_compressed_preagg") {
            node.phys_plan.agg_strategy = AggStrategy::TwoStageCompressed;
            node.phys_plan.selected_variant = "agg.a3_compressed_preagg";
        } else if (forced_variant == "agg.a6_sort_radix257" ||
                   forced_variant == "agg.l2_radix_bitmask_distinct") {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedPartitioned;
            node.phys_plan.selected_variant = forced_variant;
        } else if (forced_variant == "agg.a2_subtree_multi") {
            node.phys_plan.agg_strategy = AggStrategy::SubtreeMultiAgg;
            node.phys_plan.selected_variant = "agg.a2_subtree_multi";
        }
    }
}

void RunSelector3Recursive(ExecNode &node,
                           const GpuHardwareCostProfile &hw,
                           ExecutionTier tier,
                           const std::string &forced_variant,
                           const DagCtePlanSummary &dag_summary,
                           uint64_t vram_budget,
                           PhysicalPlanSelectionReport &report,
                           int depth) {
    if (depth > kMaxAggWalkDepth) {
        return;
    }
    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            RunSelector3Recursive(*node.children[c], hw, tier, forced_variant, dag_summary,
                                  vram_budget, report, depth + 1);
        }
    }

    node.opt_prefer_zeromat_star = false;

    if (node.kind != ExecNodeKind::AGGREGATE && node.kind != ExecNodeKind::DISTINCT) {
        return;
    }

    AqeFallbackPolicy &aqe = node.phys_plan.aqe_fallback;
    aqe.allowed_agg_strategies.clear();
    aqe.allow_hash_partition_fallback = true;
    aqe.allow_spill_to_host = true;
    aqe.allow_morsel_chunking = true;
    aqe.allow_tier1_downgrade = true;
    aqe.allow_side_swap = false;
    aqe.allow_runtime_sip = false;

    const uint64_t input_rows =
        (!node.children.empty() && node.children[0]) ? NodeEstRows(*node.children[0])
                                                     : NodeEstRows(node);
    const uint64_t est_ndv =
        (node.est_stats.populated && node.est_stats.est_ndv > 0ULL)
            ? node.est_stats.est_ndv
            : std::max<uint64_t>(1ULL, NodeEstRows(node));
    const uint32_t slot_bytes = EstimateAggSlotBytes(node);
    const bool use_l2_radix = ShouldUseL2RadixAgg(hw, est_ndv, slot_bytes);
    const uint64_t l2 = (hw.l2_cache_bytes > 0ULL) ? hw.l2_cache_bytes : (4ULL << 20);
    aqe.vram_trigger_bytes = std::max<uint64_t>(l2, node.phys_plan.estimated_vram_bytes * 2ULL);
    aqe.row_count_trigger = std::max<uint64_t>(65536ULL, input_rows * 2ULL);

    // Handle DISTINCT operator cleanly.
    if (node.kind == ExecNodeKind::DISTINCT) {
        bool has_varchar = false;
        bool all_binary_varchar = true;
        for (size_t i = 0u; i < node.output_types.size(); ++i) {
            if (node.output_types[i].id() == LogicalTypeId::VARCHAR ||
                node.output_types[i].id() == LogicalTypeId::BLOB) {
                has_varchar = true;
                if (!IsBinaryVarcharType(node.output_types[i])) {
                    all_binary_varchar = false;
                }
            }
        }
        if (tier == ExecutionTier::Tier2Spec && has_varchar && all_binary_varchar &&
            node.phys_plan.dict_meta.dict_input_mask != 0ULL) {
            node.phys_plan.agg_strategy = AggStrategy::DictLiftedGrouped;
            node.phys_plan.selected_variant = "agg.a4_global_hash";
        } else if (use_l2_radix) {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedPartitioned;
            node.phys_plan.selected_variant = "agg.a5_radix_partitioned";
        } else {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
            node.phys_plan.selected_variant = "agg.a4_global_hash";
        }
        aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedGlobal);
        aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedPartitioned);
        if (tier == ExecutionTier::Tier2Spec && has_varchar && all_binary_varchar) {
            aqe.allowed_agg_strategies.push_back(AggStrategy::DictLiftedGrouped);
        }
        return;
    }

    // Inspect AGGREGATE properties (SC-08 canonical function names only).
    bool has_m4_general = false;
    bool has_string_or_list_agg = false;
    bool has_hll_ext = false;
    bool has_distinct = false;
    bool has_extended_agg = node.has_extended_aggs;
    for (size_t i = 0u; i < node.extended_agg_specs.size(); ++i) {
        const ExecExtendedAggSpec &sp = node.extended_agg_specs[i];
        if (sp.is_m4_general_agg) {
            has_m4_general = true;
        }
        if (sp.is_distinct) {
            has_distinct = true;
        }
        if (sp.is_extended_op || sp.agg_op == TENZZA_AGG_OP_APPROX_COUNT_DISTINCT) {
            has_hll_ext = true;
        }
    }
    for (size_t i = 0u; i < node.expressions.size(); ++i) {
        if (!node.expressions[i] ||
            node.expressions[i]->GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) {
            continue;
        }
        const BoundAggregateExpression &ba = node.expressions[i]->Cast<BoundAggregateExpression>();
        if (ba.IsDistinct()) {
            has_distinct = true;
        }
        const std::string cname = CanonicalFuncName(ba);
        if (cname == "string_agg" || cname == "group_concat" || cname == "list" ||
            cname == "array_agg") {
            has_m4_general = true;
            has_string_or_list_agg = true;
        } else if (cname == "mode" || cname == "quantile" || cname == "quantile_cont" ||
                   cname == "quantile_disc") {
            has_m4_general = true;
        } else if (cname == "approx_count_distinct") {
            has_hll_ext = true;
            has_extended_agg = true;
        }
    }

    bool has_varchar_key = false;
    bool has_non_binary_varchar_key = false;
    bool has_dict_encoded_key_hint = false;
    for (size_t g = 0u; g < node.groups.size(); ++g) {
        if (!node.groups[g]) {
            continue;
        }
        const LogicalType &gt = node.groups[g]->return_type;
        if (gt.id() == LogicalTypeId::VARCHAR || gt.id() == LogicalTypeId::BLOB) {
            has_varchar_key = true;
            if (!IsBinaryVarcharType(gt)) {
                has_non_binary_varchar_key = true;
            }
        }
        if (g < node.est_stats.col_stats.size() &&
            node.est_stats.col_stats[g].is_dict_encoded_hint) {
            has_dict_encoded_key_hint = true;
        }
    }

    bool has_varchar_agg_input = false;
    for (size_t a = 0u; a < node.expressions.size(); ++a) {
        if (node.expressions[a] &&
            (node.expressions[a]->return_type.id() == LogicalTypeId::VARCHAR ||
             node.expressions[a]->return_type.id() == LogicalTypeId::BLOB)) {
            has_varchar_agg_input = true;
        }
    }

    // Check rollup producer binding from DagCtePlanSummary.
    bool is_rollup_consumer = false;
    std::unordered_map<const ExecNode *, DagSubtreeBinding>::const_iterator dit =
        dag_summary.bindings.find(&node);
    if (dit != dag_summary.bindings.end() && dit->second.is_rollup_consumer) {
        is_rollup_consumer = true;
    }

    // Ungrouped aggregation:
    //   - Tier1Base: deterministic A4GlobalHash (1-value INT32 dummy-key A4 path in GpuAggSink)
    //     so ungrouped aggs never rely on Tier-2 A0/metadata fast paths or runtime DS flags.
    //   - Tier2Spec: UngroupedFast (A0 Tree/RLE / MetadataCountStar / StoreFilteredCountStar).
    if (node.groups.empty() && !node.has_grouping_sets) {
        if (tier == ExecutionTier::Tier1Base) {
            if (IsTier2OnlyAggForcedVariant(forced_variant)) {
                report.ok = false;
                report.error = "INELIGIBLE_FORCED_VARIANT: '" + forced_variant +
                               "' is a Tier-2 specialization and cannot run under Tier1Base";
            }
            if (forced_variant == "agg.u4_ungrouped") {
                node.phys_plan.agg_strategy = AggStrategy::UngroupedFast;
                node.phys_plan.selected_variant = "agg.u4_ungrouped";
                aqe.allowed_agg_strategies.push_back(AggStrategy::UngroupedFast);
            } else {
                node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
                node.phys_plan.selected_variant = "agg.a4_global_hash";
                aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedGlobal);
            }
            return;
        }
        node.phys_plan.agg_strategy = AggStrategy::UngroupedFast;
        if (forced_variant == "agg.u4_ungrouped") {
            node.phys_plan.selected_variant = "agg.u4_ungrouped";
        } else if (forced_variant == "agg.a4_global_hash") {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
            node.phys_plan.selected_variant = "agg.a4_global_hash";
        } else if (forced_variant == "agg.a0_tree_rle") {
            node.phys_plan.selected_variant = "agg.a0_tree_rle";
        } else if (!has_m4_general && !has_distinct && !has_extended_agg &&
                   !has_varchar_agg_input && ChildIsCompressedScanHint(node)) {
            node.phys_plan.selected_variant = "agg.a0_tree_rle";
        } else {
            node.phys_plan.selected_variant = "agg.u4_ungrouped";
        }
        if (forced_variant.empty()) {
            std::vector<ExecNode *> star_joins;
            if (ShouldMarkStarZeroMatOnAgg(hw, node, star_joins)) {
                node.opt_prefer_zeromat_star = true;
                ++report.star_zeromat_marked;
                for (size_t i = 0u; i < star_joins.size(); ++i) {
                    if (star_joins[i] != nullptr) {
                        star_joins[i]->phys_plan.join_strategy = JoinStrategy::HashJoinZeroMatStar;
                    }
                }
            }
        }
        aqe.allowed_agg_strategies.push_back(AggStrategy::UngroupedFast);
        aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedGlobal);
        return;
    }

    // Grouped aggregation strategy selection:
    // Strictly prevent any Tier-2-only strategy from leaking under Tier1Base.
    const uint64_t varchar_chunk_thresh =
        plan::MemoryBoundedPolicy::ComputeVarcharAggChunkThresholdRows(
            vram_budget, tier == ExecutionTier::Tier2Spec);
    const bool dict_lift_ok =
        (tier == ExecutionTier::Tier2Spec) && !has_m4_general && !has_non_binary_varchar_key &&
        (node.phys_plan.dict_meta.can_lift_agg_on_codes ||
         (has_varchar_key &&
          (has_dict_encoded_key_hint || node.phys_plan.dict_meta.dict_input_mask != 0ULL)));

    if (tier == ExecutionTier::Tier1Base) {
        // Tier1Base: strictly general strategies only (NEVER A1 SMEM direct, DictLifted,
        // SubtreeMultiAgg, TwoStageCompressed, or RollupFromCachedProducer).
        const bool tier1_prefer_a5 =
            use_l2_radix || (est_ndv >= 2000000ULL) || (input_rows >= 8000000ULL) ||
            (has_distinct && input_rows >= 262144ULL);
        if (has_m4_general) {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
            node.phys_plan.selected_variant =
                has_string_or_list_agg ? "agg.string_list_t1" : "agg.multi_quantile_mode_t1";
        } else if (has_varchar_key && input_rows >= varchar_chunk_thresh) {
            node.phys_plan.agg_strategy = AggStrategy::ChunkedVarcharGrouped;
            node.phys_plan.selected_variant = "agg.a4_global_hash";
        } else if (tier1_prefer_a5) {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedPartitioned;
            node.phys_plan.selected_variant = "agg.a5_radix_partitioned";
        } else {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
            node.phys_plan.selected_variant = "agg.a4_global_hash";
        }

        ApplyForcedGroupedAggVariant(node, tier, forced_variant, report);

        aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedGlobal);
        aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedPartitioned);
        aqe.allowed_agg_strategies.push_back(AggStrategy::ChunkedVarcharGrouped);
        return;
    }

    const bool ndv_grounded_for_smem = HasVerifiedOrBoundedGroupNdv(node, input_rows);

    // Tier2Spec grouped aggregation selection
    if (is_rollup_consumer) {
        node.phys_plan.agg_strategy = AggStrategy::RollupFromCachedProducer;
        node.phys_plan.selected_variant = "agg.a4_global_hash";
    } else if (node.phys_plan.subtree_multi_agg_matched) {
        node.phys_plan.agg_strategy = AggStrategy::SubtreeMultiAgg;
        node.phys_plan.selected_variant = "agg.a2_subtree_multi";
    } else if (has_m4_general) {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        node.phys_plan.selected_variant =
            has_string_or_list_agg ? "agg.string_list_t1" : "agg.multi_quantile_mode_t1";
    } else if (has_distinct) {
        if (use_l2_radix || input_rows >= 262144ULL) {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedPartitioned;
            node.phys_plan.selected_variant = "agg.a5_radix_partitioned";
        } else {
            node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
            node.phys_plan.selected_variant = "agg.a4_global_hash";
        }
    } else if (dict_lift_ok) {
        node.phys_plan.agg_strategy = AggStrategy::DictLiftedGrouped;
        node.phys_plan.selected_variant =
            (ndv_grounded_for_smem && est_ndv <= 4096ULL) ? "agg.a1_smem_direct"
                                                          : "agg.a4_global_hash";
    } else if (node.is_two_stage_gpu_agg && !has_varchar_key) {
        node.phys_plan.agg_strategy = AggStrategy::TwoStageCompressed;
        node.phys_plan.selected_variant =
            (ndv_grounded_for_smem && est_ndv <= 4096ULL) ? "agg.a1_smem_direct"
                                                          : "agg.a2_smem_spill";
    } else if (has_varchar_key && input_rows >= varchar_chunk_thresh) {
        node.phys_plan.agg_strategy = AggStrategy::ChunkedVarcharGrouped;
        node.phys_plan.selected_variant = "agg.a4_global_hash";
    } else if (!has_varchar_key && !has_hll_ext && !node.has_grouping_sets &&
               ndv_grounded_for_smem && est_ndv > 0ULL && est_ndv <= 4096ULL) {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        node.phys_plan.selected_variant = "agg.a1_smem_direct";
    } else if (!has_varchar_key && !has_hll_ext && !node.has_grouping_sets &&
               ndv_grounded_for_smem && est_ndv > 4096ULL && est_ndv <= 32768ULL && !use_l2_radix) {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        node.phys_plan.selected_variant = "agg.a2_smem_spill";
    } else if (use_l2_radix) {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedPartitioned;
        node.phys_plan.selected_variant = "agg.a5_radix_partitioned";
    } else {
        node.phys_plan.agg_strategy = AggStrategy::HashGroupedGlobal;
        node.phys_plan.selected_variant = "agg.a4_global_hash";
    }

    // Honor explicit grouped agg.* forced_variant under Tier2Spec.
    ApplyForcedGroupedAggVariant(node, tier, forced_variant, report);

    // Star-ZeroMat evaluation under Tier2Spec: strictly cost-gated against Materialized Join +
    // Dedicated/Partitioned Agg (never blindly overrides HashGroupedPartitioned or unverified high-NDV).
    if (forced_variant.empty() && !has_distinct && !has_m4_general && !has_extended_agg) {
        std::vector<ExecNode *> star_joins;
        if (ShouldMarkStarZeroMatOnAgg(hw, node, star_joins, false)) {
            node.opt_prefer_zeromat_star = true;
            ++report.star_zeromat_marked;
            for (size_t i = 0u; i < star_joins.size(); ++i) {
                if (star_joins[i] != nullptr) {
                    star_joins[i]->phys_plan.join_strategy = JoinStrategy::HashJoinZeroMatStar;
                }
            }
        }
    }

    // Populate Tier2Spec AQE agg candidates.
    aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedGlobal);
    aqe.allowed_agg_strategies.push_back(AggStrategy::HashGroupedPartitioned);
    aqe.allowed_agg_strategies.push_back(AggStrategy::ChunkedVarcharGrouped);
    if (dict_lift_ok || (has_varchar_key && !has_non_binary_varchar_key)) {
        aqe.allowed_agg_strategies.push_back(AggStrategy::DictLiftedGrouped);
    }
    if (!has_varchar_key && !has_m4_general) {
        aqe.allowed_agg_strategies.push_back(AggStrategy::TwoStageCompressed);
    }
    if (node.phys_plan.subtree_multi_agg_matched) {
        aqe.allowed_agg_strategies.push_back(AggStrategy::SubtreeMultiAgg);
    }
    if (is_rollup_consumer) {
        aqe.allowed_agg_strategies.push_back(AggStrategy::RollupFromCachedProducer);
    }
}

FusionBoundaryPlanKind MapLegacyFusionBoundary(GpuFusionBoundaryKind k) {
    switch (k) {
    case GpuFusionBoundaryKind::FUSION_LEAN_AOT:
        return FusionBoundaryPlanKind::LeanAot;
    case GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG:
        return FusionBoundaryPlanKind::JoinProbeExprAgg;
    case GpuFusionBoundaryKind::FUSION_WHOLE_STAGE_E5_JIT:
        return FusionBoundaryPlanKind::WholeStageE5Jit;
    case GpuFusionBoundaryKind::FUSION_SCAN_EXPR_TOPN:
        return FusionBoundaryPlanKind::ScanExprTopN;
    case GpuFusionBoundaryKind::FUSION_NONE:
    default:
        return FusionBoundaryPlanKind::None;
    }
}

GpuFusionBoundaryKind MapPlanFusionToLegacy(FusionBoundaryPlanKind k) {
    switch (k) {
    case FusionBoundaryPlanKind::LeanAot:
        return GpuFusionBoundaryKind::FUSION_LEAN_AOT;
    case FusionBoundaryPlanKind::JoinProbeExprAgg:
        return GpuFusionBoundaryKind::FUSION_JOIN_PROBE_EXPR_AGG;
    case FusionBoundaryPlanKind::WholeStageE5Jit:
        return GpuFusionBoundaryKind::FUSION_WHOLE_STAGE_E5_JIT;
    case FusionBoundaryPlanKind::ScanExprTopN:
        return GpuFusionBoundaryKind::FUSION_SCAN_EXPR_TOPN;
    case FusionBoundaryPlanKind::None:
    default:
        return GpuFusionBoundaryKind::FUSION_NONE;
    }
}

void SyncFusionAndStageFieldsRecursive(ExecNode &node,
                                       const GpuHardwareCostProfile &hw,
                                       ExecutionTier tier,
                                       const std::string &forced_variant,
                                       bool dict_propagation_disabled,
                                       const std::unordered_set<const ExecNode *> &selector3_approved_star,
                                       uint32_t &classified_count,
                                       int depth) {
    if (depth > kMaxAggWalkDepth) {
        return;
    }

    node.phys_plan.pipeline_stage_id = node.opt_pipeline_stage_id;
    node.phys_plan.is_pipeline_breaker =
        node.opt_is_pipeline_breaker || IsExecNodePipelineBreaker(node.kind);
    if (tier == ExecutionTier::Tier1Base || dict_propagation_disabled) {
        node.opt_dict_output_mask = 0ULL;
        node.phys_plan.dict_meta.dict_output_mask = 0ULL;
        node.phys_plan.dict_meta.dict_input_mask = 0ULL;
        node.phys_plan.dict_meta.can_lift_agg_on_codes = false;
        node.phys_plan.dict_meta.can_lift_join_on_codes = false;
        node.phys_plan.dict_meta.can_lift_filter_on_codes = false;
    } else {
        node.phys_plan.dict_meta.dict_output_mask = node.opt_dict_output_mask;
    }

    if (tier == ExecutionTier::Tier1Base) {
        node.opt_fusion_boundary = GpuFusionBoundaryKind::FUSION_NONE;
        node.phys_plan.fusion_boundary = GpuFusionBoundaryKind::FUSION_NONE;
        node.phys_plan.fusion_kind = FusionBoundaryPlanKind::None;
        node.phys_plan.aot_template = AotTemplateId::None;
        node.phys_plan.expr_tier = ExprExecTier::E3BytecodeVM;
        node.phys_plan.set_disable_spec_expr_flag = true;
    } else {
        const bool forced_e3_e4 =
            (forced_variant == "expr.e3_bytecode_vm" || forced_variant == "expr.e4_microtile");
        FusionBoundaryPlanKind fk =
            forced_variant.empty() ? MapLegacyFusionBoundary(node.opt_fusion_boundary)
                                   : FusionBoundaryPlanKind::None;
        if (forced_variant.empty() && node.kind == ExecNodeKind::AGGREGATE &&
            (fk == FusionBoundaryPlanKind::JoinProbeExprAgg || node.opt_prefer_zeromat_star)) {
            bool peeled_filter = false;
            const bool upside_down = HasUpsideDownFixedDirStarJoin(node, peeled_filter);
            bool cost_approved = (selector3_approved_star.count(&node) != 0u);
            if (!cost_approved && peeled_filter && !upside_down) {
                std::vector<ExecNode *> peeled_star_joins;
                cost_approved = ShouldMarkStarZeroMatOnAgg(hw, node, peeled_star_joins, true);
            }
            if (upside_down || !cost_approved) {
                ClearStarZeroMatSpineRecursive(node, node.opt_pipeline_stage_id, 0);
                fk = FusionBoundaryPlanKind::None;
            }
        }
        // Under Tier2Spec (unless forced E3/E4), stamp Planner-Selected E5WholeStageJit or
        // AotTemplateId::AggTinyAlu strictly on eligible AGGREGATE nodes (never overwriting
        // Selector 2 expr_tier on FILTER/PROJECTION or forced E4Microtile nodes!).
        if (!forced_e3_e4 && node.kind == ExecNodeKind::AGGREGATE && !node.has_grouping_sets &&
            node.phys_plan.aot_template == AotTemplateId::None &&
            node.phys_plan.expr_tier != ExprExecTier::E5WholeStageJit) {
            if (fk == FusionBoundaryPlanKind::WholeStageE5Jit) {
                node.phys_plan.expr_tier = ExprExecTier::E5WholeStageJit;
            } else {
                bool has_fp = false;
                const bool linear_eligible = HasLinearScanFilterProjChild(node, has_fp) &&
                                             ChildFilterOrProjEligibleForAggTinyAlu(node);
                const bool generic_fused_eligible =
                    (!node.children.empty() && node.children[0] &&
                     node.groups.size() <= 8u &&
                     (node.expressions.size() <= 16u || node.groups.empty()));
                if (linear_eligible || generic_fused_eligible) {
                    if (node.phys_plan.expr_tier == ExprExecTier::E3BytecodeVM) {
                        node.phys_plan.expr_tier = ExprExecTier::AotCompiled;
                    }
                    node.phys_plan.aot_template = AotTemplateId::AggTinyAlu;
                }
            }
        }
        if (forced_e3_e4 && node.kind == ExecNodeKind::AGGREGATE) {
            node.phys_plan.aot_template = AotTemplateId::None;
            node.phys_plan.set_disable_spec_expr_flag = true;
        }
        if (!forced_variant.empty()) {
            node.opt_fusion_boundary = GpuFusionBoundaryKind::FUSION_NONE;
            node.phys_plan.fusion_boundary = GpuFusionBoundaryKind::FUSION_NONE;
            node.phys_plan.fusion_kind = FusionBoundaryPlanKind::None;
        } else {
        // Refine fusion_kind from Selector 3/4 decisions (ScanFilterAgg, TopNAgg, StarZeroMat).
        if ((fk == FusionBoundaryPlanKind::None || fk == FusionBoundaryPlanKind::LeanAot) &&
            node.kind == ExecNodeKind::AGGREGATE &&
            node.phys_plan.agg_strategy == AggStrategy::UngroupedFast &&
            node.phys_plan.aot_template != AotTemplateId::CondAffineSum &&
            node.phys_plan.aot_template != AotTemplateId::DecimalDiscountRevenue &&
            node.phys_plan.aot_template != AotTemplateId::LinearSumLift) {
            bool has_fp = false;
            if (HasLinearScanFilterProjChild(node, has_fp) &&
                IsUngroupedFixedWidthE5Eligible(node)) {
                fk = FusionBoundaryPlanKind::WholeStageE5Jit;
                node.phys_plan.expr_tier = ExprExecTier::E5WholeStageJit;
                node.phys_plan.aot_template = AotTemplateId::None;
            }
        }
        if (fk == FusionBoundaryPlanKind::None) {
            if (node.kind == ExecNodeKind::AGGREGATE && node.opt_prefer_zeromat_star) {
                fk = FusionBoundaryPlanKind::JoinProbeExprAgg;
            } else if (node.kind == ExecNodeKind::TOP_N &&
                       (node.phys_plan.sort_strategy == SortStrategy::TinyAluFusedTopN ||
                        PeelTopNToAggNode(node) != nullptr)) {
                fk = FusionBoundaryPlanKind::ScanExprTopN;
            } else if (node.phys_plan.expr_tier == ExprExecTier::E5WholeStageJit) {
                fk = FusionBoundaryPlanKind::WholeStageE5Jit;
            } else if (node.phys_plan.expr_tier == ExprExecTier::AotCompiled &&
                       node.phys_plan.aot_template != AotTemplateId::None) {
                fk = FusionBoundaryPlanKind::LeanAot;
            } else if (node.kind == ExecNodeKind::AGGREGATE) {
                bool has_fp = false;
                if (HasLinearScanFilterProjChild(node, has_fp) &&
                    (has_fp || node.phys_plan.agg_strategy == AggStrategy::UngroupedFast)) {
                    fk = FusionBoundaryPlanKind::LeanAot;
                }
            }
        }
        node.phys_plan.fusion_kind = fk;
        node.phys_plan.fusion_boundary = MapPlanFusionToLegacy(fk);
        node.opt_fusion_boundary = node.phys_plan.fusion_boundary;
        if (fk != FusionBoundaryPlanKind::None) {
            ++classified_count;
        }
        }
    }

    for (size_t c = 0u; c < node.children.size(); ++c) {
        if (node.children[c]) {
            SyncFusionAndStageFieldsRecursive(*node.children[c], hw, tier, forced_variant,
                                              dict_propagation_disabled, selector3_approved_star,
                                              classified_count, depth + 1);
        }
    }
}

} // namespace

void RunSelector3AggStrategyAndAqe(ExecNode &root,
                                   const GpuHardwareCostProfile &hw,
                                   ExecutionTier tier,
                                   const std::string &forced_variant,
                                   const DagCtePlanSummary &dag_summary,
                                   PhysicalPlanSelectionReport &report) {
    const uint64_t vram_budget =
        EffectiveQueryVramBudgetBytes(hw, report.effective_vram_budget_bytes);
    RunSelector3Recursive(root, hw, tier, forced_variant, dag_summary, vram_budget, report, 0);
}

void RunSelector5FusionBoundary(ExecNode &root,
                                const GpuHardwareCostProfile &hw,
                                ExecutionTier tier,
                                const std::string &forced_variant,
                                const DagCtePlanSummary &dag_summary,
                                bool dict_propagation_disabled,
                                PhysicalPlanSelectionReport &report) {
    const bool disable_spec = (tier == ExecutionTier::Tier1Base);
    std::unordered_set<const ExecNode *> selector3_approved_star;
    if (!disable_spec && forced_variant.empty()) {
        CollectApprovedStarAggNodesRec(root, selector3_approved_star, 0);
    }
    GpuFusionBoundaryStats fb_stats;
    RunGpuFusionBoundaryPlanner(root, hw, dag_summary, disable_spec, forced_variant, &fb_stats);
    report.pipeline_stages_sliced = fb_stats.pipeline_stages_sliced;
    report.dict_demand_nodes_annotated =
        (disable_spec || dict_propagation_disabled) ? 0u : fb_stats.dict_demand_nodes_annotated;

    uint32_t classified_nodes = 0u;
    SyncFusionAndStageFieldsRecursive(root, hw, tier, forced_variant, dict_propagation_disabled,
                                      selector3_approved_star, classified_nodes, 0);
    const uint32_t legacy_classified =
        fb_stats.fusion_join_probe_agg + fb_stats.fusion_scan_expr_topn +
        fb_stats.fusion_whole_stage_e5_jit + fb_stats.fusion_lean_aot;
    report.fusion_boundaries_classified = std::max(legacy_classified, classified_nodes);
}

} // namespace physical_selectors
} // namespace tenzza
} // namespace duckdb
